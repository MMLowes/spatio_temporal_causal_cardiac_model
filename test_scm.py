"""
test_scm.py — inference and evaluation for CombinedModelSCM.

Tasks (--task):
  sequence_completion_training
      Reconstruct the first training subject using its stored latent code.

  sequence_completion_test
      Per-patient test-time optimisation: fit a fresh shape latent code to
      each test subject's single observed frame, then reconstruct the full
      cardiac sequence.

      Freeze contract (enforced by CombinedModelSCM with test=True):
        - SdfDecoder        → frozen (requires_grad=False)
        - ClinicalSCM       → frozen (requires_grad=False)
        - Projection MLP    → frozen (requires_grad=False)
        - lat_vecs[subject] → ONLY parameter optimised

  sequence_generation
      Sample new shape codes from the training latent distribution and
      reconstruct sequences for a specified demographic condition.
      Condition is set in specs["generation_specs"]["condition_raw"].

  sequence_generation_similarconditions
      Same as sequence_generation but demographics come from the test CSV.

  sequence_counterfactual
      For each test subject: fix their shape latent, apply a do-intervention
      via the SCM (Pearl three-step), reconstruct the counterfactual sequence.

      Where to specify interventions
      ──────────────────────────────
      Option 1 — command line (single intervention scenario):
          --intervention sbp=180
          --intervention sbp=180,bmi=35   (multiple nodes at once)

      Option 2 — specs.json (multiple scenarios run in one pass):
          "counterfactual_specs": {
            "n_subjects": 10,
            "interventions": [
              {"sbp": 180},
              {"sbp": 110},
              {"bmi": 35}
            ]
          }
      CLI overrides specs.json when provided.

      Requires running sequence_completion_test first to save per-subject
      latent codes (used unless the training lat_vecs happen to be the right
      size for the test set).

Usage examples:
    python test_scm.py --exp_dir experiments/experiment_scm/ --resume last \\
                       --task sequence_completion_test

    python test_scm.py --exp_dir experiments/experiment_scm/ --resume last \\
                       --task sequence_counterfactual --intervention sbp=180

    python test_scm.py --exp_dir experiments/experiment_scm/ --resume last \\
                       --task sequence_counterfactual --intervention sbp=180,bmi=35
"""

import math
import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from models.causal.combined_model_scm import CombinedModelSCM
from models.causal.combined_model_scm_cinema import CombinedModelSCMCinema
from models.causal.combined_model_mlp import CombinedModelMLP
from dataloader.distancesamples_loader import DistanceSamplesLoader_wConditions
from utils.utils import convert_sdf_samples_to_ply, save_sdf_samples_as_nifti


# ---------------------------------------------------------------------------
# Helpers — demographics
# ---------------------------------------------------------------------------

def _load_demography(specs):
    """
    Return {subject_id: float32 tensor} from the demography CSV.
    Applies specs["column_mapping"] to translate SCM node names to CSV column names.
    """
    csv_path       = specs["demography_csv"]
    subject_id_col = specs.get("subject_id_col", "ID")
    node_order     = specs["scm_node_order"]
    mapping        = specs.get("column_mapping") or {}

    df          = pd.read_csv(csv_path).set_index(subject_id_col)
    resolved    = {node: mapping.get(node, node) for node in node_order}
    missing     = [f"{n}->{c}" for n, c in resolved.items() if c not in df.columns]
    if missing:
        raise ValueError(f"CSV columns not found in {csv_path}: {missing}")

    csv_columns = [resolved[n] for n in node_order]
    return {
        str(sid): torch.tensor(df.loc[sid, csv_columns].to_numpy(dtype=np.float32))
        for sid in df.index
    }


def _condition_tensor(demography, subject_id, device):
    if subject_id not in demography:
        raise KeyError(f"Subject '{subject_id}' not found in demography CSV.")
    return demography[subject_id].to(device)


# ---------------------------------------------------------------------------
# Helpers — latent codes and reconstruction
# ---------------------------------------------------------------------------

def _concat_code(model, condition, shape_code):
    """Build [condition_latent | shape_latent] on the model's device."""
    with torch.no_grad():
        cond_code = model.condition_encoder(condition.unsqueeze(0).to(model.device))
    return torch.cat([cond_code.squeeze(0), shape_code.to(model.device)], dim=0)


def _load_shape_code(model, exp_dir, sample_idx, id_name):
    """
    Return the per-subject shape latent saved by sequence_completion_test.
    The saved file contains [condition_latent | shape_latent]; we slice off
    the condition part to recover only the shape code.

    The fallback to training lat_vecs is intentionally absent: the training
    model's lat_vecs are indexed by TRAINING subject position, which has no
    meaningful correspondence to test subject position, so using them would
    silently produce wrong counterfactuals.
    """
    latent_path = os.path.join(exp_dir, "latent_codes", f"{id_name}_latent.npz")
    if not os.path.exists(latent_path):
        raise FileNotFoundError(
            f"No saved latent for '{id_name}' at {latent_path}. "
            "Run sequence_completion_test first to optimise and save per-subject latent codes."
        )
    saved = np.load(latent_path)["code"]
    # saved layout: [condition_latent (condition_latent_size,) | shape_latent (shape_latent_size,)]
    return torch.tensor(saved[model.condition_latent_size:], dtype=torch.float32).to(model.device)


# align_scale converts normalised SDF coordinates → mm — loaded from data/data_config.json
_DATA_CONFIG = json.load(open("data/data_config.json"))
_ALIGN_SCALE = _DATA_CONFIG["global_scale"] * _DATA_CONFIG.get("scale_margin", 1.0)


def reconstruct_timeseries(model, latent_code, retrieval_res, base_path, filename, t,
                           ds, save_nifti: bool = True):
    ply_out = os.path.join(base_path, "mesh_recon", f"mesh_{filename}.ply")
    os.makedirs(os.path.dirname(ply_out), exist_ok=True)

    g          = model.grid_extent
    voxel_size = (2 * g) / (retrieval_res - 1)

    pred_sdf = model.reconstruct_from_latent_code_time(latent_code, retrieval_res, t=t)

    if pred_sdf.min() > 0 or pred_sdf.max() < 0:
        print(f"  No zero-crossing at t={t} — skipping {filename}")
        return

    if save_nifti:
        sdf_out = os.path.join(base_path, "sdf_recon", f"sdf_{filename}.nii")
        os.makedirs(os.path.dirname(sdf_out), exist_ok=True)
        save_sdf_samples_as_nifti(
            pred_sdf.cpu(),
            voxel_grid_origin=[-g / _ALIGN_SCALE] * 3,
            voxel_size=voxel_size / _ALIGN_SCALE,
            sdf_filename_out=sdf_out,
        )
    # PLY saved in normalised units to match the GT aligned VTK meshes.
    # Do not pass scale — coordinates stay in the same space as the training data.
    convert_sdf_samples_to_ply(
        pred_sdf.cpu(),
        voxel_grid_origin=[-g] * 3,
        voxel_size=voxel_size,
        ply_filename_out=ply_out,
    )


def _sdf_grid_batch(model, latent_codes: list, retrieval_res: int, t: int,
                    ds: dict) -> list:
    """
    Decode the SDF grid for B subjects simultaneously at timepoint t.

    Processes B subjects × inference_chunk_size points per forward pass instead
    of one subject at a time, keeping the GPU much busier.

    Returns a list of B (retrieval_res³) tensors on CPU, already flipped to
    match the orientation of reconstruct_from_latent_code_time.
    """
    B   = len(latent_codes)
    dev = model.device
    g   = model.grid_extent
    N   = retrieval_res ** 3

    ax  = np.linspace(-g, g, retrieval_res)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')

    use_te = ds.get("time_encoding", False)
    if use_te:
        coords = torch.tensor(
            np.column_stack([X.ravel(), Y.ravel(), Z.ravel(),
                             np.full(N, np.cos(2 * np.pi * t / 100)),
                             np.full(N, np.sin(2 * np.pi * t / 100))]),
            dtype=torch.float32, device=dev,
        )
    else:
        coords = torch.tensor(
            np.column_stack([X.ravel(), Y.ravel(), Z.ravel(), np.full(N, float(t))]),
            dtype=torch.float32, device=dev,
        )

    latents   = torch.stack([lc.to(dev) for lc in latent_codes])  # (B, L)
    sdf_out   = [torch.zeros(N) for _ in range(B)]
    chunk     = model.inference_chunk_size

    with torch.no_grad():
        for start in range(0, N, chunk):
            end      = min(start + chunk, N)
            C        = end - start
            crds_exp = coords[start:end].unsqueeze(0).expand(B, -1, -1).reshape(B * C, -1)
            lats_exp = latents.unsqueeze(1).expand(-1, C, -1).reshape(B * C, -1)
            sdf_chunk = model.sdf_model(
                torch.cat([lats_exp, crds_exp], dim=1)
            ).squeeze(-1).reshape(B, C)
            for i in range(B):
                sdf_out[i][start:end] = sdf_chunk[i].cpu()

    shape = (retrieval_res, retrieval_res, retrieval_res)
    return [s.reshape(shape) for s in sdf_out]


def _save_sdf_as_ply(sdf_grid: torch.Tensor, grid_extent: float,
                     retrieval_res: int, ply_out: str, save_nifti: bool,
                     nifti_out: str = None):
    g          = grid_extent
    voxel_size = (2 * g) / (retrieval_res - 1)
    if sdf_grid.min() > 0 or sdf_grid.max() < 0:
        return False
    if save_nifti and nifti_out:
        os.makedirs(os.path.dirname(nifti_out), exist_ok=True)
        save_sdf_samples_as_nifti(
            sdf_grid.cpu(), voxel_grid_origin=[-g / _ALIGN_SCALE] * 3,
            voxel_size=voxel_size / _ALIGN_SCALE, sdf_filename_out=nifti_out,
        )
    os.makedirs(os.path.dirname(ply_out), exist_ok=True)
    convert_sdf_samples_to_ply(
        sdf_grid.cpu(), voxel_grid_origin=[-g] * 3, voxel_size=voxel_size,
        ply_filename_out=ply_out,
    )
    return True


def get_split_filenames(split, specs):
    return split[specs["split_dataset"]][specs["split_class"]]


# ---------------------------------------------------------------------------
# Helpers — dataloaders
# ---------------------------------------------------------------------------

def _make_dataloader(specs, split, test_mode, n_samples_test=None, test_timeframe=None,
                     batch_size=1, workers=1, shuffle=False):
    ds = specs["data_specs"]
    dataset = DistanceSamplesLoader_wConditions(
        specs["data_path"], split, test=test_mode,
        n_samples_test=n_samples_test or ds["test_samples_per_timestep"],
        test_timeframe=test_timeframe if test_timeframe is not None else ds["test_timeframe"],
        cache_in_memory=ds.get("cache_in_memory", False),
        demography_csv=specs.get("demography_csv"),
        subject_id_col=specs.get("subject_id_col", "ID"),
        scm_node_order=specs.get("scm_node_order"),
        column_mapping=specs.get("column_mapping"),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size, num_workers=workers,
        drop_last=False, shuffle=shuffle,
        pin_memory=True, persistent_workers=True,
    )


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def test(args, specs, ds):
    pl.seed_everything(specs["seed"])

    ckpt   = f"{args.resume}.ckpt" if args.resume == "last" else f"epoch={args.resume}.ckpt"
    resume = os.path.join(args.exp_dir,"checkpoints", ckpt)

    time_steps = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])

    if args.baseline:
        ModelClass = CombinedModelMLP
    elif args.cinema:
        ModelClass = CombinedModelSCMCinema
    else:
        ModelClass = CombinedModelSCM

    # ── sequence_completion_training ─────────────────────────────────────────
    if args.task == "sequence_completion_train":
        training_id = 1
        model = ModelClass.load_from_checkpoint(resume).cuda().eval()
        demography = _load_demography(specs)
        base_path  = os.path.join(args.exp_dir, "sequence_completion_training")
        os.makedirs(base_path, exist_ok=True)

        train_files = get_split_filenames(json.load(open(specs["TrainSplit"])), specs)
        id_name     = train_files[training_id]  
        shape_code  = model.lat_vecs.weight.data[training_id]
        condition   = _condition_tensor(demography, id_name, model.device)

        with torch.no_grad():
            concat_code  = _concat_code(model, condition, shape_code)
            subject_dir  = os.path.join(base_path, id_name)
            for t in time_steps:
                reconstruct_timeseries(
                    model, concat_code, args.retrieval_res, subject_dir,
                    f"{id_name}_{t}", t=t, ds=ds,
                )

    # ── sequence_completion_test ──────────────────────────────────────────────
    elif args.task == "sequence_completion_test":
        """
        Freeze contract:
          • SdfDecoder     — frozen  (test=True in __init__)
          • ClinicalSCM    — frozen  (test=True in __init__)
          • Projection MLP — frozen  (test=True in __init__)
          • lat_vecs       — optimised, one slot per pending subject

        Latent codes are saved to <exp_dir>/latent_codes/{id}_latent.npz.
        Subjects whose file already exists are skipped — re-run only adds
        the missing ones.
        """
        test_epochs = specs["test_specs"]["test_epochs"]
        test_split  = json.load(open(specs["TestSplit"], "r"))
        test_files  = get_split_filenames(test_split, specs)

        latent_dir = os.path.join(args.exp_dir, "latent_codes")
        recon_dir  = os.path.join(args.exp_dir, "sequence_completion_test")
        os.makedirs(latent_dir, exist_ok=True)
        os.makedirs(recon_dir,  exist_ok=True)

        pending = [sid for sid in test_files
                   if not os.path.exists(os.path.join(latent_dir, f"{sid}_latent.npz"))]
        n_done  = len(test_files) - len(pending)

        print(f"\nTest-time optimisation: {len(pending)} pending, {n_done} already done")
        if n_done:
            print(f"  Skipping {n_done} subjects — latents found in {latent_dir}")

        if pending:
            pending_split = {
                specs["split_dataset"]: {specs["split_class"]: pending}
            }

            # Load decoder + SCM weights. lat_vecs shape differs per run so
            # drop it before loading (strict=False would fail on size mismatch).
            trained_state = torch.load(resume, map_location="cpu")["state_dict"]
            trained_state.pop("lat_vecs.weight", None)
            test_model    = ModelClass(specs, test=True, n_subjects=len(pending))
            test_model.load_state_dict(trained_state, strict=False)

            # Verify the freeze contract
            assert not any(p.requires_grad for p in test_model.sdf_model.parameters()), \
                "SdfDecoder should be frozen in test mode"
            assert not any(p.requires_grad for p in test_model.condition_encoder.parameters()), \
                "condition_encoder (SCM + projector) should be frozen in test mode"
            assert any(p.requires_grad for p in test_model.lat_vecs.parameters()), \
                "lat_vecs should be trainable in test mode"

            print(f"  Frozen  : SdfDecoder, ClinicalSCM, projection MLP")
            print(f"  Trained : lat_vecs ({len(pending)} subjects)\n")

            test_dataloader = _make_dataloader(
                specs, pending_split, test_mode=True,
                n_samples_test=ds["test_samples_per_timestep"],
                test_timeframe=ds["test_timeframe"],
                batch_size=16, workers=16, shuffle=True,
            )

            exp_name     = os.path.basename(os.path.normpath(args.exp_dir))
            wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM",
                                       group=exp_name, job_type="test",
                                       name=f"{exp_name}/sequence_completion_test")
            trainer = pl.Trainer(
                accelerator="gpu", devices=-1, precision=32,
                max_epochs=test_epochs,
                logger=wandb_logger, log_every_n_steps=1,
            )
            trainer.fit(model=test_model, train_dataloaders=test_dataloader, ckpt_path=None)

            # ── Save latents + reconstruct newly optimised subjects ──────────
            test_model.eval()
            demography   = _load_demography(specs)
            save_nifti   = not args.no_nifti
            recon_batch  = args.recon_batch_size

            # Pre-compute concat codes (condition encoder runs once per subject)
            concat_codes = []
            with torch.no_grad():
                for sample_idx, id_name in enumerate(pending):
                    shape_code  = test_model.lat_vecs.weight.data[sample_idx]
                    condition   = _condition_tensor(demography, id_name, test_model.device)
                    concat_code = _concat_code(test_model, condition, shape_code)
                    np.savez(os.path.join(latent_dir, f"{id_name}_latent.npz"),
                             code=concat_code.cpu().numpy())
                    concat_codes.append(concat_code.detach())

        else:
            print("  All latent codes already saved — skipping optimisation.")

        # ── Reconstruct ALL subjects from saved latents ──────────────────────
        # Runs whether or not any subjects needed optimisation.
        # Loads the frozen model fresh so reconstruction is independent of
        # whether test_model was created above.
        recon_model = ModelClass.load_from_checkpoint(resume).cuda().eval()
        demography  = _load_demography(specs)
        save_nifti  = not args.no_nifti
        recon_batch = args.recon_batch_size

        all_codes = []
        for id_name in test_files:
            saved = np.load(os.path.join(latent_dir, f"{id_name}_latent.npz"))["code"]
            all_codes.append(
                torch.tensor(saved, dtype=torch.float32).to(recon_model.device)
            )

        print(f"\n  Reconstructing {len(test_files)} subjects × {len(time_steps)} "
              f"timepoints  (recon_batch={recon_batch}, nifti={save_nifti})")
        for t in time_steps:
            for b_start in range(0, len(test_files), recon_batch):
                b_ids   = test_files[b_start:b_start + recon_batch]
                b_codes = all_codes[b_start:b_start + recon_batch]
                grids   = _sdf_grid_batch(recon_model, b_codes,
                                          args.retrieval_res, t, ds)
                for id_name, sdf_grid in zip(b_ids, grids):
                    subject_dir = os.path.join(recon_dir, id_name)
                    ply_out   = os.path.join(subject_dir, "mesh_recon",
                                             f"mesh_{id_name}_{t}.ply")
                    nifti_out = os.path.join(subject_dir, "sdf_recon",
                                             f"sdf_{id_name}_{t}.nii")
                    ok = _save_sdf_as_ply(sdf_grid, recon_model.grid_extent,
                                          args.retrieval_res, ply_out,
                                          save_nifti, nifti_out)
                    if not ok:
                        print(f"  No zero-crossing: {id_name} t={t}")
            print(f"  t={t:3d}  done")

    elif args.task == "sequence_completion_test_single":
        """
        Freeze contract:
          • SdfDecoder     — frozen  (test=True in __init__)
          • ClinicalSCM    — frozen  (test=True in __init__)
          • Projection MLP — frozen  (test=True in __init__)
          • lat_vecs       — optimised, one slot per test subject

        Each subject's latent is initialised fresh and optimised for
        test_epochs gradient steps on the single observed timeframe.
        """
        test_epochs = specs["test_specs"]["test_epochs"]
        test_split  = json.load(open(specs["TestSplit"], "r"))
        test_files  = get_split_filenames(test_split, specs)
        if len(test_files) == 0:
            raise ValueError("Test split is empty.")

        # Only optimise a single test patient.
        id_name = test_files[1]
        n_test  = 1
        single_test_split = {
            **test_split,
            specs["split_dataset"]: {
                **test_split[specs["split_dataset"]],
                specs["split_class"]: [id_name],
            },
        }

        # Load decoder + SCM weights from training checkpoint.
        # lat_vecs.weight is dropped before loading: the shape differs (training
        # subject count vs. test subject count), and strict=False only skips
        # missing/unexpected keys, not size mismatches. Dropping it makes it a
        # missing key so strict=False skips it and lat_vecs is kept fresh.
        trained_state = torch.load(resume, map_location="cpu")["state_dict"]
        trained_state.pop("lat_vecs.weight", None)
        test_model    = ModelClass(specs, test=True, n_subjects=n_test)
        test_model.load_state_dict(trained_state, strict=False)

        # Verify the freeze contract
        assert not any(p.requires_grad for p in test_model.sdf_model.parameters()), \
            "SdfDecoder should be frozen in test mode"
        assert not any(p.requires_grad for p in test_model.condition_encoder.parameters()), \
            "condition_encoder (SCM + projector) should be frozen in test mode"
        assert any(p.requires_grad for p in test_model.lat_vecs.parameters()), \
            "lat_vecs should be trainable in test mode"

        print(f"\nTest-time optimisation: {n_test} subject × {test_epochs} epochs")
        print("  Frozen  : SdfDecoder, ClinicalSCM, projection MLP")
        print("  Trained : lat_vecs (one slot per subject)\n")

        # Each epoch iterates over the selected test subject once (one gradient
        # step per epoch). max_epochs=test_epochs gives exactly test_epochs
        # gradient steps for the patient latent.
        test_dataloader = _make_dataloader(
            specs, single_test_split, test_mode=True,
            n_samples_test=ds["test_samples_per_timestep"],
            test_timeframe=ds["test_timeframe"],
            batch_size=16, workers=16, shuffle=True,
        )

        latent_dir = os.path.join(args.exp_dir, "latent_codes")
        recon_dir  = os.path.join(args.exp_dir, "sequence_completion_test_single")
        os.makedirs(latent_dir, exist_ok=True)
        os.makedirs(recon_dir,  exist_ok=True)

        latent_path = os.path.join(latent_dir, f"{id_name}_latent.npz")
        if os.path.exists(latent_path):
            print(f"  Latent for '{id_name}' already saved — skipping optimisation.")
        else:
            exp_name     = os.path.basename(os.path.normpath(args.exp_dir))
            wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM",
                                       group=exp_name, job_type="test",
                                       name=f"{exp_name}/sequence_completion_test_single")
            trainer = pl.Trainer(
                accelerator="gpu", devices=-1, precision=32,
                max_epochs=test_epochs,
                logger=wandb_logger, log_every_n_steps=1,
            )
            trainer.fit(model=test_model, train_dataloaders=test_dataloader, ckpt_path=None)

            test_model.eval()
            demography_s = _load_demography(specs)
            with torch.no_grad():
                shape_code  = test_model.lat_vecs.weight.data[0]
                condition   = _condition_tensor(demography_s, id_name, test_model.device)
                concat_code = _concat_code(test_model, condition, shape_code)
                np.savez(latent_path, code=concat_code.cpu().numpy())

        # Always reconstruct from the saved latent (covers re-runs with fixed code)
        recon_model = ModelClass.load_from_checkpoint(resume).cuda().eval()
        save_nifti  = not args.no_nifti
        recon_batch = args.recon_batch_size
        saved_code  = np.load(latent_path)["code"]
        concat_code = torch.tensor(saved_code, dtype=torch.float32).to(recon_model.device)
        subject_dir = os.path.join(recon_dir, id_name)

        print(f"\n  Reconstructing {id_name}  (nifti={save_nifti})")
        for t in time_steps:
            grids = _sdf_grid_batch(recon_model, [concat_code], args.retrieval_res, t, ds)
            ply_out   = os.path.join(subject_dir, "mesh_recon", f"mesh_{id_name}_{t}.ply")
            nifti_out = os.path.join(subject_dir, "sdf_recon",  f"sdf_{id_name}_{t}.nii")
            ok = _save_sdf_as_ply(grids[0], recon_model.grid_extent,
                                  args.retrieval_res, ply_out, save_nifti, nifti_out)
            if not ok:
                print(f"  No zero-crossing at t={t}")
        print("  Done.")

    # ── sequence_generation ──────────────────────────────────────────────────
    elif args.task == "sequence_generation":
        model = ModelClass.load_from_checkpoint(resume).cuda().eval()
        demography = _load_demography(specs)
        base_path  = os.path.join(args.exp_dir, "sequence_generation")
        os.makedirs(base_path, exist_ok=True)

        gen_specs    = specs.get("generation_specs", {})
        n_examples   = gen_specs.get("n_examples", 5)
        gen_cond_raw = gen_specs.get("condition_raw")
        if gen_cond_raw is None:
            raise ValueError(
                "Set specs['generation_specs']['condition_raw'] to a dict "
                "{node_name: value} in natural units (e.g. age, sbp, bmi …)."
            )

        node_order    = specs["scm_node_order"]
        condition_vec = torch.tensor(
            [gen_cond_raw[n] for n in node_order], dtype=torch.float32
        ).to(model.device)

        # Fit a Gaussian to the training shape codes for plausible sampling
        data           = model.lat_vecs.weight.data.detach().cpu()
        estimated_mean = data.mean(dim=0)
        estimated_cov  = (data - estimated_mean).T @ (data - estimated_mean) / data.size(0)
        mvn            = torch.distributions.MultivariateNormal(estimated_mean, estimated_cov)

        with torch.no_grad():
            cond_code = model.condition_encoder(condition_vec.unsqueeze(0)).squeeze(0)
            for ex in range(n_examples):
                shape_code  = mvn.sample((1,)).squeeze().to(model.device)
                concat_code = torch.cat([cond_code, shape_code], dim=0)
                ex_dir      = os.path.join(base_path, f"sample_{str(ex).zfill(2)}")
                os.makedirs(ex_dir, exist_ok=True)
                np.savez(os.path.join(ex_dir, f"{ex}_latent.npz"),
                         code=concat_code.cpu().numpy())
                for t in time_steps:
                    reconstruct_timeseries(
                        model, concat_code, args.retrieval_res, ex_dir,
                        f"{ex}_{str(t).zfill(2)}", t=t, ds=ds,
                    )

    # ── sequence_generation_similarconditions ────────────────────────────────
    elif args.task == "sequence_generation_similarconditions":
        model = ModelClass.load_from_checkpoint(resume).cuda().eval()
        demography = _load_demography(specs)
        base_path  = os.path.join(args.exp_dir, "sequence_generation_similarconditions")
        os.makedirs(base_path, exist_ok=True)

        n_examples = specs.get("generation_specs", {}).get("n_examples", 1)
        test_files = get_split_filenames(json.load(open(specs["TestSplit"], "r")), specs)

        data           = model.lat_vecs.weight.data.detach().cpu()
        estimated_mean = data.mean(dim=0)
        estimated_cov  = (data - estimated_mean).T @ (data - estimated_mean) / data.size(0)
        mvn            = torch.distributions.MultivariateNormal(estimated_mean, estimated_cov)

        with torch.no_grad():
            for id_name in test_files:
                condition = _condition_tensor(demography, id_name, model.device)
                cond_code = model.condition_encoder(condition.unsqueeze(0)).squeeze(0)
                subject_dir = os.path.join(base_path, id_name)
                for ex in range(n_examples):
                    shape_code  = mvn.sample((1,)).squeeze().cuda()
                    concat_code = torch.cat([cond_code, shape_code], dim=0)
                    for t in time_steps:
                        reconstruct_timeseries(
                            model, concat_code, args.retrieval_res, subject_dir,
                            f"{id_name}_{str(ex).zfill(2)}_{str(t).zfill(2)}", t=t, ds=ds,
                        )

    # ── sequence_counterfactual ──────────────────────────────────────────────
    elif args.task == "sequence_counterfactual":
        """
        Where to specify interventions
        ───────────────────────────────
        CLI  : --intervention sbp=180        (single scenario, value is float)
               --intervention sbp=180,bmi=35 (multiple nodes in one scenario)
               Overrides specs.json when provided.

        JSON : experiments/experiment_scm/specs.json
               "counterfactual_specs": {
                 "n_subjects": 10,
                 "interventions": [
                   {"sbp": 180},
                   {"sbp": 110},
                   {"bmi": 35}
                 ]
               }
               Each dict in the list is a separate scenario run for every subject.
        """
        model = ModelClass.load_from_checkpoint(resume).cuda().eval()
        demography = _load_demography(specs)
        base_path  = os.path.join(args.exp_dir, "sequence_counterfactual")
        os.makedirs(base_path, exist_ok=True)

        # Resolve interventions: CLI overrides specs.json
        if args.intervention:
            interventions = [args.intervention]  # already parsed to dict
        else:
            cf_specs      = specs.get("counterfactual_specs", {})
            interventions = cf_specs.get("interventions", [])
            if not interventions:
                raise ValueError(
                    "No interventions found. Either pass --intervention node=value "
                    "or set specs['counterfactual_specs']['interventions']."
                )

        cf_specs   = specs.get("counterfactual_specs", {})
        test_files = get_split_filenames(json.load(open(specs["TestSplit"], "r")), specs)
        n_subjects = cf_specs.get("n_subjects", len(test_files))

        save_nifti  = not args.no_nifti
        recon_batch = args.recon_batch_size
        subjects    = test_files[:n_subjects]

        print(f"\nCounterfactual generation — {n_subjects} subjects")
        for interv in interventions:
            label = ", ".join(f"do({k}={v})" for k, v in interv.items())
            print(f"  Scenario: {label}")
        print(f"  recon_batch={recon_batch}  nifti={save_nifti}\n")

        # ── Pre-compute all factual + CF codes (condition encoder runs once) ──
        factual_codes       = []
        cf_codes_per_interv = {i: [] for i in range(len(interventions))}

        with torch.no_grad():
            for sample_idx, id_name in enumerate(subjects):
                condition  = _condition_tensor(demography, id_name, model.device)
                shape_code = _load_shape_code(model, args.exp_dir, sample_idx, id_name)
                factual_codes.append(_concat_code(model, condition, shape_code))

                for i, interv in enumerate(interventions):
                    cf_cond = model.condition_encoder.counterfactual_encode(
                        condition.unsqueeze(0), interv
                    ).squeeze(0)
                    cf_codes_per_interv[i].append(
                        torch.cat([cf_cond, shape_code], dim=0)
                    )

        # ── Batch reconstruction: timepoints outer, batched subjects inner ───
        for t in time_steps:
            # Factual
            for b in range(0, len(subjects), recon_batch):
                b_ids = subjects[b:b + recon_batch]
                grids = _sdf_grid_batch(model, factual_codes[b:b + recon_batch],
                                        args.retrieval_res, t, ds)
                for id_name, grid in zip(b_ids, grids):
                    subj_dir = os.path.join(base_path, id_name)
                    fn = f"{id_name}_factual_{str(t).zfill(2)}"
                    _save_sdf_as_ply(
                        grid, model.grid_extent, args.retrieval_res,
                        ply_out=os.path.join(subj_dir, "mesh_recon", f"mesh_{fn}.ply"),
                        save_nifti=save_nifti,
                        nifti_out=os.path.join(subj_dir, "sdf_recon", f"sdf_{fn}.nii"),
                    )

            # Counterfactual — one batch pass per scenario
            for i, interv in enumerate(interventions):
                interv_label = "_".join(f"{k}{v}" for k, v in interv.items())
                for b in range(0, len(subjects), recon_batch):
                    b_ids = subjects[b:b + recon_batch]
                    grids = _sdf_grid_batch(model,
                                            cf_codes_per_interv[i][b:b + recon_batch],
                                            args.retrieval_res, t, ds)
                    for id_name, grid in zip(b_ids, grids):
                        subj_dir = os.path.join(base_path, id_name)
                        fn = f"{id_name}_{interv_label}_{str(t).zfill(2)}"
                        _save_sdf_as_ply(
                            grid, model.grid_extent, args.retrieval_res,
                            ply_out=os.path.join(subj_dir, "mesh_recon", f"mesh_{fn}.ply"),
                            save_nifti=save_nifti,
                            nifti_out=os.path.join(subj_dir, "sdf_recon", f"sdf_{fn}.nii"),
                        )

            print(f"  t={t:3d}  done")

    else:
        raise ValueError(
            f"Unknown task '{args.task}'. Choose from: sequence_completion_training, "
            "sequence_completion_test, sequence_generation, "
            "sequence_generation_similarconditions, sequence_counterfactual"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_intervention(s):
    """
    Parse 'sbp=180' or 'sbp=180,bmi=35' into a dict {node: float}.
    Called by argparse for --intervention.
    """
    result = {}
    for pair in s.split(","):
        pair = pair.strip()
        if "=" not in pair:
            raise argparse.ArgumentTypeError(
                f"Invalid intervention '{pair}'. Expected format: node=value "
                "(e.g. sbp=180 or sbp=180,bmi=35)"
            )
        key, val = pair.split("=", 1)
        try:
            result[key.strip()] = float(val.strip())
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Value for '{key}' must be numeric, got '{val}'."
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SCM-conditioned INR inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--exp_dir", "-e", default="./experiments/experiment_scm/",
        help="Experiment directory containing specs.json.",
    )
    parser.add_argument(
        "--resume", "-r", default="last",
        help="Checkpoint to load: integer epoch number or 'last'.",
    )
    parser.add_argument(
        "--task", "-t", default="sequence_completion_test",
        help=(
            "sequence_completion_training | sequence_completion_test | "
            "sequence_generation | sequence_generation_similarconditions | "
            "sequence_counterfactual"
        ),
    )
    parser.add_argument(
        "--intervention", "-i",
        type=_parse_intervention,
        default=None,
        metavar="node=value[,node=value…]",
        help=(
            "Counterfactual intervention for sequence_counterfactual. "
            "Examples: --intervention sbp=180  |  --intervention sbp=180,bmi=35. "
            "Overrides specs['counterfactual_specs']['interventions'] when provided."
        ),
    )
    parser.add_argument("--retrieval_res", "-res", default=128, type=int)
    parser.add_argument(
        "--recon_batch_size", "-rb", default=8, type=int,
        help="Subjects per batched reconstruction pass (higher = more GPU throughput, "
             "more VRAM). Default 8.",
    )
    parser.add_argument(
        "--no_nifti", action="store_true",
        help="Skip saving NIfTI SDF files (saves time and disk space; PLY meshes still saved).",
    )
    parser.add_argument(
        "--cinema", action="store_true",
        help="Load a CombinedModelSCMCinema checkpoint (SIREN + FiLM decoder).",
    )
    parser.add_argument(
        "--baseline", action="store_true",
        help="Load a CombinedModelMLP checkpoint (plain MLP condition encoder).",
    )

    args  = parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    ds    = specs["data_specs"]
    print("Experiment:", args.exp_dir)
    print(specs.get("Description", ""))

    test(args, specs, ds)
