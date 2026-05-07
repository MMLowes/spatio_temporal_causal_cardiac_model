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
    latent_path = os.path.join(exp_dir, "sequence_completion_test", f"{id_name}_latent.npz")
    if not os.path.exists(latent_path):
        raise FileNotFoundError(
            f"No saved latent for '{id_name}' at {latent_path}. "
            "Run sequence_completion_test first to optimise and save per-subject latent codes."
        )
    saved = np.load(latent_path)["code"]
    # saved layout: [condition_latent (condition_latent_size,) | shape_latent (shape_latent_size,)]
    return torch.tensor(saved[model.condition_latent_size:], dtype=torch.float32).to(model.device)


def reconstruct_timeseries(model, latent_code, retrieval_res, base_path, filename, t, ds):
    
    sdf_out = os.path.join(base_path, "sdf_recon", f"sdf_{filename}.nii")
    ply_out  = os.path.join(base_path, "mesh_recon", f"mesh_{filename}.ply")
    os.makedirs(os.path.dirname(sdf_out), exist_ok=True)
    os.makedirs(os.path.dirname(ply_out), exist_ok=True)

    g            = model.grid_extent
    voxel_size   = (2 * g) / (retrieval_res - 1)
    voxel_origin = [-g * 2] * 3

    pred_sdf = model.reconstruct_from_latent_code_time(
        latent_code, retrieval_res, t=t
    )
    pred_sdf = torch.flip(pred_sdf, [0, 1])

    if pred_sdf.min() > 0 or pred_sdf.max() < 0:
        print(f"  No zero-crossing at t={t} — skipping {filename}")
        return

    save_sdf_samples_as_nifti(pred_sdf.cpu(), voxel_origin, voxel_size, sdf_out)
    convert_sdf_samples_to_ply(pred_sdf.cpu(), voxel_origin, voxel_size, ply_out,
                                scale=1.0 / g)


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
        time_normalization=ds["time_normalization"],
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


    # ── sequence_completion_training ─────────────────────────────────────────
    if args.task == "sequence_completion_training":
        training_id = 1
        model = CombinedModelSCM.load_from_checkpoint(resume).cuda().eval()
        demography = _load_demography(specs)
        base_path  = os.path.join(args.exp_dir, "sequence_completion_training")
        os.makedirs(base_path, exist_ok=True)

        train_files = get_split_filenames(json.load(open(specs["TrainSplit"])), specs)
        id_name     = train_files[training_id]  
        shape_code  = model.lat_vecs.weight.data[training_id]
        condition   = _condition_tensor(demography, id_name, model.device)

        with torch.no_grad():
            concat_code = _concat_code(model, condition, shape_code)
            for t in time_steps:
                reconstruct_timeseries(
                    model, concat_code, args.retrieval_res, base_path,
                    f"{id_name}_{t}", t=t, ds=ds,
                )

    # ── sequence_completion_test ──────────────────────────────────────────────
    elif args.task == "sequence_completion_test":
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
        n_test      = len(test_files)

        # Load decoder + SCM weights from training checkpoint.
        # lat_vecs is intentionally re-initialised for test subjects (strict=False
        # silently ignores the size mismatch vs. training num_examples).
        trained_state = torch.load(resume, map_location="cpu")["state_dict"]
        test_model    = CombinedModelSCM(specs, test=True, n_subjects=n_test)
        test_model.load_state_dict(trained_state, strict=False)

        # Verify the freeze contract
        assert not any(p.requires_grad for p in test_model.sdf_model.parameters()), \
            "SdfDecoder should be frozen in test mode"
        assert not any(p.requires_grad for p in test_model.condition_encoder.parameters()), \
            "condition_encoder (SCM + projector) should be frozen in test mode"
        assert any(p.requires_grad for p in test_model.lat_vecs.parameters()), \
            "lat_vecs should be trainable in test mode"

        print(f"\nTest-time optimisation: {n_test} subjects × {test_epochs} epochs")
        print("  Frozen  : SdfDecoder, ClinicalSCM, projection MLP")
        print("  Trained : lat_vecs (one slot per subject)\n")

        # Each epoch iterates over all test subjects once (one gradient step per
        # subject per epoch). max_epochs=test_epochs gives exactly test_epochs
        # gradient steps per subject latent.
        test_dataloader = _make_dataloader(
            specs, test_split, test_mode=True,
            n_samples_test=ds["test_samples_per_timestep"],
            test_timeframe=ds["test_timeframe"],
            batch_size=1, workers=1, shuffle=True,
        )

        wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM")
        trainer = pl.Trainer(
            accelerator="gpu", devices=-1, precision=32,
            max_epochs=test_epochs,          # exactly test_epochs steps per subject
            logger=wandb_logger, log_every_n_steps=1,
        )
        trainer.fit(model=test_model, train_dataloaders=test_dataloader, ckpt_path=None)

        # ── Reconstruct full sequences with optimised latents ────────────────
        base_path = os.path.join(args.exp_dir, "sequence_completion_test")
        os.makedirs(base_path, exist_ok=True)

        test_model.eval()
        demography = _load_demography(specs)

        with torch.no_grad():
            for sample_idx, id_name in enumerate(test_files):
                # lat_vecs[sample_idx] is the latent optimised for this subject
                shape_code  = test_model.lat_vecs.weight.data[sample_idx]
                condition   = _condition_tensor(demography, id_name, test_model.device)
                concat_code = _concat_code(test_model, condition, shape_code)

                # Save latent for downstream use (e.g. sequence_counterfactual)
                np.savez(
                    os.path.join(base_path, f"{id_name}_latent.npz"),
                    code=concat_code.cpu().numpy(),
                )
                for t in time_steps:
                    reconstruct_timeseries(
                        test_model, concat_code, args.retrieval_res, base_path,
                        f"{id_name}_{t}", t=t, ds=ds,
                    )

    # ── sequence_generation ──────────────────────────────────────────────────
    elif args.task == "sequence_generation":
        model = CombinedModelSCM.load_from_checkpoint(resume).cuda().eval()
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
                np.savez(os.path.join(base_path, f"{ex}_latent.npz"),
                         code=concat_code.cpu().numpy())
                for t in time_steps:
                    reconstruct_timeseries(
                        model, concat_code, args.retrieval_res, base_path,
                        f"{ex}_{str(t).zfill(2)}", t=t, ds=ds,
                    )

    # ── sequence_generation_similarconditions ────────────────────────────────
    elif args.task == "sequence_generation_similarconditions":
        model = CombinedModelSCM.load_from_checkpoint(resume).cuda().eval()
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
                for ex in range(n_examples):
                    shape_code  = mvn.sample((1,)).squeeze().cuda()
                    concat_code = torch.cat([cond_code, shape_code], dim=0)
                    for t in time_steps:
                        reconstruct_timeseries(
                            model, concat_code, args.retrieval_res, base_path,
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
        model = CombinedModelSCM.load_from_checkpoint(resume).cuda().eval()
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

        print(f"\nCounterfactual generation — {n_subjects} subjects")
        for interv in interventions:
            label = ", ".join(f"do({k}={v})" for k, v in interv.items())
            print(f"  Scenario: {label}")
        print()

        with torch.no_grad():
            for sample_idx, id_name in enumerate(test_files[:n_subjects]):
                condition  = _condition_tensor(demography, id_name, model.device)
                shape_code = _load_shape_code(model, args.exp_dir, sample_idx, id_name)

                # Factual reconstruction (observed demographics, optimised shape)
                factual_code = _concat_code(model, condition, shape_code)
                for t in time_steps:
                    reconstruct_timeseries(
                        model, factual_code, args.retrieval_res, base_path,
                        f"{id_name}_factual_{str(t).zfill(2)}", t=t, ds=ds,
                    )

                # Counterfactual reconstructions (intervened demographics, same shape)
                for interv in interventions:
                    interv_label = "_".join(f"{k}{v}" for k, v in interv.items())
                    print(f"  {id_name}  do({interv_label})")

                    cf_cond = model.condition_encoder.counterfactual_encode(
                        condition.unsqueeze(0), interv
                    ).squeeze(0)
                    cf_concat = torch.cat([cf_cond, shape_code], dim=0)
                    for t in time_steps:
                        reconstruct_timeseries(
                            model, cf_concat, args.retrieval_res, base_path,
                            f"{id_name}_{interv_label}_{str(t).zfill(2)}", t=t, ds=ds,
                        )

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
        "--intervention",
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

    args  = parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    ds    = specs["data_specs"]
    print("Experiment:", args.exp_dir)
    print(specs.get("Description", ""))

    test(args, specs, ds)
