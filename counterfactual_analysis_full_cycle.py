"""
counterfactual_analysis_full_cycle.py

Like counterfactual_analysis.py but optimises latent codes on the FULL cardiac
cycle (all 20 timepoints) rather than a single test frame.

Optimising on all timeframes produces latent codes that capture the complete 4D
motion — better suited for volume-timeseries and ejection-fraction analysis than
codes fitted to a single snapshot.

Epoch recommendation
────────────────────
Single-frame test uses test_epochs (default 800) on one snapshot with
test_samples_per_timestep (default 8000) points.  Full-cycle uses all 20
timeframes with train_samples_per_timestep (default 800) points each = 16 000
samples per epoch.  We default to 2 × test_epochs (1600), giving ~4× the total
gradient steps of single-frame optimisation.  Increase to 3200+ for a stricter
fit; reduce if you hit OOM.

Latent codes → <exp_dir>/latent_codes_full/{id}_latent.npz
Results      → <exp_dir>/counterfactual_analysis_full/

Usage
─────
  # Optimise (auto-skips subjects already saved)
  python counterfactual_analysis_full_cycle.py \\
      --exp_dir experiments/experiment_scm/ --resume last --task optimise

  # Volume distribution
  python counterfactual_analysis_full_cycle.py \\
      --exp_dir experiments/experiment_scm/ --resume last \\
      --task volume_distribution --intervention female=1

  # Volume timeseries
  python counterfactual_analysis_full_cycle.py \\
      --exp_dir experiments/experiment_scm/ --resume last \\
      --task volume_timeseries --intervention female=1

  # All three in one go
  python counterfactual_analysis_full_cycle.py \\
      --exp_dir experiments/experiment_scm/ --resume last \\
      --task all --intervention female=1
"""

import argparse
import json
import os
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger

from dataloader.distancesamples_loader import DistanceSamplesLoader_wConditions
from models.causal.combined_model_scm import CombinedModelSCM
from models.causal.combined_model_scm_cinema import CombinedModelSCMCinema
from models.causal.combined_model_mlp import CombinedModelMLP

# Reuse all analysis helpers from the standard script
from counterfactual_analysis import (
    parse_intervention,
    _load_demography,
    _condition_tensor,
    build_groups,
    make_intervention_dict,
    task_volume_distribution,
    task_volume_timeseries,
    _sdf_grid_batch,
    _save_ply,
    TO_ML,
    _ALIGN_SCALE,
)

LATENT_SUBDIR = "latent_codes_full"
RESULTS_SUBDIR = "counterfactual_analysis_full"


# ---------------------------------------------------------------------------
# Shape code helpers
# ---------------------------------------------------------------------------

def _latent_dir(exp_dir: str) -> str:
    return os.path.join(exp_dir, LATENT_SUBDIR)


def _load_shape_codes_full(exp_dir: str, test_files: list,
                           condition_latent_size: int) -> dict:
    """
    Load per-subject shape latent codes from latent_codes_full/.

    Raises FileNotFoundError with clear instructions if any are missing.
    """
    latent_dir = _latent_dir(exp_dir)
    codes, missing = {}, []
    for sid in test_files:
        path = os.path.join(latent_dir, f"{sid}_latent.npz")
        if not os.path.exists(path):
            missing.append(sid)
            continue
        saved = np.load(path)["code"]
        codes[sid] = torch.tensor(saved[condition_latent_size:], dtype=torch.float32)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} full-cycle shape codes missing from {latent_dir}.\n"
            "Run first:  python counterfactual_analysis_full_cycle.py --task optimise"
        )
    return codes


# ---------------------------------------------------------------------------
# Dataloader
# ---------------------------------------------------------------------------

def _make_full_cycle_dataloader(specs, split, batch_size=16, workers=8):
    """
    Training-mode dataloader restricted to the given split subjects.
    Samples from ALL timeframes — the full cardiac cycle.
    """
    ds = specs["data_specs"]
    dataset = DistanceSamplesLoader_wConditions(
        specs["data_path"], split, test=False,   # all timeframes
        n_samples_test=ds["test_samples_per_timestep"],
        test_timeframe=ds.get("test_timeframe", 0),
        cache_in_memory=ds.get("cache_in_memory", False),
        demography_csv=specs.get("demography_csv"),
        subject_id_col=specs.get("subject_id_col", "ID"),
        scm_node_order=specs.get("scm_node_order"),
        column_mapping=specs.get("column_mapping"),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size, num_workers=workers,
        drop_last=False, shuffle=True,
        pin_memory=True, persistent_workers=True,
    )


# ---------------------------------------------------------------------------
# concat / load helpers (mirrors test_scm.py)
# ---------------------------------------------------------------------------

def _concat_code(model, condition: torch.Tensor,
                 shape_code: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        cond_latent = model.condition_encoder(condition.unsqueeze(0)).squeeze(0)
    return torch.cat([cond_latent, shape_code], dim=0)


# ---------------------------------------------------------------------------
# Full-cycle optimisation
# ---------------------------------------------------------------------------

def optimize_full_cycle_latents(args, specs, ModelClass, test_split, test_files):
    """
    Test-time optimisation on the full cardiac cycle.

    Freeze contract (same as sequence_completion_test):
      SdfDecoder, ClinicalSCM, projection MLP — frozen
      lat_vecs                                 — optimised, one slot per subject

    Subjects whose latent already exists in latent_codes_full/ are skipped.
    After training, latents are saved and a full-cycle reconstruction is written
    to sequence_completion_test_full/.
    """
    latent_dir = _latent_dir(args.exp_dir)
    recon_dir  = os.path.join(args.exp_dir, "sequence_completion_test_full")
    os.makedirs(latent_dir, exist_ok=True)
    os.makedirs(recon_dir,  exist_ok=True)

    ds          = specs["data_specs"]
    time_steps  = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])
    test_epochs = args.full_epochs or (2 * specs["test_specs"]["test_epochs"])

    ckpt_dir = os.path.join(args.exp_dir, "checkpoints")
    resume   = (os.path.join(ckpt_dir, "last.ckpt") if args.resume == "last"
                else os.path.join(ckpt_dir, f"epoch={args.resume}.ckpt"))

    pending = [sid for sid in test_files
               if not os.path.exists(os.path.join(latent_dir, f"{sid}_latent.npz"))]
    n_done  = len(test_files) - len(pending)

    print(f"\nFull-cycle latent optimisation  ({test_epochs} epochs per subject)")
    print(f"  {len(pending)} pending  |  {n_done} already saved in {latent_dir}")

    if pending:
        pending_split = {
            specs["split_dataset"]: {specs["split_class"]: pending}
        }

        trained_state = torch.load(resume, map_location="cpu")["state_dict"]
        trained_state.pop("lat_vecs.weight", None)
        test_model = ModelClass(specs, test=True, n_subjects=len(pending))
        test_model.load_state_dict(trained_state, strict=False)

        assert not any(p.requires_grad for p in test_model.sdf_model.parameters())
        assert not any(p.requires_grad for p in test_model.condition_encoder.parameters())
        assert any(p.requires_grad for p in test_model.lat_vecs.parameters())

        print(f"  Frozen  : SdfDecoder, ClinicalSCM, projection MLP")
        print(f"  Trained : lat_vecs ({len(pending)} subjects, full cycle)\n")

        dataloader = _make_full_cycle_dataloader(
            specs, pending_split,
            batch_size=16, workers=16,
        )

        exp_name     = os.path.basename(os.path.normpath(args.exp_dir))
        wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM",
                                   group=exp_name, job_type="test",
                                   name=f"{exp_name}/full_cycle_latent_opt")
        trainer = pl.Trainer(
            accelerator="gpu", devices=-1, precision=32,
            max_epochs=test_epochs,
            logger=wandb_logger, log_every_n_steps=1,
        )
        trainer.fit(model=test_model, train_dataloaders=dataloader, ckpt_path=None)
        test_model.eval()
        del trainer, dataloader  # free memory before reconstruction

    else:
        print("  All latent codes already saved — skipping optimisation.")

    # ── Reconstruct all subjects from saved latents ──────────────────────────
    recon_model = ModelClass.load_from_checkpoint(resume).cuda().eval()
    demography  = _load_demography(specs)
    save_nifti  = not args.no_nifti
    recon_batch = args.recon_batch_size

    # Save latents for newly optimised subjects and build all_codes list
    if pending:
        for sample_idx, id_name in enumerate(pending):
            shape_code  = test_model.lat_vecs.weight.data[sample_idx]
            condition   = _condition_tensor(demography, id_name, test_model.device)
            concat_code = _concat_code(test_model, condition, shape_code)
            np.savez(os.path.join(latent_dir, f"{id_name}_latent.npz"),
                     code=concat_code.cpu().numpy())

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
            grids   = _sdf_grid_batch(recon_model, b_codes, args.retrieval_res, t)
            for id_name, sdf_grid in zip(b_ids, grids):
                subject_dir = os.path.join(recon_dir, id_name)
                ply_out     = os.path.join(subject_dir, "mesh_recon",
                                           f"mesh_{id_name}_{t}.ply")
                _save_ply(sdf_grid, recon_model.grid_extent,
                          args.retrieval_res, ply_out)
        print(f"  t={t:3d}  done", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--exp_dir",      "-e", default="experiments/experiment_scm/")
    parser.add_argument("--resume",       "-r", default="last")
    parser.add_argument("--task",         "-t", required=True,
                        choices=["optimise", "volume_distribution",
                                 "volume_timeseries", "all"],
                        help="optimise: fit latent codes on full cycle.  "
                             "volume_distribution/timeseries: run analysis.  "
                             "all: optimise then both analyses.")
    parser.add_argument("--intervention", "-i", default=None,
                        help="e.g. 'female=1' or 'age+=20'  (required for analysis tasks)")
    parser.add_argument("--cinema",    action="store_true")
    parser.add_argument("--baseline",  action="store_true",
                        help="Use MLP baseline model (CombinedModelMLP) instead of SCM.")
    parser.add_argument("--full_epochs", type=int, default=None,
                        help="Optimisation epochs (default: 2 × specs test_epochs).")
    parser.add_argument("--retrieval_res", "-res", default=128, type=int)
    parser.add_argument("--recon_batch_size", "-rb", default=8, type=int)
    parser.add_argument("--vol_batch_size", "-vb", default=16, type=int)
    parser.add_argument("--no_nifti", action="store_true")
    parser.add_argument("--no_ply",   action="store_true",
                        help="Skip saving PLY meshes during CF analysis (major speed-up).")
    args = parser.parse_args()

    do_optimise  = args.task in ("optimise", "all")
    do_analysis  = args.task in ("volume_distribution", "volume_timeseries", "all")
    do_dist      = args.task in ("volume_distribution", "all")
    do_ts        = args.task in ("volume_timeseries", "all")

    if do_analysis and args.intervention is None:
        parser.error("--intervention is required for analysis tasks")

    torch.set_float32_matmul_precision("high")

    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    pl.seed_everything(specs.get("seed", 42))

    if args.baseline:
        ModelClass = CombinedModelMLP
    elif args.cinema:
        ModelClass = CombinedModelSCMCinema
    else:
        ModelClass = CombinedModelSCM

    test_split = json.load(open(specs["TestSplit"]))
    key        = specs["split_dataset"]
    cls        = specs["split_class"]
    test_files = test_split[key][cls]

    # ── Optimise ──────────────────────────────────────────────────────────────
    if do_optimise:
        optimize_full_cycle_latents(args, specs, ModelClass, test_split, test_files)

    # ── Analysis ──────────────────────────────────────────────────────────────
    if do_analysis:
        ckpt_dir  = os.path.join(args.exp_dir, "checkpoints")
        resume    = (os.path.join(ckpt_dir, "last.ckpt") if args.resume == "last"
                     else os.path.join(ckpt_dir, f"epoch={args.resume}.ckpt"))

        interv_spec = parse_intervention(args.intervention)
        node_order  = specs["scm_node_order"]

        if interv_spec["mode"] == "absolute" and interv_spec["node"] not in node_order:
            raise ValueError(f"Node '{interv_spec['node']}' not in "
                             f"scm_node_order: {node_order}")

        demography = _load_demography(specs)
        model      = ModelClass.load_from_checkpoint(resume).cuda().eval()

        cond_ls    = specs["latent_specs"]["condition_latent_size"]
        shape_codes = _load_shape_codes_full(args.exp_dir, test_files, cond_ls)

        out_dir = os.path.join(args.exp_dir, RESULTS_SUBDIR)
        os.makedirs(out_dir, exist_ok=True)

        if do_dist:
            task_volume_distribution(args, specs, model, shape_codes, test_files,
                                     demography, interv_spec, node_order, out_dir)
        if do_ts:
            task_volume_timeseries(args, specs, model, shape_codes, test_files,
                                   demography, interv_spec, node_order, out_dir)


if __name__ == "__main__":
    main()
