"""
train_scm.py — two-phase training for the SCM-conditioned INR.

Phase 1 (--task fit_scm, OPTIONAL):
    Fit the ClinicalSCM on a tabular cohort CSV (per-mechanism MLE).
    Saves SCM weights to <exp_dir>/scm_weights.pth.
    Good initialisation but not required — the joint training loss includes a
    tabular MLE term (scm_mle_weight) that keeps the SCM calibrated from scratch.

Phase 2 (default, no --task):
    Joint training of the full pipeline (CombinedModelSCM):
      • SDF reconstruction loss  — adapts the abduction path for shape prediction
      • Tabular MLE auxiliary    — keeps the SCM causally calibrated (scm_mle_weight)
    All edges from the SCM to the condition latent are trained end-to-end.

Usage:
    # Fit SCM first:
    python train_scm.py --exp_dir experiments/experiment_scm/ \\
                        --task fit_scm --cohort_csv data/cohort.csv

    # Then train INR:
    python train_scm.py --exp_dir experiments/experiment_scm/ \\
                        --batch_size 4 --workers 4

    # Resume INR training:
    python train_scm.py --exp_dir experiments/experiment_scm/ --resume last

Condition file format (per subject):
    <data_path>/<subject_id>/conditions_scm.npz  (key: "cond")
    Shape: (n_nodes,) float32, values in natural units (years, mmHg, 0/1 …)
    Column order must match specs["scm_node_order"].
"""

import os
import json
import argparse

import numpy as np
import torch
import torch.utils.data
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger

from models.causal.combined_model_scm import CombinedModelSCM
from models.causal import ClinicalSCM
from dataloader.distancesamples_loader import DistanceSamplesLoader_wConditions


# ---------------------------------------------------------------------------
# Phase 1: fit the SCM on tabular data
# ---------------------------------------------------------------------------

def fit_scm(args, specs):
    """Train ClinicalSCM by MLE on a cohort CSV, save weights to <exp_dir>/scm_weights.pth."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for fit_scm. Install with: pip install pandas")

    scm_spec_path  = specs["scm_spec_path"]
    scm_weights_out = os.path.join(args.exp_dir, "scm_weights.pth")

    df = pd.read_csv(args.cohort_csv)
    print(f"Cohort: {len(df)} subjects, columns: {list(df.columns)}")

    scm_fit_specs = specs.get("scm_fit_specs", {})
    scm = ClinicalSCM.from_json(scm_spec_path)

    pl.seed_everything(specs["seed"])
    history = scm.fit(
        df,
        epochs    = scm_fit_specs.get("epochs",     2000),
        lr        = scm_fit_specs.get("lr",          1e-3),
        batch_size = scm_fit_specs.get("batch_size", 1024),
        val_frac  = scm_fit_specs.get("val_frac",    0.1),
        verbose   = True,
    )

    torch.save(scm.state_dict(), scm_weights_out)
    print(f"\nSCM weights saved → {scm_weights_out}")

    # Print final val NLL per node
    print("\nFinal validation NLL per node:")
    for node, h in history.items():
        print(f"  {node:12s}  val_nll = {h['val_nll'][-1]:.4f}")


# ---------------------------------------------------------------------------
# Phase 2: train the INR
# ---------------------------------------------------------------------------

def train_inr(args, specs):
    """Train CombinedModelSCM using the pre-fitted SCM encoder."""
    pl.seed_everything(specs["seed"])

    ds = specs["data_specs"]
    conditions_file = specs.get("conditions_file", "conditions_scm.npz")
    time_sequence   = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])
    cache           = ds.get("cache_in_memory", False)

    train_dataset = DistanceSamplesLoader_wConditions(
        specs["data_path"],
        json.load(open(specs["TrainSplit"], "r")),
        time_sequence=time_sequence,
        n_samples_train=ds["train_samples_per_timestep"],
        time_normalization=ds["time_normalization"],
        cache_in_memory=cache,
        conditions_file=conditions_file,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size, num_workers=args.workers,
        drop_last=True, shuffle=True, pin_memory=True, persistent_workers=True,
    )

    val_dataset = DistanceSamplesLoader_wConditions(
        specs["data_path"],
        json.load(open(specs["ValSplit"], "r")),
        time_sequence=time_sequence,
        n_samples_train=ds["train_samples_per_timestep"],
        time_normalization=ds["time_normalization"],
        cache_in_memory=cache,
        conditions_file=conditions_file,
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1, num_workers=args.workers,
        drop_last=False, shuffle=False, pin_memory=True, persistent_workers=True,
    )

    periodic_checkpoint = ModelCheckpoint(
        dirpath=args.exp_dir, filename='{epoch}',
        save_top_k=-1, save_last=True, every_n_epochs=specs["log_freq"],
    )
    best_val_checkpoint = ModelCheckpoint(
        dirpath=args.exp_dir, filename='best_val',
        monitor="val_reconstruction", mode="min",
        save_top_k=1, every_n_epochs=specs["log_freq"],
    )
    lr_monitor   = LearningRateMonitor(logging_interval='step')
    wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM")

    model = CombinedModelSCM(specs)

    if args.resume is not None:
        ckpt   = "{}.ckpt".format(args.resume) if args.resume == 'last' else "epoch={}.ckpt".format(args.resume)
        resume = os.path.join(args.exp_dir, ckpt)
    else:
        resume = None

    trainer = pl.Trainer(
        accelerator='gpu', devices=-1, precision=32,
        max_epochs=specs["num_epochs"],
        callbacks=[periodic_checkpoint, best_val_checkpoint, lr_monitor],
        logger=wandb_logger, log_every_n_steps=1,
        check_val_every_n_epoch=specs["log_freq"],
    )
    trainer.fit(
        model=model,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=resume,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SCM-conditioned INR training")
    parser.add_argument(
        "--exp_dir", "-e", default="./experiments/experiment_scm/",
        help="Experiment directory containing specs.json.",
    )
    parser.add_argument(
        "--task", "-t", default=None,
        choices=["fit_scm"],
        help="fit_scm: train the ClinicalSCM on tabular data. "
             "Omit to train the INR (default).",
    )
    parser.add_argument(
        "--cohort_csv", default=None,
        help="Path to cohort CSV for --task fit_scm. "
             "Columns must include all trained SCM nodes.",
    )
    parser.add_argument(
        "--resume", "-r", default=None,
        help="Resume INR from checkpoint: integer epoch number or 'last'.",
    )
    parser.add_argument("--batch_size", "-b", default=4, type=int)
    parser.add_argument("--workers",    "-w", default=4, type=int)

    args  = parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print("Experiment:", args.exp_dir)
    print(specs.get("Description", ""))

    if args.task == "fit_scm":
        if args.cohort_csv is None:
            parser.error("--cohort_csv is required for --task fit_scm")
        fit_scm(args, specs)
    else:
        train_inr(args, specs)
