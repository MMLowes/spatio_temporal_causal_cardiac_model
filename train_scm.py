"""
train_scm.py — two-phase training for the SCM-conditioned INR.

Phase 1 (--pretrain_scm, OPTIONAL):
    Fit the ClinicalSCM on the demography CSV by per-mechanism MLE.
    Saves weights to <exp_dir>/scm_weights.pth, then immediately starts Phase 2
    with those weights loaded.  Strongly recommended when scm_weights_path is null
    in specs.json — random-init SCM NLL (~14 000) dwarfs the reconstruction loss
    and can cause the SDF to collapse to -clamp_value.

Phase 2 (default):
    Joint training of the full pipeline (CombinedModelSCM):
      • SDF reconstruction loss  — adapts the abduction path for shape prediction
      • Tabular MLE auxiliary    — keeps the SCM causally calibrated (scm_mle_weight)
    All edges from the SCM to the condition latent are trained end-to-end.
    Demographics are loaded from the CSV specified in specs["demography_csv"].

Usage:
    # Pretrain SCM then immediately start joint INR training (recommended)
    python train_scm.py --exp_dir experiments/experiment_scm/ --pretrain_scm --batch_size 4

    # Joint training only (SCM random-init or loaded from scm_weights_path in specs)
    python train_scm.py --exp_dir experiments/experiment_scm/ --batch_size 4 --workers 4

    # SCM pretraining only (no INR training)
    python train_scm.py --exp_dir experiments/experiment_scm/ --task fit_scm

    # Resume INR training from checkpoint
    python train_scm.py --exp_dir experiments/experiment_scm/ --resume last
"""

import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
import torch.utils.data
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger

from models.causal.combined_model_scm import CombinedModelSCM
from models.causal.combined_model_scm_cinema import CombinedModelSCMCinema
from models.causal.combined_model_mlp import CombinedModelMLP
from models.causal import ClinicalSCM
from dataloader.distancesamples_loader import DistanceSamplesLoader_wConditions


# ---------------------------------------------------------------------------
# Phase 1: fit the SCM on tabular data
# ---------------------------------------------------------------------------

def _load_scm_train_df(specs, csv_path_override=None) -> pd.DataFrame:
    """
    Load and return the demography DataFrame restricted to training subjects,
    with columns renamed from CSV names to SCM node names.

    The training split (specs["TrainSplit"]) defines which subjects to include.
    column_mapping (if any) maps SCM node name → CSV column name; only entries
    that differ from the node name need to be listed.
    """
    csv_path = csv_path_override or specs.get("demography_csv")
    if csv_path is None:
        raise ValueError(
            "No CSV path. Either pass --cohort_csv or set 'demography_csv' in specs.json."
        )

    # Exclude test and val subjects so the full demography CSV (which may contain
    # more subjects than the INR train split) can be used for SCM fitting.
    test_ids = set(json.load(open(specs["TestSplit"]))[specs["split_dataset"]][specs["split_class"]])
    val_ids  = set(json.load(open(specs["ValSplit"]))[specs["split_dataset"]][specs["split_class"]])
    remove_ids = test_ids | val_ids

    df = pd.read_csv(csv_path)
    subject_id_col = specs.get("subject_id_col", "ID")
    df = df[~df[subject_id_col].astype(str).isin(remove_ids)].reset_index(drop=True)

    # Rename CSV columns to SCM node names so validate_observations passes.
    node_order   = specs["scm_node_order"]
    col_mapping  = specs.get("column_mapping") or {}
    rename = {col_mapping.get(node, node): node for node in node_order
              if col_mapping.get(node, node) != node}
    if rename:
        df = df.rename(columns=rename)

    return df


def fit_scm(args, specs):
    """
    Train ClinicalSCM by MLE on the demography CSV (training subjects only).
    Saves weights to <exp_dir>/checkpoints/scm_weights.pth.
    """
    scm_weights_out = os.path.join(args.exp_dir, "checkpoints", "scm_weights.pth")
    os.makedirs(os.path.dirname(scm_weights_out), exist_ok=True)

    df = _load_scm_train_df(specs, csv_path_override=args.cohort_csv)
    print(f"SCM training set: {len(df)} subjects  |  columns: {list(df.columns)}")

    scm_fit_specs = specs.get("scm_fit_specs", {})
    scm = ClinicalSCM.from_json(specs["scm_spec_path"])

    pl.seed_everything(specs["seed"])
    history = scm.fit(
        df,
        epochs     = scm_fit_specs.get("epochs",     2000),
        lr         = scm_fit_specs.get("lr",          1e-3),
        batch_size = scm_fit_specs.get("batch_size",  1024),
        val_frac   = scm_fit_specs.get("val_frac",    0.1),
        verbose    = True,
    )

    torch.save(scm.state_dict(), scm_weights_out)
    print(f"\nSCM weights saved → {scm_weights_out}")
    print("\nFinal validation NLL per node:")
    for node, h in history.items():
        print(f"  {node:12s}  val_nll = {h['val_nll'][-1]:.4f}")

    return scm_weights_out

# ---------------------------------------------------------------------------
# Dataloader factory
# ---------------------------------------------------------------------------

def _make_dataloader(specs, split_path, batch_size, workers,
                     drop_last, shuffle, time_sequence):
    """Build a DistanceSamplesLoader_wConditions from specs."""
    ds = specs["data_specs"]
    return torch.utils.data.DataLoader(
        DistanceSamplesLoader_wConditions(
            specs["data_path"],
            json.load(open(split_path, "r")),
            time_sequence=time_sequence,
            n_samples_train=ds["train_samples_per_timestep"],
            time_encoding=ds["time_encoding"],
            cache_in_memory=ds.get("cache_in_memory", False),
            demography_csv=specs.get("demography_csv"),
            subject_id_col=specs.get("subject_id_col", "ID"),
            scm_node_order=specs.get("scm_node_order"),
            column_mapping=specs.get("column_mapping"),
        ),
        batch_size=batch_size, num_workers=workers,
        drop_last=drop_last, shuffle=shuffle,
        pin_memory=True, persistent_workers=True,
    )


# ---------------------------------------------------------------------------
# Phase 2: train the INR
# ---------------------------------------------------------------------------

def train_inr(args, specs):
    """Joint training of CombinedModelSCM (SCM + projection MLP + SDF decoder)."""
    pl.seed_everything(specs["seed"])
    checkpoint_dir = os.path.join(args.exp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    ds = specs["data_specs"]
    time_sequence = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])

    train_dataloader = _make_dataloader(
        specs, specs["TrainSplit"],
        batch_size=args.batch_size, workers=args.workers,
        drop_last=True, shuffle=True, time_sequence=time_sequence,
    )
    val_dataloader = _make_dataloader(
        specs, specs["ValSplit"],
        batch_size=1, workers=args.workers,
        drop_last=False, shuffle=False, time_sequence=time_sequence,
    )

    periodic_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir, filename="{epoch}",
        save_top_k=-1, save_last=True, every_n_epochs=specs["log_freq"],
    )
    best_val_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir, filename="best_val",
        monitor="val_reconstruction", mode="min",
        save_top_k=1, every_n_epochs=specs["log_freq"],
    )
    lr_monitor   = LearningRateMonitor(logging_interval="step")
    exp_name     = os.path.basename(os.path.normpath(args.exp_dir))
    wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM",
                               group=exp_name, job_type="train")

    if args.baseline:
        ModelClass = CombinedModelMLP
    elif args.cinema:
        ModelClass = CombinedModelSCMCinema
    else:
        ModelClass = CombinedModelSCM
    model = ModelClass(specs)

    if args.resume is not None:
        ckpt   = f"{args.resume}.ckpt" if args.resume == "last" else f"epoch={args.resume}.ckpt"
        resume = os.path.join(checkpoint_dir, ckpt)
    else:
        resume = None

    trainer = pl.Trainer(
        accelerator="gpu", devices=-1, precision=32,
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
        "--task", "-t", default=None, choices=["fit_scm"],
        help="fit_scm: pretrain ClinicalSCM by MLE only (no INR training). "
             "Use --pretrain_scm to pretrain then immediately start joint training.",
    )
    parser.add_argument(
        "--pretrain_scm", action="store_true",
        help="Pretrain the SCM by tabular MLE first, then run joint INR training. "
             "Saves SCM weights to <exp_dir>/scm_weights.pth and loads them "
             "automatically before INR training starts.",
    )
    parser.add_argument(
        "--cohort_csv", default=None,
        help="Override demography CSV path for SCM pretraining "
             "(default: specs['demography_csv']).",
    )
    parser.add_argument(
        "--resume", "-r", default=None,
        help="Resume INR from checkpoint: integer epoch number or 'last'.",
    )
    parser.add_argument("--batch_size", "-b", default=4, type=int)
    parser.add_argument("--workers",    "-w", default=4, type=int)
    parser.add_argument(
        "--cinema", action="store_true",
        help="Use Cinema-style SIREN decoder with per-layer FiLM latent modulation.",
    )
    parser.add_argument(
        "--baseline", action="store_true",
        help="Use plain MLP condition encoder (no SCM). For experiment_baseline/.",
    )

    args  = parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print("Experiment:", args.exp_dir)
    print(specs.get("Description", ""))

    if args.task == "fit_scm":
        fit_scm(args, specs)
    elif args.pretrain_scm:
        scm_path = fit_scm(args, specs)
        # Point specs at the freshly saved weights so CombinedModelSCM loads them.
        specs["scm_weights_path"] = scm_path
        train_inr(args, specs)
    else:
        train_inr(args, specs)
