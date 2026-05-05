import torch
import torch.utils.data
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger

import os
import json
import numpy as np

from models.combined_model import CombinedModel
from dataloader.distancesamples_loader import DistanceSamplesLoader_wConditions


def train():
    pl.seed_everything(specs["seed"])

    ds = specs["data_specs"]
    time_sequence = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])
    cache = ds.get("cache_in_memory", False)

    train_dataset = DistanceSamplesLoader_wConditions(
        specs["data_path"],
        json.load(open(specs["TrainSplit"], "r")),
        time_sequence=time_sequence,
        n_samples_train=ds["train_samples_per_timestep"],
        time_normalization=ds["time_normalization"],
        cache_in_memory=cache,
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
    )
    # batch_size=1 is required by validation_step: each subject needs its own
    # inner optimisation loop to fit a fresh latent from a single timeframe.
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1, num_workers=args.workers,
        drop_last=False, shuffle=False, pin_memory=True, persistent_workers=True,
    )

    # Save a checkpoint every log_freq epochs and separately track the best val model
    periodic_checkpoint = ModelCheckpoint(
        dirpath=args.exp_dir, filename='{epoch}',
        save_top_k=-1, save_last=True, every_n_epochs=specs["log_freq"],
    )
    best_val_checkpoint = ModelCheckpoint(
        dirpath=args.exp_dir, filename='best_val',
        monitor="val_reconstruction", mode="min",
        save_top_k=1, every_n_epochs=specs["log_freq"],
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')

    wandb_logger = WandbLogger(project="SpatioTemporalHeart")

    model = CombinedModel(specs)

    if args.resume is not None:
        ckpt = "{}.ckpt".format(args.resume) if args.resume == 'last' else "epoch={}.ckpt".format(args.resume)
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
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader, ckpt_path=resume)


if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--exp_dir", "-e", default="./experiments/experiment1/",
        help="Experiment directory containing specs.json. Checkpoints and logs are written here.",
    )
    arg_parser.add_argument(
        "--resume", "-r", default=None,
        help="Resume from checkpoint: integer epoch number or 'last'.",
    )
    arg_parser.add_argument("--batch_size", "-b", default=4, type=int)
    arg_parser.add_argument("--workers", "-w", default=4, type=int)

    args = arg_parser.parse_args()
    print("Experiment directory:", args.exp_dir)
    print("Current directory:", os.getcwd())
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print(specs["Description"])

    train()
