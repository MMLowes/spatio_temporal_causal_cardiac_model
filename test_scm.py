"""
test_scm.py — inference and evaluation for CombinedModelSCM.

Tasks (--task):
  sequence_completion_training   Reconstruct a training subject at all time steps.
  sequence_completion_test       Fit latent codes to test subjects (single observed
                                 frame), then reconstruct full sequences.
  sequence_generation            Sample new shape codes and generate sequences for
                                 user-specified demographic conditions.
  sequence_generation_similarconditions
                                 Like sequence_generation but conditions are read
                                 from test subjects' condition files.
  sequence_counterfactual        For each test subject: fix the shape latent, apply
                                 a do-intervention via the SCM, and reconstruct the
                                 counterfactual cardiac sequence.
                                 Interventions are defined in specs["counterfactual_specs"].

Usage:
    python test_scm.py --exp_dir experiments/experiment_scm/ --resume last \\
                       --task sequence_counterfactual
"""

import os
import json
import argparse

import numpy as np
import torch
import torch.utils.data
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from models.causal.combined_model_scm import CombinedModelSCM
from dataloader.distancesamples_loader import DistanceSamplesLoader_wConditions
from models.utils import convert_sdf_samples_to_ply, save_sdf_samples_as_nifti


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _load_condition(data_path, subject_id, conditions_file):
    path = os.path.join(data_path, subject_id, conditions_file)
    return torch.tensor(np.load(path)["cond"], dtype=torch.float32)


def reconstruct_timeseries(model, latent_code, retrieval_res, base_path, filename, t, ds):
    sdf_out = os.path.join(base_path, "reconstruction" + filename + ".nii")
    ply_out  = os.path.join(base_path, "reconstruction" + filename + ".ply")

    g         = model.grid_extent
    voxel_size   = (2 * g) / (retrieval_res - 1)
    voxel_origin = [-g * 2] * 3

    pred_sdf = model.reconstruct_from_latent_code_time(
        latent_code, retrieval_res, t=t / ds["time_normalization"]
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


def _concat_code(model, condition, shape_code):
    """Build the full latent = [condition_latent | shape_latent] on the model's device."""
    cond_code = model.condition_encoder(condition.unsqueeze(0).to(model.device))
    return torch.cat([cond_code.squeeze(0), shape_code.to(model.device)], dim=0)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

@torch.no_grad()
def test(args, specs, ds):
    pl.seed_everything(specs["seed"])

    ckpt   = "{}.ckpt".format(args.resume) if args.resume == 'last' else "epoch={}.ckpt".format(args.resume)
    resume = os.path.join(args.exp_dir, ckpt)
    model  = CombinedModelSCM.load_from_checkpoint(resume).cuda().eval()

    conditions_file = specs.get("conditions_file", "conditions_scm.npz")
    time_steps      = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])

    # ------------------------------------------------------------------
    if args.task == "sequence_completion_training":
        base_path = os.path.join(args.exp_dir, "sequence_completion_training")
        os.makedirs(base_path, exist_ok=True)

        train_files = get_split_filenames(json.load(open(specs["TrainSplit"])), specs)
        subject_idx = 0
        id_name     = train_files[subject_idx]
        shape_code  = model.lat_vecs.weight.data[subject_idx]
        condition   = _load_condition(specs["data_path"], id_name, conditions_file).cuda()
        concat_code = _concat_code(model, condition, shape_code)

        for t in time_steps:
            reconstruct_timeseries(
                model, concat_code, args.retrieval_res, base_path,
                f"{id_name}_{t}", t=t, ds=ds,
            )

    # ------------------------------------------------------------------
    elif args.task == "sequence_completion_test":
        base_path = os.path.join(args.exp_dir, "sequence_completion_test")
        os.makedirs(base_path, exist_ok=True)

        test_epochs  = specs["test_specs"]["test_epochs"]
        test_split   = json.load(open(specs["TestSplit"], "r"))

        test_dataset = DistanceSamplesLoader_wConditions(
            specs["data_path"], test_split, test=True,
            n_samples_test=ds["test_samples_per_timestep"],
            test_timeframe=ds["test_timeframe"],
            time_normalization=ds["time_normalization"],
            cache_in_memory=ds.get("cache_in_memory", False),
            conditions_file=conditions_file,
        )
        n_test = len(test_dataset)
        test_dataloader = torch.utils.data.DataLoader(
            test_dataset, batch_size=1, num_workers=1,
            drop_last=True, shuffle=True, pin_memory=True, persistent_workers=True,
        )

        callback     = ModelCheckpoint(
            dirpath=args.exp_dir, filename='{test_time}',
            save_top_k=-1, save_last=False, every_n_epochs=test_epochs,
        )
        wandb_logger = WandbLogger(project="SpatioTemporalHeart_SCM")

        trained_state = torch.load(resume)["state_dict"]
        test_model    = CombinedModelSCM(specs, test=True, n_subjects=n_test)
        test_model.load_state_dict(trained_state, strict=False)

        trainer = pl.Trainer(
            accelerator='gpu', devices=-1, precision=32,
            max_epochs=specs["num_epochs"] + test_epochs,
            callbacks=[callback],
            logger=wandb_logger, log_every_n_steps=1,
        )
        trainer.fit(model=test_model, train_dataloaders=test_dataloader, ckpt_path=None)

        test_model.eval()
        test_model = test_model.to("cuda:0")
        test_files = get_split_filenames(test_split, specs)

        for sample_idx in range(n_test):
            id_name    = test_files[sample_idx]
            shape_code = test_model.lat_vecs.weight.data[sample_idx]
            condition  = _load_condition(specs["data_path"], id_name, conditions_file).to("cuda:0")
            concat_code = _concat_code(test_model, condition, shape_code)

            np.savez(
                os.path.join(base_path, f"{id_name}_latent.npz"),
                code=concat_code.cpu().numpy(),
            )
            for t in time_steps:
                reconstruct_timeseries(
                    test_model, concat_code, args.retrieval_res, base_path,
                    f"{id_name}_{t}", t=t, ds=ds,
                )

    # ------------------------------------------------------------------
    elif args.task == "sequence_generation":
        base_path = os.path.join(args.exp_dir, "sequence_generation")
        os.makedirs(base_path, exist_ok=True)

        n_examples = specs.get("generation_specs", {}).get("n_examples", 5)

        # Fit a Gaussian over training shape codes for sampling
        data             = model.lat_vecs.weight.data.detach().cpu()
        estimated_mean   = data.mean(dim=0)
        estimated_cov    = torch.matmul((data - estimated_mean).T, (data - estimated_mean)) / data.size(0)
        mvn              = torch.distributions.MultivariateNormal(estimated_mean, estimated_cov)

        # Specified condition: build raw condition vector from specs
        gen_cond_raw = specs.get("generation_specs", {}).get("condition_raw")
        if gen_cond_raw is None:
            raise ValueError(
                "specs['generation_specs']['condition_raw'] must be provided for "
                "sequence_generation. It is a dict {node_name: value} in natural units."
            )
        node_order = specs["scm_node_order"]
        condition_vec = torch.tensor(
            [gen_cond_raw[n] for n in node_order], dtype=torch.float32
        ).cuda()

        cond_code = model.condition_encoder(condition_vec.unsqueeze(0)).squeeze(0)

        for ex in range(n_examples):
            shape_code  = mvn.sample((1,)).squeeze().cuda()
            concat_code = torch.cat([cond_code, shape_code], dim=0)

            np.savez(
                os.path.join(base_path, f"{ex}_latent.npz"),
                code=concat_code.cpu().numpy(),
            )
            for t in time_steps:
                reconstruct_timeseries(
                    model, concat_code, args.retrieval_res, base_path,
                    f"{ex}_{str(t).zfill(2)}", t=t, ds=ds,
                )

    # ------------------------------------------------------------------
    elif args.task == "sequence_generation_similarconditions":
        base_path = os.path.join(args.exp_dir, "sequence_generation_similarconditions")
        os.makedirs(base_path, exist_ok=True)

        n_examples   = specs.get("generation_specs", {}).get("n_examples", 1)
        test_files   = get_split_filenames(json.load(open(specs["TestSplit"], "r")), specs)

        data           = model.lat_vecs.weight.data.detach().cpu()
        estimated_mean = data.mean(dim=0)
        estimated_cov  = torch.matmul((data - estimated_mean).T, (data - estimated_mean)) / data.size(0)
        mvn            = torch.distributions.MultivariateNormal(estimated_mean, estimated_cov)

        for id_name in test_files:
            condition   = _load_condition(specs["data_path"], id_name, conditions_file).cuda()
            cond_code   = model.condition_encoder(condition.unsqueeze(0)).squeeze(0)

            for ex in range(n_examples):
                shape_code  = mvn.sample((1,)).squeeze().cuda()
                concat_code = torch.cat([cond_code, shape_code], dim=0)

                for t in time_steps:
                    reconstruct_timeseries(
                        model, concat_code, args.retrieval_res, base_path,
                        f"{id_name}_{str(ex).zfill(2)}_{str(t).zfill(2)}", t=t, ds=ds,
                    )

    # ------------------------------------------------------------------
    elif args.task == "sequence_counterfactual":
        """
        For each test subject:
          1. Load their observed condition and shape code.
          2. For each intervention defined in specs["counterfactual_specs"]["interventions"]:
               a. Compute counterfactual condition latent via SCM three-step procedure.
               b. Reconstruct the cardiac sequence under the intervened demographics.
          Outputs are saved alongside the factual reconstruction for comparison.
        """
        base_path = os.path.join(args.exp_dir, "sequence_counterfactual")
        os.makedirs(base_path, exist_ok=True)

        cf_specs     = specs.get("counterfactual_specs", {})
        interventions = cf_specs.get("interventions", [])
        if not interventions:
            raise ValueError("No interventions defined in specs['counterfactual_specs']['interventions']")

        test_files   = get_split_filenames(json.load(open(specs["TestSplit"], "r")), specs)
        n_subjects   = cf_specs.get("n_subjects", len(test_files))

        # Shape codes come from the trained model's lat_vecs if available,
        # otherwise fall back to a zero code (require sequence_completion_test first).
        have_test_latents = model.lat_vecs.weight.shape[0] == len(test_files)

        for sample_idx, id_name in enumerate(test_files[:n_subjects]):
            condition = _load_condition(specs["data_path"], id_name, conditions_file).cuda()

            if have_test_latents:
                shape_code = model.lat_vecs.weight.data[sample_idx]
            else:
                # Fall back: load latent saved by sequence_completion_test
                latent_path = os.path.join(
                    args.exp_dir, "sequence_completion_test", f"{id_name}_latent.npz"
                )
                if os.path.exists(latent_path):
                    saved = np.load(latent_path)["code"]
                    # saved = [cond_latent | shape_latent] concatenated
                    shape_code = torch.tensor(
                        saved[model.condition_latent_size:], dtype=torch.float32
                    ).cuda()
                else:
                    print(f"  No latent found for {id_name}. Run sequence_completion_test first.")
                    continue

            # Factual reconstruction
            factual_code = _concat_code(model, condition, shape_code)
            for t in time_steps:
                reconstruct_timeseries(
                    model, factual_code, args.retrieval_res, base_path,
                    f"{id_name}_factual_{str(t).zfill(2)}", t=t, ds=ds,
                )

            # Counterfactual reconstructions
            for interv in interventions:
                interv_label = "_".join(f"{k}{v}" for k, v in interv.items())
                print(f"  {id_name}  do({interv_label})")

                cf_cond_code = model.condition_encoder.counterfactual_encode(
                    condition.unsqueeze(0), interv
                ).squeeze(0)
                cf_concat = torch.cat([cf_cond_code, shape_code.to(model.device)], dim=0)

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SCM-conditioned INR inference")
    parser.add_argument(
        "--exp_dir", "-e", default="./experiments/experiment_scm/",
        help="Experiment directory containing specs.json.",
    )
    parser.add_argument(
        "--resume", "-r", default="last",
        help="Checkpoint to load: integer epoch or 'last'.",
    )
    parser.add_argument(
        "--task", "-t", default="sequence_completion_test",
        help=(
            "sequence_completion_training | sequence_completion_test | "
            "sequence_generation | sequence_generation_similarconditions | "
            "sequence_counterfactual"
        ),
    )
    parser.add_argument("--retrieval_res", "-res", default=128, type=int)

    args  = parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    ds    = specs["data_specs"]
    print("Experiment:", args.exp_dir)
    print(specs.get("Description", ""))

    test(args, specs, ds)
