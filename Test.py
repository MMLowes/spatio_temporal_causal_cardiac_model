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
from models.utils import convert_sdf_samples_to_ply, save_sdf_samples_as_nifti


def reconstruct_timeseries_from_latent_code(model, latent_code, retrieval_res, base_path, filename, t):
    sdf_filename_out = os.path.join(base_path, "reconstruction" + filename + ".nii")
    vtk_filename_out = os.path.join(base_path, "reconstruction" + filename + ".ply")

    grid_extent = model.grid_extent
    voxel_size = (2 * grid_extent) / (retrieval_res - 1)
    voxel_origin = [-grid_extent * 2] * 3  # output mesh space is twice the model grid space

    pred_sdf = model.reconstruct_from_latent_code_time(latent_code, retrieval_res, t=t / ds["time_normalization"])
    print(torch.min(pred_sdf))
    print(torch.max(pred_sdf))
    pred_sdf = torch.flip(pred_sdf, [0, 1])

    if torch.min(pred_sdf) > 0 or torch.max(pred_sdf) < 0:
        print("There is no zero-level in the distance field - Could not reconstruct")
    else:
        save_sdf_samples_as_nifti(pred_sdf.to('cpu'), voxel_origin, voxel_size, sdf_filename_out)
        convert_sdf_samples_to_ply(pred_sdf.to('cpu'), voxel_origin, voxel_size, vtk_filename_out,
                                   scale=1.0 / grid_extent)


def get_split_filenames(split):
    return split[specs["split_dataset"]][specs["split_class"]]


@torch.no_grad()
def test():
    pl.seed_everything(specs["seed"])

    ckpt = "{}.ckpt".format(args.resume) if args.resume == 'last' else "epoch={}.ckpt".format(args.resume)
    resume = os.path.join(args.exp_dir, ckpt)
    # load_from_checkpoint works without extra kwargs because specs are saved via save_hyperparameters
    model = CombinedModel.load_from_checkpoint(resume).cuda().eval()

    time_steps = np.arange(ds["time_start"], ds["time_end"], ds["time_step"])

    if args.task == "sequence_completion_training":
        base_path = os.path.join(args.exp_dir, "sequence_completion_training")
        os.makedirs(base_path, exist_ok=True)
        number = 0

        train_files = get_split_filenames(json.load(open(specs["TrainSplit"])))
        shape_code = model.lat_vecs.weight.data[number]
        id_name = train_files[number]
        condition = torch.tensor(
            np.load(os.path.join(specs["data_path"], id_name, "conditions_v2.npz"))["cond"]
        ).cuda()
        condition_code = model.condition_model(condition)
        concat_code = torch.cat([condition_code, shape_code], dim=0)

        for i in time_steps:
            reconstruct_timeseries_from_latent_code(
                model, concat_code, args.retrieval_res, base_path, id_name + "_" + str(i), t=i
            )

    elif args.task == "sequence_completion_test":
        base_path = os.path.join(args.exp_dir, "sequence_completion_test")
        os.makedirs(base_path, exist_ok=True)

        test_epochs = specs["test_specs"]["test_epochs"]
        test_split = json.load(open(specs["TestSplit"], "r"))

        test_dataset = DistanceSamplesLoader_wConditions(
            specs["data_path"], test_split, test=True,
            n_samples_test=ds["test_samples_per_timestep"],
            test_timeframe=ds["test_timeframe"],
            time_normalization=ds["time_normalization"],
            cache_in_memory=ds.get("cache_in_memory", False),
        )
        n_test = len(test_dataset)
        test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1, num_workers=1,
            drop_last=True, shuffle=True, pin_memory=True, persistent_workers=True,
        )

        callback = ModelCheckpoint(
            dirpath=args.exp_dir, filename='{test_time}',
            save_top_k=-1, save_last=False, every_n_epochs=test_epochs,
        )
        lr_monitor = LearningRateMonitor(logging_interval='step')
        wandb_logger = WandbLogger(project="SpatioTemporalHeart")

        # Load only the decoder and condition_model weights from the training checkpoint.
        # lat_vecs is intentionally re-initialised for the test subjects (strict=False
        # silently skips the size mismatch when n_subjects != num_examples).
        trained_state_dict = torch.load(resume)["state_dict"]
        model = CombinedModel(specs, test=True, n_subjects=n_test)
        model.load_state_dict(trained_state_dict, strict=False)

        trainer = pl.Trainer(
            accelerator='gpu', devices=-1, precision=32,
            max_epochs=specs["num_epochs"] + test_epochs,
            callbacks=[callback, lr_monitor],
            logger=wandb_logger, log_every_n_steps=1,
        )
        # ckpt_path=None: we already loaded the decoder weights above; do not restore
        # the full training checkpoint (which would overwrite the fresh lat_vecs)
        trainer.fit(model=model, train_dataloaders=test_dataloader, ckpt_path=None)

        model.eval()
        model = model.to("cuda:0")
        for sample_idx in range(n_test):
            id_name = get_split_filenames(test_split)[sample_idx]
            shape_code = model.lat_vecs.weight.data[sample_idx, :]
            condition = torch.tensor(
                np.load(os.path.join(specs["data_path"], id_name, "conditions_v2.npz"))["cond"]
            ).cuda()
            condition_code = model.condition_model(condition)
            concat_code = torch.cat([condition_code, shape_code], dim=0)

            np.savez(os.path.join(base_path, id_name + "latent.npz"), code=np.array(concat_code.cpu()))

            for i in time_steps:
                reconstruct_timeseries_from_latent_code(
                    model, concat_code, args.retrieval_res, base_path, id_name + "_" + str(i), t=i
                )

    elif args.task == "sequence_generation":
        base_path = os.path.join(args.exp_dir, "sequence_generation")
        os.makedirs(base_path, exist_ok=True)

        n_examples = 5

        data = model.lat_vecs.weight.data.detach().cpu()
        estimated_mean = data.mean(dim=0)
        estimated_cov = torch.matmul((data - estimated_mean).T, (data - estimated_mean)) / data.size(0)
        multivariate_normal = torch.distributions.MultivariateNormal(estimated_mean, estimated_cov)

        # Specify conditions: gender (0=female), age bin (one-hot), blood pressure
        cn = specs["condition_normalization"]
        gender = 0
        age = np.array([0, 1, 0, 0, 0])
        bp_normalized = (130 - cn["bp_min"]) / (cn["bp_max"] - cn["bp_min"])
        condition = torch.tensor(np.concatenate(([gender], np.squeeze(age), [bp_normalized]))).cuda()
        condition_code = model.condition_model(condition)

        for example in range(n_examples):
            shape_code = multivariate_normal.sample((1,)).squeeze().cuda()
            concat_code = torch.cat([condition_code, shape_code], dim=0)

            np.savez(os.path.join(base_path, str(example) + "_latent.npz"), code=np.array(concat_code.cpu()))

            for i in time_steps:
                reconstruct_timeseries_from_latent_code(
                    model, concat_code, args.retrieval_res, base_path,
                    str(example) + "_" + str(i).zfill(2), t=i
                )

    elif args.task == "sequence_generation_similarconditions":
        base_path = os.path.join(args.exp_dir, "sequence_generation_similarconditions")
        os.makedirs(base_path, exist_ok=True)

        n_examples = 1

        test_filenames = get_split_filenames(json.load(open(specs["TestSplit"], "r")))

        data = model.lat_vecs.weight.data.detach().cpu()
        estimated_mean = data.mean(dim=0)
        estimated_cov = torch.matmul((data - estimated_mean).T, (data - estimated_mean)) / data.size(0)
        multivariate_normal = torch.distributions.MultivariateNormal(estimated_mean, estimated_cov)

        for id_name in test_filenames:
            condition = torch.tensor(
                np.load(os.path.join(specs["data_path"], id_name, "conditions_v2.npz"))["cond"]
            ).cuda()
            condition_code = model.condition_model(condition)

            for ex in range(n_examples):
                shape_code = multivariate_normal.sample((1,)).squeeze().cuda()
                concat_code = torch.cat([condition_code, shape_code], dim=0)

                for i in time_steps:
                    reconstruct_timeseries_from_latent_code(
                        model, concat_code, args.retrieval_res, base_path,
                        id_name + "_" + str(ex).zfill(2) + "_" + str(i).zfill(2), t=i
                    )

    else:
        print(args.task + " is not a valid task!")


if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--exp_dir", "-e", default="/experiments/Test_training/",
        help="Experiment directory containing specs.json.",
    )
    arg_parser.add_argument("--resume", "-r", default="last", help="Epoch checkpoint to load: integer or 'last'.")
    arg_parser.add_argument("--task", "-t", default="sequence_completion_test",
                            help="One of: sequence_completion_training, sequence_completion_test, "
                                 "sequence_generation, sequence_generation_similarconditions")
    arg_parser.add_argument("--retrieval_res", "-res", default=128, type=int)

    args = arg_parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    ds = specs["data_specs"]
    print(specs["Description"])

    test()
