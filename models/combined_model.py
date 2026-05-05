import torch
import torch.utils.data
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import math

from models.decoder_arch import SdfDecoder
from models.condition_arch import ConditionModel


class CombinedModel(pl.LightningModule):
    def __init__(self, specs, test=False, n_subjects=None):
        super().__init__()

        # save_hyperparameters enables load_from_checkpoint without manually passing specs
        self.save_hyperparameters({"specs": specs, "test": test, "n_subjects": n_subjects})

        self.test = test

        ls = specs["latent_specs"]
        lms = specs["latent_model_specs"]
        cms = specs["condition_model_specs"]
        opts = specs["optimizer_specs"]
        recs = specs["reconstruction_specs"]

        self.latent_size = ls["latent_size"]
        self.shape_latent_size = ls["shape_latent_size"]
        self.condition_latent_size = ls["condition_latent_size"]
        self.n_conditions = ls["n_conditions"]
        self.CodeInitStdDev = ls["CodeInitStdDev"]
        self.reg_weight = ls["CodeRegularizationLambda"]
        self.cond_reg_weight = ls["ConditionRegularizationLambda"]
        self.clamp_value = ls["clamp_value"]
        self.reg_warmup_epochs = opts["reg_warmup_epochs"]
        self.inference_chunk_size = recs["inference_chunk_size"]
        self.grid_extent = recs["grid_extent"]

        self.loss_l1 = nn.L1Loss(reduction='mean')

        # n_subjects overrides num_examples when provided (e.g. for test-time optimisation
        # where the number of test subjects may differ from the training set size)
        embedding_size = n_subjects if n_subjects is not None else ls["num_examples"]

        self.sdf_model = SdfDecoder(
            latent_size=self.latent_size,
            dims=lms["dims"],
            dropout=lms["dropout"],
            dropout_prob=lms["dropout_prob"],
            norm_layers=lms["norm_layers"],
            latent_in=lms["latent_in"],
        )
        self.lat_vecs = torch.nn.Embedding(embedding_size, self.shape_latent_size, max_norm=None)
        self.condition_model = ConditionModel(
            dim_in=self.n_conditions,
            depth=cms["depth"],
            hidden_dim=cms["hidden_dim"],
            dim_out=self.condition_latent_size,
        )

        torch.nn.init.normal_(
            self.lat_vecs.weight.data,
            0.0,
            self.CodeInitStdDev / math.sqrt(self.shape_latent_size),
        )

        if self.test:
            # At test time only the shape latent codes are optimized
            self.sdf_model.requires_grad_(False)
            self.condition_model.requires_grad_(False)

    def training_step(self, x, idx):
        if not self.test:
            return self.train_latent(x)
        else:
            return self.optimize_latent_testtime(x)

    def configure_optimizers(self):
        opts = self.hparams["specs"]["optimizer_specs"]
        ls = self.hparams["specs"]["latent_specs"]
        if not self.test:
            params_list = [
                {'params': self.lat_vecs.parameters(), 'lr': ls["latent_lr"]},
                {'params': self.sdf_model.parameters(), 'lr': ls["sdf_lr"]},
                {'params': self.condition_model.parameters(), 'lr': ls["sdf_lr"]},
            ]
            gamma = opts["lr_scheduler_gamma_train"]
        else:
            params_list = [
                {'params': self.lat_vecs.parameters(), 'lr': opts["test_latent_lr"]},
                {'params': self.sdf_model.parameters(), 'lr': 0},
                {'params': self.condition_model.parameters(), 'lr': 0},
            ]
            gamma = opts["lr_scheduler_gamma_test"]

        optimizer = torch.optim.Adam(params_list)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, opts["lr_scheduler_step"], gamma=gamma, last_epoch=-1, verbose=False
        )
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

    def _forward_pass(self, x):
        """Shared forward pass for train and test-time steps."""
        coords = x["coord"].view(-1, x["coord"].size(2))
        distances = x["dist"].view(-1)
        index = x["index"]
        conditions = x["condition"]

        n_samples = coords.shape[0] / len(index)
        index_repeat = index.repeat_interleave(int(n_samples))

        shape_latent = self.lat_vecs(index_repeat)
        pred_cond = self.condition_model(conditions)
        condition_latent = pred_cond.repeat_interleave(int(n_samples), dim=0)
        concat_input = torch.cat([condition_latent, shape_latent, coords], dim=1)

        pred_sdf = self.sdf_model(concat_input).squeeze()
        pred_sdf = torch.clamp(pred_sdf, -self.clamp_value, self.clamp_value)
        distances = torch.clamp(distances, -self.clamp_value, self.clamp_value)

        return pred_sdf, distances, index, pred_cond

    def train_latent(self, x):
        pred_sdf, distances, index, pred_cond = self._forward_pass(x)

        l1_loss = self.loss_l1(pred_sdf, distances)
        reg_loss = torch.sum(torch.norm(self.lat_vecs(index), dim=1))
        logprob_loss = self.cdf_loss(self.lat_vecs(index))
        condition_reg_loss = torch.sum(torch.norm(pred_cond, dim=1))

        reg_ramp = min(1, self.current_epoch / self.reg_warmup_epochs)
        total_loss = l1_loss + self.reg_weight * reg_loss * reg_ramp

        self.log_dict({
            "total": total_loss,
            "regularization": reg_loss,
            "log_prob": logprob_loss,
            "condition_regularization": condition_reg_loss,
            "reconstruction": l1_loss,
            "pred_min": pred_sdf.min(),
            "pred_max": pred_sdf.max(),
        }, prog_bar=True, enable_graph=False)

        return total_loss

    def validation_step(self, x, idx):
        # Sequence completion validation: optimise a fresh latent code from a single
        # observed timeframe (timeframe 0), then evaluate reconstruction across all
        # remaining timeframes. Mirrors the sequence_completion_test task in Test.py.
        #
        # Data layout from the dataloader (time_sequence = [0, 5, 10, ..., 95]):
        #   coords rows 0         : n_samples  → timeframe 0  (fit)
        #   coords rows n_samples : end         → timeframes 5–95 (eval)
        #
        # Val dataloader must use batch_size=1 — enforced in Train.py.

        coords_all = x["coord"].squeeze(0)   # [n_timesteps * n_samples, 4]
        dist_all   = x["dist"].squeeze(0)    # [n_timesteps * n_samples]
        conditions = x["condition"]          # [1, n_conditions]

        opts      = self.hparams["specs"]["optimizer_specs"]
        n_samples = self.hparams["specs"]["data_specs"]["train_samples_per_timestep"]

        coords_fit  = coords_all[:n_samples]
        dist_fit    = dist_all[:n_samples]
        coords_eval = coords_all[n_samples:]
        dist_eval   = dist_all[n_samples:]

        # Condition embedding is fixed — compute once outside the inner loop
        with torch.no_grad():
            pred_cond = self.condition_model(conditions)  # [1, condition_latent_size]

        # Fresh latent for this val subject
        z = torch.zeros(1, self.shape_latent_size, device=self.device)
        torch.nn.init.normal_(z, 0.0, self.CodeInitStdDev / math.sqrt(self.shape_latent_size))
        z.requires_grad_(True)

        # Temporarily freeze model weights so backward only accumulates grad on z
        self.sdf_model.requires_grad_(False)
        self.condition_model.requires_grad_(False)

        inner_optimizer = torch.optim.Adam([z], lr=opts["test_latent_lr"])

        with torch.enable_grad():
            for _ in range(opts["val_inner_steps"]):
                inner_optimizer.zero_grad()
                concat_input = torch.cat(
                    [pred_cond.expand(n_samples, -1), z.expand(n_samples, -1), coords_fit], dim=1
                )
                pred_sdf   = torch.clamp(self.sdf_model(concat_input).squeeze(), -self.clamp_value, self.clamp_value)
                dist_clamp = torch.clamp(dist_fit, -self.clamp_value, self.clamp_value)
                self.loss_l1(pred_sdf, dist_clamp).backward()
                inner_optimizer.step()

        # Restore model gradients for training
        self.sdf_model.requires_grad_(True)
        self.condition_model.requires_grad_(True)

        # Evaluate the optimised latent on held-out timeframes
        n_eval = coords_eval.shape[0]
        concat_eval    = torch.cat(
            [pred_cond.expand(n_eval, -1), z.detach().expand(n_eval, -1), coords_eval], dim=1
        )
        pred_sdf_eval   = torch.clamp(self.sdf_model(concat_eval).squeeze(), -self.clamp_value, self.clamp_value)
        dist_eval_clamp = torch.clamp(dist_eval, -self.clamp_value, self.clamp_value)
        val_loss = self.loss_l1(pred_sdf_eval, dist_eval_clamp)

        self.log("val_reconstruction", val_loss, prog_bar=True, on_epoch=True, sync_dist=True)
        return val_loss

    def optimize_latent_testtime(self, x):
        self.sdf_model.eval()
        self.condition_model.eval()

        pred_sdf, distances, index, pred_cond = self._forward_pass(x)

        l1_loss = self.loss_l1(pred_sdf, distances)
        reg_loss = torch.sum(torch.norm(self.lat_vecs(index), dim=1))
        logprob_loss = self.cdf_loss(self.lat_vecs(index))
        condition_reg_loss = torch.sum(torch.norm(pred_cond, dim=1))

        reg_ramp = min(1, self.current_epoch / self.reg_warmup_epochs)
        # Use the same L2 norm regularisation as train_latent (DeepSDF-style)
        total_loss = l1_loss + self.reg_weight * reg_loss * reg_ramp

        self.log_dict({
            "total": total_loss,
            "regularization": reg_loss,
            "log_prob": logprob_loss,
            "condition_regularization": condition_reg_loss,
            "reconstruction": l1_loss,
            "pred_min": pred_sdf.min(),
            "pred_max": pred_sdf.max(),
        }, prog_bar=True, enable_graph=False)

        return total_loss

    def reconstruct_from_latent_code_time(self, latent_code, retrieval_res, t):
        self.sdf_model.eval()

        g = self.grid_extent
        x = np.linspace(-g, g, retrieval_res)
        X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
        X = X.reshape((np.prod(X.shape),))
        Y = Y.reshape((np.prod(Y.shape),))
        Z = Z.reshape((np.prod(Z.shape),))
        T = np.ones(X.shape) * t

        samples = torch.tensor(np.column_stack((X, Y, Z, T)))
        num_samples = retrieval_res ** 3
        latent_repeat = latent_code.unsqueeze(0).repeat_interleave(num_samples, dim=0)
        pred_sdf = torch.zeros(num_samples)

        chunk = self.inference_chunk_size
        for start in range(0, num_samples, chunk):
            end = min(start + chunk, num_samples)
            concat_input = torch.cat(
                [latent_repeat[start:end], samples[start:end].to(self.device)], dim=1
            )
            pred_sdf[start:end] = self.sdf_model(concat_input).squeeze().detach().cpu()

        pred_sdf = pred_sdf.reshape(retrieval_res, retrieval_res, retrieval_res)
        pred_sdf = pred_sdf.flip(0, 1)

        return pred_sdf

    def cdf_loss(self, sample):
        mean = torch.zeros(sample.shape[1], device=sample.device)
        covariance_matrix = torch.eye(sample.shape[1], device=sample.device)
        mvn = torch.distributions.MultivariateNormal(loc=mean, covariance_matrix=covariance_matrix)
        return torch.mean(torch.abs(mvn.log_prob(sample)))
