"""
combined_model_mlp.py — MLP-baseline condition encoder, same interface as CombinedModelSCM.

Replaces the ClinicalSCM abduction path with:
  raw_conditions  →  z-score standardise  →  MLP  →  condition_latent

Mean/std are computed from the training CSV at model init and stored as buffers so they
are saved in checkpoints and restored on load_from_checkpoint.

Counterfactual generation uses a naive do() operator:
  set the intervened variable to the target value in natural units, pass through encoder.
This is the non-causal baseline: no propagation through parent/child variables, no
abduction of exogenous noise.

Usage (identical to CombinedModelSCM, just add --baseline flag):

  python train_scm.py --exp_dir experiments/experiment_baseline/ --batch_size 4 --baseline
  python test_scm.py  --exp_dir experiments/experiment_baseline/ --resume last \\
                      --task sequence_completion_test --baseline
  python counterfactual_analysis.py --exp_dir experiments/experiment_baseline/ \\
                      --resume last --task volume_distribution \\
                      --intervention female=1 --baseline
"""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl

from models.decoder_arch import SdfDecoder


# ---------------------------------------------------------------------------
# Condition encoder: z-score MLP
# ---------------------------------------------------------------------------

class MLPConditionEncoder(nn.Module):
    """
    Maps raw clinical observations (natural units) to a condition latent via:
      1. Z-score standardisation (buffers: cond_mean, cond_std).
      2. Small MLP (depth layers, hidden_dim units, SiLU activation).

    Public API is in natural units, matching SCMConditionEncoder's API so the
    two classes are interchangeable in CombinedModelSCM / CombinedModelMLP.
    """

    def __init__(
        self,
        n_conditions: int,
        hidden_dim: int,
        depth: int,
        condition_latent_size: int,
        node_order: List[str],
        cond_mean: Optional[torch.Tensor] = None,
        cond_std:  Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.node_order = node_order

        # Standardisation buffers — default to identity if not provided
        if cond_mean is None:
            cond_mean = torch.zeros(n_conditions)
        if cond_std is None:
            cond_std = torch.ones(n_conditions)
        self.register_buffer("cond_mean", cond_mean.float())
        self.register_buffer("cond_std",  cond_std.float())

        # MLP
        layers: List[nn.Module] = [
            nn.Linear(n_conditions, hidden_dim),
            nn.SiLU(),
        ]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, condition_latent_size))
        self.mlp = nn.Sequential(*layers)

    def _standardise(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.cond_mean) / (self.cond_std + 1e-8)

    def forward(self, conditions: torch.Tensor) -> torch.Tensor:
        """(B, n_conditions) or (n_conditions,) → (B, condition_latent_size)."""
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        return self.mlp(self._standardise(conditions))

    def counterfactual_encode(
        self,
        conditions: torch.Tensor,
        intervention: Dict[str, Union[float, torch.Tensor]],
    ) -> torch.Tensor:
        """
        Naive do() counterfactual: replace the intervened variable(s) in the raw
        condition vector and forward through the MLP.

        No propagation through parent/child nodes — this is the non-causal baseline.
        """
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        cf = conditions.clone().float()
        for node, value in intervention.items():
            idx = self.node_order.index(node)
            if isinstance(value, (int, float)):
                cf[:, idx] = float(value)
            else:
                cf[:, idx] = value.float().to(cf.device)
        return self.forward(cf)


# ---------------------------------------------------------------------------
# Combined model
# ---------------------------------------------------------------------------

class CombinedModelMLP(pl.LightningModule):
    """
    INR auto-decoder with a plain MLP condition encoder (non-causal baseline).

    Identical to CombinedModelSCM in every way except:
    • condition_encoder = MLPConditionEncoder  (not SCMConditionEncoder)
    • No auxiliary tabular MLE loss
    • counterfactual_encode = naive do() (set variable, no SCM propagation)

    Required extra specs keys:
      scm_node_order                   list of node names (same as SCM variant)
      condition_model_specs.mlp_depth  MLP depth (default 2)
      condition_model_specs.mlp_hidden hidden dim (default 64)
    """

    def __init__(self, specs, test: bool = False, n_subjects: Optional[int] = None):
        super().__init__()
        self.save_hyperparameters({"specs": specs, "test": test, "n_subjects": n_subjects})
        self.test = test

        ls   = specs["latent_specs"]
        lms  = specs["latent_model_specs"]
        opts = specs["optimizer_specs"]
        recs = specs["reconstruction_specs"]
        cms  = specs.get("condition_model_specs", {})

        self.latent_size           = ls["latent_size"]
        self.shape_latent_size     = ls["shape_latent_size"]
        self.condition_latent_size = ls["condition_latent_size"]
        self.CodeInitStdDev        = ls["CodeInitStdDev"]
        self.reg_weight            = ls["CodeRegularizationLambda"]
        self.cond_reg_weight       = ls["ConditionRegularizationLambda"]
        self.clamp_value           = ls["clamp_value"]
        self.reg_warmup_epochs     = opts["reg_warmup_epochs"]
        self.inference_chunk_size  = recs["inference_chunk_size"]
        self.grid_extent           = recs["grid_extent"]

        self.loss_l1 = nn.L1Loss(reduction="mean")

        embedding_size = n_subjects if n_subjects is not None else ls["num_examples"]

        self.sdf_model = SdfDecoder(
            latent_size=self.latent_size,
            dims=lms["dims"],
            dropout=lms["dropout"],
            dropout_prob=lms["dropout_prob"],
            norm_layers=lms["norm_layers"],
            latent_in=lms["latent_in"],
            time_encoding=specs["data_specs"].get("time_encoding", False),
        )

        self.lat_vecs = nn.Embedding(embedding_size, self.shape_latent_size, max_norm=None)
        nn.init.normal_(
            self.lat_vecs.weight.data,
            0.0,
            self.CodeInitStdDev / math.sqrt(self.shape_latent_size),
        )

        node_order = specs["scm_node_order"]
        n_cond     = len(node_order)
        mean, std  = _compute_stats(specs)

        self.condition_encoder = MLPConditionEncoder(
            n_conditions          = n_cond,
            hidden_dim            = cms.get("mlp_hidden", 64),
            depth                 = cms.get("mlp_depth", 2),
            condition_latent_size = self.condition_latent_size,
            node_order            = node_order,
            cond_mean             = mean,
            cond_std              = std,
        )

        if self.test:
            self.sdf_model.requires_grad_(False)
            self.condition_encoder.requires_grad_(False)

    # ------------------------------------------------------------------
    # Train/eval mode management
    # ------------------------------------------------------------------

    def train(self, mode: bool = True):
        super().train(mode)
        if self.test:
            self.sdf_model.eval()
            self.condition_encoder.eval()
        return self

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, x, idx):
        return self.train_latent(x) if not self.test else self.optimize_latent_testtime(x)

    def configure_optimizers(self):
        opts   = self.hparams["specs"]["optimizer_specs"]
        ls     = self.hparams["specs"]["latent_specs"]
        sdf_lr = ls["sdf_lr"]

        if not self.test:
            params = [
                {"params": self.lat_vecs.parameters(),        "lr": ls["latent_lr"]},
                {"params": self.sdf_model.parameters(),       "lr": sdf_lr},
                {"params": self.condition_encoder.parameters(),"lr": sdf_lr},
            ]
            gamma = opts["lr_scheduler_gamma_train"]
        else:
            params = [{"params": self.lat_vecs.parameters(), "lr": opts["test_latent_lr"]}]
            gamma  = opts["lr_scheduler_gamma_test"]

        optimizer = torch.optim.Adam(params)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, opts["lr_scheduler_step"], gamma=gamma, last_epoch=-1
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    # ------------------------------------------------------------------
    # Forward / loss
    # ------------------------------------------------------------------

    def _forward_pass(self, x):
        coords     = x["coord"].view(-1, x["coord"].size(2))
        distances  = x["dist"].view(-1)
        index      = x["index"]
        conditions = x["condition"]

        n_samples    = coords.shape[0] / len(index)
        index_repeat = index.repeat_interleave(int(n_samples))

        shape_latent     = self.lat_vecs(index_repeat)
        pred_cond        = self.condition_encoder(conditions)
        condition_latent = pred_cond.repeat_interleave(int(n_samples), dim=0)
        concat_input     = torch.cat([condition_latent, shape_latent, coords], dim=1)

        pred_sdf  = torch.clamp(self.sdf_model(concat_input).squeeze(), -self.clamp_value, self.clamp_value)
        distances = torch.clamp(distances, -self.clamp_value, self.clamp_value)

        return pred_sdf, distances, index, pred_cond, conditions

    def train_latent(self, x):
        pred_sdf, distances, index, pred_cond, _ = self._forward_pass(x)

        l1_loss            = self.loss_l1(pred_sdf, distances)
        reg_loss           = torch.sum(torch.norm(self.lat_vecs(index), dim=1))
        condition_reg_loss = torch.sum(torch.norm(pred_cond, dim=1))

        reg_ramp   = min(1.0, self.current_epoch / self.reg_warmup_epochs)
        total_loss = l1_loss + self.reg_weight * reg_loss * reg_ramp

        self.log_dict({
            "total":         total_loss,
            "recon":         l1_loss,
            "latent_reg":    reg_loss,
            "condition_reg": condition_reg_loss,
            "pred_min":      pred_sdf.min(),
            "pred_max":      pred_sdf.max(),
        }, prog_bar=True, enable_graph=False)

        return total_loss

    def validation_step(self, x, idx):
        coords_all = x["coord"].squeeze(0)
        dist_all   = x["dist"].squeeze(0)
        conditions = x["condition"]

        opts      = self.hparams["specs"]["optimizer_specs"]
        n_samples = self.hparams["specs"]["data_specs"]["train_samples_per_timestep"]

        coords_fit, dist_fit    = coords_all[:n_samples], dist_all[:n_samples]
        coords_eval, dist_eval  = coords_all[n_samples:],  dist_all[n_samples:]

        with torch.no_grad():
            pred_cond = self.condition_encoder(conditions)

        z = torch.zeros(1, self.shape_latent_size, device=self.device)
        nn.init.normal_(z, 0.0, self.CodeInitStdDev / math.sqrt(self.shape_latent_size))
        z.requires_grad_(True)

        self.sdf_model.requires_grad_(False)
        self.condition_encoder.requires_grad_(False)

        inner_opt = torch.optim.Adam([z], lr=opts["test_latent_lr"])
        with torch.enable_grad():
            for _ in range(opts["val_inner_steps"]):
                inner_opt.zero_grad()
                inp  = torch.cat([pred_cond.expand(n_samples, -1), z.expand(n_samples, -1), coords_fit], dim=1)
                pred = torch.clamp(self.sdf_model(inp).squeeze(), -self.clamp_value, self.clamp_value)
                self.loss_l1(pred, torch.clamp(dist_fit, -self.clamp_value, self.clamp_value)).backward()
                inner_opt.step()

        self.sdf_model.requires_grad_(True)
        self.condition_encoder.requires_grad_(True)

        n_eval    = coords_eval.shape[0]
        inp_eval  = torch.cat([pred_cond.expand(n_eval, -1), z.detach().expand(n_eval, -1), coords_eval], dim=1)
        pred_eval = torch.clamp(self.sdf_model(inp_eval).squeeze(), -self.clamp_value, self.clamp_value)
        val_loss  = self.loss_l1(pred_eval, torch.clamp(dist_eval, -self.clamp_value, self.clamp_value))

        self.log("val_reconstruction", val_loss, prog_bar=True, on_epoch=True, sync_dist=True)
        return val_loss

    def optimize_latent_testtime(self, x):
        self.sdf_model.eval()
        self.condition_encoder.eval()

        pred_sdf, distances, index, pred_cond, _ = self._forward_pass(x)

        l1_loss    = self.loss_l1(pred_sdf, distances)
        reg_loss   = torch.sum(torch.norm(self.lat_vecs(index), dim=1))
        reg_ramp   = min(1.0, self.current_epoch / self.reg_warmup_epochs)
        total_loss = l1_loss + self.reg_weight * reg_loss * reg_ramp

        self.log_dict({
            "total": total_loss, "reconstruction": l1_loss,
            "regularization": reg_loss,
            "pred_min": pred_sdf.min(), "pred_max": pred_sdf.max(),
        }, prog_bar=True, enable_graph=False)

        return total_loss

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def reconstruct_from_latent_code_time(self, latent_code, retrieval_res, t):
        self.sdf_model.eval()
        g  = self.grid_extent
        ax = np.linspace(-g, g, retrieval_res)
        X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
        if self.hparams["specs"]["data_specs"].get("time_encoding", False):
            T_cos = np.ones_like(X.ravel()) * np.cos(2 * np.pi * t / 100)
            T_sin = np.ones_like(X.ravel()) * np.sin(2 * np.pi * t / 100)
            samples = torch.tensor(np.column_stack((X.ravel(), Y.ravel(), Z.ravel(), T_cos, T_sin)))
        else:
            T = np.ones_like(X.ravel()) * t
            samples = torch.tensor(np.column_stack((X.ravel(), Y.ravel(), Z.ravel(), T)))

        num_samples   = retrieval_res ** 3
        latent_repeat = latent_code.unsqueeze(0).repeat_interleave(num_samples, dim=0)
        pred_sdf      = torch.zeros(num_samples)

        for start in range(0, num_samples, self.inference_chunk_size):
            end  = min(start + self.inference_chunk_size, num_samples)
            inp  = torch.cat([latent_repeat[start:end], samples[start:end].to(self.device)], dim=1)
            pred_sdf[start:end] = self.sdf_model(inp).squeeze().detach().cpu()

        return pred_sdf.reshape(retrieval_res, retrieval_res, retrieval_res)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def cdf_loss(self, sample):
        mvn = torch.distributions.MultivariateNormal(
            loc=torch.zeros(sample.shape[1], device=sample.device),
            covariance_matrix=torch.eye(sample.shape[1], device=sample.device),
        )
        return torch.mean(torch.abs(mvn.log_prob(sample)))


# ---------------------------------------------------------------------------
# Stats helper
# ---------------------------------------------------------------------------

def _compute_stats(specs) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Compute z-score mean/std from the training CSV (training subjects only).
    Returns (None, None) if demography_csv is not set in specs.
    """
    csv_path = specs.get("demography_csv")
    if csv_path is None:
        return None, None

    node_order  = specs["scm_node_order"]
    sid_col     = specs.get("subject_id_col", "ID")
    col_mapping = specs.get("column_mapping") or {}

    train_split = json.load(open(specs["TrainSplit"]))
    train_ids   = set(train_split[specs["split_dataset"]][specs["split_class"]])

    df = pd.read_csv(csv_path)
    df = df[df[sid_col].astype(str).isin(train_ids)].reset_index(drop=True)

    # Build a column-name map: node_name → csv_column
    csv_cols = [col_mapping.get(n, n) for n in node_order]
    data = df[csv_cols].values.astype(np.float32)

    mean = torch.tensor(data.mean(axis=0), dtype=torch.float32)
    std  = torch.tensor(data.std(axis=0),  dtype=torch.float32)
    std  = torch.clamp(std, min=1e-8)
    return mean, std
