"""
CombinedModelSCM — INR auto-decoder with a jointly-trained ClinicalSCM encoder.

Demographic encoding pipeline:
  raw_conditions  →  SCM.abduct()  →  ε per node  →  projection MLP  →  condition_latent

All edges from the SCM to the condition latent are trained jointly with the INR:
  • Projection MLP parameters  — at sdf_lr
  • SCM mechanism parameters   — at scm_lr (slower; default 0.1 × sdf_lr)

The training objective is:
  L = L_SDF  +  λ_reg · L_reg  +  λ_mle · L_SCM_MLE

L_SCM_MLE is the negative tabular log-likelihood under the SCM factorization.
It prevents the SCM from degenerating into a pure shape-encoder by keeping its
causal calibration on the clinical variables.  Set scm_mle_weight=0 to disable.

Set freeze_scm=true in specs to keep a pretrained SCM fully fixed (useful when
you want to study only the projection layer or when SCM pre-training is trusted).

Workflow:
  # Optional: pretrain the SCM on tabular data for better initialisation
  python train_scm.py --exp_dir experiments/experiment_scm/ \\
                      --task fit_scm --cohort_csv data/cohort.csv

  # Joint training (required):
  python train_scm.py --exp_dir experiments/experiment_scm/ --batch_size 4

  # Inference / counterfactual generation:
  python test_scm.py  --exp_dir experiments/experiment_scm/ --resume last \\
                      --task sequence_counterfactual
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl

from models.decoder_arch import SdfDecoder, SdfDecoderHarmonic
from models.causal.clinical_scm import ClinicalSCM


# ---------------------------------------------------------------------------
# Condition encoder: SCM abduction + projection
# ---------------------------------------------------------------------------

class SCMConditionEncoder(nn.Module):
    """
    Maps raw clinical observations to a condition latent via:
      1. ClinicalSCM.abduct() → exogenous noise ε per trained node.
      2. Projection MLP       → condition_latent_size-dim embedding.

    The ε vector is the causal representation: each component independently
    captures where a patient sits in the marginal of that clinical variable
    given its parents.  This structure enables counterfactual conditioning
    via SCM.counterfactual() without touching the shape latent.

    Gradients from the SDF reconstruction loss flow all the way back through
    the projection MLP and through the SCM's abduction path (normalizing flow
    inverses and binary MLP outputs).

    Public API is in natural units (years, mmHg, 0/1).
    """

    def __init__(
        self,
        scm: ClinicalSCM,
        scm_node_order: List[str],
        condition_latent_size: int,
        projection_hidden: Optional[int] = None,
    ):
        super().__init__()
        self.scm = scm
        self.scm_node_order = scm_node_order
        n_nodes = len(scm.spec.trained_nodes)

        if projection_hidden:
            self.projector = nn.Sequential(
                nn.Linear(n_nodes, projection_hidden),
                nn.SiLU(),
                nn.Linear(projection_hidden, condition_latent_size),
            )
        else:
            self.projector = nn.Linear(n_nodes, condition_latent_size)

    def _abduct_eps(self, conditions: torch.Tensor) -> torch.Tensor:
        """(B, n_raw) raw conditions → (B, n_nodes) ε in SCM topo order."""
        conditions = conditions.float()
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        obs_dict = {node: conditions[:, i] for i, node in enumerate(self.scm_node_order)}
        eps_dict = self.scm.abduct(obs_dict)
        return torch.stack([eps_dict[n] for n in self.scm.spec.trained_nodes], dim=1)

    def forward(self, conditions: torch.Tensor) -> torch.Tensor:
        """(B, n_raw) or (n_raw,) → (B, condition_latent_size)."""
        return self.projector(self._abduct_eps(conditions))

    def scm_log_prob(self, conditions: torch.Tensor) -> torch.Tensor:
        """(B, n_raw) → (B,) joint log p under the SCM factorization.
        Used as an auxiliary tabular MLE term to keep the SCM calibrated.
        """
        conditions = conditions.float()
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        obs_dict = {node: conditions[:, i] for i, node in enumerate(self.scm_node_order)}
        return self.scm.log_prob(obs_dict)

    def counterfactual_encode(
        self,
        conditions: torch.Tensor,
        intervention: Dict[str, Union[float, torch.Tensor]],
    ) -> torch.Tensor:
        """
        Encode the counterfactual condition latent under a do-intervention.

        Three-step procedure:
          1. Abduct ε from observed conditions.
          2. SCM.counterfactual() → counterfactual natural-unit values.
          3. Re-abduct ε from the CF values → project → condition latent.

        Step 3 gives the ε encoding of 'what kind of patient this subject would be'
        under the intervention — the correct input for the SDF decoder.

        conditions:   (B, n_raw) raw observed values in natural units.
        intervention: {node_name: scalar or (B,) tensor}
        Returns:      (B, condition_latent_size)
        """
        conditions = conditions.float()
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        B = conditions.shape[0]

        obs_dict = {node: conditions[:, i] for i, node in enumerate(self.scm_node_order)}
        interv_t = {
            k: (torch.full((B,), float(v), dtype=torch.float32, device=conditions.device)
                if isinstance(v, (int, float)) else v.float().to(conditions.device))
            for k, v in intervention.items()
        }
        cf_obs = self.scm.counterfactual(obs_dict, interv_t)
        eps_dict = self.scm.abduct(cf_obs)
        eps_vec = torch.stack([eps_dict[n] for n in self.scm.spec.trained_nodes], dim=1)
        return self.projector(eps_vec)


# ---------------------------------------------------------------------------
# Combined model
# ---------------------------------------------------------------------------

class CombinedModelSCM(pl.LightningModule):
    """
    INR auto-decoder with a jointly-trained ClinicalSCM demographic encoder.

    Differences from CombinedModel:
    • condition_model (fixed MLP) → SCMConditionEncoder (SCM abduction + projection).
    • SCM and projection MLP are trained jointly with the INR by default.
    • An auxiliary tabular MLE loss (scm_mle_weight) keeps the SCM causally calibrated.
    • Counterfactual generation via condition_encoder.counterfactual_encode().

    Required specs keys:
      scm_spec_path       path to DAG JSON (configs/scm/...)
      scm_weights_path    path to pre-trained SCM state dict (.pth), or null to
                          start from random initialisation with tabular MLE supervision.
      scm_node_order      list of node names matching columns of the condition vector
      scm_mle_weight      weight for the auxiliary tabular NLL term (default 0.1)
      freeze_scm          if true, keep SCM weights fixed (default false)
      conditions_file     filename of the per-subject condition npz
      latent_specs.scm_lr LR for SCM mechanisms (default 0.1 × sdf_lr)
      condition_model_specs.projection_hidden  hidden dim of projection MLP (optional)
    """

    def __init__(self, specs, test: bool = False, n_subjects: Optional[int] = None):
        super().__init__()
        self.save_hyperparameters({"specs": specs, "test": test, "n_subjects": n_subjects})
        self.test = test

        ls   = specs["latent_specs"]
        lms  = specs["latent_model_specs"]
        opts = specs["optimizer_specs"]
        recs = specs["reconstruction_specs"]

        self.latent_size           = ls["latent_size"]
        self.shape_latent_size     = ls["shape_latent_size"]
        self.condition_latent_size = ls["condition_latent_size"]
        self.CodeInitStdDev        = ls["CodeInitStdDev"]
        self.reg_weight            = ls["CodeRegularizationLambda"]
        self.cond_reg_weight       = ls["ConditionRegularizationLambda"]
        self.clamp_value           = ls["clamp_value"]
        self.reg_warmup_epochs     = opts["reg_warmup_epochs"]
        self.scm_mle_warmup_epochs = opts.get("scm_mle_warmup_epochs", 0)
        self.inference_chunk_size  = recs["inference_chunk_size"]
        self.grid_extent           = recs["grid_extent"]
        self.scm_mle_weight        = specs.get("scm_mle_weight", 0.1)
        self.freeze_scm            = specs.get("freeze_scm", False)

        self.loss_l1 = nn.L1Loss(reduction='mean')

        embedding_size = n_subjects if n_subjects is not None else ls["num_examples"]

        num_harmonics = lms.get("num_harmonics", 0)
        DecoderClass  = SdfDecoderHarmonic if num_harmonics > 0 else SdfDecoder
        self.sdf_model = DecoderClass(
            latent_size=self.latent_size,
            dims=lms["dims"],
            dropout=lms["dropout"],
            dropout_prob=lms["dropout_prob"],
            norm_layers=lms["norm_layers"],
            latent_in=lms["latent_in"],
            time_encoding=specs["data_specs"].get("time_encoding", False),
            **({"num_harmonics": num_harmonics} if num_harmonics > 0 else {}),
        )

        self.lat_vecs = nn.Embedding(embedding_size, self.shape_latent_size, max_norm=None)
        nn.init.normal_(
            self.lat_vecs.weight.data,
            0.0,
            self.CodeInitStdDev / math.sqrt(self.shape_latent_size),
        )

        # Build and (optionally) load SCM
        scm = ClinicalSCM.from_json(specs["scm_spec_path"])
        scm_weights = specs.get("scm_weights_path")
        if scm_weights:
            scm.load_state_dict(torch.load(scm_weights, map_location="cpu"))

        self.condition_encoder = SCMConditionEncoder(
            scm=scm,
            scm_node_order=specs["scm_node_order"],
            condition_latent_size=self.condition_latent_size,
            projection_hidden=specs.get("condition_model_specs", {}).get("projection_hidden"),
        )

        if self.freeze_scm:
            self.condition_encoder.scm.requires_grad_(False)

        if self.test:
            self.sdf_model.requires_grad_(False)
            self.condition_encoder.requires_grad_(False)

    # ------------------------------------------------------------------
    # Train/eval mode management
    # ------------------------------------------------------------------

    def train(self, mode: bool = True):
        super().train(mode)
        if self.test:
            # Keep frozen submodules in eval mode regardless of what Lightning
            # does — sdf_model has dropout, which must be off so that the latent
            # optimisation targets a deterministic, stable decoder mapping.
            self.sdf_model.eval()
            self.condition_encoder.eval()
        return self

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, x, idx):
        return self.train_latent(x) if not self.test else self.optimize_latent_testtime(x)

    def configure_optimizers(self):
        opts = self.hparams["specs"]["optimizer_specs"]
        ls   = self.hparams["specs"]["latent_specs"]
        sdf_lr = ls["sdf_lr"]
        scm_lr = ls.get("scm_lr", sdf_lr * 0.1)

        if not self.test:
            params = [
                {"params": self.lat_vecs.parameters(),
                 "lr": ls["latent_lr"]},
                {"params": self.sdf_model.parameters(),
                 "lr": sdf_lr},
                {"params": self.condition_encoder.projector.parameters(),
                 "lr": sdf_lr},
            ]
            if not self.freeze_scm:
                params.append(
                    {"params": self.condition_encoder.scm.parameters(), "lr": scm_lr}
                )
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
        pred_sdf, distances, index, pred_cond, conditions = self._forward_pass(x)

        l1_loss            = self.loss_l1(pred_sdf, distances)
        reg_loss           = torch.sum(torch.norm(self.lat_vecs(index), dim=1))
        logprob_loss       = self.cdf_loss(self.lat_vecs(index))
        condition_reg_loss = torch.sum(torch.norm(pred_cond, dim=1))

        reg_ramp = min(1.0, self.current_epoch / self.reg_warmup_epochs)

        # Ramp SCM MLE weight from 0 → scm_mle_weight to prevent it dominating
        # reconstruction when the SCM starts from random initialisation.
        if self.scm_mle_warmup_epochs > 0:
            scm_mle_ramp = min(1.0, self.current_epoch / self.scm_mle_warmup_epochs)
        else:
            scm_mle_ramp = 1.0

        scm_nll = torch.tensor(0.0, device=self.device)
        if self.scm_mle_weight > 0 and not self.freeze_scm:
            scm_nll = -self.condition_encoder.scm_log_prob(conditions).mean()

        total_loss = (
            l1_loss
            + self.reg_weight * reg_loss * reg_ramp
            + self.scm_mle_weight * scm_mle_ramp * scm_nll
        )

        self.log_dict({
            "total":         total_loss,
            "recon":         l1_loss,
            "latent_reg":    reg_loss,
            # "log_prob":      logprob_loss,
            "condition_reg": condition_reg_loss,
            "scm_nll":       scm_nll,
            "scm_mle_ramp":  scm_mle_ramp,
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

        coords_fit  = coords_all[:n_samples]
        dist_fit    = dist_all[:n_samples]
        coords_eval = coords_all[n_samples:]
        dist_eval   = dist_all[n_samples:]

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

        # Restore exactly the training-time requires_grad state.
        # Projector is always trainable; SCM only when freeze_scm=False.
        self.sdf_model.requires_grad_(True)
        self.condition_encoder.projector.requires_grad_(True)
        if not self.freeze_scm:
            self.condition_encoder.scm.requires_grad_(True)

        n_eval = coords_eval.shape[0]
        inp_eval  = torch.cat([pred_cond.expand(n_eval, -1), z.detach().expand(n_eval, -1), coords_eval], dim=1)
        pred_eval = torch.clamp(self.sdf_model(inp_eval).squeeze(), -self.clamp_value, self.clamp_value)
        val_loss  = self.loss_l1(pred_eval, torch.clamp(dist_eval, -self.clamp_value, self.clamp_value))

        self.log("val_reconstruction", val_loss, prog_bar=True, on_epoch=True, sync_dist=True)
        return val_loss

    def optimize_latent_testtime(self, x):
        self.sdf_model.eval()
        self.condition_encoder.eval()

        pred_sdf, distances, index, pred_cond, conditions = self._forward_pass(x)

        l1_loss   = self.loss_l1(pred_sdf, distances)
        reg_loss  = torch.sum(torch.norm(self.lat_vecs(index), dim=1))
        logprob_loss = self.cdf_loss(self.lat_vecs(index))
        reg_ramp  = min(1.0, self.current_epoch / self.reg_warmup_epochs)
        total_loss = l1_loss + self.reg_weight * reg_loss * reg_ramp

        self.log_dict({
            "total": total_loss, "reconstruction": l1_loss,
            "regularization": reg_loss, "log_prob": logprob_loss,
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
        X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')
        if self.hparams["specs"]["data_specs"].get("time_encoding", False):
            T_cos = np.ones_like(X.ravel()) * np.cos(2 * np.pi * t / 100)
            T_sin = np.ones_like(X.ravel()) * np.sin(2 * np.pi * t / 100)
            samples       = torch.tensor(np.column_stack((X.ravel(), Y.ravel(), Z.ravel(), T_cos, T_sin)))
        else:
            T = np.ones_like(X.ravel()) * t
            samples       = torch.tensor(np.column_stack((X.ravel(), Y.ravel(), Z.ravel(), T)))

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
