"""
Tests for CombinedModelSCM and SCMConditionEncoder.

Uses a minimal synthetic SCM (3-node ABC spec) and tiny model dimensions so
the full suite runs in a few seconds without a GPU.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT))

from models.causal import ClinicalSCM, load_spec
from models.causal.combined_model_scm import SCMConditionEncoder, CombinedModelSCM


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

ABC_SPEC = {
    "name": "test_abc", "description": "",
    "nodes": {
        "A": {"type": "continuous", "parents": [], "unit": "",
              "mechanism": {"kind": "nsf", "transforms": 2, "bins": 4, "hidden_features": [16, 16]}},
        "B": {"type": "binary", "parents": ["A"], "unit": "",
              "mechanism": {"kind": "conditional_bernoulli", "hidden_features": [16, 16]}},
        "C": {"type": "continuous", "parents": ["B"], "unit": "",
              "mechanism": {"kind": "gaussian", "hidden_features": [16, 16]}},
    },
}

# Minimal SdfDecoder-compatible dims (latent_size=12, shape=4, cond=8, xyz+t=4 → input=12+4=16 to decoder)
_LATENT  = 12   # condition_latent_size + shape_latent_size
_SHAPE   = 4
_COND    = 8    # condition_latent_size
_N_NODES = 3    # A, B, C


def _write_spec(d):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(d, f); f.close()
    return f.name


def _make_scm() -> ClinicalSCM:
    """Untrained (random-init) SCM for structural tests."""
    return ClinicalSCM.from_json(_write_spec(ABC_SPEC))


def _make_encoder(scm: ClinicalSCM, projection_hidden=None) -> SCMConditionEncoder:
    return SCMConditionEncoder(
        scm=scm,
        scm_node_order=["A", "B", "C"],
        condition_latent_size=_COND,
        projection_hidden=projection_hidden,
    )


def _minimal_specs(scm_spec_path: str, scm_weights_path: str = None) -> dict:
    """Smallest valid specs dict for CombinedModelSCM."""
    return {
        "scm_spec_path":    scm_spec_path,
        "scm_weights_path": scm_weights_path,
        "scm_node_order":   ["A", "B", "C"],
        "freeze_scm":       False,
        "scm_mle_weight":   0.1,
        "conditions_file":  "conditions_scm.npz",
        "latent_specs": {
            "latent_size":                _LATENT,
            "shape_latent_size":          _SHAPE,
            "condition_latent_size":      _COND,
            "CodeInitStdDev":             0.01,
            "sdf_lr":                     1e-3,
            "scm_lr":                     1e-4,
            "latent_lr":                  1e-3,
            "CodeRegularizationLambda":   1e-4,
            "ConditionRegularizationLambda": 1e-4,
            "clamp_value":                0.1,
            "num_examples":               4,
            "n_conditions":               3,
        },
        "latent_model_specs": {
            "dims":         [32, 32],
            "dropout":      [],
            "dropout_prob": 0.0,
            "norm_layers":  [],
            "latent_in":    [],
        },
        "condition_model_specs": {"projection_hidden": None},
        "data_specs": {
            "time_start": 0, "time_end": 10, "time_step": 5,
            "time_normalization": 100,
            "train_samples_per_timestep": 8,
            "test_samples_per_timestep": 8,
            "test_timeframe": 0, "cache_in_memory": False,
        },
        "optimizer_specs": {
            "lr_scheduler_step":        100,
            "lr_scheduler_gamma_train": 0.5,
            "lr_scheduler_gamma_test":  0.9,
            "test_latent_lr":           1e-3,
            "reg_warmup_epochs":        10,
            "val_inner_steps":          2,
        },
        "reconstruction_specs": {"inference_chunk_size": 64, "grid_extent": 0.5},
    }


def _make_conditions(B: int = 2) -> torch.Tensor:
    """Random raw condition batch: (B, 3) — [A, B, C] in natural units."""
    rng = torch.Generator().manual_seed(0)
    A = torch.randn(B, 1, generator=rng)
    Bv = (torch.rand(B, 1, generator=rng) > 0.5).float()
    C = 0.5 * Bv + torch.randn(B, 1, generator=rng) * 0.5
    return torch.cat([A, Bv, C], dim=1)


def _fake_batch(B: int = 2, n_samples: int = 8, n_times: int = 2):
    """Minimal training batch matching the dataloader's output format."""
    coords    = torch.randn(B, n_samples * n_times, 4)
    dist      = torch.randn(B, n_samples * n_times) * 0.05
    index     = torch.arange(B)
    condition = _make_conditions(B)
    return {"coord": coords, "dist": dist, "index": index, "condition": condition}


# ---------------------------------------------------------------------------
# SCMConditionEncoder tests
# ---------------------------------------------------------------------------

def test_encoder_output_shape():
    """Forward pass returns (B, condition_latent_size)."""
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=5)
    out = enc(cond)
    assert out.shape == (5, _COND), f"Expected ({5}, {_COND}), got {out.shape}"


def test_encoder_1d_input():
    """Single (n_raw,) condition vector is handled as batch-of-1."""
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond_1d = _make_conditions(B=1).squeeze(0)
    out = enc(cond_1d)
    assert out.shape == (1, _COND)


def test_encoder_with_projection_hidden():
    """projection_hidden wires a 2-layer MLP instead of a linear map."""
    scm = _make_scm()
    enc = _make_encoder(scm, projection_hidden=32)
    assert isinstance(enc.projector, nn.Sequential)
    out = enc(_make_conditions(B=3))
    assert out.shape == (3, _COND)


def test_gradient_flows_through_projector():
    """Loss gradient reaches projector parameters."""
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=4)
    out = enc(cond)
    loss = out.sum()
    loss.backward()
    for name, p in enc.projector.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, \
            f"No gradient on projector.{name}"


def test_gradient_flows_through_scm_abduction():
    """
    Gradient from a downstream loss reaches SCM mechanism parameters via the
    abduction path (NSF inverse for continuous nodes, MLP for binary nodes).
    This is the key property that enables joint end-to-end training.
    """
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=4)

    out  = enc(cond)
    loss = out.sum()
    loss.backward()

    # Check NSF (A — continuous root)
    nsf_params = list(enc.scm.mechanisms["A"].flow.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nsf_params), \
        "No gradient reached NSF parameters of node A through abduction path"

    # Check ConditionalBernoulli (B — binary with parent A)
    cb_params = list(enc.scm.mechanisms["B"].net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in cb_params), \
        "No gradient reached ConditionalBernoulli parameters of node B through abduction path"

    # Check ConditionalGaussian (C — continuous with binary parent B)
    cg_params = list(enc.scm.mechanisms["C"].net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in cg_params), \
        "No gradient reached ConditionalGaussian parameters of node C through abduction path"


def test_scm_log_prob_shape():
    """scm_log_prob returns (B,) tensor."""
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=6)
    lp = enc.scm_log_prob(cond)
    assert lp.shape == (6,), f"Expected (6,), got {lp.shape}"
    assert torch.isfinite(lp).all(), "log_prob contains non-finite values"


def test_gradient_flows_through_scm_log_prob():
    """Tabular MLE gradient reaches SCM parameters."""
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=4)
    loss = -enc.scm_log_prob(cond).mean()
    loss.backward()
    # Check at least one set of SCM parameters received a gradient
    all_params = list(enc.scm.parameters())
    has_grad = [p.grad is not None and p.grad.abs().sum() > 0 for p in all_params]
    assert any(has_grad), "No gradient reached SCM parameters via log_prob"


def test_freeze_scm_blocks_gradient():
    """When freeze_scm=True, SCM parameters must not accumulate gradients."""
    scm = _make_scm()
    scm.requires_grad_(False)          # freeze
    enc = _make_encoder(scm)
    cond = _make_conditions(B=4)
    loss = enc(cond).sum()
    loss.backward()
    for p in enc.scm.parameters():
        assert p.grad is None, "SCM parameter received gradient despite being frozen"
    # Projector should still get gradients
    for name, p in enc.projector.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, \
            f"Projector.{name} received no gradient even though SCM was frozen"


def test_counterfactual_encode_changes_output():
    """
    Counterfactual encoding under a do-intervention must differ from the
    factual encoding (unless the intervention is a no-op).
    """
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=4)

    factual_latent = enc(cond)
    # do(A = 5): large A shift should change ε_A and propagate to B, C
    cf_latent = enc.counterfactual_encode(cond, {"A": 5.0})

    assert cf_latent.shape == factual_latent.shape
    assert not torch.allclose(cf_latent, factual_latent, atol=1e-4), \
        "Counterfactual encoding is identical to factual — intervention had no effect"


def test_counterfactual_identity_intervention():
    """
    An empty intervention must reproduce the factual condition latent exactly.
    """
    scm = _make_scm()
    enc = _make_encoder(scm)
    cond = _make_conditions(B=4)

    factual = enc(cond)
    cf_noop = enc.counterfactual_encode(cond, {})
    torch.testing.assert_close(cf_noop, factual, atol=1e-4, rtol=0)


# ---------------------------------------------------------------------------
# CombinedModelSCM tests
# ---------------------------------------------------------------------------

def _make_model(freeze_scm=False, scm_mle_weight=0.1) -> CombinedModelSCM:
    spec_path = _write_spec(ABC_SPEC)
    specs = _minimal_specs(spec_path)
    specs["freeze_scm"] = freeze_scm
    specs["scm_mle_weight"] = scm_mle_weight
    return CombinedModelSCM(specs)


def test_model_construction():
    """CombinedModelSCM builds without error."""
    model = _make_model()
    assert hasattr(model, "condition_encoder")
    assert hasattr(model, "sdf_model")
    assert hasattr(model, "lat_vecs")


def test_model_forward_pass_shape():
    """_forward_pass returns tensors of the expected shapes."""
    model = _make_model()
    batch = _fake_batch(B=2, n_samples=8, n_times=2)
    pred_sdf, distances, index, pred_cond, _ = model._forward_pass(batch)
    assert pred_sdf.shape  == distances.shape
    assert pred_cond.shape == (2, _COND)


def test_optimizer_includes_scm_when_unfrozen():
    """When freeze_scm=False, the optimizer must include SCM parameters."""
    model = _make_model(freeze_scm=False)
    opt_cfg = model.configure_optimizers()
    optimizer = opt_cfg["optimizer"]
    param_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    scm_param_ids = {id(p) for p in model.condition_encoder.scm.parameters()}
    assert scm_param_ids.issubset(param_ids), \
        "SCM parameters missing from optimizer when freeze_scm=False"


def test_optimizer_excludes_scm_when_frozen():
    """When freeze_scm=True, SCM parameters must not appear in the optimizer."""
    model = _make_model(freeze_scm=True)
    opt_cfg = model.configure_optimizers()
    optimizer = opt_cfg["optimizer"]
    param_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    scm_param_ids = {id(p) for p in model.condition_encoder.scm.parameters()}
    assert scm_param_ids.isdisjoint(param_ids), \
        "SCM parameters appear in optimizer despite freeze_scm=True"


def test_training_step_includes_scm_nll():
    """
    When scm_mle_weight > 0 and freeze_scm=False, the scm_nll logged value
    must be non-zero (it equals -log_prob averaged over the batch).
    """
    model = _make_model(freeze_scm=False, scm_mle_weight=0.5)
    model.train()
    batch = _fake_batch(B=2, n_samples=8, n_times=2)

    logged = {}
    original_log_dict = model.log_dict
    def capture_log_dict(d, **kwargs):
        logged.update(d)
    model.log_dict = capture_log_dict

    model.train_latent(batch)
    assert "scm_nll" in logged, "scm_nll not logged during training step"
    assert logged["scm_nll"].item() != 0.0, \
        "scm_nll is zero — tabular MLE term is not being computed"


def test_training_step_zero_scm_nll_when_weight_is_zero():
    """scm_mle_weight=0 disables the tabular term (scm_nll should be 0)."""
    model = _make_model(freeze_scm=False, scm_mle_weight=0.0)
    model.train()
    batch = _fake_batch(B=2, n_samples=8, n_times=2)

    logged = {}
    model.log_dict = lambda d, **kw: logged.update(d)
    model.train_latent(batch)
    assert logged["scm_nll"].item() == 0.0


def test_sdf_gradient_reaches_scm_parameters():
    """
    A synthetic SDF loss propagated through the full model must reach all
    SCM mechanism parameters (NSF, ConditionalBernoulli, ConditionalGaussian).
    This validates the end-to-end gradient path described in CLAUDE.md.
    """
    model = _make_model(freeze_scm=False, scm_mle_weight=0.0)
    model.train()
    batch = _fake_batch(B=2, n_samples=8, n_times=2)

    loss = model.train_latent(batch)
    loss.backward()

    enc = model.condition_encoder
    for node_name, mech in enc.scm.mechanisms.items():
        params = list(mech.parameters())
        if not params:
            continue  # EmpiricalBernoulli has no parameters
        has_grad = [p.grad is not None and p.grad.abs().sum() > 0 for p in params]
        assert any(has_grad), \
            f"SDF loss gradient did not reach any parameter of SCM node '{node_name}'"


def test_projector_lr_different_from_scm_lr():
    """The optimizer must use a lower LR for SCM params than for the projector."""
    model = _make_model(freeze_scm=False)
    opt_cfg = model.configure_optimizers()
    groups = opt_cfg["optimizer"].param_groups

    scm_ids = {id(p) for p in model.condition_encoder.scm.parameters()}
    proj_ids = {id(p) for p in model.condition_encoder.projector.parameters()}

    scm_lrs  = [g["lr"] for g in groups if any(id(p) in scm_ids  for p in g["params"])]
    proj_lrs = [g["lr"] for g in groups if any(id(p) in proj_ids for p in g["params"])]

    assert scm_lrs,  "SCM parameter group not found in optimizer"
    assert proj_lrs, "Projector parameter group not found in optimizer"
    assert max(scm_lrs) < min(proj_lrs), \
        f"SCM LR ({max(scm_lrs)}) should be < projector LR ({min(proj_lrs)})"


def test_freeze_scm_sets_requires_grad_correctly():
    """
    freeze_scm=True  → all SCM parameters have requires_grad=False.
    freeze_scm=False → all SCM parameters have requires_grad=True.
    The optimizer tests and gradient-flow tests cover the downstream effects;
    this test verifies the construction contract directly.
    """
    frozen_model = _make_model(freeze_scm=True)
    for p in frozen_model.condition_encoder.scm.parameters():
        assert not p.requires_grad, "SCM parameter should be frozen"
    # Projector must still be trainable
    for p in frozen_model.condition_encoder.projector.parameters():
        assert p.requires_grad, "Projector should not be frozen"

    live_model = _make_model(freeze_scm=False)
    for p in live_model.condition_encoder.scm.parameters():
        assert p.requires_grad, "SCM parameter should be trainable"


def test_test_mode_eval_contract():
    """
    In test mode, frozen submodules must stay in eval mode even after
    Lightning calls model.train() at the start of each epoch.
    sdf_model has dropout — being in train mode would make the latent
    optimisation target a stochastic, non-deterministic decoder, producing
    a noisier and suboptimal optimised latent code.
    """
    spec_path = _write_spec(ABC_SPEC)
    specs = _minimal_specs(spec_path)
    model = CombinedModelSCM(specs, test=True, n_subjects=4)

    # Simulate what Lightning does at the start of each epoch
    model.train()

    assert model.lat_vecs.training, \
        "lat_vecs should be in train mode (it is being optimised)"
    assert not model.sdf_model.training, \
        "sdf_model should stay in eval mode (frozen; has dropout)"
    assert not model.condition_encoder.training, \
        "condition_encoder should stay in eval mode (frozen)"

    # Calling eval() on the whole model should not break the contract either
    model.eval()
    model.train()
    assert not model.sdf_model.training
    assert not model.condition_encoder.training
