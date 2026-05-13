"""
Tests for counterfactual_analysis.py.

Covers all logic that can run without real data or a GPU:
  - Intervention parsing and intervention-dict construction
  - Patient grouping (absolute + relative)
  - Volume computation from a known SDF grid
  - Per-subject reconstruction + volume via a minimal CPU model
  - Plot functions (no-exception smoke tests)
  - Label helpers
  - task_volume_distribution + task_volume_timeseries end-to-end
    (minimal model, temp output dir, no real data)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from counterfactual_analysis import (
    _batch_volumes,
    _cf_baseline_label,
    _cf_label,
    _factual_label,
    _factual_volume,
    _volumes_for_subject,
    build_groups,
    compute_volume,
    make_intervention_dict,
    parse_intervention,
    task_volume_distribution,
    task_volume_timeseries,
)
from models.causal.combined_model_scm import CombinedModelSCM


# ---------------------------------------------------------------------------
# Minimal model fixture (reuses pattern from test_combined_model_scm.py)
# ---------------------------------------------------------------------------

_ABC_SPEC = {
    "name": "test_abc", "description": "",
    "nodes": {
        "A": {"type": "continuous", "parents": [], "unit": "",
              "mechanism": {"kind": "nsf", "transforms": 2, "bins": 4,
                            "hidden_features": [16, 16]}},
        "B": {"type": "binary", "parents": ["A"], "unit": "",
              "mechanism": {"kind": "conditional_bernoulli",
                            "hidden_features": [16, 16]}},
        "C": {"type": "continuous", "parents": ["B"], "unit": "",
              "mechanism": {"kind": "gaussian", "hidden_features": [16, 16]}},
    },
}

_LATENT = 12
_SHAPE  = 4
_COND   = 8


def _write_json(d):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(d, f)
    f.close()
    return f.name


def _minimal_specs(scm_spec_path: str, n_subjects: int = 3) -> dict:
    return {
        "scm_spec_path":    scm_spec_path,
        "scm_weights_path": None,
        "scm_node_order":   ["A", "B", "C"],
        "freeze_scm":       False,
        "scm_mle_weight":   0.0,
        "latent_specs": {
            "latent_size":                     _LATENT,
            "shape_latent_size":               _SHAPE,
            "condition_latent_size":           _COND,
            "CodeInitStdDev":                  0.01,
            "sdf_lr":                          1e-3,
            "scm_lr":                          1e-4,
            "latent_lr":                       1e-3,
            "CodeRegularizationLambda":        1e-4,
            "ConditionRegularizationLambda":   1e-4,
            "clamp_value":                     0.1,
            "num_examples":                    n_subjects,
            "n_conditions":                    3,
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
            "train_samples_per_timestep": 8,
            "test_samples_per_timestep":  8,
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
        "test_specs": {"test_epochs": 2},
        "data_path": "/tmp/dummy",
        "TrainSplit": "/tmp/train.json",
        "ValSplit":   "/tmp/val.json",
        "TestSplit":  "/tmp/test.json",
        "split_dataset": "acronym",
        "split_class":   "X",
    }


@pytest.fixture(scope="module")
def minimal_model():
    scm_path = _write_json(_ABC_SPEC)
    specs    = _minimal_specs(scm_path, n_subjects=3)
    model    = CombinedModelSCM(specs, test=False, n_subjects=3)
    model.eval()
    return model, specs


def _make_shape_codes(model) -> dict:
    """Build a shape_codes dict (as returned by _load_shape_codes) from lat_vecs."""
    return {
        sid: model.lat_vecs.weight.data[i].detach()
        for i, sid in enumerate(TEST_FILES)
    }


NODE_ORDER = ["A", "B", "C"]

# Three synthetic subjects: A in [-2..2], B binary, C continuous
DEMOGRAPHY = {
    "s0": torch.tensor([1.5,  1.0, 0.8]),   # B=1 → "female" analogue
    "s1": torch.tensor([-0.5, 0.0, 0.2]),   # B=0
    "s2": torch.tensor([2.0,  1.0, 1.1]),   # B=1
}
TEST_FILES = ["s0", "s1", "s2"]


# ---------------------------------------------------------------------------
# parse_intervention
# ---------------------------------------------------------------------------

def test_parse_absolute():
    spec = parse_intervention("female=1")
    assert spec == {"node": "female", "value": 1.0, "mode": "absolute"}


def test_parse_relative():
    spec = parse_intervention("age+=20")
    assert spec == {"node": "age", "delta": 20.0, "mode": "relative"}


def test_parse_float_value():
    spec = parse_intervention("sbp=180.5")
    assert spec["value"] == pytest.approx(180.5)


# ---------------------------------------------------------------------------
# make_intervention_dict
# ---------------------------------------------------------------------------

def test_make_interv_absolute():
    cond = torch.tensor([60.0, 0.0, 25.0])
    d = make_intervention_dict({"node": "B", "value": 1.0, "mode": "absolute"},
                               cond, NODE_ORDER)
    assert d == {"B": 1.0}


def test_make_interv_relative():
    cond = torch.tensor([60.0, 0.0, 25.0])
    d = make_intervention_dict({"node": "A", "delta": 20.0, "mode": "relative"},
                               cond, NODE_ORDER)
    assert d == {"A": pytest.approx(80.0)}


# ---------------------------------------------------------------------------
# build_groups
# ---------------------------------------------------------------------------

def test_build_groups_absolute_splits_correctly():
    interv = {"node": "B", "value": 1.0, "mode": "absolute"}
    factual, cf = build_groups(TEST_FILES, DEMOGRAPHY, interv, NODE_ORDER)
    assert set(factual) == {"s0", "s2"}  # B=1
    assert set(cf)      == {"s1"}        # B=0


def test_build_groups_absolute_complement():
    interv = {"node": "B", "value": 0.0, "mode": "absolute"}
    factual, cf = build_groups(TEST_FILES, DEMOGRAPHY, interv, NODE_ORDER)
    assert set(factual) == {"s1"}
    assert set(cf)      == {"s0", "s2"}


def test_build_groups_relative_all_subjects():
    interv = {"node": "A", "delta": 10.0, "mode": "relative"}
    factual, cf = build_groups(TEST_FILES, DEMOGRAPHY, interv, NODE_ORDER)
    assert factual == cf == TEST_FILES


# ---------------------------------------------------------------------------
# compute_volume
# ---------------------------------------------------------------------------

def test_compute_volume_all_inside():
    # Positive SDF = inside the LA cavity (dataset convention)
    grid = torch.full((10, 10, 10), 0.1)
    vol  = compute_volume(grid, grid_extent=0.5, retrieval_res=10)
    voxel = (2 * 0.5) / (10 - 1)
    assert vol == pytest.approx(1000 * voxel ** 3)


def test_compute_volume_all_outside():
    # Negative SDF = outside/background (dataset convention)
    grid = torch.full((10, 10, 10), -0.1)
    assert compute_volume(grid, 0.5, 10) == pytest.approx(0.0)


def test_compute_volume_half():
    grid = torch.zeros(4, 4, 4)
    grid[:2, :, :] = 0.1   # 32 interior voxels (positive = inside)
    vol  = compute_volume(grid, 0.5, 4)
    voxel = (2 * 0.5) / (4 - 1)
    assert vol == pytest.approx(32 * voxel ** 3)


# ---------------------------------------------------------------------------
# _volumes_for_subject  (CPU, minimal model)
# ---------------------------------------------------------------------------

def test_factual_volume_returns_float(minimal_model):
    model, _ = minimal_model
    shape_code = model.lat_vecs.weight.data[0].detach()
    condition  = DEMOGRAPHY["s0"]
    vol = _factual_volume(model, shape_code, condition, retrieval_res=8, t=0)
    assert isinstance(vol, float)
    assert vol >= 0.0


def test_volumes_for_subject_returns_floats(minimal_model):
    model, _ = minimal_model
    shape_code = model.lat_vecs.weight.data[0].detach()
    condition  = DEMOGRAPHY["s0"]
    interv     = {"B": 1.0}

    vol_f, vol_cf = _volumes_for_subject(model, shape_code, condition,
                                          interv, retrieval_res=8, t=0)
    assert isinstance(vol_f,  float)
    assert isinstance(vol_cf, float)
    assert vol_f  >= 0.0
    assert vol_cf >= 0.0


def test_volumes_factual_cf_differ_on_nontrivial_intervention(minimal_model):
    """Counterfactual encode with an actual intervention should change the
    condition latent, so factual and CF volumes are not guaranteed to be
    identical (they may coincidentally match for a random model but that's
    astronomically unlikely for a 3-node NSF SCM)."""
    model, _ = minimal_model
    shape_code = model.lat_vecs.weight.data[1].detach()
    # s1 has B=0; intervene to B=1 → should change condition latent
    condition = DEMOGRAPHY["s1"]
    interv    = {"B": 1.0}

    with torch.no_grad():
        cond_code = model.condition_encoder(condition.unsqueeze(0))
        cf_code   = model.condition_encoder.counterfactual_encode(
            condition.unsqueeze(0), interv
        )
    # Codes should differ
    assert not torch.allclose(cond_code, cf_code), \
        "CF encode with do(B=1) should change the condition latent for a B=0 subject"


def test_volumes_empty_intervention_equals_factual(minimal_model):
    """Empty intervention dict → counterfactual_encode is a no-op."""
    model, _ = minimal_model
    shape_code = model.lat_vecs.weight.data[0].detach()
    condition  = DEMOGRAPHY["s0"]

    with torch.no_grad():
        cond_code = model.condition_encoder(condition.unsqueeze(0))
        cf_code   = model.condition_encoder.counterfactual_encode(
            condition.unsqueeze(0), {}
        )
    assert torch.allclose(cond_code, cf_code, atol=1e-5), \
        "Empty intervention should leave the condition latent unchanged"


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def test_factual_label_absolute():
    spec  = {"node": "B", "value": 1.0, "mode": "absolute"}
    label = _factual_label(spec, NODE_ORDER)
    assert "B" in label and "1" in label and "true" in label.lower()


def test_cf_label_absolute():
    spec  = {"node": "B", "value": 1.0, "mode": "absolute"}
    label = _cf_label(spec, NODE_ORDER)
    assert "do(B=1)" in label


def test_factual_label_relative():
    spec = {"node": "A", "delta": 20.0, "mode": "relative"}
    assert _factual_label(spec, NODE_ORDER) == "factual"


def test_cf_label_relative():
    spec  = {"node": "A", "delta": 20.0, "mode": "relative"}
    label = _cf_label(spec, NODE_ORDER)
    assert "do(A+=20)" in label


# ---------------------------------------------------------------------------
# Plot smoke tests (no exception = pass)
# ---------------------------------------------------------------------------

def test_batch_volumes_factual_only(minimal_model):
    model, _ = minimal_model
    shapes = [model.lat_vecs.weight.data[i].detach() for i in range(3)]
    conds  = [DEMOGRAPHY[sid] for sid in TEST_FILES]
    f_vols, cf_vols = _batch_volumes(model, shapes, conds, None, retrieval_res=8, t=0)
    assert cf_vols is None
    assert len(f_vols) == 3
    assert all(isinstance(v, float) and v >= 0.0 for v in f_vols)


def test_batch_volumes_with_cf(minimal_model):
    model, _ = minimal_model
    shapes  = [model.lat_vecs.weight.data[i].detach() for i in range(3)]
    conds   = [DEMOGRAPHY[sid] for sid in TEST_FILES]
    intervs = [{"B": 1.0}] * 3
    f_vols, cf_vols = _batch_volumes(model, shapes, conds, intervs, retrieval_res=8, t=0)
    assert cf_vols is not None
    assert len(f_vols) == len(cf_vols) == 3
    assert all(isinstance(v, float) and v >= 0.0 for v in f_vols + cf_vols)


def test_batch_volumes_matches_per_subject(minimal_model):
    """_batch_volumes must give the same result as per-subject calls."""
    model, _ = minimal_model
    shapes  = [model.lat_vecs.weight.data[i].detach() for i in range(2)]
    conds   = [DEMOGRAPHY["s0"], DEMOGRAPHY["s1"]]
    intervs = [{"B": 1.0}, {"B": 1.0}]

    f_batch, cf_batch = _batch_volumes(model, shapes, conds, intervs, retrieval_res=8, t=0)

    for i, (shape, cond, interv) in enumerate(zip(shapes, conds, intervs)):
        f_single, cf_single = _volumes_for_subject(model, shape, cond, interv,
                                                    retrieval_res=8, t=0)
        assert abs(f_batch[i]  - f_single)  < 1e-9, f"factual mismatch subject {i}"
        assert abs(cf_batch[i] - cf_single) < 1e-9, f"cf mismatch subject {i}"


# ---------------------------------------------------------------------------
# task_volume_distribution  (end-to-end, no data, retrieval_res=4)
# ---------------------------------------------------------------------------

class _Args:
    def __init__(self, task, intervention, retrieval_res=4, vol_batch_size=2):
        self.task           = task
        self.intervention   = intervention
        self.retrieval_res  = retrieval_res
        self.vol_batch_size = vol_batch_size


def test_task_volume_distribution_end_to_end(minimal_model, tmp_path):
    model, specs = minimal_model
    interv_spec  = parse_intervention("B=1")
    shape_codes  = _make_shape_codes(model)

    task_volume_distribution(
        _Args("volume_distribution", "B=1"),
        specs, model, shape_codes, TEST_FILES, DEMOGRAPHY,
        interv_spec, NODE_ORDER, str(tmp_path),
    )

    tag = "B_eq_1"
    json_path = tmp_path / f"volume_distribution_{tag}.json"
    assert json_path.exists(), "JSON output not written"

    result = json.loads(json_path.read_text())
    assert result["intervention"] == "B=1"

    factual_label   = _factual_label(interv_spec, NODE_ORDER)
    baseline_label  = _cf_baseline_label(interv_spec)
    cf_label        = _cf_label(interv_spec, NODE_ORDER)

    # All three groups present for absolute intervention
    assert factual_label  in result
    assert baseline_label in result
    assert cf_label       in result

    # factual group = s0, s2 (B=1); cf / baseline group = s1 (B=0)
    assert set(result[factual_label]["subjects"])  == {"s0", "s2"}
    assert set(result[baseline_label]["subjects"]) == {"s1"}
    assert set(result[cf_label]["subjects"])       == {"s1"}
    assert len(result[factual_label]["volumes"])   == 2
    assert len(result[baseline_label]["volumes"])  == 1
    assert len(result[cf_label]["volumes"])        == 1


def test_task_volume_distribution_relative(minimal_model, tmp_path):
    model, specs = minimal_model
    interv_spec  = parse_intervention("A+=1")
    shape_codes  = _make_shape_codes(model)

    task_volume_distribution(
        _Args("volume_distribution", "A+=1"),
        specs, model, shape_codes, TEST_FILES, DEMOGRAPHY,
        interv_spec, NODE_ORDER, str(tmp_path),
    )

    json_path = tmp_path / "volume_distribution_A_plus_1.json"
    assert json_path.exists()
    result = json.loads(json_path.read_text())

    factual_label = _factual_label(interv_spec, NODE_ORDER)
    cf_label      = _cf_label(interv_spec, NODE_ORDER)

    # Relative → two groups only (factual + CF, no separate baseline key)
    data_keys = [k for k in result if k != "intervention"]
    assert len(data_keys) == 2
    assert factual_label in result
    assert cf_label      in result
    assert set(result[factual_label]["subjects"]) == set(TEST_FILES)
    assert set(result[cf_label]["subjects"])      == set(TEST_FILES)


# ---------------------------------------------------------------------------
# task_volume_timeseries  (end-to-end, no data, retrieval_res=4)
# ---------------------------------------------------------------------------

def test_task_volume_timeseries_end_to_end(minimal_model, tmp_path):
    model, specs = minimal_model
    interv_spec  = parse_intervention("B=1")
    shape_codes  = _make_shape_codes(model)

    task_volume_timeseries(
        _Args("volume_timeseries", "B=1"),
        specs, model, shape_codes, TEST_FILES, DEMOGRAPHY,
        interv_spec, NODE_ORDER, str(tmp_path),
    )

    tag = "B_eq_1"
    json_path = tmp_path / f"volume_timeseries_{tag}.json"
    assert json_path.exists()

    result = json.loads(json_path.read_text())
    assert result["intervention"] == "B=1"
    assert result["timesteps"] == [0, 5]

    interv_spec    = parse_intervention("B=1")
    factual_label  = _factual_label(interv_spec, NODE_ORDER)
    baseline_label = _cf_baseline_label(interv_spec)
    cf_label       = _cf_label(interv_spec, NODE_ORDER)

    # Three groups present for absolute intervention
    assert factual_label  in result
    assert baseline_label in result
    assert cf_label       in result

    for t in ["0", "5"]:
        assert len(result[factual_label]["volumes_by_time"][t])  == 2   # s0, s2
        assert len(result[baseline_label]["volumes_by_time"][t]) == 1   # s1 factual
        assert len(result[cf_label]["volumes_by_time"][t])       == 1   # s1 CF
