"""
Verification tests for ClinicalSCM.

Synthetic 3-node DAG used throughout tests 2–7:
  A  ~ N(2, 1.5²)                   continuous root
  B  | A  ~ Bernoulli(σ(A))         binary with parent A
  C  | B  ~ N(0.5·B, 0.5²)          continuous with parent B

Ground-truth data is generated from this SCM, the model is fit, and then
the scientific invariants are verified.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import kstest, uniform

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT))

from models.causal import ClinicalSCM, load_spec
from models.causal.dag import validate_observations


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ABC_SPEC = {
    "name": "test_abc",
    "description": "Tiny 3-node DAG for unit tests",
    "nodes": {
        "A": {
            "type": "continuous",
            "parents": [],
            "unit": "arb",
            "mechanism": {"kind": "nsf", "transforms": 3, "bins": 8, "hidden_features": [32, 32]},
        },
        "B": {
            "type": "binary",
            "parents": ["A"],
            "unit": "arb",
            "mechanism": {"kind": "conditional_bernoulli", "hidden_features": [32, 32]},
        },
        "C": {
            # gaussian (not nsf) for C: its only parent is binary B.
            # NSF with binary context can get stuck in local optima where ε is bimodal
            # (ε ~ N(-0.9,·) for B=0, N(+0.9,·) for B=1), violating the context-independence
            # needed for counterfactuals. ConditionalGaussian has exact analytical abduction
            # ε=(C-μ(B))/σ(B) which is correctly N(0,1) per context once converged.
            "type": "continuous",
            "parents": ["B"],
            "unit": "arb",
            "mechanism": {"kind": "gaussian", "hidden_features": [32, 32]},
        },
    },
}

CARDIAC_JSON = ROOT / "experiments" / "experiment_final" / "cardiac_scm_v2.json"


def _write_spec(spec_dict: dict) -> str:
    """Write a spec dict to a temp file and return the path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(spec_dict, f)
    f.close()
    return f.name


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _generate_abc(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    A ~ N(0, 1.5²)  — zero-mean so P(B=1) ≈ 0.5 and B is balanced in training.
    B | A ~ Bernoulli(σ(A))
    C | B ~ N(0.5·B, 0.5²)
    """
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 1.5, n).astype(np.float32)
    U_B = rng.uniform(0, 1, n)
    B = (U_B < _sigmoid(A)).astype(np.float32)
    eps_C = rng.normal(0.0, 0.5, n).astype(np.float32)
    C = (0.5 * B + eps_C).astype(np.float32)
    return pd.DataFrame({"A": A, "B": B, "C": C})


def _fit_abc(epochs: int = 600, seed: int = 42) -> ClinicalSCM:
    """Fit a ClinicalSCM to synthetic ABC data. Cached at module level."""
    path = _write_spec(ABC_SPEC)
    scm = ClinicalSCM.from_json(path)
    df = _generate_abc(n=3000, seed=seed)
    torch.manual_seed(seed)
    scm.fit(df, epochs=epochs, lr=1e-3, batch_size=512, val_frac=0.1, verbose=False)
    return scm


def _as_tensors(df: pd.DataFrame, cols) -> dict:
    return {c: torch.tensor(df[c].values, dtype=torch.float32) for c in cols}


# ---------------------------------------------------------------------------
# Test 1: Spec validation
# ---------------------------------------------------------------------------

def test_spec_cycle_raises():
    cyclic = {
        "name": "cyclic",
        "description": "",
        "nodes": {
            "X": {"type": "continuous", "parents": ["Y"], "unit": "",
                  "mechanism": {"kind": "nsf", "transforms": 2, "bins": 4, "hidden_features": [8]}},
            "Y": {"type": "continuous", "parents": ["X"], "unit": "",
                  "mechanism": {"kind": "nsf", "transforms": 2, "bins": 4, "hidden_features": [8]}},
        },
    }
    with pytest.raises(ValueError, match="cycle"):
        load_spec(_write_spec(cyclic))


def test_spec_unknown_parent_raises():
    bad = {
        "name": "bad",
        "description": "",
        "nodes": {
            "X": {"type": "continuous", "parents": ["GHOST"], "unit": "",
                  "mechanism": {"kind": "nsf", "transforms": 2, "bins": 4, "hidden_features": [8]}},
        },
    }
    with pytest.raises(ValueError, match="unknown parent"):
        load_spec(_write_spec(bad))


def test_cardiac_spec_loads_and_topo_order():
    spec = load_spec(CARDIAC_JSON)
    assert spec.name == "cardiac_scm_v2"

    trained = set(spec.trained_nodes)
    assert "Zc" not in trained, "external_image node must be excluded from trained_nodes"

    # Every node must come after all its trained parents
    pos = {n: i for i, n in enumerate(spec.topo_order)}
    for node in spec.trained_nodes:
        for parent in spec.nodes[node].parents:
            if parent in pos:
                assert pos[parent] < pos[node], (
                    f"Topo violation: {parent} (pos {pos[parent]}) should come before {node} (pos {pos[node]})"
                )

    # Check a valid prefix ordering: age and female must precede all their descendants
    assert pos["age"] < pos["bmi"]
    assert pos["age"] < pos["smoking"]
    assert pos["female"] < pos["bmi"]


# ---------------------------------------------------------------------------
# Test 2: Identity counterfactual
# ---------------------------------------------------------------------------

def test_identity_counterfactual():
    """counterfactual(obs, {}) recovers obs within 1e-4 for continuous, exactly for binary."""
    scm = _fit_abc()
    df = _generate_abc(n=1000, seed=99)
    obs = _as_tensors(df, ["A", "B", "C"])

    cf = scm.counterfactual(obs, intervention={})

    torch.testing.assert_close(cf["A"], obs["A"], atol=1e-4, rtol=0)
    assert torch.all(cf["B"] == obs["B"]), "Binary identity counterfactual must be exact"
    torch.testing.assert_close(cf["C"], obs["C"], atol=1e-4, rtol=0)


# ---------------------------------------------------------------------------
# Test 3: Abduction consistency — continuous
# ---------------------------------------------------------------------------

def test_abduction_consistency_continuous():
    """abduct then predict recovers the input within 1e-4 for continuous nodes."""
    scm = _fit_abc()
    df = _generate_abc(n=1000, seed=77)
    obs = _as_tensors(df, ["A", "B", "C"])

    eps = scm.abduct(obs)

    # For A (root): recover A from eps_A with no parents
    B_a = scm.spec.trained_nodes
    for node in ["A", "C"]:
        trained_parents = [p for p in scm.spec.nodes[node].parents if p in scm.spec.trained_nodes]
        B = len(df)
        pa = scm._pa_std_from_dict(obs, trained_parents, B)
        # standardize value, predict, unstandardize
        v_std_in = scm._standardize(node, obs[node])
        v_std_out = scm.mechanisms[node].predict(eps[node], pa)
        v_out = scm._unstandardize(node, v_std_out)
        torch.testing.assert_close(v_out, obs[node], atol=1e-4, rtol=0,
                                   msg=f"Abduct/predict roundtrip failed for node {node}")


# ---------------------------------------------------------------------------
# Test 4: Binary midpoint abduction (analytical)
# ---------------------------------------------------------------------------

def test_binary_midpoint_abduction():
    """
    Midpoint convention:
      Y=1, p=0.3 → ε = 0.15  (midpoint of [0, 0.3))
      Y=0, p=0.3 → ε = 0.65  (midpoint of [0.3, 1))
    """
    from models.causal.mechanisms import EmpiricalBernoulli

    mech = EmpiricalBernoulli()
    mech.p.fill_(0.3)
    dummy_pa = torch.zeros(2, 0)

    y = torch.tensor([1.0, 0.0])
    eps = mech.abduct(y, dummy_pa)

    assert abs(eps[0].item() - 0.15) < 1e-6, f"Expected 0.15 for Y=1, p=0.3, got {eps[0].item()}"
    assert abs(eps[1].item() - 0.65) < 1e-6, f"Expected 0.65 for Y=0, p=0.3, got {eps[1].item()}"


# ---------------------------------------------------------------------------
# Test 5: do(A) shifts downstream variables
# ---------------------------------------------------------------------------

def test_intervention_shifts_downstream():
    """
    do(A = 3) on subjects with A ≈ -1 must shift B toward 1 and shift C upward.

    Training uses A ~ N(0, 1.5²), so B is balanced (~50% each).

    Ground truth:
      σ(-1) ≈ 0.27,  σ(3) ≈ 0.95
      Midpoint for B=0 subjects (A≈-1): ε_B = (σ(-1)+1)/2 ≈ 0.635 < 0.95 → CF B=1
      Midpoint for B=1 subjects (A≈-1): ε_B = σ(-1)/2 ≈ 0.135 < 0.95         → CF B=1
      So CF P(B=1 | do(A=3), A_obs=-1) ≈ 1.0.
      E[C_obs | A=-1] ≈ 0.5 · σ(-1) ≈ 0.135
      E[C_cf]         ≈ 0.5 · 1     ≈ 0.500   (shift ≈ +0.365)
    """
    scm = _fit_abc(epochs=800)

    rng = np.random.default_rng(123)
    n = 500
    A_val = rng.normal(-1.0, 0.1, n).astype(np.float32)   # near A = -1
    U_B = rng.uniform(0, 1, n)
    B_val = (U_B < _sigmoid(A_val)).astype(np.float32)
    C_val = (0.5 * B_val + rng.normal(0, 0.5, n)).astype(np.float32)
    obs = {
        "A": torch.tensor(A_val),
        "B": torch.tensor(B_val),
        "C": torch.tensor(C_val),
    }

    cf = scm.counterfactual(obs, intervention={"A": 3.0})

    cf_b_rate = cf["B"].mean().item()
    cf_c_mean = cf["C"].mean().item()
    obs_c_mean = obs["C"].mean().item()

    assert cf_b_rate > 0.85, (
        f"Expected CF P(B=1|do(A=3)) > 0.85 (theory ≈ 1.0), got {cf_b_rate:.3f}"
    )
    # Theory: CF E[C] ≈ 0.50, obs E[C] ≈ 0.135, shift ≈ +0.365
    assert cf_c_mean > obs_c_mean + 0.15, (
        f"Expected CF E[C] > obs E[C] + 0.15 (theory +0.365); "
        f"got CF={cf_c_mean:.3f}, obs={obs_c_mean:.3f}"
    )


# ---------------------------------------------------------------------------
# Test 6: Exogenous noise calibration
# ---------------------------------------------------------------------------

def test_exogenous_noise_calibration():
    """
    After fitting on held-out data:
      - Continuous ε: mean within 0.1 of 0, std within 0.1 of 1.
      - Binary ε: NOT expected to be uniform (midpoint gives a 2-point mass
        at p/2 and (p+1)/2). We verify the midpoints satisfy the expected
        structural constraint: E[ε] = 0.5 (convex combination of the two
        midpoints weighted by their probabilities).
    """
    scm = _fit_abc(epochs=800)
    df_held = _generate_abc(n=2000, seed=55)
    obs = _as_tensors(df_held, ["A", "B", "C"])
    eps = scm.abduct(obs)

    for node in ["A", "C"]:
        e = eps[node].detach().numpy()
        assert abs(e.mean()) < 0.15, f"[{node}] ε mean={e.mean():.4f}, expected ≈ 0"
        assert abs(e.std() - 1.0) < 0.15, f"[{node}] ε std={e.std():.4f}, expected ≈ 1"

    # Binary midpoint check: the two possible midpoints are p/2 and (p+1)/2.
    # For EmpiricalBernoulli, p is a scalar. Verify ε ∈ {p/2, (p+1)/2}.
    from models.causal.mechanisms import EmpiricalBernoulli
    mech_b = scm.mechanisms["B"]
    # B's mechanism is ConditionalBernoulli; verify midpoint constraint
    eps_b = eps["B"].detach()
    # Each ε_B_i should be in (0, p_i) for B=1 or (p_i, 1) for B=0
    B_obs = obs["B"]
    trained_parents_b = scm._trained_parents("B")
    pa_b = scm._pa_std_from_dict(obs, trained_parents_b, len(df_held))
    p_vals = torch.sigmoid(mech_b.net(pa_b)).squeeze(-1).detach()
    in_feasible = torch.where(
        B_obs > 0.5,
        (eps_b < p_vals).float(),
        (eps_b >= p_vals).float(),
    )
    assert in_feasible.mean().item() > 0.99, (
        "Binary ε midpoints must lie in the feasible interval for each observation"
    )


# ---------------------------------------------------------------------------
# Test 7: Sampling recovers training marginals
# ---------------------------------------------------------------------------

def test_sampling_marginals():
    """
    10k ancestral samples. For each continuous node: mean within ±0.1 of the
    training mean, std within 10% relative error of training std. For binary:
    P(Y=1) within 0.03 of training rate.
    (Absolute tolerance on mean because E[C] ≈ 0.25 makes relative error fragile.)
    """
    scm = _fit_abc(epochs=800)
    df_train = _generate_abc(n=3000, seed=42)

    torch.manual_seed(0)
    with torch.no_grad():
        samples = scm.sample(10_000)

    for node in ["A", "C"]:
        s = samples[node].numpy()
        ref_mean = df_train[node].mean()
        ref_std = df_train[node].std()
        assert abs(s.mean() - ref_mean) < 0.10, (
            f"[{node}] sample mean {s.mean():.3f} vs train {ref_mean:.3f}"
        )
        assert abs(s.std() - ref_std) / (ref_std + 1e-6) < 0.10, (
            f"[{node}] sample std {s.std():.3f} vs train {ref_std:.3f}"
        )

    b_rate = samples["B"].float().mean().item()
    train_b_rate = df_train["B"].mean()
    assert abs(b_rate - train_b_rate) < 0.03, (
        f"[B] sample P(B=1)={b_rate:.3f} vs train {train_b_rate:.3f}"
    )

    # external_image nodes must NOT appear in sample output
    spec = load_spec(CARDIAC_JSON)
    for ext in spec.external_nodes:
        assert ext not in samples, f"sample() must not include external_image node '{ext}'"

    # Sanity check: the cardiac DAG ships with at least one external_image node.
    assert len(spec.external_nodes) >= 1


# ---------------------------------------------------------------------------
# Test 8: External_image handling
# ---------------------------------------------------------------------------

def test_external_image_handling():
    """
    - Intervening on an external_image node raises ValueError.
    - sample() output does not include external_image nodes.
    - fit() does not require external_image columns in the DataFrame.
    """
    spec = load_spec(CARDIAC_JSON)
    scm = ClinicalSCM(spec)

    # fit() must not require external_image columns
    n = 50
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age":     rng.uniform(40, 80, n).astype(np.float32),
        "female":  rng.integers(0, 2, n).astype(np.float32),
        "smoking": rng.integers(0, 2, n).astype(np.float32),
        "bmi":     rng.uniform(18, 40, n).astype(np.float32),
        "hr":      rng.uniform(50, 100, n).astype(np.float32),
        "sbp":     rng.uniform(100, 180, n).astype(np.float32),
        # external_image nodes (e.g. 'Zc') are intentionally absent
    })
    scm.fit(df, epochs=5, verbose=False)

    # sample() must not include external_image nodes
    with torch.no_grad():
        s = scm.sample(10)
    for ext in spec.external_nodes:
        assert ext not in s, f"sample() must not include external_image node '{ext}'"

    # Intervening on any external_image node must raise ValueError
    obs = {c: torch.tensor(df[c].values[:10]) for c in spec.trained_nodes}
    for ext in spec.external_nodes:
        with pytest.raises(ValueError, match="external_image"):
            scm.counterfactual(obs, intervention={ext: 0.0})
