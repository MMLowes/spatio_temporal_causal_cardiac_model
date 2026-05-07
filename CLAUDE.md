# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.


This codebase learns a continuous **4D signed distance field (SDF)** representation of the cardiac cycle, conditioned on patient demographics. The central research goal is to integrate a **structural causal model (SCM)** of clinical variables with the 4D INR auto-decoder so that the demographic conditioning is causally grounded and supports counterfactual generation (e.g. "how would this patient's heart look if their SBP were 180 mmHg?").

**Two model variants exist and should both be maintained:**

| Variant | Entry points | Condition encoder | Use case |
|---------|-------------|-------------------|----------|
| **Baseline** (`experiment1/`) | `Train.py` / `Test.py` | `ConditionModel` — MLP over a raw encoded condition vector | MICCAI 2024 baseline; comparison target |
| **Causal** (`experiment_scm/`) | `train_scm.py` / `test_scm.py` | `SCMConditionEncoder` — SCM abduction (ε) + projection MLP | Primary research direction |

The baseline should remain runnable for ablation studies. New features go into the causal variant.

---

## Environment Setup

**Requirements:** Python 3.12, NVIDIA driver ≥ 525 (CUDA 12.x), PyTorch 2.4+.

```bash
# 1. Install PyTorch from the CUDA index matching your driver (cu124, cu126, …)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 2. Install everything else
pip install -r requirements.txt
```

Key dependencies: Python 3.12, PyTorch 2.4+, pytorch-lightning 2.x, zuko 1.x.

> **GPU:** Tested on RTX 4090 (driver 565, CUDA 12.7).
> Do **not** install `torchvision` — the project doesn't use it, and mismatched
> PyPI wheels break `pytorch-lightning`'s import with `operator torchvision::nms does not exist`.

> **Conda env:** The project uses the `causal` conda env (Python 3.11). Activate with
> `conda activate causal` before running any training or test scripts.

---

## Architecture

### Shared backbone

Both variants share the same spatial decoder and shape latent structure:

- **`SdfDecoder`** (`models/decoder_arch.py`): 8-layer DeepSDF-style MLP with skip connection at layer 4. Input: `[condition_latent | shape_latent | x, y, z, t]`. `t` is normalised by `time_normalization`. Outputs a scalar SDF value.
- **`lat_vecs`** (`nn.Embedding`): Per-subject learnable shape latent code (`shape_latent_size`). One embedding per training subject. At test time only `lat_vecs` is optimised; the rest is frozen.

**Forward**: `[condition_latent | shape_latent]` broadcast over (x,y,z,t) points → SdfDecoder → clamped L1 loss + L2 regularisation on shape codes (ramped over `reg_warmup_epochs`).

---

### Baseline condition encoder — `ConditionModel` (`models/condition_arch.py`)

A small MLP (`depth` layers of `hidden_dim`) mapping the raw encoded condition vector directly to `condition_latent_size`. Trained end-to-end with the INR.

**Condition vector format** (`conditions_v2.npz["cond"]`, 7–9 elements):
`[gender, age_bin0, ..., age_bin4, bp_normalized]` (one-hot age bins, normalised BP).

This encoding is **not causally structured** — it treats demographics as a flat feature vector with no modelled relationships between variables.

**Model class**: `CombinedModel` (`models/combined_model.py`)

---

### Causal condition encoder — `SCMConditionEncoder` (`models/causal/combined_model_scm.py`)

Replaces the MLP encoder with a two-stage causal pipeline:

```
raw_conditions  →  ClinicalSCM.abduct()  →  ε per node  →  projection MLP  →  condition_latent
```

**Stage 1 — SCM abduction**: The pre-trained `ClinicalSCM` runs Pearl's abduction step, inverting each node's mechanism to recover the exogenous noise ε that generated the observed value given its parents. ε is a causally disentangled representation: each component independently captures where a patient sits in the conditional distribution of one clinical variable given its parents.

**Stage 2 — projection**: A small MLP maps the concatenated ε vector (one scalar per trained SCM node) to `condition_latent_size`.

**Condition vector format** — read from the shared demography CSV (`demography_csv` in specs):
One row per subject, columns in `scm_node_order`, raw natural units (years, mmHg, 0/1 — no binning, no normalisation). CSV column names are mapped to SCM node names via `column_mapping` where they differ.

**Model class**: `CombinedModelSCM` (`models/causal/combined_model_scm.py`)

#### Joint training objective

Both the SCM and the projection MLP are trained jointly with the INR:

```
L = L_SDF  +  λ_reg · L_shape_reg  +  λ_mle · L_SCM_MLE
```

- `L_SDF` — clamped L1 SDF reconstruction loss.
- `L_shape_reg` — L2 norm on shape latent codes (DeepSDF-style), ramped in over `reg_warmup_epochs`.
- `L_SCM_MLE` — negative tabular log-likelihood under the SCM factorisation. Keeps the SCM causally calibrated while `L_SDF` adapts it for shape prediction. Disable with `scm_mle_weight: 0`.

**Gradient paths** (both reach the SCM mechanisms):

```
L_SDF → sdf_model → condition_latent → projector → ε_vec → scm.abduct()
                                                              └── NSF inverses, binary MLPs

L_SCM_MLE → scm.log_prob() → NSF forward, binary MLPs
```

SCM mechanisms train at `scm_lr` (default 0.1 × `sdf_lr`) — a lower rate than the SDF decoder and projector to protect causal structure from large SDF-driven updates.

`logprob_loss` (CDF regularisation on shape codes) is computed and **logged for monitoring only** — it is not added to `total_loss`. This matches the original baseline behaviour.

#### Test-time optimisation — freeze contract

`sequence_completion_test` uses `CombinedModelSCM(specs, test=True, n_subjects=n_test)`. The freeze contract is enforced in `__init__` when `test=True`:

| Component | Training | Test-time optimisation |
|-----------|----------|----------------------|
| `lat_vecs` | ✓ trained | ✓ **only parameter optimised** |
| `SdfDecoder` | ✓ trained | ✗ frozen (`requires_grad=False`) |
| `SCMConditionEncoder` (SCM + projector) | ✓ trained | ✗ frozen (`requires_grad=False`) |

Each test subject has its own latent slot (`lat_vecs[dataset_index]`). The DataLoader shuffle during optimisation does **not** break the index mapping — `x["index"]` from `__getitem__` is always the stable dataset index, regardless of shuffle order. After `test_epochs` epochs of optimisation, `lat_vecs[i]` holds the optimised latent for the i-th subject in the test split.

The SCM runs in inference mode during test-time optimisation (forward pass only, no weight updates) to produce the condition latent from each subject's demographics.

#### Counterfactual intervention specification

Interventions for `sequence_counterfactual` can be set in two ways (CLI overrides specs.json):

```bash
# CLI — single scenario, one or more nodes at once
python test_scm.py ... --task sequence_counterfactual --intervention sbp=180
python test_scm.py ... --task sequence_counterfactual --intervention sbp=180,bmi=35

# specs.json — multiple scenarios run in one pass
"counterfactual_specs": {
  "n_subjects": 10,
  "interventions": [{"sbp": 180}, {"sbp": 110}, {"bmi": 35}]
}
```

Each scenario produces a factual reconstruction (observed demographics) and a counterfactual reconstruction (intervened demographics) for every test subject, keeping the shape latent fixed.

#### Counterfactual generation

`SCMConditionEncoder.counterfactual_encode(conditions, intervention)` applies Pearl's three-step procedure to produce a condition latent under a do-intervention (e.g. `do(sbp=180)`), without changing the shape latent. This enables the `sequence_counterfactual` task in `test_scm.py`.

---

## Commands

### Data Preparation
```bash
python data/sample_distances_time.py --config data/data_config.json
```
Edit `data/data_config.json` for input/output paths, template subject (`align_to`), and sampling parameters. Produces `samples_<tt>.npz` files per subject per time frame.

For the causal model, demographics are loaded from the shared CSV (`demography_csv` in specs) — no per-subject condition files are needed.

### Baseline model
```bash
# Train
python Train.py --exp_dir "experiments/experiment1/" --batch_size 4 --workers 4
python Train.py --exp_dir "experiments/experiment1/" --resume last        # resume

# Inference
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_completion_training
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_completion_test
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_generation
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_generation_similarconditions
```

### Causal model
```bash
# Optional: pretrain SCM on tabular cohort data for better initialisation
python train_scm.py --exp_dir "experiments/experiment_scm/" \
                    --task fit_scm --cohort_csv data/cohort.csv

# Joint training (SCM + INR end-to-end)
python train_scm.py --exp_dir "experiments/experiment_scm/" --batch_size 4 --workers 4
python train_scm.py --exp_dir "experiments/experiment_scm/" --resume last  # resume

# Inference
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last --task sequence_completion_training
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last --task sequence_completion_test
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last --task sequence_generation
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last --task sequence_generation_similarconditions
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last --task sequence_counterfactual
```

Training logs to W&B project `"SpatioTemporalHeart_SCM"`. Counterfactual interventions are defined in `specs["counterfactual_specs"]["interventions"]`.

---

## Data Format

Each subject folder under `data_path` contains:
- `samples_<tt>.npz` per time frame (`samples_00.npz`, `samples_05.npz`, …, `samples_95.npz`). Each `.npz` has `pos` and `neg` arrays with columns `[x, y, z, sdf, time]`. ~210k points per frame; the dataloader draws `train_samples_per_timestep` randomly per step.
- **Baseline only**: `conditions_v2.npz["cond"]` — 7–9-element encoded vector `[gender, age_bin0…4, bp_normalized]`, loaded per-subject from disk.

**Causal model — shared demography CSV:**
Demographics are loaded once from a single CSV (no per-subject npz files needed):

| Spec key | Purpose |
|----------|---------|
| `demography_csv` | Absolute path to the CSV (`/storage/DTU-CFA-2-v2/LALAAPV/DTU-CFA2_V2_demography.csv`) |
| `subject_id_col` | Column whose values match the instance names in the split files (`"pseudo_id"` for this dataset) |
| `scm_node_order` | List of SCM node names in the order they appear in the condition vector |
| `column_mapping` | Optional `{scm_node: csv_column}` dict for name mismatches (e.g. `{"hr": "HR", "diabetes": "diabets", "smoking": "smoker"}`) |

CSV columns must include one column per `scm_node_order` entry in raw natural units (years, mmHg, 0/1 — no binning, no normalisation). The SCM handles standardisation internally. The dataloader validates at startup that every subject in the split is present in the CSV and raises a clear `KeyError` if any are missing.

Data splits (`data/splits/train.json`, `val.json`, `test.json`): nested `{"acronym": {"LALAA": ["ID0001", …]}}`. Keys set in `specs.json` as `split_dataset` / `split_class`.

---

## Experiment Configuration

All hyperparameters live in `experiments/<name>/specs.json`.

**Shared keys (both variants):**

| Key | Purpose |
|-----|---------|
| `data_path` | Path to per-subject sample folders |
| `split_dataset` / `split_class` | Keys to index into split JSON files |
| `latent_specs.latent_size` | Must equal `shape_latent_size + condition_latent_size` |
| `latent_specs.num_examples` | Must match training subject count |
| `latent_specs.sdf_lr` / `latent_lr` | Decoder and latent code learning rates |
| `latent_model_specs.latent_in` | Skip-connection layer indices |
| `data_specs` | Time axis, sample counts, `test_timeframe`, `cache_in_memory` |
| `optimizer_specs` | LR scheduler step/gamma, `test_latent_lr`, `reg_warmup_epochs`, `val_inner_steps` |
| `reconstruction_specs` | `inference_chunk_size`, `grid_extent` |
| `test_specs.test_epochs` | Optimisation steps for test-time latent fitting |
| `seed` | Passed to `pl.seed_everything()` |

**Baseline-only keys** (`condition_model_specs`): `depth`, `hidden_dim`.

**Causal-only keys:**

| Key | Purpose |
|-----|---------|
| `scm_spec_path` | Path to DAG JSON (`configs/scm/cardiac_scm_v1.json`) |
| `scm_weights_path` | Path to pre-trained SCM `.pth`, or `null` for random init |
| `scm_node_order` | Column order of the raw condition vector |
| `freeze_scm` | Keep SCM weights fixed (default `false` — train jointly) |
| `scm_mle_weight` | Weight for auxiliary tabular NLL term (default `0.1`) |
| `latent_specs.scm_lr` | LR for SCM mechanisms (default 0.1 × `sdf_lr`) |
| `condition_model_specs.projection_hidden` | Hidden dim of projection MLP (optional) |
| `demography_csv` | Absolute path to the shared demography CSV |
| `subject_id_col` | CSV column matching split-file instance names (`"pseudo_id"` for this dataset) |
| `column_mapping` | `{scm_node: csv_column}` for name mismatches; only differing entries needed |
| `generation_specs.condition_raw` | Natural-unit dict for `sequence_generation` task |
| `counterfactual_specs.interventions` | List of `{node: value}` dicts for `sequence_counterfactual` |

---

## Dataloader

`DistanceSamplesLoader_wConditions` (`dataloader/distancesamples_loader.py`) opens all SDF sample `.npz` files once at `__init__` using `mmap_mode='r'`.

Two demographic modes, selected by which constructor arguments are provided:

| Mode | Key args | Used by |
|------|----------|---------|
| **CSV** (causal) | `demography_csv`, `subject_id_col`, `scm_node_order`, `column_mapping` | `train_scm.py`, `test_scm.py` |
| **NPZ** (baseline) | `conditions_file` (default `"conditions_v2.npz"`) | `Train.py`, `Test.py` |

In CSV mode the dataloader validates at startup that every subject in the split has a row in the CSV and raises a `KeyError` listing missing subjects if not.

The `"index"` key in each batch is the **stable dataset index** (position of the subject in the split file). `lat_vecs[index]` always maps to the correct subject regardless of DataLoader shuffle order — the shuffle only changes the order subjects are processed within an epoch.

Set `"cache_in_memory": true` only for small datasets (≲100 subjects).

---

## Reconstruction Output

Both `Test.py` and `test_scm.py` call `reconstruct_from_latent_code_time()`, which queries the SdfDecoder on a dense grid (default 128³) at fixed `t`, chunked into `inference_chunk_size`-point batches. Zero-level set extracted via marching cubes (`models/utils.py: convert_sdf_samples_to_ply`). If no zero-crossing exists the frame is skipped with a warning.

---

## Causal Module (`models/causal/`)

A JSON-configurable clinical SCM for Pearl's three-step counterfactual inference. The spatial (INR) mechanism is **not** part of this module — it is the `la` external_image node in the cardiac DAG.

### Files

| File | Purpose |
|------|---------|
| `models/causal/dag.py` | `DAGSpec`, `NodeSpec`, `load_spec`, `validate_observations` |
| `models/causal/mechanisms.py` | `NSFContinuous`, `ConditionalGaussian`, `EmpiricalBernoulli`, `ConditionalBernoulli`, `build_mechanism` |
| `models/causal/clinical_scm.py` | `ClinicalSCM`: `fit`, `log_prob`, `abduct`, `counterfactual`, `sample` |
| `models/causal/combined_model_scm.py` | `SCMConditionEncoder`, `CombinedModelSCM` |
| `models/causal/__init__.py` | Exports `ClinicalSCM`, `load_spec` |
| `configs/scm/cardiac_scm_v1.json` | Cardiac DAG: age/sex → bmi/smoking → diabetes/hr/sbp → la |

### DAG spec — mechanism kinds

| `type` | `kind` | Notes |
|--------|--------|-------|
| `continuous` | `nsf` | Neural Spline Flow (zuko). Keys: `transforms`, `bins`, `hidden_features` |
| `continuous` | `gaussian` | Conditional Gaussian (MLP mean/std). Exact analytical abduction. Use when the only parents are binary — NSF with discrete context can get stuck in a bimodal ε local optimum. |
| `binary` | `empirical_bernoulli` | Root; stores P(Y=1). No keys. |
| `binary` | `conditional_bernoulli` | MLP → sigmoid → Bernoulli. Key: `hidden_features` |
| `external_image` | *(none)* | DAG documentation only; no mechanism, no training. |

### Key design notes

- **Standardisation**: `fit()` computes z-score buffers for continuous nodes from training data before fitting any mechanism. Public API is natural units; internals are z-scored.
- **Topological order** for `cardiac_scm_v1.json`: `age, sex, smoking, bmi, diabetes, hr, sbp` (`la` is external_image).
- **Binary abduction (Pawlowski midpoint)**: Y=1 → ε = p(pa)/2; Y=0 → ε = (p(pa)+1)/2. ε takes two values per subject — not uniform.
- **Gradient flow**: `abduct` and `predict` in all mechanisms are differentiable w.r.t. mechanism parameters. (`torch.no_grad()` appears only in `sample` and inside `fit` training loops.) This is what makes end-to-end joint training possible.
- **Counterfactual correctness**: propagation uses *counterfactual* parents at each step — not observed parents. Observed parents silently break do-calculus.
- **`external_image` nodes**: intervening raises `ValueError`; `sample()` excludes them; `fit()` does not require their columns.

### Tests

```bash
python -m pytest tests/test_clinical_scm.py -v        # 10 tests: SCM behaviour
python -m pytest tests/test_combined_model_scm.py -v  # 19 tests: encoder + joint model
```

Run each file separately — running both together in one pytest session triggers a CUDA driver conflict on this machine.

**`test_combined_model_scm.py` key tests:**
- Gradient flows through projector, NSF abduction, ConditionalBernoulli, ConditionalGaussian
- SCM MLE auxiliary term is non-zero when `scm_mle_weight > 0`
- End-to-end SDF loss gradient reaches every SCM mechanism
- Optimizer includes/excludes SCM params correctly based on `freeze_scm`
- `scm_lr < projector_lr` is enforced by the optimizer
- Counterfactual encoding changes output; empty intervention is a no-op
