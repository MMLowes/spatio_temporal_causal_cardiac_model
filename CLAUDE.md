# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This codebase learns a continuous **4D signed distance field (SDF)** representation of the cardiac cycle, conditioned on patient demographics. The central research goal is to integrate a **structural causal model (SCM)** of clinical variables with the 4D INR auto-decoder so that the demographic conditioning is causally grounded and supports counterfactual generation (e.g. *"how would this patient's heart look if their BMI were 35?"*).

The paper reports two configurations:

- `experiments/experiment_final/` — the **SCM** variant (c-projector, 6-node DAG, no diabetes, smoking → SBP edge). This is the paper headline.
- `experiments/experiment_baseline/` — the **MLP baseline** comparator from MICCAI 2024.

Everything in the repo is organised around a **four-step workflow**:

```
train  →  test  →  cf  →  plots
```

with one Python entry point per step (or two when both models need to run).

---

## Four-step workflow

### 1. Train

```bash
python train_scm.py --exp_dir experiments/experiment_final/    --pretrain_scm
python Train.py     --exp_dir experiments/experiment_baseline/
```

### 2. Test (test-time latent optimisation + reconstruction)

```bash
python test_scm.py --exp_dir experiments/experiment_final/    --resume last --task sequence_completion_test
python Test.py     --exp_dir experiments/experiment_baseline/ --resume last --task sequence_completion_test
```

### 3. Counterfactual analysis

One call per intervention on each model:

```bash
for INT in female=1 age=40 age=50 age=60 age=70 age=80; do
    python counterfactual_analysis_full_cycle.py --exp_dir experiments/experiment_final/    --resume last --task all --intervention $INT
    python counterfactual_analysis_full_cycle.py --exp_dir experiments/experiment_baseline/ --resume last --task all --intervention $INT
done

# Optional cycle-consistency (male → female → male)
python roundtrip_cf.py        --exp_dir experiments/experiment_final/    --task all
python roundtrip_cf.py        --exp_dir experiments/experiment_baseline/ --task all --baseline
python roundtrip_hausdorff.py --exp_dir experiments/experiment_final/
python roundtrip_hausdorff.py --exp_dir experiments/experiment_baseline/ --baseline
```

### 4. Paper figures + tables

```bash
python plot_paper_figures.py \
    --exp_dir experiments/experiment_final/ \
    --baseline_dir experiments/experiment_baseline/ \
    --out_dir figures/
```

Produces `figures/fig1_female.{pdf,png}`, `figures/fig2_age.{pdf,png}`, `figures/table1_female_t0.{csv,tex}`, `figures/table2_age.{csv,tex}` — i.e. everything that appears in the paper.

---

## Environment setup

**Requirements:** Python 3.12, NVIDIA driver ≥ 525 (CUDA 12.x), PyTorch 2.4+.

```bash
# 1. PyTorch — pick the CUDA index URL that matches your driver
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 2. Everything else
pip install -r requirements.txt
```

Key dependencies: pytorch-lightning 2.x, zuko 1.x, SimpleITK, vtk, scikit-image, scipy, pandas, matplotlib.

> **GPU:** Tested on RTX 5090 (CUDA 12.x).
> Do **not** install `torchvision` — mismatched wheels break pytorch-lightning's import.

> **Conda env:** the `causal` conda env. Activate with `conda activate causal` before any script.

---

## Architecture

### Shared backbone

Both the baseline and the SCM variant share the same spatial decoder and shape-latent structure:

- **`SdfDecoder`** (`models/decoder_arch.py`): 8-layer DeepSDF-style MLP with skip connection at layer 4. Input: `[condition_latent | shape_latent | x, y, z, t]`. When `time_encoding: true`, `t` is encoded as `[cos(2π·t/100), sin(2π·t/100)]` (5-dim coord vector). Outputs a scalar SDF value.
- **`lat_vecs`** (`nn.Embedding`): Per-subject learnable shape latent code (`shape_latent_size`). One embedding per training subject. At test time only `lat_vecs` is optimised; everything else is frozen.

**Forward**: `[condition_latent | shape_latent]` broadcast over (x,y,z,t) points → SdfDecoder → clamped L1 loss + L2 regularisation on shape codes (ramped over `reg_warmup_epochs`).

**SDF sign convention**: **Positive SDF = inside the LA cavity**, negative = outside. This is the opposite of standard DeepSDF. Volume computation must count `SDF > 0` voxels. Marching-cubes zero-crossings are unaffected.

**Coordinate system**: All SDF samples, GT VTK meshes, and reconstructed PLY meshes use **normalised units** with `align_scale = global_scale × scale_margin ≈ 0.006120` (norm units per mm). So **1 normalised unit ≈ 163.4 mm**, and the SDF clamp `δ = 0.1` ≈ 16.3 mm. Do not divide PLY coordinates by `align_scale` when saving — this was a past bug that produced mm-scale PLY files.

### Baseline condition encoder — `ConditionModel` (`models/condition_arch.py`)

Small MLP mapping the raw encoded condition vector directly to `condition_latent_size`. Model class: `CombinedModelMLP` (`models/causal/combined_model_mlp.py`) — also `CombinedModel` in `models/combined_model.py` for the original MICCAI 2024 build.

### SCM condition encoder — `SCMConditionEncoder` (`models/causal/combined_model_scm.py`)

**c-projector architecture:**

```
raw_conditions  →  standardize(c)  →  projection MLP  →  condition_latent
```

Continuous nodes are z-scored via the SCM's fitted `_mean_<node>` / `_std_<node>` buffers; binary nodes pass through as 0/1. The SCM is used only for counterfactual value propagation (`scm.counterfactual()`) — **image-loss gradients never reach the SCM**. Recommended: `freeze_scm: true` with a pretrained SCM.

Model class: `CombinedModelSCM` (`models/causal/combined_model_scm.py`).

#### Joint training objective

```
L = clamped-L1(SDF)  +  λ_reg · ‖z_s‖₂ (ramped)  +  λ_mle · L_SCM_NLL (ramped)
```

with clamp value δ = 0.1 (≈ 16.3 mm). For `experiment_final` we set `freeze_scm: true` and `scm_mle_weight: 0`, so the SCM contributes only counterfactual value propagation.

#### Test-time optimisation — freeze contract

| Component | Training | Test-time optimisation |
|-----------|----------|----------------------|
| `lat_vecs` | ✓ trained | ✓ **only parameter optimised** |
| `SdfDecoder` | ✓ trained | ✗ frozen |
| `SCMConditionEncoder` (SCM + projector) | ✓ trained | ✗ frozen |

`CombinedModelSCM` overrides `train()` to keep frozen submodules in eval mode even when Lightning calls `model.train()` — prevents dropout noise during test-time latent optimisation.

#### Counterfactual generation

`SCMConditionEncoder.counterfactual_encode(conditions, intervention)`:
1. `scm.counterfactual(obs, intervention)` → CF natural-unit values (abduction + intervention + forward propagation inside the SCM).
2. Standardize `c_cf` → project → condition latent. No re-abduction.

---

## Data format

Each subject folder under `data_path` contains `samples_<tt>.npz` per time frame. Each `.npz` has `pos` (SDF > 0, outside LA) and `neg` (SDF < 0, inside LA wall / background) arrays with columns `[x, y, z, sdf, time]`.

**Demography CSV** (`demography_csv` in specs): one row per subject, columns in `scm_node_order`, raw natural units. `column_mapping` handles name mismatches.

**Data splits** (`data/splits/`):
| File | Subjects | Purpose |
|------|----------|---------|
| `train.json` | 679 | INR training |
| `val.json`   | 85  | Validation |
| `test.json`  | 196 | Test |

Split format: `{"acronym": {"LALAA": [id, ...]}}`. Keys set by `split_dataset` / `split_class` in specs.

**SCM training data** (`_load_scm_train_df` in `train_scm.py`) excludes test and val subjects from the demography CSV, using all remaining rows.

---

## Output structure

```
experiments/experiment_final/
├── checkpoints/                    # Lightning checkpoints + scm_weights.pth
├── latent_codes/                   # Per-subject [cond|shape] codes, single-frame optimised
│   └── {id}_latent.npz             #   code[:128] = cond_latent, code[128:] = shape_latent
├── latent_codes_full/              # Same, full-cycle optimised (all 20 timepoints)
├── sequence_completion_test_full/  # Reconstructed PLY meshes from latent_codes_full
└── counterfactual_analysis_full/
    ├── volume_distribution_*.json
    ├── volume_timeseries_*.json
    └── roundtrip_female_male/
        ├── volume_distribution_roundtrip.json
        ├── volume_timeseries_roundtrip.json
        ├── delta_vol_obs_cf2.json
        ├── roundtrip_latents.npz          # zr / zr2 / cond_latents cache
        ├── surface_distances.csv          # per-subject Hausdorff / Chamfer (mm)
        └── surface_distances_summary.json
```

Latent file layout: `_latent.npz["code"]` is `[cond_latent (128,) | shape_latent (64,)]`.

---

## Experiment configuration

All hyperparameters live in `experiments/<name>/specs.json`. Causal-only keys:

| Key | Purpose |
|-----|---------|
| `scm_spec_path` | Path to DAG JSON (`cardiac_scm_v2.json` for `experiment_final`) |
| `scm_weights_path` | Pre-trained SCM `.pth`, or `null` (set automatically by `--pretrain_scm`) |
| `scm_node_order` | Column order of the raw condition vector |
| `freeze_scm` | Keep SCM weights fixed — recommended `true` for c-projector |
| `scm_mle_weight` | Weight for tabular NLL term — set `0` when `freeze_scm: true` |
| `latent_specs.condition_latent_size` | Dimension of condition latent (128) |
| `latent_specs.shape_latent_size` | Dimension of shape latent (64) |
| `latent_specs.clamp_value` | SDF clamp δ (default 0.1 ≈ 16.3 mm) |
| `latent_specs.num_examples` | Number of INR training subjects (must match train split length) |
| `data_specs.time_encoding` | `true` → cos/sin time encoding |
| `demography_csv` | Path to demography CSV |
| `subject_id_col` | CSV column matching split-file instance names |
| `column_mapping` | `{scm_node: csv_column}` for name mismatches |
| `condition_model_specs.projection_hidden` | Hidden dim of projection MLP (64) |

---

## Volume computation

`compute_volume(sdf_grid, grid_extent, retrieval_res)` in `counterfactual_analysis.py`:

```python
voxel_size   = (2 * grid_extent) / (retrieval_res - 1)
volume_norm3 = float((sdf_grid > 0).sum()) * voxel_size ** 3   # SDF > 0 = inside LA
volume_ml    = volume_norm3 * TO_ML
```

`TO_ML = (1 / ALIGN_SCALE)^3 / 1000`, `ALIGN_SCALE = global_scale × scale_margin`. Read from `data/data_config.json` — **never hard-code them**. Currently `global_scale = 0.00764992`, `scale_margin = 0.8`, so `ALIGN_SCALE ≈ 0.006120`, `TO_ML ≈ 4363`. Expected LA volume ≈ 70–95 ml at t=0 for adults.

**Do not** count `SDF < 0` — gives ~1200 ml (entire grid) due to the inverted SDF convention.

---

## Reconstruction notes

`reconstruct_from_latent_code_time()` returns the raw SDF tensor with no axis flip. `_sdf_grid_batch()` returns a **list** of CPU tensors (one per subject) — callers should iterate, not stack-and-flatten. PLY files are saved in normalised units; **do not pass `scale=align_scale`** to `convert_sdf_samples_to_ply`.

**Batched reconstruction** (`_sdf_grid_batch`): processes B subjects simultaneously. Use `--recon_batch_size 16` on RTX 5090.

---

## Counterfactual analysis scripts

### `counterfactual_analysis.py` / `counterfactual_analysis_full_cycle.py`

Population-level volume analysis. Single-frame variant uses `latent_codes/`; full-cycle variant first re-optimises latents on the full cardiac cycle (1600 epochs) and writes to `latent_codes_full/` + `counterfactual_analysis_full/`.

- `volume_distribution`: volumes at t=0, one PLY per subject (use `--no_ply` to skip mesh saves during sweeps)
- `volume_timeseries`: volumes at all 20 timepoints
- `--task all`: optimise + volume_distribution + volume_timeseries

**Intervention syntax**: `node=value` (absolute) or `node+=delta` (relative).

For continuous absolute interventions (e.g. `bmi=35`), subjects are split at the median of the intervention value — those above form the "high" group (factual), those below are intervened on. See `_resolve_direction()`.

Training logs to W&B project `"SpatioTemporalHeart_SCM"`.

### `roundtrip_cf.py`

Round-trip cycle-consistency test: obs (male) → CF₁ = do(female=1) → re-fit shape latent zr₂ on CF₁'s decoded SDF → CF₂ = do(female=0) re-abducted from CF₁.

- For the SCM, CF₂ ≠ obs because re-abduction yields different mediator (BMI / HR / SBP) values than the original male.
- For the baseline (MLP), `do(female=0) ∘ do(female=1)` is column-overwrite identity → CF₂ = decode(factual_cond, zr₂), and the only error is from the zr₂ refit. This makes the baseline a **trivial round-trip floor**, not a comparator.
- Caches `roundtrip_latents.npz` so downstream shape analyses skip the expensive zr₂ refit.

### `roundtrip_hausdorff.py`

Surface-distance metrics for the round-trip. If `roundtrip_latents.npz` exists it loads the cached zr₂ + cond latents; otherwise it runs the optimisation in-process. Reports per-subject **Hausdorff**, **H95** (95th-percentile NN dist), **Chamfer-L1** (mean bidirectional NN dist), **Chamfer-L2** (mean squared NN dist), and the RMS variant — all in mm via `ALIGN_SCALE`.

---

## Paper figures

`plot_paper_figures.py` is the **single** entry point for paper outputs. It consumes the CF JSONs produced in step 3 and writes:

| File | What |
|------|------|
| `figures/fig1_female.{pdf,png}` | Violin distribution of `do(female=1)` LA-complex volume at t=0 vs GT female and GT male + mean trajectory ± 95 % CI over the cardiac cycle |
| `figures/fig2_age.{pdf,png}` | Pooled LA volume + fractional change vs intervened age (40–80 y), with GT ±5 y window overlaid |
| `figures/table1_female_t0.{csv,tex}` | `do(female=1)` distributions at t=0: GT male, GT female, baseline CF, SCM CF — n / mean / std / median / range |
| `figures/table2_age.{csv,tex}` | Pooled age dose-response: Vol Baseline / SCM / GT, FC Baseline / SCM / GT |

The script reads `data/data_config.json` for `ALIGN_SCALE` → `TO_ML` and ground-truth VTK meshes from `/data/DTU-CFA-2-V2/LALAAPV/aligned_mesh/`.

`notebooks/` is git-ignored — exploratory work only, not part of the repo.

---

## Dataloader

`DistanceSamplesLoader_wConditions` (`dataloader/distancesamples_loader.py`):

| Mode | Key args | Used by |
|------|----------|---------|
| **CSV** (causal) | `demography_csv`, `subject_id_col`, `scm_node_order`, `column_mapping` | `train_scm.py`, `test_scm.py` |
| **NPZ** (baseline) | `conditions_file` (default `"conditions_v2.npz"`) | `Train.py`, `Test.py` |

---

## Causal module (`models/causal/`)

| File | Purpose |
|------|---------|
| `dag.py` | `DAGSpec`, `NodeSpec`, `load_spec`, `validate_observations` |
| `mechanisms.py` | `NSFContinuous`, `ConditionalGaussian`, `EmpiricalBernoulli`, `ConditionalBernoulli`, `build_mechanism` |
| `clinical_scm.py` | `ClinicalSCM`: `fit`, `log_prob`, `abduct`, `counterfactual`, `sample` |
| `combined_model_scm.py` | `SCMConditionEncoder` (c-projector), `CombinedModelSCM` |
| `combined_model_mlp.py` | `CombinedModelMLP` for the baseline |
| `__init__.py` | Exports `ClinicalSCM`, `load_spec` |

### Cardiac DAG (`cardiac_scm_v2.json` in `experiment_final/`)

Nodes: `age, female, smoking, bmi, hr, sbp` (no diabetes). Edges: `age/female → smoking/bmi`, `age/female/smoking/bmi → hr/sbp`, then all six → image latent.

**Topological order**: `age, female, smoking, bmi, hr, sbp`.

### Key design notes

- **Standardisation**: `fit()` computes z-score buffers from training data. Public API is natural units.
- **Binary abduction (Pawlowski midpoint)**: Y=1 → ε = p(pa)/2; Y=0 → ε = (p(pa)+1)/2.
- **Counterfactual correctness**: propagation uses counterfactual parents at each step.
- **c-projector standardization**: reads `scm._mean_<node>` / `scm._std_<node>` buffers — only valid after `fit()` or loading pretrained weights via `--pretrain_scm`.

### Tests

```bash
python -m pytest tests/test_clinical_scm.py -v           # SCM behaviour
python -m pytest tests/test_combined_model_scm.py -v     # encoder + joint model
python -m pytest tests/test_counterfactual_analysis.py -v # analysis pipeline
```

Run each file separately — running all together triggers a CUDA driver conflict on this machine.
