# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This codebase learns a continuous **4D signed distance field (SDF)** representation of the cardiac cycle, conditioned on patient demographics. The central research goal is to integrate a **structural causal model (SCM)** of clinical variables with the 4D INR auto-decoder so that the demographic conditioning is causally grounded and supports counterfactual generation (e.g. "how would this patient's heart look if their BMI were 35?").

---

## Model Variants

| Variant | Experiment dir | Entry points | Condition encoder |
|---------|---------------|--------------|-------------------|
| **Baseline** | `experiment_baseline/` | `Train.py` / `Test.py` | `ConditionModel` — MLP over raw condition vector |
| **ε-projector** | `experiment_scm/` | `train_scm.py` / `test_scm.py` | `SCMConditionEncoder` — SCM abduction (ε) + projection MLP |
| **c-projector** | `experiment_c_proj/` | `train_scm.py` / `test_scm.py` | `SCMConditionEncoder` — standardized c + projection MLP (current branch) |
| **c-projector + full data** | `experiment_c_fulldata/` | `train_scm.py` / `test_scm.py` | Same as c-projector; 782 INR train subjects + 13 352 SCM subjects |

**Active branch:** `eps-to-c-projector` — uses the c-projector architecture where `SCMConditionEncoder` conditions on standardized clinical values `c` instead of abducted noise `ε`. The ε-projector (`experiment_scm/`) is kept for comparison. The baseline should remain runnable for ablation studies.

Pipeline scripts exist for each experiment:

| Script | Experiment |
|--------|-----------|
| `run_baseline_pipeline.sh` | experiment_baseline |
| `run_c_proj_pipeline.sh` | experiment_c_proj |
| `run_c_fulldata_pipeline.sh` | experiment_c_fulldata |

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

> **GPU:** Tested on RTX 5090 (CUDA 12.x).
> Do **not** install `torchvision` — mismatched wheels break pytorch-lightning's import.

> **Conda env:** Uses the `causal` conda env. Activate with `conda activate causal` before any script.

---

## Architecture

### Shared backbone

All causal variants share the same spatial decoder and shape latent structure:

- **`SdfDecoder`** (`models/decoder_arch.py`): 8-layer DeepSDF-style MLP with skip connection at layer 4. Input: `[condition_latent | shape_latent | x, y, z, t]`. When `time_encoding: true`, `t` is encoded as `[cos(2π·t/100), sin(2π·t/100)]` (5-dim coord vector). Outputs a scalar SDF value.
- **`lat_vecs`** (`nn.Embedding`): Per-subject learnable shape latent code (`shape_latent_size`). One embedding per training subject. At test time only `lat_vecs` is optimised; everything else is frozen.

**Forward**: `[condition_latent | shape_latent]` broadcast over (x,y,z,t) points → SdfDecoder → clamped L1 loss + L2 regularisation on shape codes (ramped over `reg_warmup_epochs`).

**SDF sign convention**: **Positive SDF = inside the LA cavity**, negative = outside. This is the opposite of standard DeepSDF. Volume computation must count `SDF > 0` voxels. Marching cubes zero-crossings are unaffected.

**Coordinate system**: All SDF samples, GT VTK meshes, and reconstructed PLY meshes use **normalised units** (`1 unit ≈ 106 mm`). Do not divide PLY coordinates by `align_scale` when saving — this was a past bug that produced mm-scale PLY files.

---

### Baseline condition encoder — `ConditionModel` (`models/condition_arch.py`)

Small MLP mapping the raw encoded condition vector directly to `condition_latent_size`.

**Model class**: `CombinedModel` (`models/combined_model.py`)

---

### Causal condition encoder — `SCMConditionEncoder` (`models/causal/combined_model_scm.py`)

**Current architecture (c-projector, `eps-to-c-projector` branch):**

```
raw_conditions  →  standardize(c)  →  projection MLP  →  condition_latent
```

Continuous nodes are z-scored via the SCM's fitted `_mean_<node>`/`_std_<node>` buffers; binary nodes pass through as 0/1. The SCM is used only for counterfactual value propagation (`scm.counterfactual()`) — **image-loss gradients never reach the SCM**. Recommended: `freeze_scm: true` with a pretrained SCM.

**Why c-projector over ε-projector:**
1. CF cascade fully visible — `do(bmi)` propagates to `hr`, `sbp` etc., and all changed values reach the projector.
2. Image gradients decouple from SCM — cleaner separation of concerns.

**Model class**: `CombinedModelSCM` (`models/causal/combined_model_scm.py`)

#### Joint training objective

```
L = L_SDF  +  λ_reg · L_shape_reg  +  λ_mle · L_SCM_MLE
```

Set `scm_mle_weight: 0` and `freeze_scm: true` (recommended for c-projector) to disable the MLE term entirely.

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

Interventions for `sequence_counterfactual`:
```bash
python test_scm.py ... --task sequence_counterfactual --intervention sbp=180
python test_scm.py ... --task sequence_counterfactual --intervention sbp=180,bmi=35
```

---

## Commands

### Baseline model
```bash
python Train.py --exp_dir "experiments/experiment_baseline/" --batch_size 16 --workers 16
python Test.py  --exp_dir "experiments/experiment_baseline/" --resume last --task sequence_completion_test
```

### Causal model — training
```bash
# Pretrain SCM then immediately start joint training (recommended):
python train_scm.py --exp_dir "experiments/experiment_c_proj/" --pretrain_scm --batch_size 16 --workers 16

# Resume:
python train_scm.py --exp_dir "experiments/experiment_c_proj/" --resume last
```

### Causal model — inference (`test_scm.py`)

```bash
# Test-time latent optimisation + full reconstruction (skips existing latents)
python test_scm.py --exp_dir "experiments/experiment_c_proj/" --resume last \
    --task sequence_completion_test --no_nifti --recon_batch_size 16

# Quick single-subject check
python test_scm.py --exp_dir "experiments/experiment_c_proj/" --resume last \
    --task sequence_completion_test_single --no_nifti

# Other tasks
python test_scm.py ... --task sequence_completion_training
python test_scm.py ... --task sequence_generation
python test_scm.py ... --task sequence_counterfactual
```

**Key `test_scm.py` flags:**

| Flag | Default | Purpose |
|------|---------|---------|
| `--recon_batch_size` | 8 | Subjects decoded simultaneously |
| `--no_nifti` | off | Skip NIfTI SDF saves (PLY only); saves ~50% I/O |
| `--retrieval_res` | 128 | Voxel grid resolution |

### Counterfactual analysis

**Prerequisite**: run `sequence_completion_test` first to populate `latent_codes/`.

```bash
# Single-frame volume analysis
python counterfactual_analysis.py \
    --exp_dir experiments/experiment_c_proj/ --resume last \
    --task volume_distribution --intervention female=1 --vol_batch_size 16

python counterfactual_analysis.py \
    --exp_dir experiments/experiment_c_proj/ --resume last \
    --task volume_timeseries --intervention female=1 --vol_batch_size 16

# Full-cycle variant
python counterfactual_analysis_full_cycle.py \
    --exp_dir experiments/experiment_c_proj/ --resume last \
    --task all --intervention female=1 --recon_batch_size 16 --vol_batch_size 16
```

**Intervention syntax**: `node=value` (absolute) or `node+=delta` (relative), e.g. `female=1`, `age+=20`, `bmi=35`.

**Continuous intervention grouping**: for absolute interventions on continuous variables (e.g. `bmi=35`), subjects are split at the median of the intervention value — those above form the "high" group (factual), those below are intervened on. See `_resolve_direction()` in `counterfactual_analysis.py`.

Training logs to W&B project `"SpatioTemporalHeart_SCM"`.

---

## Data Format

Each subject folder under `data_path` contains:
- `samples_<tt>.npz` per time frame. Each `.npz` has `pos` (SDF > 0, outside LA) and `neg` (SDF < 0, inside LA wall / background) arrays with columns `[x, y, z, sdf, time]`.

**Demography CSV** (`demography_csv` in specs): one row per subject, columns in `scm_node_order`, raw natural units. `column_mapping` handles name mismatches.

**Two demography CSVs exist:**
| CSV | Subjects | Used by |
|-----|----------|---------|
| `DTU-CFA2_V2_demography.csv` | ~960 (matched to INR splits) | `experiment_scm`, `experiment_c_proj` |
| `DTU-CFA2_V2_demography_full.csv` | ~13 544 | `experiment_c_fulldata` (SCM training only) |

**Data splits:**
| File | Subjects | Purpose |
|------|----------|---------|
| `data/splits/train.json` | 679 | INR training (standard) |
| `data/splits/train_full.json` | 782 | INR training (extended — 103 additional subjects with samples + demography) |
| `data/splits/val.json` | 85 | Validation |
| `data/splits/test.json` | 196 | Test |

**SCM training data** (`_load_scm_train_df` in `train_scm.py`): excludes test and val subjects from the demography CSV, using all remaining rows. This allows the full demography CSV to provide many more SCM training subjects than the INR train split.

Split format: `{"acronym": {"LALAA": [id, ...]}}`. Keys set by `split_dataset` / `split_class` in specs.

---

## Output Structure

```
experiments/experiment_c_proj/
├── checkpoints/                    # Lightning checkpoints + scm_weights.pth
├── latent_codes/                   # Per-subject [cond|shape] codes, single-frame optimised
│   └── {id}_latent.npz             #   code[:128] = cond_latent, code[128:] = shape_latent
├── latent_codes_full/              # Same, full-cycle optimised (all 20 timepoints)
├── sequence_completion_test/       # Reconstructed PLY meshes (normalised units)
│   └── {id}/mesh_recon/*.ply
├── sequence_counterfactual/        # Per-subject factual + CF meshes
├── counterfactual_analysis/        # Volume analysis from latent_codes/
│   ├── volume_distribution_*.json
│   ├── volume_timeseries_*.json
│   └── meshes_*/
└── counterfactual_analysis_full/   # Same, from latent_codes_full/
```

**Latent file layout**: `_latent.npz["code"]` is a 1D array `[cond_latent (128,) | shape_latent (64,)]`.

---

## Experiment Configuration

All hyperparameters live in `experiments/<name>/specs.json`.

**Causal-only keys:**

| Key | Purpose |
|-----|---------|
| `scm_spec_path` | Path to DAG JSON |
| `scm_weights_path` | Pre-trained SCM `.pth`, or `null` (set automatically by `--pretrain_scm`) |
| `scm_node_order` | Column order of the raw condition vector |
| `freeze_scm` | Keep SCM weights fixed — recommended `true` for c-projector |
| `scm_mle_weight` | Weight for tabular NLL term — set `0` when `freeze_scm: true` |
| `latent_specs.scm_lr` | LR for SCM mechanisms (unused when frozen) |
| `latent_specs.condition_latent_size` | Dimension of condition latent (128) |
| `latent_specs.shape_latent_size` | Dimension of shape latent (64) |
| `latent_specs.num_examples` | Number of INR training subjects (must match train split length) |
| `data_specs.time_encoding` | `true` → cos/sin time encoding |
| `demography_csv` | Path to demography CSV (INR conditions + SCM training data) |
| `subject_id_col` | CSV column matching split-file instance names |
| `column_mapping` | `{scm_node: csv_column}` for name mismatches |
| `condition_model_specs.projection_hidden` | Hidden dim of projection MLP (64) |

---

## Volume Computation

`compute_volume(sdf_grid, grid_extent, retrieval_res)` in `counterfactual_analysis.py`:

```python
voxel_size = (2 * grid_extent) / (retrieval_res - 1)
volume_norm3 = float((sdf_grid > 0).sum()) * voxel_size ** 3   # SDF > 0 = inside LA
volume_ml    = volume_norm3 * TO_ML
```

`TO_ML = (1 / ALIGN_SCALE)^3 / 1000`, `ALIGN_SCALE = global_scale × scale_margin`.

`global_scale` and `scale_margin` are loaded from `data/data_config.json` — **never hardcode them**. Currently `global_scale = 0.00764992`, `scale_margin = 0.8`, so `ALIGN_SCALE ≈ 0.006120`, `TO_ML ≈ 4363`. Expected LA volume ≈ 20–30 ml at t=0.

**Do not** count `SDF < 0` — gives ~1200 ml (entire grid) due to inverted SDF convention.

---

## Reconstruction Notes

`reconstruct_from_latent_code_time()` returns the raw SDF tensor with no axis flip. `_sdf_grid_batch()` also returns unflipped tensors. PLY files are saved in normalised units — **do not pass `scale=align_scale`** to `convert_sdf_samples_to_ply`.

**Batched reconstruction** (`_sdf_grid_batch`): processes B subjects simultaneously. Use `--recon_batch_size 16` on RTX 5090.

---

## Counterfactual Analysis Scripts

### `counterfactual_analysis.py`
Population-level volume analysis using latents from `latent_codes/`.

- `volume_distribution`: volumes at t=0, one PLY mesh per subject
- `volume_timeseries`: volumes at all 20 timepoints, per-timepoint PLY meshes
- `_resolve_direction(intervention)`: for continuous absolute interventions, determines which subjects form the factual/CF groups by splitting at the intervention value median

### `counterfactual_analysis_full_cycle.py`
Same analysis but first optimises latent codes on the full cardiac cycle.

- `--task optimise`: fits latent codes to all 20 timeframes (1600 epochs)
- `--task all`: optimise + volume_distribution + volume_timeseries
- Saves to `latent_codes_full/` and `counterfactual_analysis_full/`

---

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `notebooks/comparison_baseline_scm.ipynb` | Multi-experiment comparison: Baseline vs SCM for `female=1` and `bmi=35` interventions. Single-frame and full-cycle sections. |
| `notebooks/counterfactual_plots.ipynb` | Detailed CF plots for a single experiment |
| `notebooks/scm_visualization.ipynb` | DAG edge weights (standardised β coefficients from the SCM) |

GT data loaded from `/data/DTU-CFA-2-V2/LALAAPV/aligned_mesh/` — VTK files in normalised units.

---

## Dataloader

`DistanceSamplesLoader_wConditions` (`dataloader/distancesamples_loader.py`):

| Mode | Key args | Used by |
|------|----------|---------|
| **CSV** (causal) | `demography_csv`, `subject_id_col`, `scm_node_order`, `column_mapping` | `train_scm.py`, `test_scm.py` |
| **NPZ** (baseline) | `conditions_file` (default `"conditions_v2.npz"`) | `Train.py`, `Test.py` |

---

## Causal Module (`models/causal/`)

| File | Purpose |
|------|---------|
| `models/causal/dag.py` | `DAGSpec`, `NodeSpec`, `load_spec`, `validate_observations` |
| `models/causal/mechanisms.py` | `NSFContinuous`, `ConditionalGaussian`, `EmpiricalBernoulli`, `ConditionalBernoulli`, `build_mechanism` |
| `models/causal/clinical_scm.py` | `ClinicalSCM`: `fit`, `log_prob`, `abduct`, `counterfactual`, `sample` |
| `models/causal/combined_model_scm.py` | `SCMConditionEncoder` (c-projector), `CombinedModelSCM` |
| `models/causal/combined_model_scm_cinema.py` | `CombinedModelSCMCinema` (SIREN+FiLM decoder) |
| `models/causal/__init__.py` | Exports `ClinicalSCM`, `load_spec` |

**Cardiac DAG** (`cardiac_scm_v1.json` in each experiment dir): `age/female → smoking/bmi → diabetes/hr/sbp → Zc (image)`.

**Topological order**: `age, female, smoking, bmi, diabetes, hr, sbp`.

### Key design notes

- **Standardisation**: `fit()` computes z-score buffers from training data. Public API is natural units.
- **Binary abduction (Pawlowski midpoint)**: Y=1 → ε = p(pa)/2; Y=0 → ε = (p(pa)+1)/2.
- **Counterfactual correctness**: propagation uses counterfactual parents at each step.
- **c-projector standardization**: reads `scm._mean_<node>`/`scm._std_<node>` buffers — only valid after `fit()` or loading pretrained weights via `--pretrain_scm`.

### Tests

```bash
python -m pytest tests/test_clinical_scm.py -v           # SCM behaviour
python -m pytest tests/test_combined_model_scm.py -v     # encoder + joint model
python -m pytest tests/test_counterfactual_analysis.py -v # analysis pipeline
```

Run each file separately — running all together triggers a CUDA driver conflict on this machine.
