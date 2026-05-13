# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.


This codebase learns a continuous **4D signed distance field (SDF)** representation of the cardiac cycle, conditioned on patient demographics. The central research goal is to integrate a **structural causal model (SCM)** of clinical variables with the 4D INR auto-decoder so that the demographic conditioning is causally grounded and supports counterfactual generation (e.g. "how would this patient's heart look if their SBP were 180 mmHg?").

**Three model variants exist:**

| Variant | Entry points | Condition encoder | Use case |
|---------|-------------|-------------------|----------|
| **Baseline** (`experiment1/`) | `Train.py` / `Test.py` | `ConditionModel` — MLP over a raw encoded condition vector | MICCAI 2024 baseline; comparison target |
| **Causal** (`experiment_scm/`) | `train_scm.py` / `test_scm.py` | `SCMConditionEncoder` — SCM abduction (ε) + projection MLP | Primary research direction |
| **Causal+Cinema** (`experiment_scm/`) | same + `--cinema` flag | same encoder, SIREN+FiLM SDF decoder | Alternative SDF decoder; same analysis pipeline |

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

- **`SdfDecoder`** (`models/decoder_arch.py`): 8-layer DeepSDF-style MLP with skip connection at layer 4. Input: `[condition_latent | shape_latent | x, y, z, t]`. When `time_encoding: true` in specs, `t` is encoded as `[cos(2π·t/100), sin(2π·t/100)]` giving a 5-dim coordinate vector. Outputs a scalar SDF value.
- **`lat_vecs`** (`nn.Embedding`): Per-subject learnable shape latent code (`shape_latent_size`). One embedding per training subject. At test time only `lat_vecs` is optimised; the rest is frozen.

**Forward**: `[condition_latent | shape_latent]` broadcast over (x,y,z,t) points → SdfDecoder → clamped L1 loss + L2 regularisation on shape codes (ramped over `reg_warmup_epochs`).

**SDF sign convention**: This dataset uses **positive SDF = inside the LA cavity**, negative SDF = outside/background. This is the opposite of the standard DeepSDF convention. Volume computation must count `SDF > 0` voxels, not `SDF < 0`. Marching cubes zero-crossings are unaffected by convention.

**Coordinate system**: All SDF samples, GT aligned VTK meshes, and reconstructed PLY meshes use **normalised units** where `1 unit = 1/(global_scale × scale_margin) ≈ 106 mm`. Do not divide PLY coordinates by `align_scale` when saving — this was a past bug that produced mm-scale PLY files incompatible with GT VTK meshes.

---

### Baseline condition encoder — `ConditionModel` (`models/condition_arch.py`)

A small MLP (`depth` layers of `hidden_dim`) mapping the raw encoded condition vector directly to `condition_latent_size`. Trained end-to-end with the INR.

**Model class**: `CombinedModel` (`models/combined_model.py`)

---

### Causal condition encoder — `SCMConditionEncoder` (`models/causal/combined_model_scm.py`)

Replaces the MLP encoder with a two-stage causal pipeline:

```
raw_conditions  →  ClinicalSCM.abduct()  →  ε per node  →  projection MLP  →  condition_latent
```

**Model class**: `CombinedModelSCM` (`models/causal/combined_model_scm.py`)

**Cinema variant**: `CombinedModelSCMCinema` (`models/causal/combined_model_scm_cinema.py`) uses a SIREN+FiLM SDF decoder instead of the standard MLP. Pass `--cinema` to any `train_scm.py` / `test_scm.py` / `counterfactual_analysis*.py` call to use it.

#### Joint training objective

```
L = L_SDF  +  λ_reg · L_shape_reg  +  λ_mle · L_SCM_MLE
```

SCM mechanisms train at `scm_lr` (default 0.1 × `sdf_lr`).

#### Test-time optimisation — freeze contract

`CombinedModelSCM` overrides `train()` to keep frozen submodules in eval mode even when Lightning calls `model.train()` between epochs — this prevents dropout noise during test-time latent optimisation.

| Component | Training | Test-time optimisation |
|-----------|----------|----------------------|
| `lat_vecs` | ✓ trained | ✓ **only parameter optimised** |
| `SdfDecoder` | ✓ trained | ✗ frozen |
| `SCMConditionEncoder` (SCM + projector) | ✓ trained | ✗ frozen |

#### Counterfactual generation

`SCMConditionEncoder.counterfactual_encode(conditions, intervention)` applies Pearl's three-step procedure. Interventions for `sequence_counterfactual`:

```bash
python test_scm.py ... --task sequence_counterfactual --intervention sbp=180
python test_scm.py ... --task sequence_counterfactual --intervention sbp=180,bmi=35
```

---

## Commands

### Data Preparation
```bash
python data/sample_distances_time.py --config data/data_config.json
```

### Baseline model
```bash
python Train.py --exp_dir "experiments/experiment1/" --batch_size 4 --workers 4
python Test.py  --exp_dir "experiments/experiment1/" --resume last --task sequence_completion_test
```

### Causal model — training
```bash
# Optional SCM pre-training
python train_scm.py --exp_dir "experiments/experiment_scm/" \
                    --task fit_scm --cohort_csv data/cohort.csv

# Joint training
python train_scm.py --exp_dir "experiments/experiment_scm/" --batch_size 4 --workers 4
python train_scm.py --exp_dir "experiments/experiment_scm/" --resume last  # resume
```

### Causal model — inference (`test_scm.py`)

```bash
# Test-time latent optimisation (single test frame) + full reconstruction
# Skips subjects whose latent already exists in latent_codes/
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last \
    --task sequence_completion_test --no_nifti --recon_batch_size 8

# Quick single-subject check (always reconstructs even if latent exists)
python test_scm.py --exp_dir "experiments/experiment_scm/" --resume last \
    --task sequence_completion_test_single --no_nifti

# Other inference tasks
python test_scm.py ... --task sequence_completion_training
python test_scm.py ... --task sequence_generation
python test_scm.py ... --task sequence_generation_similarconditions
python test_scm.py ... --task sequence_counterfactual
```

**Key `test_scm.py` flags:**

| Flag | Default | Purpose |
|------|---------|---------|
| `--recon_batch_size` | 8 | Subjects decoded simultaneously — higher = faster GPU, more VRAM |
| `--no_nifti` | off | Skip NIfTI SDF saves (PLY only); saves ~50% I/O time |
| `--retrieval_res` | 128 | Voxel grid resolution |

**Reconstruction loop order**: timepoints outer, batched subjects inner. Condition encoder runs once per subject (not once per subject×timepoint). This matches the `_sdf_grid_batch` helper used throughout.

### Counterfactual analysis

**Prerequisite**: run `sequence_completion_test` first to populate `latent_codes/`.

```bash
# Population-level volume analysis (single-frame latents)
python counterfactual_analysis.py \
    --exp_dir experiments/experiment_scm/ --resume last \
    --task volume_distribution --intervention female=1

python counterfactual_analysis.py \
    --exp_dir experiments/experiment_scm/ --resume last \
    --task volume_timeseries --intervention female=1

# Full-cycle variant: optimise latent codes on all 20 timepoints first
python counterfactual_analysis_full_cycle.py \
    --exp_dir experiments/experiment_scm/ --resume last \
    --task optimise                   # 1600 epochs, all timeframes

python counterfactual_analysis_full_cycle.py \
    --exp_dir experiments/experiment_scm/ --resume last \
    --task all --intervention female=1   # optimise + both analyses in one go
```

**Intervention syntax**: `node=value` (absolute) or `node+=delta` (relative), e.g. `female=1`, `age+=20`.

Training logs to W&B project `"SpatioTemporalHeart_SCM"`, grouped by experiment name with `job_type` distinguishing `train` vs `test`.

---

## Data Format

Each subject folder under `data_path` contains:
- `samples_<tt>.npz` per time frame. Each `.npz` has `pos` (SDF > 0, outside LA) and `neg` (SDF < 0, inside LA wall / background) arrays with columns `[x, y, z, sdf, time]`.

**Demography CSV** (`demography_csv` in specs): one row per subject, columns in `scm_node_order`, raw natural units. `column_mapping` handles name mismatches.

Data splits: nested `{"acronym": {"LALAA": [...]}}`. Keys set in specs as `split_dataset` / `split_class`.

---

## Output Structure

```
experiments/experiment_scm/
├── checkpoints/                    # Lightning checkpoints
├── latent_codes/                   # Per-subject [cond|shape] codes, single-frame optimised
│   └── {id}_latent.npz             #   code[:128] = cond_latent, code[128:] = shape_latent
├── latent_codes_full/              # Same, full-cycle optimised (all 20 timepoints)
├── sequence_completion_test/       # Reconstructed PLY meshes from latent_codes/
│   └── {id}/mesh_recon/*.ply       #   Normalised units, one file per timepoint
├── sequence_completion_test_full/  # Reconstructed PLY meshes from latent_codes_full/
├── sequence_counterfactual/        # Per-subject factual + CF meshes
│   └── {id}/mesh_recon/*.ply
├── counterfactual_analysis/        # Volume analysis from latent_codes/
│   ├── volume_distribution_*.json
│   ├── volume_timeseries_*.json
│   └── meshes_*/                   # Per-subject factual + CF PLY at t=0 (or all t)
└── counterfactual_analysis_full/   # Same, from latent_codes_full/
```

**Latent file layout**: each `_latent.npz["code"]` is a 1D array `[cond_latent (condition_latent_size,) | shape_latent (shape_latent_size,)]`. Load with `saved[condition_latent_size:]` to get the shape code.

---

## Experiment Configuration

All hyperparameters live in `experiments/<name>/specs.json`.

**Causal-only keys:**

| Key | Purpose |
|-----|---------|
| `scm_spec_path` | Path to DAG JSON (`configs/scm/cardiac_scm_v1.json`) |
| `scm_weights_path` | Pre-trained SCM `.pth`, or `null` for random init |
| `scm_node_order` | Column order of the raw condition vector |
| `freeze_scm` | Keep SCM weights fixed (default `false`) |
| `scm_mle_weight` | Weight for auxiliary tabular NLL term (default `0.1`) |
| `latent_specs.scm_lr` | LR for SCM mechanisms (default 0.1 × `sdf_lr`) |
| `latent_specs.condition_latent_size` | Dimension of condition latent (e.g. 128) |
| `latent_specs.shape_latent_size` | Dimension of shape latent (e.g. 64) |
| `data_specs.time_encoding` | `true` → cos/sin time encoding; affects coord dimension |
| `demography_csv` | Absolute path to the shared demography CSV |
| `subject_id_col` | CSV column matching split-file instance names |
| `column_mapping` | `{scm_node: csv_column}` for name mismatches |
| `generation_specs.condition_raw` | Natural-unit dict for `sequence_generation` |
| `counterfactual_specs.interventions` | List of `{node: value}` dicts for `sequence_counterfactual` |

---

## Volume Computation

`compute_volume(sdf_grid, grid_extent, retrieval_res)` in `counterfactual_analysis.py`:

```python
voxel_size = (2 * grid_extent) / (retrieval_res - 1)
volume_norm3 = float((sdf_grid > 0).sum()) * voxel_size ** 3   # SDF > 0 = inside LA
volume_ml    = volume_norm3 * TO_ML
```

where `TO_ML = (1 / ALIGN_SCALE)^3 / 1000` and `ALIGN_SCALE = global_scale × scale_margin`.

`global_scale` and `scale_margin` are loaded from `data/data_config.json` — **never hardcode them**. Currently `global_scale = 0.00764992`, `scale_margin = 0.8`, so `ALIGN_SCALE ≈ 0.006120`, `TO_ML ≈ 4363`. Expected LA volume ≈ 20–30 ml at t=0.

**Do not** count `SDF < 0` — that gives ~1200 ml (entire grid) due to this dataset's inverted SDF convention.

---

## Reconstruction Notes

`reconstruct_from_latent_code_time()` in `CombinedModelSCM` returns the raw SDF tensor with no axis flip. The `_sdf_grid_batch()` helper (used in all batch reconstruction paths) also returns unflipped tensors. PLY files are saved in normalised units — **do not pass `scale=align_scale`** to `convert_sdf_samples_to_ply`, as this was a past bug that put meshes in mm.

**Batched reconstruction** (`_sdf_grid_batch`): processes B subjects simultaneously by expanding the shared voxel grid across subjects. Effective GPU batch = B × inference_chunk_size. Use `--recon_batch_size 8` (or higher if VRAM allows).

---

## Counterfactual Analysis Scripts

### `counterfactual_analysis.py`
Population-level volume analysis using latents from `latent_codes/`.

- `volume_distribution`: volumes at t=0, one PLY mesh per subject
- `volume_timeseries`: volumes at all 20 timepoints, per-timepoint PLY meshes
- Loop order: timepoints outer, batched subjects inner — condition encoder runs once per subject

### `counterfactual_analysis_full_cycle.py`
Same analysis but first optimises latent codes on the full cardiac cycle.

- `--task optimise`: fits latent codes to all 20 timeframes (default 2× test_epochs = 1600)
- `--task all`: optimise + volume_distribution + volume_timeseries
- Saves to `latent_codes_full/` and `counterfactual_analysis_full/`
- Full-cycle codes have lower shape_code norms (~0.1) than single-frame codes (~0.3) — expected

---

## Notebook

`notebooks/counterfactual_plots.ipynb` — plots GT vs model counterfactual results.

Config cell (top of notebook) controls everything:
```python
EXP_DIR      = 'experiments/experiment_scm'
FULL_CYCLE   = False   # True → uses latent_codes_full/ and counterfactual_analysis_full/
INTERVENTION = 'female=1'
```

Plots produced:
1. Volume distribution violin (GT female | GT male | Model do(intervention)) at t=TIMEFRAME
2. Paired individual causal effect lines
3. Ejection fraction violin (GT + model CF)
4. Timeseries median+IQR (GT dashed bands + model CF solid band)
5. Individual subject trajectories per group
6. Causal effect (CF − factual) over cardiac cycle
7. Single configurable timepoint violin (`T_SINGLE`)
8. Four-timepoint violin grid (`T_GRID`)

GT data loaded from `/data/DTU-CFA-2-V2/LALAAPV/aligned_mesh/` — VTK files in normalised units.

---

## Dataloader

`DistanceSamplesLoader_wConditions` (`dataloader/distancesamples_loader.py`):

| Mode | Key args | Used by |
|------|----------|---------|
| **CSV** (causal) | `demography_csv`, `subject_id_col`, `scm_node_order`, `column_mapping` | `train_scm.py`, `test_scm.py` |
| **NPZ** (baseline) | `conditions_file` (default `"conditions_v2.npz"`) | `Train.py`, `Test.py` |

For full-cycle latent optimisation (`counterfactual_analysis_full_cycle.py`), `test=False` is passed to use training-mode sampling across all timeframes.

---

## Causal Module (`models/causal/`)

| File | Purpose |
|------|---------|
| `models/causal/dag.py` | `DAGSpec`, `NodeSpec`, `load_spec`, `validate_observations` |
| `models/causal/mechanisms.py` | `NSFContinuous`, `ConditionalGaussian`, `EmpiricalBernoulli`, `ConditionalBernoulli`, `build_mechanism` |
| `models/causal/clinical_scm.py` | `ClinicalSCM`: `fit`, `log_prob`, `abduct`, `counterfactual`, `sample` |
| `models/causal/combined_model_scm.py` | `SCMConditionEncoder`, `CombinedModelSCM` |
| `models/causal/combined_model_scm_cinema.py` | `CombinedModelSCMCinema` (SIREN+FiLM decoder) |
| `models/causal/__init__.py` | Exports `ClinicalSCM`, `load_spec` |
| `configs/scm/cardiac_scm_v1.json` | Cardiac DAG: age/sex → bmi/smoking → diabetes/hr/sbp → la |

**Topological order** for `cardiac_scm_v1.json`: `age, female, smoking, bmi, diabetes, hr, sbp` (`la` is external_image).

### Key design notes

- **Standardisation**: `fit()` computes z-score buffers from training data. Public API is natural units.
- **Binary abduction (Pawlowski midpoint)**: Y=1 → ε = p(pa)/2; Y=0 → ε = (p(pa)+1)/2.
- **Gradient flow**: `abduct` and `predict` are differentiable — enables end-to-end joint training.
- **Counterfactual correctness**: propagation uses counterfactual parents at each step.

### Tests

```bash
python -m pytest tests/test_clinical_scm.py -v           # 10 tests: SCM behaviour
python -m pytest tests/test_combined_model_scm.py -v     # 19 tests: encoder + joint model
python -m pytest tests/test_counterfactual_analysis.py -v # 25 tests: analysis pipeline
```

Run each file separately — running all together in one pytest session triggers a CUDA driver conflict on this machine.
