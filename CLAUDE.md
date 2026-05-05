# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the codebase for the MICCAI 2024 paper: *"Spatio-temporal neural distance fields for conditional generative modeling of the heart"*. It learns a continuous 4D signed distance field (SDF) representation of the cardiac cycle, conditioned on patient demographics, enabling both reconstruction and generation of heart motion sequences.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate hyper1
```

Key dependencies: Python 3.7, PyTorch 1.13.1, CUDA 11.7, pytorch-lightning 1.5.10, open3d, trimesh, SimpleITK, vtk, pymeshlab.

## Commands

### Data Preparation
```bash
python data/sample_distances_time.py --config data/data_config.json
```
Edit `data/data_config.json` to set input/output paths, the template subject (`align_to`), and sampling parameters before running. Runs multiprocessing (`n_workers`) to align cardiac meshes to a common template, scale them to the unit sphere, and sample coordinate–distance pairs per time frame.

### Training
```bash
python Train.py --exp_dir "experiments/experiment1/" --batch_size 4 --workers 4
# Resume from checkpoint:
python Train.py --exp_dir "experiments/experiment1/" --resume last
python Train.py --exp_dir "experiments/experiment1/" --resume 500
```
Training logs to Weights & Biases project `"SpatioTemporalHeart"`. Checkpoints saved every `log_freq` epochs.

### Testing / Inference
```bash
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_completion_training
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_completion_test
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_generation
python Test.py --exp_dir "experiments/experiment1/" --resume last --task sequence_generation_similarconditions
```
Outputs are written as `.ply` mesh files and `.nii` SDF volumes per time step under `<exp_dir>/<task>/`.

## Architecture

The model (`models/combined_model.py`, `CombinedModel`) has three learnable components:

1. **`ConditionModel`** (`models/condition_arch.py`): A small MLP (depth/hidden_dim from `condition_model_specs`) that encodes a 7-dim demographic condition vector (gender, age bins, blood pressure) into a `condition_latent_size`-dim embedding.

2. **`lat_vecs`** (`nn.Embedding`): A per-subject learnable shape latent code of size `shape_latent_size`. At train time, one embedding per training subject. At test time only these are optimised; the decoder and condition model are frozen (`requires_grad_(False)`).

3. **`SdfDecoder`** (`models/decoder_arch.py`): An 8-layer MLP (DeepSDF-style) with skip connection at layer 4. Input is `[condition_latent | shape_latent | x, y, z, t]` (128 + 4 dims total). The `t` coordinate is normalized by `time_normalization`. Outputs a scalar signed distance value.

**Forward pass**: condition embedding + shape latent are concatenated and broadcast over all sampled (x,y,z,t) points. Loss is clamped L1 on SDF values plus DeepSDF-style L2 norm regularisation on shape latent codes, ramped up linearly over `reg_warmup_epochs`.

**Test-time optimisation** (`sequence_completion_test` task): A fresh `CombinedModel` is created with `test=True` and `n_subjects=len(test_dataset)`. Decoder and condition model weights are loaded from the training checkpoint (`strict=False`); `lat_vecs` is re-initialised and optimised on a single observed time frame per subject.

**Checkpointing**: `save_hyperparameters()` is called in `__init__`, so `CombinedModel.load_from_checkpoint(path)` works without passing `specs` manually.

## Data Format

Each subject folder under `data_path` must contain:
- `samples_<tt>.npz` per time frame (e.g., `samples_00.npz`, `samples_05.npz`, ..., `samples_95.npz`). Each `.npz` has `pos` and `neg` arrays with columns `[x, y, z, sdf, time]`. Files contain ~210k points (10k uniform + 200k surface-sampled); the dataloader draws a random subset of `train_samples_per_timestep` per step.
- `conditions.npz` with key `"cond"`: a 7-element float vector `[gender, age_bin0, ..., age_bin4, bp_normalized]`. Blood pressure normalisation range is defined in `specs.json` under `condition_normalization`.

Data splits in `data/splits/train.json` and `test.json` use nested structure: `{"acronym": {"LALAA": ["ID0001", ...]}}`. The two nesting keys are set in `specs.json` as `split_dataset` / `split_class`.

## Experiment Configuration

All hyperparameters live in `experiments/<name>/specs.json`. Key fields:

| Key | Purpose |
|-----|---------|
| `data_path` | Path to per-subject sample folders |
| `split_dataset` / `split_class` | Keys to index into split JSON files |
| `latent_specs.latent_size` | Total decoder input size — must equal `shape_latent_size + condition_latent_size` |
| `latent_specs.num_examples` | Must match number of training subjects in the split |
| `latent_model_specs.latent_in` | Layer indices that receive the skip connection |
| `condition_model_specs` | `depth` and `hidden_dim` for the demographic encoder MLP |
| `data_specs` | Time axis (`time_start/end/step/normalization`), sample counts, `test_timeframe`, `cache_in_memory` |
| `optimizer_specs` | LR scheduler step/gamma for train and test, `test_latent_lr`, `reg_warmup_epochs` |
| `reconstruction_specs` | `inference_chunk_size` (points per decoder forward pass at inference), `grid_extent` (half-width of the query grid — must match data normalisation scale) |
| `test_specs.test_epochs` | Optimisation steps for test-time latent fitting |
| `condition_normalization` | `bp_min` / `bp_max` used to normalise blood pressure in `sequence_generation` |
| `seed` | Passed to `pl.seed_everything()` at the start of train and test |

Data preparation paths and sampling parameters are configured separately in `data/data_config.json`.

## Dataloader

`DistanceSamplesLoader_wConditions` opens all `.npz` files once at `__init__` using `mmap_mode='r'` by default. This keeps file handles open and lets the OS page cache retain hot pages across epochs, avoiding repeated file-open overhead without requiring all ~80 MB/patient to be resident in RAM. Set `"cache_in_memory": true` in `data_specs` only for small datasets (≲100 subjects) where full RAM residency is affordable.

## Reconstruction Output

`Test.py` calls `reconstruct_from_latent_code_time()` which queries the SdfDecoder on a dense grid (default `128³`) at fixed `t`, chunked into `inference_chunk_size`-point batches that cover every point including any remainder. The zero-level set is extracted via marching cubes (`models/utils.py: convert_sdf_samples_to_ply`). If no zero-crossing exists the frame is skipped with a warning.

## Causal Module (`models/causal/`)

A JSON-driven clinical structural causal model (SCM) for Pearl's three-step counterfactual inference on clinical variables. The image mechanism (INR auto-decoder) is **not** part of this module.

### Environment

The causal module requires **Python ≥ 3.9** and `zuko` (not in `hyper1`):
```bash
pip install zuko
```

### Usage

```python
from models.causal import ClinicalSCM, load_spec

# Construct from a JSON DAG spec
scm = ClinicalSCM.from_json("configs/scm/cardiac_scm_v1.json")

# Fit on a DataFrame (columns = trained node names)
scm.fit(df, epochs=2000, lr=1e-3, batch_size=1024)

# Ancestral sampling (natural units, external_image nodes excluded)
samples = scm.sample(n=1000)

# Three-step counterfactual
cf = scm.counterfactual(observations, intervention={"age": 70.0})
```

### DAG spec schema (`configs/scm/`)

Each node entry has `type`, `parents`, `unit`, and `mechanism`. Valid `type` values:

| `type` | `mechanism.kind` | Description |
|--------|-----------------|-------------|
| `continuous` | `nsf` | Neural Spline Flow (zuko). Keys: `transforms`, `bins`, `hidden_features` |
| `continuous` | `gaussian` | Conditional Gaussian with MLP mean/std. Keys: `hidden_features`. Use when the only parents are binary — NSF with binary context can get stuck in a local optimum where ε is bimodal, breaking counterfactuals. |
| `binary` | `empirical_bernoulli` | Root binary node; stores empirical P(Y=1). No extra keys. |
| `binary` | `conditional_bernoulli` | MLP → sigmoid → Bernoulli. Keys: `hidden_features` |
| `external_image` | *(none)* | Recorded in DAG for completeness; no mechanism, no training, not sampled. |

Spec validation (`dag.py: load_spec`) enforces: no cycles, no unknown parents, at least one trained node.

### Files

| File | Purpose |
|------|---------|
| `models/causal/dag.py` | `DAGSpec`, `NodeSpec`, `load_spec`, `validate_observations` |
| `models/causal/mechanisms.py` | `NSFContinuous`, `ConditionalGaussian`, `EmpiricalBernoulli`, `ConditionalBernoulli`, `build_mechanism` |
| `models/causal/clinical_scm.py` | `ClinicalSCM`: `fit`, `log_prob`, `abduct`, `counterfactual`, `sample` |
| `models/causal/__init__.py` | Exports `ClinicalSCM`, `load_spec` |
| `configs/scm/cardiac_scm_v1.json` | Cardiac DAG: age → bmi/smoking → diabetes/hr/sbp → la (external) |

### Key design notes

- **Standardization**: `fit()` computes z-score buffers (mean/std) from training data for all continuous nodes before fitting any mechanism. All internal computation is in standardized space; public API (`fit`, `counterfactual`, `sample`) is in natural units.
- **Topological order for `cardiac_scm_v1.json`**: `age, sex, smoking, bmi, diabetes, hr, sbp` (`la` is external_image).
- **Binary abduction (Pawlowski midpoint)**: Y=1 → ε = p(pa)/2; Y=0 → ε = (p(pa)+1)/2. This is a point estimate; ε is NOT uniform on [0,1] — it takes two values. See test 4 in `tests/test_clinical_scm.py` for the analytic check.
- **Counterfactual correctness**: when propagating forward, each non-intervened node uses its *counterfactual* parents (not observed). Violating this silently breaks do-calculus.
- **`external_image` nodes**: intervening on them raises `ValueError`; `sample()` excludes them; `fit()` does not require their columns.

### Tests

```bash
python -m pytest tests/test_clinical_scm.py -v
```

10 tests covering: spec validation (cycle/unknown-parent detection), identity counterfactual, abduction round-trip, binary midpoint check, do-calculus downstream shift, exogenous noise calibration, sampling marginals, and external_image handling.
