# Causally grounded counterfactual cardiac anatomy

A 4D implicit neural representation of the left-atrial complex (LA + LAA + PVs) coupled with a **structural causal model (SCM)** over a six-variable clinical DAG (age, sex, smoking, BMI, heart rate, systolic blood pressure). Counterfactual interventions on demographics propagate through clinically meaningful mediators and produce **causally grounded counterfactual cardiac anatomy** at any spatial location and any phase of the cardiac cycle.

> *"How would this patient's heart look if their BMI were 35?"* / *"What if this patient were female?"* — the model answers these queries with a continuous signed distance field that can be marched into a mesh at any timepoint.

## What the repo contains

| Entry point | Purpose |
|---|---|
| `train_scm.py` / `test_scm.py` | Train and test the SCM-conditioned INR (paper headline; lives in `experiments/experiment_final/`) |
| `Train.py` / `Test.py` | MLP-conditioned baseline for comparison (`experiments/experiment_baseline/`) |
| `counterfactual_analysis.py` / `counterfactual_analysis_full_cycle.py` | Population-level CF analysis under `do(node=value)` interventions |
| `roundtrip_cf.py` | Round-trip cycle-consistency test (male → female → male) |
| `roundtrip_hausdorff.py` | Surface-distance metrics (Hausdorff / H95 / Chamfer-L1 / Chamfer-L2) for the round-trip |
| `plot_paper_figures.py` | Single script that produces every figure and table in the paper |

The SCM extension is implemented as the **c-projector**: clinical values from the SCM are standardised and projected to the INR's condition latent through a small MLP. **Image gradients never reach the SCM**, which is pretrained on the demographic table and frozen during INR training. Counterfactual generation propagates `do()` interventions through the DAG, recomputes the mediator values, and re-projects to the condition latent — no re-abduction on the way back.

## Architecture

```
clinical vector c  ─► [SCM]  ─►  z-scored c̃  ─►  projection MLP  ─►  condition latent
                                                                        │
                                                                        ▼
                                                shape latent  +  (x, y, z, t)
                                                                        │
                                                                        ▼
                                                                  SdfDecoder
                                                                        │
                                                                        ▼
                                                                  signed distance
```

- **SdfDecoder** (8-layer DeepSDF-style MLP with skip at layer 4). Inputs: `[cond | shape | x, y, z, t]`. Time is encoded as `[cos(2π·t/100), sin(2π·t/100)]`.
- **Shape latent** is per-subject (`nn.Embedding`); only this gets optimised at test time, everything else is frozen.
- **SCM** is a 6-node clinical DAG (`age, female, smoking, bmi, hr, sbp`) with normalising-flow (`zuko`) and conditional-Gaussian / conditional-Bernoulli mechanisms. Spec at `experiments/experiment_final/cardiac_scm_v2.json`.

## Installation

Python 3.12 + CUDA 12.x (tested on RTX 5090).

```bash
# 1. PyTorch — pick the CUDA index URL that matches your driver
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 2. Everything else
pip install -r requirements.txt
```

Key dependencies: PyTorch 2.4+, pytorch-lightning 2.x, zuko 1.x, SimpleITK, vtk, scikit-image, scipy, pandas, matplotlib.

> Do **not** install `torchvision` — mismatched wheels break pytorch-lightning's import.

## Data

Each subject contributes 20 distance-sample `.npz` files (one per cardiac phase `tt ∈ {00, 05, …, 95}`), holding `[x, y, z, sdf, time]` columns split into `pos`/`neg` (outside / inside LA). All meshes share a common alignment template and a global scale factor (read from `data/data_config.json` — never hard-code).

The SCM is trained from a **demography CSV** (one row per subject, columns matching `scm_node_order` in the experiment spec). Train / val / test splits live in `data/splits/{train,val,test}.json`.

GT reference meshes live at `/data/DTU-CFA-2-V2/LALAAPV/aligned_mesh/<sid>_<tt>.vtk` and are only read by the plotting script for visual overlays.

## Four-step workflow

The whole paper is reproduced by four Python entry points: **train → test → cf → plots**.

### 1. Train

```bash
# SCM (paper headline) — pretrain SCM first, then joint-train the INR
python train_scm.py --exp_dir experiments/experiment_final/ --pretrain_scm

# MLP baseline (for comparison)
python Train.py --exp_dir experiments/experiment_baseline/
```

### 2. Test (test-time latent optimisation + reconstruction)

```bash
python test_scm.py --exp_dir experiments/experiment_final/    --resume last --task sequence_completion_test
python Test.py     --exp_dir experiments/experiment_baseline/ --resume last --task sequence_completion_test
```

### 3. Counterfactual analysis

One call per intervention on each model. The paper figures use `do(female=1)` and the age sweep `do(age ∈ {40, 50, 60, 70, 80})`:

```bash
for INT in female=1 age=40 age=50 age=60 age=70 age=80; do
    python counterfactual_analysis_full_cycle.py \
        --exp_dir experiments/experiment_final/ \
        --resume last --task all --intervention $INT
    python counterfactual_analysis_full_cycle.py \
        --exp_dir experiments/experiment_baseline/ \
        --resume last --task all --intervention $INT
done

# Cycle-consistency analysis (male → female → male)
python roundtrip_cf.py        --exp_dir experiments/experiment_final/    --task all
python roundtrip_cf.py        --exp_dir experiments/experiment_baseline/ --task all --baseline
python roundtrip_hausdorff.py --exp_dir experiments/experiment_final/
python roundtrip_hausdorff.py --exp_dir experiments/experiment_baseline/ --baseline
```

Intervention syntax: `node=value` (absolute) or `node+=delta` (relative), e.g. `female=1`, `age+=20`, `bmi=35`.

### 4. Paper figures + tables

```bash
python plot_paper_figures.py \
    --exp_dir experiments/experiment_final/ \
    --baseline_dir experiments/experiment_baseline/ \
    --out_dir figures/
```

Outputs to `figures/`:
- `fig1_female.{pdf,png}` — `do(female=1)` violin distribution at t=0 + mean trajectory ± 95 % CI over the cardiac cycle.
- `fig2_age.{pdf,png}` — pooled LA volume + fractional change vs intervened age (40–80 y), with GT ±5 y window overlaid.
- `table1_female_t0.{csv,tex}` — `do(female=1)` distributions at t=0 (n / mean / std / median / range) for GT male, GT female, baseline CF, SCM CF.
- `table2_age.{csv,tex}` — pooled age dose-response (Vol Baseline / SCM / GT, FC Baseline / SCM / GT).

## Repository layout

```
├── Train.py / Test.py                              # MLP baseline
├── train_scm.py / test_scm.py                      # SCM-conditioned variant
├── counterfactual_analysis.py                      # CF analysis (single-frame latents)
├── counterfactual_analysis_full_cycle.py           # CF analysis (full-cycle latents)
├── roundtrip_cf.py                                 # male → female → male volume Δ
├── roundtrip_hausdorff.py                          # surface-distance metrics
├── plot_paper_figures.py                           # step 4 (figures + tables)
├── models/                                         # SdfDecoder, condition encoders, ClinicalSCM
├── dataloader/                                     # distance-sample + CSV loaders
├── utils/                                          # shared helpers
├── tests/                                          # SCM and CF unit tests (run with pytest)
├── data/
│   ├── data_config.json                            # ALIGN_SCALE — never hard-code
│   └── splits/                                     # train / val / test JSON splits
└── experiments/
    ├── experiment_baseline/                        # MLP comparator
    │   └── specs.json
    └── experiment_final/                           # SCM (paper headline)
        ├── specs.json
        └── cardiac_scm_v2.json                     # 6-node clinical DAG
```

`figures/` and `notebooks/` (if you create one) are git-ignored — generated outputs and exploratory work only, not part of the repo.

## Tests

```bash
python -m pytest tests/test_clinical_scm.py -v
python -m pytest tests/test_combined_model_scm.py -v
python -m pytest tests/test_counterfactual_analysis.py -v
```

Run the test files separately — running all together can trigger a CUDA driver conflict on some setups.

## Related work

This repository builds on the **MICCAI 2024** paper *Spatio-Temporal Neural Distance Fields for Conditional Generative Modeling of the Heart* (Sørensen et al.) — [paper](https://link.springer.com/chapter/10.1007/978-3-031-72384-1_40) | [preprint](https://arxiv.org/abs/2407.10663). The MLP baseline (`Train.py` / `Test.py`) is the original conditioning architecture from that paper. The SCM extension is the contribution of this codebase.

The SCM uses [zuko](https://github.com/probabilists/zuko) for the normalising-flow mechanisms; the INR backbone borrows from [DeepSDF](https://github.com/facebookresearch/DeepSDF). Distance samples were generated with the [NUDF](https://github.com/kristineaajuhl/NUDF) procedure (samples are read directly — no preparation script ships with this repo).
