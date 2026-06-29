# Causally grounded counterfactual cardiac anatomy

A 4D implicit neural representation of the left-atrial complex (LA + LAA + PVs) coupled with a **structural causal model (SCM)** over a six-variable clinical DAG (age, sex, smoking, BMI, heart rate, systolic blood pressure). Counterfactual interventions on demographics propagate through clinically meaningful mediators and produce **causally grounded counterfactual cardiac anatomy** at any spatial location and any phase of the cardiac cycle.

> *"How would this patient's heart look if their age were 80 instead of 40?"* — the model answers with a continuous SDF that can be marched into a mesh at any timepoint.

![Method overview: (a) clinical DAG; (b) SCM-conditioned 4D implicit neural representation.](assets/dag_minus_diabetes_v2.png)

*(a) The 6-node clinical DAG (`cardiac_scm_v2.json`). (b) The c-projector pipeline: clinical variables **c** are projected to a condition latent **z_c** through the SCM-aware encoder `g_φ`; a patient-specific shape latent **z_r** is concatenated with **z_c** and a spatio-temporal query **x**, and the SDF decoder `f_θ` predicts the distance `d̂(x)`.*

The SCM extension is implemented as the **c-projector**: clinical values from the SCM are standardised and projected to the INR's condition latent through a small MLP. Image gradients never reach the SCM, which is pretrained on the demographic table and frozen during INR training. Counterfactual generation propagates `do()` interventions through the DAG and re-projects to the condition latent.

## Counterfactual age sweep — example

`do(age ∈ {40, 50, 60, 70, 80})` applied to a single test patient, factual male in the centre. The LA-complex volume grows monotonically with intervened age, matching the observational dose-response in the cohort.

<video src="assets/Supplementary_Video_1.mp4" controls width="800" muted loop></video>

> If your viewer does not render the embedded video, download [`assets/Supplementary_Video_1.mp4`](assets/Supplementary_Video_1.mp4) directly.

## Four-step workflow

The whole paper is reproduced by **train → test → cf → plots**.

### 1. Train

```bash
python train_scm.py --exp_dir experiments/experiment_final/ --pretrain_scm
python Train.py     --exp_dir experiments/experiment_baseline/
```

### 2. Test

```bash
python test_scm.py --exp_dir experiments/experiment_final/    --resume last --task sequence_completion_test
python Test.py     --exp_dir experiments/experiment_baseline/ --resume last --task sequence_completion_test
```

### 3. Counterfactual analysis

One call per intervention. The paper uses `do(female=1)` and the age sweep `do(age ∈ {40, 50, 60, 70, 80})`:

```bash
for INT in female=1 age=40 age=50 age=60 age=70 age=80; do
    python counterfactual_analysis_full_cycle.py --exp_dir experiments/experiment_final/    --resume last --task all --intervention $INT
    python counterfactual_analysis_full_cycle.py --exp_dir experiments/experiment_baseline/ --resume last --task all --intervention $INT
done

# Cycle-consistency (round-trip male → female → male) + surface-distance metrics
python roundtrip_cf.py --exp_dir experiments/experiment_final/    --task all
python roundtrip_cf.py --exp_dir experiments/experiment_baseline/ --task all --baseline
```

Intervention syntax: `node=value` (absolute) or `node+=delta` (relative).

### 4. Paper figures + tables

```bash
python plot_paper_figures.py \
    --exp_dir experiments/experiment_final/ \
    --baseline_dir experiments/experiment_baseline/ \
    --out_dir figures/
```

Writes to `figures/`:
- `fig1_female.{pdf,png}` — `do(female=1)` violin at t=0 + mean trajectory ± 95 % CI.
- `fig2_age.{pdf,png}` — LA volume + fractional change vs intervened age (40–80 y) with GT ±5 y window.
- `table1_female_t0.{csv,tex}` — `do(female=1)` distributions: GT male / GT female / Baseline CF / SCM CF (n, mean, std, median, range).
- `table2_age.{csv,tex}` — pooled age dose-response (Vol & FC for baseline / SCM / GT).

## Tests

```bash
python -m pytest tests/ -v
```

Run the test files separately if running all together triggers a CUDA driver conflict.

## Related work

Builds on the **MICCAI 2024** paper *Spatio-Temporal Neural Distance Fields for Conditional Generative Modeling of the Heart* (Sørensen et al., [paper](https://link.springer.com/chapter/10.1007/978-3-031-72384-1_40)). The MLP baseline (`Train.py` / `Test.py`) is the original conditioning architecture; the SCM extension is the contribution of this codebase. SCM uses [zuko](https://github.com/probabilists/zuko) for normalising-flow mechanisms; the INR backbone borrows from [DeepSDF](https://github.com/facebookresearch/DeepSDF); distance samples follow the [NUDF](https://github.com/kristineaajuhl/NUDF) procedure.
