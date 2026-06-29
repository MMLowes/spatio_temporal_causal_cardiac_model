# Causally grounded counterfactual cardiac anatomy

A 4D implicit neural representation of the left-atrial complex (LA + LAA + PVs) coupled with a **structural causal model (SCM)** over a six-variable clinical DAG (age, sex, smoking, BMI, heart rate, systolic blood pressure). Counterfactual interventions on demographics propagate through clinically meaningful mediators and produce **causally grounded counterfactual cardiac anatomy** at any spatial location and any phase of the cardiac cycle.

> *"How would this patient's heart look if their age were 80 instead of 40?"* — the model answers with a continuous SDF that can be marched into a mesh at any timepoint.

![Method overview: (a) clinical DAG; (b) SCM-conditioned 4D implicit neural representation.](assets/dag_minus_diabetes_v2.png)

*(a) proposed causal graph for cardiac anatomy, where the nodes are grouped to simplify the visualization. An edge between two groups of nodes, $A \to B$, indicates that every node in A connects to every node in B. (b) clinical variables are encoded to the latent space  $\mathbf{z}_c = g_\phi (\mathbf{c})$ and concatenated with the patient latent $\mathbf{z}_r$ and spatio-temporal point $\mathbf{x}$ to estimate the signed distance  $\hat d (\mathbf{x}) = f_\theta(\mathbf{x},\mathbf{z}_c,\mathbf{z}_r)$.*

During counterfactual generation $\mathbf{z}_r$ is optimized from the observed surfaces and observed clinical values, then the clinical variables are changed with the SCM to generate $\mathbf{z}_c$ for the counterfactual surfaces.

## Counterfactual age sweep — example

Applying $\mathrm{do}(\mathrm{age}{=}\alpha)$, where $\alpha \in \{40,50,60,70,80\}$ applied to a single test patient (age=83). 

<img src="assets/Supplementary_Video_1.gif" controls width="800" muted loop></video>

> If your viewer does not render the embedded video, download [`assets/Supplementary_Video_1.mp4`](assets/Supplementary_Video_1.mp4) directly.

## Reproducing the paper

Five steps end-to-end: **sample data → train → test → counterfactual analysis → plot**.  Each step takes `--exp_dir` and reads `specs.json` from that directory; commands below are for the SCM (`experiment_final`), repeat with `experiments/experiment_baseline/` for the MLP baseline.

```bash
# 0. Sample SDF point-distance pairs from the aligned VTK meshes
#    (one samples_<tt>.npz per subject per cardiac phase tt ∈ {00, 05, …, 95})
python data/sample_distances_time.py -c data/data_config.json

# 1. Train  — joint INR + frozen SCM (use --pretrain_scm to fit the SCM first)
python train_scm.py --exp_dir experiments/experiment_final/ --pretrain_scm

# 2. Test   — test-time latent optimisation, writes latent_codes/ + reconstructed meshes
python test_scm.py  --exp_dir experiments/experiment_final/ --resume last --task sequence_completion_test

# 3. Counterfactual analysis — one call per intervention, writes volume_*.json under counterfactual_analysis_full/
for INT in female=1 age=40 age=50 age=60 age=70 age=80; do
    python counterfactual_analysis_full_cycle.py \
        --exp_dir experiments/experiment_final/ --resume last --task all --intervention $INT
done
#    Round-trip male → female → male + per-subject Hausdorff/Chamfer
python roundtrip_cf.py --exp_dir experiments/experiment_final/ --task all

# 4. Plot  — consumes the JSONs from step 3 and writes Fig 1, Fig 2, Table 1, Table 2 to figures/
python plot_paper_figures.py \
    --exp_dir experiments/experiment_final/ \
    --baseline_dir experiments/experiment_baseline/ \
    --out_dir figures/
```

Intervention syntax: `node=value` (absolute) or `node+=delta` (relative). The plot script produces `fig1_female`, `fig2_age` (each `.pdf` + `.png`), `table1_female_t0`, and `table2_age` (each `.csv` + `.tex`).

## Tests

```bash
python -m pytest tests/ -v
```

Run the test files separately if running all together triggers a CUDA driver conflict.

## Related work

Builds on the **MICCAI 2024** paper *Spatio-Temporal Neural Distance Fields for Conditional Generative Modeling of the Heart* (Sørensen et al., [paper](https://link.springer.com/chapter/10.1007/978-3-031-72384-1_40)). The MLP baseline (`Train.py` / `Test.py`) is the original conditioning architecture; the SCM extension is the contribution of this codebase. SCM uses [zuko](https://github.com/probabilists/zuko) for normalising-flow mechanisms; the INR backbone borrows from [DeepSDF](https://github.com/facebookresearch/DeepSDF); distance samples follow the [NUDF](https://github.com/kristineaajuhl/NUDF) procedure.
