"""
Population-level counterfactual analysis for the SCM+INR cardiac model.

Tasks
-----
volume_distribution
    Compare LA volume at t=0 between the factual group (patients who already
    satisfy the target condition) and the counterfactual group (patients who
    don't, reconstructed under a do-intervention via the SCM).
    Output: JSON + terminal summary (mean ± std per group).

volume_timeseries
    Same comparison across the full cardiac cycle.
    Output: JSON + terminal summary.

Intervention syntax
-------------------
  --intervention female=1      absolute: set node to value
  --intervention age+=20       relative: shift node by delta

Usage
-----
  python counterfactual_analysis.py \\
      --exp_dir experiments/experiment_scm/ \\
      --resume last \\
      --task volume_distribution \\
      --intervention female=1
"""

import argparse
import json
import os
import pandas as pd
import numpy as np
import torch

from models.causal.combined_model_scm import CombinedModelSCM
from models.causal.combined_model_scm_cinema import CombinedModelSCMCinema
from models.causal.combined_model_mlp import CombinedModelMLP
from utils.utils import convert_sdf_samples_to_ply


# ---------------------------------------------------------------------------
# Intervention helpers
# ---------------------------------------------------------------------------

def parse_intervention(s: str) -> dict:
    """
    "female=1"  → {"node": "female", "value": 1.0,  "mode": "absolute"}
    "age+=20"   → {"node": "age",    "delta": 20.0, "mode": "relative"}
    """
    if "+=" in s:
        node, delta = s.split("+=", 1)
        return {"node": node.strip(), "delta": float(delta), "mode": "relative"}
    node, value = s.split("=", 1)
    return {"node": node.strip(), "value": float(value), "mode": "absolute"}


def make_intervention_dict(interv_spec: dict, condition_vec: torch.Tensor,
                           node_order: list) -> dict:
    """Build the {node: value} dict expected by counterfactual_encode."""
    node = interv_spec["node"]
    if interv_spec["mode"] == "absolute":
        return {node: interv_spec["value"]}
    idx = node_order.index(node)
    return {node: float(condition_vec[idx]) + interv_spec["delta"]}


# ---------------------------------------------------------------------------
# Demographics
# ---------------------------------------------------------------------------

def _load_demography(specs: dict) -> dict:
    csv_path       = specs["demography_csv"]
    subject_id_col = specs.get("subject_id_col", "ID")
    node_order     = specs["scm_node_order"]
    mapping        = specs.get("column_mapping") or {}

    df          = pd.read_csv(csv_path).set_index(subject_id_col)
    resolved    = {node: mapping.get(node, node) for node in node_order}
    missing     = [f"{n}->{c}" for n, c in resolved.items() if c not in df.columns]
    if missing:
        raise ValueError(f"CSV columns not found in {csv_path}: {missing}")

    csv_columns = [resolved[n] for n in node_order]
    return {
        str(sid): torch.tensor(df.loc[sid, csv_columns].to_numpy(dtype=np.float32))
        for sid in df.index
    }


def _condition_tensor(demography: dict, subject_id: str,
                      device: torch.device) -> torch.Tensor:
    if subject_id not in demography:
        raise KeyError(f"Subject '{subject_id}' not found in demography CSV.")
    return demography[subject_id].to(device)





# ---------------------------------------------------------------------------
# Dataloader
# ---------------------------------------------------------------------------
# Shape code loading
# ---------------------------------------------------------------------------

def _load_shape_codes(exp_dir: str, test_files: list,
                      condition_latent_size: int) -> dict:
    """
    Load per-subject shape latent codes saved by sequence_completion_test.

    Each file contains [condition_latent | shape_latent]; we slice off the
    condition part.  Raises FileNotFoundError with clear instructions if any
    subject's file is missing — run sequence_completion_test first.
    """
    latent_dir = os.path.join(exp_dir, "latent_codes")
    codes, missing = {}, []
    for sid in test_files:
        path = os.path.join(latent_dir, f"{sid}_latent.npz")
        if not os.path.exists(path):
            missing.append(sid)
            continue
        saved = np.load(path)["code"]
        codes[sid] = torch.tensor(saved[condition_latent_size:], dtype=torch.float32)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shape codes missing from {latent_dir}.\n"
            "Run first:  python test_scm.py --task sequence_completion_test"
        )
    return codes


# ---------------------------------------------------------------------------
# Reconstruction + volume for one patient at one timepoint
# ---------------------------------------------------------------------------

# Conversion factor: normalised units³ → ml
# align_scale = global_scale × scale_margin — loaded from data/data_config.json
# so a single edit to that file propagates everywhere.
_DATA_CONFIG = json.load(open("data/data_config.json"))
_ALIGN_SCALE = _DATA_CONFIG["global_scale"] * _DATA_CONFIG.get("scale_margin", 1.0)
TO_ML        = (1 / _ALIGN_SCALE) ** 3 / 1000


def compute_volume(sdf_grid: torch.Tensor, grid_extent: float, retrieval_res: int) -> float:
    """Count voxels with SDF > 0 and multiply by voxel_size³ (normalised units).

    This dataset uses the convention that positive SDF = inside the LA cavity
    and negative SDF = outside/background, which is the opposite of the standard
    DeepSDF convention. The marching-cubes zero-crossing is identical either way.
    """
    voxel_size = (2 * grid_extent) / (retrieval_res - 1)
    return float((sdf_grid > 0).sum()) * voxel_size ** 3


def _sdf_grid_batch(model, full_codes: list, retrieval_res: int, t: int) -> list:
    """
    Decode SDF grids for B subjects simultaneously at timepoint t.

    full_codes: list of (latent_dim,) tensors — already concatenated [cond | shape].
    Returns list of B (retrieval_res, retrieval_res, retrieval_res) tensors on CPU,
    flipped to match the marching-cubes orientation convention.
    """
    B   = len(full_codes)
    dev = model.device
    g   = model.grid_extent
    N   = retrieval_res ** 3

    ax  = np.linspace(-g, g, retrieval_res)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')

    use_te = model.hparams["specs"]["data_specs"].get("time_encoding", False)
    if use_te:
        coords = torch.tensor(
            np.column_stack([X.ravel(), Y.ravel(), Z.ravel(),
                             np.full(N, np.cos(2 * np.pi * t / 100)),
                             np.full(N, np.sin(2 * np.pi * t / 100))]),
            dtype=torch.float32, device=dev,
        )
    else:
        coords = torch.tensor(
            np.column_stack([X.ravel(), Y.ravel(), Z.ravel(), np.full(N, float(t))]),
            dtype=torch.float32, device=dev,
        )

    latents = torch.stack([c.to(dev) for c in full_codes])  # (B, L)
    chunk   = model.inference_chunk_size
    sdf_out = [torch.zeros(N) for _ in range(B)]

    with torch.no_grad():
        for start in range(0, N, chunk):
            end      = min(start + chunk, N)
            C        = end - start
            crds_exp = coords[start:end].unsqueeze(0).expand(B, -1, -1).reshape(B * C, -1)
            lats_exp = latents.unsqueeze(1).expand(-1, C, -1).reshape(B * C, -1)
            sdf_chunk = model.sdf_model(
                torch.cat([lats_exp, crds_exp], dim=1)
            ).squeeze(-1).reshape(B, C)
            for i in range(B):
                sdf_out[i][start:end] = sdf_chunk[i].cpu()

    shape = (retrieval_res, retrieval_res, retrieval_res)
    return [s.reshape(shape) for s in sdf_out]


def _save_ply(sdf_grid: torch.Tensor, grid_extent: float, retrieval_res: int,
              out_path: str) -> bool:
    """Save a PLY mesh from an SDF grid. Returns False if no zero-crossing."""
    if sdf_grid.min() > 0 or sdf_grid.max() < 0:
        return False
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    voxel_size = (2 * grid_extent) / (retrieval_res - 1)
    # PLY in normalised units — same coordinate system as GT aligned VTK meshes.
    convert_sdf_samples_to_ply(
        sdf_grid.cpu(),
        voxel_grid_origin=[-grid_extent] * 3,
        voxel_size=voxel_size,
        ply_filename_out=out_path,
    )
    return True


def _batch_volumes(model, shape_codes: list, conditions: list,
                   interv_dicts, retrieval_res: int, t: int):
    """
    Compute factual (and optionally CF) volumes for a batch of subjects.

    Encodes conditions and builds full [cond | shape] codes, then calls
    _sdf_grid_batch to evaluate the SDF grid for all subjects at once.

    shape_codes:  list of (shape_latent_size,) tensors, length B
    conditions:   list of (n_cond,) tensors, length B
    interv_dicts: list of {node: value} dicts length B, or None to skip CF

    Returns (factual_vols: list[float], cf_vols: list[float] | None)
    """
    B   = len(shape_codes)
    dev = model.device

    conds_t  = torch.stack([c.to(dev) for c in conditions])
    shapes_t = torch.stack([s.to(dev) for s in shape_codes])
    with torch.no_grad():
        cond_codes = model.condition_encoder(conds_t)

    full_f = [torch.cat([cond_codes[i], shapes_t[i]]) for i in range(B)]
    grids_f = _sdf_grid_batch(model, full_f, retrieval_res, t)
    f_vols  = [compute_volume(g, model.grid_extent, retrieval_res) for g in grids_f]

    if interv_dicts is None:
        return f_vols, None

    with torch.no_grad():
        cf_cond_codes = torch.stack([
            model.condition_encoder.counterfactual_encode(
                conds_t[i:i + 1], interv_dicts[i]
            ).squeeze(0)
            for i in range(B)
        ])
    full_cf  = [torch.cat([cf_cond_codes[i], shapes_t[i]]) for i in range(B)]
    grids_cf = _sdf_grid_batch(model, full_cf, retrieval_res, t)
    cf_vols  = [compute_volume(g, model.grid_extent, retrieval_res) for g in grids_cf]

    return f_vols, cf_vols


def _factual_volume(model, shape_code: torch.Tensor, condition: torch.Tensor,
                    retrieval_res: int, t: int) -> float:
    """Return the factual volume at timepoint t (no counterfactual)."""
    f_vols, _ = _batch_volumes(model, [shape_code], [condition], None, retrieval_res, t)
    return f_vols[0]


def _volumes_for_subject(model, shape_code: torch.Tensor,
                          condition: torch.Tensor, interv_dict: dict,
                          retrieval_res: int, t: int) -> tuple:
    """Return (vol_factual, vol_cf) at timepoint t.

    Only call this for subjects who actually need the CF reconstruction.
    For subjects in the factual group under an absolute intervention,
    do(node=value) is a no-op — use _factual_volume instead.
    """
    f_vols, cf_vols = _batch_volumes(model, [shape_code], [condition], [interv_dict],
                                      retrieval_res, t)
    return f_vols[0], cf_vols[0]


# ---------------------------------------------------------------------------
# Patient grouping
# ---------------------------------------------------------------------------

def _resolve_direction(interv_spec: dict, test_files: list,
                       demography: dict, node_order: list) -> None:
    """
    Set interv_spec["direction"] in-place for absolute interventions.

    Binary variable (e.g. female=1): direction = "exact" — factual group is
    subjects whose value exactly equals the target.

    Continuous variable (e.g. bmi=35): no subject has the exact value, so we
    split on a threshold.  If target > median → "above" (factual = cond ≥ target);
    if target < median → "below" (factual = cond ≤ target).
    """
    if interv_spec["mode"] != "absolute" or "direction" in interv_spec:
        return
    node  = interv_spec["node"]
    value = interv_spec["value"]
    idx   = node_order.index(node)
    vals  = [float(demography[sid][idx]) for sid in test_files]
    if any(abs(v - value) < 1e-6 for v in vals):
        interv_spec["direction"] = "exact"
    else:
        interv_spec["direction"] = "above" if value > np.median(vals) else "below"


def build_groups(test_files: list, demography: dict, interv_spec: dict,
                 node_order: list) -> tuple:
    """
    Returns (factual_ids, cf_ids).

    Absolute intervention — binary (e.g. female=1):
      factual_ids = subjects where condition[node] == value  (already there)
      cf_ids      = subjects where condition[node] != value  (need intervention)

    Absolute intervention — continuous (e.g. bmi=35):
      direction="above": factual = cond ≥ value, cf = cond < value
      direction="below": factual = cond ≤ value, cf = cond > value
      Call _resolve_direction() before this function to set the direction.

    Relative intervention (e.g. age+=20):
      factual_ids = all subjects  (factual baseline for every patient)
      cf_ids      = all subjects
    """
    if interv_spec["mode"] == "relative":
        return list(test_files), list(test_files)

    node      = interv_spec["node"]
    value     = interv_spec["value"]
    idx       = node_order.index(node)
    direction = interv_spec.get("direction", "exact")

    factual_ids, cf_ids = [], []
    for sid in test_files:
        cond_val = float(demography[sid][idx])
        if direction == "above":
            (factual_ids if cond_val >= value else cf_ids).append(sid)
        elif direction == "below":
            (factual_ids if cond_val <= value else cf_ids).append(sid)
        else:  # exact (binary)
            (factual_ids if abs(cond_val - value) < 1e-6 else cf_ids).append(sid)

    return factual_ids, cf_ids


# ---------------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------------

def _print_summary(vols: dict, tag: str = ""):
    """Print mean ± std in ml for each group."""
    header = f"Summary{' — ' + tag if tag else ''}"
    print(f"\n{header}")
    for label, (_, volumes) in vols.items():
        arr    = np.array(volumes) * TO_ML
        median = np.median(arr)
        print(f"  {label:<55}  n={len(arr):4d}  "
              f"mean={arr.mean():.1f} ml  std={arr.std():.1f} ml  median={median:.1f} ml")


def _print_timeseries_summary(groups: dict, timesteps: list):
    """Print mean ± std in ml at the timepoint with highest variance (proxy for peak effect)."""
    print("\nSummary — time-series (mean ± std in ml across all timepoints)")
    for label, (_, vbt) in groups.items():
        all_vols = [v * TO_ML for vs in vbt.values() for v in vs]
        arr      = np.array(all_vols)
        print(f"  {label:<55}  overall mean={arr.mean():.1f} ml  std={arr.std():.1f} ml")


# ---------------------------------------------------------------------------
# Task: volume_distribution
# ---------------------------------------------------------------------------

def task_volume_distribution(args, specs, model, shape_codes, test_files, demography,
                              interv_spec, node_order, out_dir):
    _resolve_direction(interv_spec, test_files, demography, node_order)
    factual_ids, cf_ids = build_groups(test_files, demography, interv_spec, node_order)
    is_absolute = interv_spec["mode"] == "absolute"
    B           = args.vol_batch_size

    print(f"\nvolume_distribution  (retrieval_res={args.retrieval_res}, batch={B})")
    print(f"  Factual group: {len(factual_ids)}  |  CF group: {len(cf_ids)}")

    interv_str     = args.intervention
    factual_label  = _factual_label(interv_spec, node_order)
    cf_label       = _cf_label(interv_spec, node_order)
    baseline_label = _cf_baseline_label(interv_spec)

    vols: dict = {factual_label: ([], [])}
    if is_absolute:
        vols[baseline_label] = ([], [])
    vols[cf_label] = ([], [])

    def _shapes_conds(batch_ids):
        shapes = [shape_codes[s] for s in batch_ids]
        conds  = [_condition_tensor(demography, s, torch.device("cpu")) for s in batch_ids]
        return shapes, conds

    model.eval()

    # Factual-only pass (absolute: subjects already satisfy the target condition)
    if is_absolute:
        factual_list = list(factual_ids)
        for start in range(0, len(factual_list), B):
            batch         = factual_list[start:start + B]
            shapes, conds = _shapes_conds(batch)
            f_vols, _     = _batch_volumes(model, shapes, conds, None,
                                            args.retrieval_res, t=0)
            for sid, vf in zip(batch, f_vols):
                vols[factual_label][0].append(sid)
                vols[factual_label][1].append(vf)
            print(f"  [factual  {start + len(batch):4d}/{len(factual_list)}]")

    # CF pass — factual + counterfactual for subjects needing the intervention
    cf_list = list(cf_ids)
    for start in range(0, len(cf_list), B):
        batch         = cf_list[start:start + B]
        shapes, conds = _shapes_conds(batch)
        intervs       = [make_intervention_dict(interv_spec, c, node_order) for c in conds]
        f_vols, cf_vols = _batch_volumes(model, shapes, conds, intervs,
                                          args.retrieval_res, t=0)
        for sid, vf, vcf in zip(batch, f_vols, cf_vols):
            if not is_absolute:
                vols[factual_label][0].append(sid)
                vols[factual_label][1].append(vf)
            if is_absolute:
                vols[baseline_label][0].append(sid)
                vols[baseline_label][1].append(vf)
            vols[cf_label][0].append(sid)
            vols[cf_label][1].append(vcf)
        print(f"  [cf+base  {start + len(batch):4d}/{len(cf_list)}]")

    result = {
        "intervention": interv_str,
        **{
            label: {"label": label, "subjects": subj, "volumes": vvols}
            for label, (subj, vvols) in vols.items()
        },
    }
    tag = interv_str.replace("+=", "_plus_").replace("=", "_eq_")
    json_path = os.path.join(out_dir, f"volume_distribution_{tag}.json")
    with open(json_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"  Saved: {json_path}")
    _print_summary(vols, tag=interv_str)

    if getattr(args, "no_ply", False):
        print("  --no_ply set: skipping mesh save")
        return

    # ── Mesh generation (t=0, batched) ───────────────────────────────────────
    mesh_dir = os.path.join(out_dir, f"meshes_{tag}")
    print(f"\n  Saving meshes → {mesh_dir}")
    dev = model.device

    # Pre-compute all full codes (encoder runs once per subject)
    fct_sids, fct_codes = [], []
    cfb_sids, cfb_codes = [], []   # CF group — factual baseline
    cf_sids,  cf_codes  = [], []   # CF group — counterfactual

    with torch.no_grad():
        for sid in factual_ids:
            shape = shape_codes[sid].to(dev)
            cond  = _condition_tensor(demography, sid, dev)
            cc    = model.condition_encoder(cond.unsqueeze(0)).squeeze(0)
            fct_sids.append(sid)
            fct_codes.append(torch.cat([cc, shape]))

        for sid in cf_ids:
            shape  = shape_codes[sid].to(dev)
            cond   = _condition_tensor(demography, sid, dev)
            interv = make_intervention_dict(interv_spec, cond, node_order)
            cc     = model.condition_encoder(cond.unsqueeze(0)).squeeze(0)
            cf_cc  = model.condition_encoder.counterfactual_encode(
                cond.unsqueeze(0), interv).squeeze(0)
            cfb_sids.append(sid); cfb_codes.append(torch.cat([cc,    shape]))
            cf_sids.append(sid);  cf_codes.append(torch.cat([cf_cc, shape]))

    for sids, codes, fname in [
        (fct_sids, fct_codes, "mesh_factual.ply"),
        (cfb_sids, cfb_codes, "mesh_factual.ply"),
        (cf_sids,  cf_codes,  "mesh_cf.ply"),
    ]:
        for start in range(0, len(sids), B):
            b_sids  = sids[start:start + B]
            b_codes = codes[start:start + B]
            grids   = _sdf_grid_batch(model, b_codes, args.retrieval_res, t=0)
            for sid, grid in zip(b_sids, grids):
                _save_ply(grid, model.grid_extent, args.retrieval_res,
                          out_path=os.path.join(mesh_dir, sid, fname))
    print("  Done.")


# ---------------------------------------------------------------------------
# Task: volume_timeseries
# ---------------------------------------------------------------------------

def task_volume_timeseries(args, specs, model, shape_codes, test_files, demography,
                            interv_spec, node_order, out_dir):
    ds          = specs["data_specs"]
    timesteps   = list(range(ds["time_start"], ds["time_end"], ds["time_step"]))
    _resolve_direction(interv_spec, test_files, demography, node_order)
    factual_ids, cf_ids = build_groups(test_files, demography, interv_spec, node_order)
    is_absolute = interv_spec["mode"] == "absolute"
    B           = args.vol_batch_size

    print(f"\nvolume_timeseries  (retrieval_res={args.retrieval_res}, "
          f"batch={B}, {len(timesteps)} timepoints)")
    print(f"  Factual group: {len(factual_ids)}  |  CF group: {len(cf_ids)}")

    interv_str     = args.intervention
    factual_label  = _factual_label(interv_spec, node_order)
    cf_label       = _cf_label(interv_spec, node_order)
    baseline_label = _cf_baseline_label(interv_spec)

    groups: dict = {factual_label: ([], {str(t): [] for t in timesteps})}
    if is_absolute:
        groups[baseline_label] = ([], {str(t): [] for t in timesteps})
    groups[cf_label] = ([], {str(t): [] for t in timesteps})

    def _shapes_conds(batch_ids):
        shapes = [shape_codes[s] for s in batch_ids]
        conds  = [_condition_tensor(demography, s, torch.device("cpu")) for s in batch_ids]
        return shapes, conds

    model.eval()
    dev = model.device

    # Pre-compute full codes once — condition encoder runs once per subject,
    # not once per (subject × timepoint) like the old subjects-outer loop did.
    factual_list = list(factual_ids)
    cf_list      = list(cf_ids)

    for sid in factual_list:
        groups[factual_label][0].append(sid)
    for sid in cf_list:
        if is_absolute:
            groups[baseline_label][0].append(sid)
        groups[cf_label][0].append(sid)

    fct_codes, cfb_codes, cf_full_codes = [], [], []
    with torch.no_grad():
        if is_absolute:
            for sid in factual_list:
                shape = shape_codes[sid].to(dev)
                cond  = _condition_tensor(demography, sid, dev)
                cc    = model.condition_encoder(cond.unsqueeze(0)).squeeze(0)
                fct_codes.append(torch.cat([cc, shape]))

        for sid in cf_list:
            shape  = shape_codes[sid].to(dev)
            cond   = _condition_tensor(demography, sid, dev)
            interv = make_intervention_dict(interv_spec, cond, node_order)
            cc     = model.condition_encoder(cond.unsqueeze(0)).squeeze(0)
            cf_cc  = model.condition_encoder.counterfactual_encode(
                cond.unsqueeze(0), interv).squeeze(0)
            cfb_codes.append(torch.cat([cc,    shape]))
            cf_full_codes.append(torch.cat([cf_cc, shape]))

    # Timepoints outer, batched subjects inner — coord grid built once per timepoint.
    for t in timesteps:
        if is_absolute:
            for start in range(0, len(factual_list), B):
                b_sids  = factual_list[start:start + B]
                b_codes = fct_codes[start:start + B]
                grids   = _sdf_grid_batch(model, b_codes, args.retrieval_res, t)
                for vf in [compute_volume(g, model.grid_extent, args.retrieval_res)
                           for g in grids]:
                    groups[factual_label][1][str(t)].append(vf)

        for start in range(0, len(cf_list), B):
            b_sids    = cf_list[start:start + B]
            b_cfb     = cfb_codes[start:start + B]
            b_cf      = cf_full_codes[start:start + B]
            grids_f   = _sdf_grid_batch(model, b_cfb, args.retrieval_res, t)
            grids_cf  = _sdf_grid_batch(model, b_cf,  args.retrieval_res, t)
            for gf, gcf in zip(grids_f, grids_cf):
                vf  = compute_volume(gf,  model.grid_extent, args.retrieval_res)
                vcf = compute_volume(gcf, model.grid_extent, args.retrieval_res)
                if not is_absolute:
                    groups[factual_label][1][str(t)].append(vf)
                if is_absolute:
                    groups[baseline_label][1][str(t)].append(vf)
                groups[cf_label][1][str(t)].append(vcf)
        print(f"  t={t:3d}  done", flush=True)

    result = {
        "intervention": interv_str,
        "timesteps": timesteps,
        **{
            label: {"label": label, "subjects": subj, "volumes_by_time": vbt}
            for label, (subj, vbt) in groups.items()
        },
    }
    tag = interv_str.replace("+=", "_plus_").replace("=", "_eq_")
    json_path = os.path.join(out_dir, f"volume_timeseries_{tag}.json")
    with open(json_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"  Saved: {json_path}")
    _print_timeseries_summary(groups, timesteps)

    if getattr(args, "no_ply", False):
        print("  --no_ply set: skipping mesh save")
        return

    # ── Mesh generation (all timepoints, batched) ────────────────────────────
    mesh_dir = os.path.join(out_dir, f"meshes_{tag}")
    print(f"\n  Saving meshes → {mesh_dir}")
    dev = model.device

    # Pre-compute all full codes (encoder runs once per subject, not per timepoint)
    fct_sids, fct_codes = [], []
    cfb_sids, cfb_codes = [], []
    cf_sids,  cf_codes  = [], []

    with torch.no_grad():
        for sid in factual_ids:
            shape = shape_codes[sid].to(dev)
            cond  = _condition_tensor(demography, sid, dev)
            cc    = model.condition_encoder(cond.unsqueeze(0)).squeeze(0)
            fct_sids.append(sid)
            fct_codes.append(torch.cat([cc, shape]))

        for sid in cf_ids:
            shape  = shape_codes[sid].to(dev)
            cond   = _condition_tensor(demography, sid, dev)
            interv = make_intervention_dict(interv_spec, cond, node_order)
            cc     = model.condition_encoder(cond.unsqueeze(0)).squeeze(0)
            cf_cc  = model.condition_encoder.counterfactual_encode(
                cond.unsqueeze(0), interv).squeeze(0)
            cfb_sids.append(sid); cfb_codes.append(torch.cat([cc,    shape]))
            cf_sids.append(sid);  cf_codes.append(torch.cat([cf_cc, shape]))

    # Timepoints outer, batched subjects inner — mirrors test_scm.py structure
    for t in timesteps:
        for sids, codes, fname_tmpl in [
            (fct_sids, fct_codes, "mesh_factual_t{tt}.ply"),
            (cfb_sids, cfb_codes, "mesh_factual_t{tt}.ply"),
            (cf_sids,  cf_codes,  "mesh_cf_t{tt}.ply"),
        ]:
            tt = str(t).zfill(2)
            for start in range(0, len(sids), B):
                b_sids  = sids[start:start + B]
                b_codes = codes[start:start + B]
                grids   = _sdf_grid_batch(model, b_codes, args.retrieval_res, t)
                for sid, grid in zip(b_sids, grids):
                    _save_ply(grid, model.grid_extent, args.retrieval_res,
                              out_path=os.path.join(mesh_dir, sid, fname_tmpl.format(tt=tt)))
        print(f"  t={t:3d}  done", flush=True)
    print("  Done.")


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def _factual_label(interv_spec: dict, node_order: list) -> str:
    node = interv_spec["node"]
    if interv_spec["mode"] == "absolute":
        v   = interv_spec["value"]
        sym = {"above": f"≥{v:.4g}", "below": f"≤{v:.4g}"}.get(
              interv_spec.get("direction", "exact"), f"={v:.4g}")
        return f"{node}{sym} (true)"
    return "factual"


def _cf_baseline_label(interv_spec: dict) -> str:
    """Label for the CF group reconstructed factually (no intervention)."""
    node = interv_spec["node"]
    if interv_spec["mode"] == "absolute":
        v   = interv_spec["value"]
        sym = {"above": f"<{v:.4g}", "below": f">{v:.4g}"}.get(
              interv_spec.get("direction", "exact"), f"≠{v:.4g}")
        return f"{node}{sym} (true)"
    return "factual"


def _cf_label(interv_spec: dict, node_order: list) -> str:
    node = interv_spec["node"]
    if interv_spec["mode"] == "absolute":
        v      = interv_spec["value"]
        cf_sym = {"above": f"<{v:.4g}", "below": f">{v:.4g}"}.get(
                 interv_spec.get("direction", "exact"), f"≠{v:.4g}")
        return f"{node}{cf_sym} → do({node}={v:.4g})"
    return f"do({node}+={interv_spec['delta']:.4g})"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp_dir",      "-e", default="experiments/experiment_scm/")
    parser.add_argument("--resume",       "-r", default="last")
    parser.add_argument("--task",         "-t", required=True,
                        choices=["volume_distribution", "volume_timeseries"])
    parser.add_argument("--intervention", "-i", required=True,
                        help="e.g. 'female=1' or 'age+=20'")
    parser.add_argument("--cinema", action="store_true",
                        help="Load a CombinedModelSCMCinema checkpoint.")
    parser.add_argument("--baseline", action="store_true",
                        help="Load a CombinedModelMLP checkpoint (plain MLP condition encoder).")
    parser.add_argument("--retrieval_res", "-res", default=128, type=int,
                        help="Voxel grid resolution for volume computation (default 128).")
    parser.add_argument("--vol_batch_size", "-vb", default=16, type=int,
                        help="Subjects per volume batch (higher = faster, more VRAM).")
    parser.add_argument("--no_ply", action="store_true",
                        help="Skip saving PLY meshes (volumes-only).  Major speed-up for large sweeps.")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")

    specs     = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    ckpt_dir  = os.path.join(args.exp_dir, "checkpoints")
    if args.resume == "last":
        resume = os.path.join(ckpt_dir, "last.ckpt")
    else:
        resume = os.path.join(ckpt_dir, f"epoch={args.resume}.ckpt")

    interv_spec = parse_intervention(args.intervention)
    node_order  = specs["scm_node_order"]

    if interv_spec["mode"] == "absolute" and interv_spec["node"] not in node_order:
        raise ValueError(f"Node '{interv_spec['node']}' not in scm_node_order: {node_order}")

    if args.baseline:
        ModelClass = CombinedModelMLP
    elif args.cinema:
        ModelClass = CombinedModelSCMCinema
    else:
        ModelClass = CombinedModelSCM

    test_split = json.load(open(specs["TestSplit"]))
    key        = specs["split_dataset"]
    cls        = specs["split_class"]
    test_files = test_split[key][cls]
    demography = _load_demography(specs)

    seed = specs.get("seed", 42)
    torch.manual_seed(seed)

    # Load the trained model — frozen decoder, frozen SCM; no test-time optimisation here.
    # Shape latent codes come from sequence_completion_test (already optimised).
    model = ModelClass.load_from_checkpoint(resume)
    model = model.cuda().eval()

    condition_latent_size = specs["latent_specs"]["condition_latent_size"]
    shape_codes = _load_shape_codes(args.exp_dir, test_files, condition_latent_size)

    out_dir = os.path.join(args.exp_dir, "counterfactual_analysis")
    os.makedirs(out_dir, exist_ok=True)

    if args.task == "volume_distribution":
        task_volume_distribution(args, specs, model, shape_codes, test_files,
                                  demography, interv_spec, node_order, out_dir)
    elif args.task == "volume_timeseries":
        task_volume_timeseries(args, specs, model, shape_codes, test_files,
                                demography, interv_spec, node_order, out_dir)


if __name__ == "__main__":
    main()
