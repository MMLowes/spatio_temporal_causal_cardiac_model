"""Round-trip counterfactual experiment with shape-latent re-fit (zr → CF1 → zr2 → CF2).

For every GT male in the test split (factual female=0) that has an optimised
full-cycle shape latent (`zr`) in `latent_codes_full/`:

    1. obs   = factual conditions + zr  (already done; we only load zr from disk)
    2. CF1   = decode( do(female=1) on factual cond, zr )
    3. zr2   = argmin_z  Σ_t  || decoder( cf1_cond, z, xyz, t ) − CF1_SDF( xyz, t ) ||₁
              (test-time latent optimisation against CF1's own SDF samples)
    4. CF2   = decode( do(female=0) on cf1_obs   cond, zr2 )

Outputs (in `<exp_dir>/counterfactual_analysis_full/roundtrip_female_male/`):
    volume_distribution_roundtrip.json   # t=0  for obs / CF1 / CF2
    volume_timeseries_roundtrip.json     # 20 timepoints
    delta_vol_obs_cf2.json               # per-patient Δvol = CF2 − obs (ml)
    roundtrip_latents.npz                # zr / zr2 / cond latents (cache)
    surface_distances.csv                # per-subject Hausdorff / Chamfer (mm)
    surface_distances_summary.json       # mean / median / std / IQR per metric

Usage:
    python roundtrip_cf.py --exp_dir experiments/experiment_final    --task all
    python roundtrip_cf.py --exp_dir experiments/experiment_baseline --task all --baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import skimage.measure as sk
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import directed_hausdorff

# Reuse helpers from counterfactual_analysis.py
from counterfactual_analysis import (
    TO_ML,
    compute_volume,
    _condition_tensor,
    _load_demography,
    _sdf_grid_batch,
)
from models.causal.combined_model_mlp import CombinedModelMLP
from models.causal.combined_model_scm import CombinedModelSCM


# ─── helpers ────────────────────────────────────────────────────────────────
def _load_shape_codes(exp_dir: str, condition_latent_size: int) -> Dict[str, torch.Tensor]:
    latent_dir = os.path.join(exp_dir, "latent_codes_full")
    if not os.path.isdir(latent_dir):
        sys.exit(f"missing {latent_dir} — run sequence_completion test / optimise first")
    out: Dict[str, torch.Tensor] = {}
    for fname in sorted(os.listdir(latent_dir)):
        if not fname.endswith("_latent.npz"):
            continue
        sid  = fname.replace("_latent.npz", "")
        data = np.load(os.path.join(latent_dir, fname))
        code = torch.from_numpy(data["code"]).float()
        out[sid] = code[condition_latent_size:].contiguous()      # (shape_latent_size,)
    print(f"  loaded {len(out)} shape latents from {latent_dir}")
    return out


def _time_encoding(t: float, use_te: bool, dev: torch.device) -> torch.Tensor:
    if use_te:
        return torch.tensor([np.cos(2*np.pi*t/100), np.sin(2*np.pi*t/100)], dtype=torch.float32, device=dev)
    return torch.tensor([float(t)], dtype=torch.float32, device=dev)


def _decode_sdf_at_points(model, full_codes: torch.Tensor, xyz: torch.Tensor,
                          t: float, use_te: bool) -> torch.Tensor:
    """Vectorised decode for B subjects × N query points at time t.

    full_codes : (B, cond_dim + shape_dim)
    xyz        : (N, 3)
    Returns    : (B, N) SDF
    """
    B = full_codes.shape[0]
    N = xyz.shape[0]
    dev = full_codes.device
    t_enc = _time_encoding(t, use_te, dev)                                   # (te_dim,)
    coords = torch.cat([xyz, t_enc.unsqueeze(0).expand(N, -1)], dim=1)       # (N, 3+te_dim)

    # Tile: each subject's latent repeats N times; xyz repeats B times.
    code_rep   = full_codes.repeat_interleave(N, dim=0)                      # (B*N, latent_dim)
    coords_rep = coords.repeat(B, 1)                                         # (B*N, 3+te_dim)
    inp        = torch.cat([code_rep, coords_rep], dim=1)
    sdf        = model.sdf_model(inp).squeeze(-1)                            # (B*N,)
    return sdf.view(B, N)


def _round_trip_cond_natural(model, factual_obs_dict, is_baseline: bool, dev: torch.device,
                              node_order: list, intervention_node: str = "female"):
    """Return (cf1_obs_dict, cf2_obs_dict) — natural-unit values after do(female=1) then do(female=0).

    For the MLP baseline there is no SCM; CF1 obs = factual with female=1 overridden,
    CF2 obs = factual exactly.
    """
    B = next(iter(factual_obs_dict.values())).shape[0]
    if is_baseline:
        cf1_obs = {n: v.clone() for n, v in factual_obs_dict.items()}
        cf1_obs[intervention_node] = torch.ones(B, device=dev)
        cf2_obs = {n: v.clone() for n, v in factual_obs_dict.items()}        # ≡ factual
        return cf1_obs, cf2_obs
    scm = model.condition_encoder.scm
    cf1_obs = scm.counterfactual(factual_obs_dict,
                                 {intervention_node: torch.ones(B,  device=dev)})
    cf2_obs = scm.counterfactual(cf1_obs,
                                 {intervention_node: torch.zeros(B, device=dev)})
    return cf1_obs, cf2_obs


def _encode_obs(model, obs_dict, node_order, is_baseline: bool):
    """Stack natural-unit obs in node_order and run through the model's condition encoder."""
    c = torch.stack([obs_dict[n] for n in node_order], dim=1)                # (B, n_cond)
    if is_baseline:
        return model.condition_encoder.forward(c)
    return model.condition_encoder.forward(c)                                # same for SCM (c-projector path)


# ─── test-time latent optimisation against CF1 samples ──────────────────────
def _optimise_zr2(
    model,
    cf1_cond_latents: torch.Tensor,            # (B, cond_latent_size)  — frozen
    zr_init:          torch.Tensor,            # (B, shape_latent_size) — init
    timesteps:        List[int],
    n_samples_per_t:  int,
    n_epochs:         int,
    lr:               float,
    reg_lambda:       float,
    reg_warmup:       int,
    clamp_value:      float,
    grid_extent:      float,
    use_te:           bool,
) -> torch.Tensor:
    """Optimise a new shape latent zr2 to fit CF1's own decoded SDF at random query points.

    Each epoch resamples fresh xyz points to act like the standard training samples.
    """
    dev = cf1_cond_latents.device
    B   = cf1_cond_latents.shape[0]

    zr2 = zr_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([zr2], lr=lr)
    loss_l1 = torch.nn.L1Loss(reduction="mean")
    T = len(timesteps)

    for epoch in range(n_epochs):
        xyz = (torch.rand(n_samples_per_t, 3, device=dev) * 2 - 1) * grid_extent
        opt.zero_grad(set_to_none=True)

        # ── L1 term: per-timestep backward to avoid holding 20× autograd graphs ──
        epoch_l1 = 0.0
        for t in timesteps:
            with torch.no_grad():
                full_target = torch.cat([cf1_cond_latents, zr_init], dim=1)
                sdf_target  = _decode_sdf_at_points(model, full_target, xyz, t, use_te)
                sdf_target  = sdf_target.clamp(-clamp_value, clamp_value)
            full_pred = torch.cat([cf1_cond_latents, zr2], dim=1)
            sdf_pred  = _decode_sdf_at_points(model, full_pred, xyz, t, use_te)
            sdf_pred  = sdf_pred.clamp(-clamp_value, clamp_value)
            l1 = loss_l1(sdf_pred, sdf_target) / T            # so total grad is the mean over T
            l1.backward()
            epoch_l1 += l1.item()
            del sdf_pred, sdf_target, full_pred, full_target

        # ── Regularisation term — small graph, can do all-at-once ──
        reg_ramp = min(1.0, (epoch + 1) / max(1, reg_warmup))
        reg_loss = zr2.norm(dim=1).sum()
        (reg_lambda * reg_loss * reg_ramp).backward()

        opt.step()

        if (epoch + 1) % max(1, n_epochs // 10) == 0:
            print(f"    epoch {epoch+1:>4}/{n_epochs}   "
                  f"L1={epoch_l1*T/T:.5f}   "      # equiv to mean L1 across t
                  f"||zr2−zr||={ (zr2 - zr_init).norm(dim=1).mean().item():.4f}")

    return zr2.detach()


# ─── volume helpers ─────────────────────────────────────────────────────────
def _volumes_at_time(model, full_codes: List[torch.Tensor], t: int, retrieval_res: int, B: int):
    vols = []
    for start in range(0, len(full_codes), B):
        batch = full_codes[start:start + B]
        grids = _sdf_grid_batch(model, batch, retrieval_res, t)
        vols.extend(compute_volume(g, model.grid_extent, retrieval_res) for g in grids)
    return vols


def _print_summary(label: str, vols):
    arr = np.array(vols) * TO_ML
    print(f"  {label:<40}  n={len(arr):>3}   "
          f"mean={arr.mean():>6.2f} ml   std={arr.std(ddof=1):>5.2f}   median={np.median(arr):>6.2f}")


# ─── surface-distance helpers (Hausdorff / Chamfer) ─────────────────────────
def _surface_from_sdf(grid: np.ndarray, extent: float):
    """Marching cubes at SDF=0.  Returns Nx3 vertex array (no faces) in
    normalised units centred at zero, or None if the surface is empty."""
    if grid.min() >= 0 or grid.max() <= 0:
        return None
    res = grid.shape[0]
    voxel_size = (2 * extent) / (res - 1)
    verts, _, _, _ = sk.marching_cubes(grid.astype(np.float32), level=0.0,
                                       spacing=[voxel_size] * 3)
    return verts - extent


def _surface_metrics_mm(A: np.ndarray, B: np.ndarray, mm_per_unit: float):
    """Symmetric surface distances between point clouds A and B, in mm.

    Reports Hausdorff (max NN), 95th-percentile Hausdorff, mean/RMS bidirectional
    NN distance (= Chamfer-L1), and Chamfer-L2 (mean squared NN distance)."""
    if A is None or B is None or len(A) == 0 or len(B) == 0:
        return None
    h_ab = directed_hausdorff(A, B)[0]
    h_ba = directed_hausdorff(B, A)[0]
    hausdorff = max(h_ab, h_ba) * mm_per_unit

    tA, tB = cKDTree(A), cKDTree(B)
    d_ab, _ = tB.query(A, k=1)
    d_ba, _ = tA.query(B, k=1)
    d_ab_mm = d_ab * mm_per_unit
    d_ba_mm = d_ba * mm_per_unit
    all_d = np.concatenate([d_ab_mm, d_ba_mm])

    h95 = max(float(np.percentile(d_ab_mm, 95)),
              float(np.percentile(d_ba_mm, 95)))
    chamfer_l2 = 0.5 * (float((d_ab_mm ** 2).mean()) + float((d_ba_mm ** 2).mean()))

    return dict(hausdorff_mm=float(hausdorff),
                hausdorff95_mm=h95,
                mean_mm=float(all_d.mean()),
                rms_mm=float(np.sqrt((all_d ** 2).mean())),
                chamfer_l2_mm2=chamfer_l2,
                chamfer_l2_sqrt_mm=float(np.sqrt(chamfer_l2)))


def _sdf_grids_at_t0(model, full_codes, retrieval_res, batch=8):
    """Decode SDF grid per subject at t=0.  Returns list of (res, res, res) np arrays."""
    grids = []
    for start in range(0, len(full_codes), batch):
        g_list = _sdf_grid_batch(model, full_codes[start:start + batch],
                                  retrieval_res, t=0)
        grids.extend([t.numpy() for t in g_list])
    return grids


def _surface_distance_report(model, full_fac, full_cf2, male_ids,
                             retrieval_res, decode_batch, grid_extent, out_dir):
    """Decode SDF for factual + CF2 at t=0, run marching cubes, and compute
    surface-distance metrics per subject.  Writes CSV + summary JSON."""
    cfg = json.load(open("data/data_config.json"))
    mm_per_unit = 1.0 / (cfg["global_scale"] * cfg.get("scale_margin", 1.0))

    print("\nDecoding SDF grids at t=0 for surface-distance metrics …")
    g_fac = _sdf_grids_at_t0(model, full_fac, retrieval_res, decode_batch)
    g_cf2 = _sdf_grids_at_t0(model, full_cf2, retrieval_res, decode_batch)

    print("Marching cubes + surface metrics per subject …")
    metric_keys = ["hausdorff_mm", "hausdorff95_mm", "mean_mm", "rms_mm",
                   "chamfer_l2_mm2", "chamfer_l2_sqrt_mm"]
    rows = []
    for i, sid in enumerate(male_ids):
        A = _surface_from_sdf(g_fac[i], grid_extent)
        B = _surface_from_sdf(g_cf2[i], grid_extent)
        m = _surface_metrics_mm(A, B, mm_per_unit)
        rows.append(dict(sid=sid, **(m if m else {k: np.nan for k in metric_keys})))
        if (i + 1) % 10 == 0:
            done = rows[-10:]
            print(f"  {i+1}/{len(male_ids)}  "
                  f"Hausdorff(last10) median = "
                  f"{np.nanmedian([r['hausdorff_mm']  for r in done]):.2f} mm   "
                  f"H95 = {np.nanmedian([r['hausdorff95_mm'] for r in done]):.2f} mm")

    df = pd.DataFrame(rows)

    def _stats(col):
        return {"mean":   float(df[col].mean()),
                "median": float(df[col].median()),
                "std":    float(df[col].std(ddof=1)),
                "iqr":    [float(df[col].quantile(0.25)),
                           float(df[col].quantile(0.75))]}

    summary = {
        "n_subjects":         len(df),
        "hausdorff_mm":       _stats("hausdorff_mm"),
        "hausdorff95_mm":     _stats("hausdorff95_mm"),
        "mean_surf_mm":       _stats("mean_mm"),
        "rms_surf_mm":        _stats("rms_mm"),
        "chamfer_l2_mm2":     _stats("chamfer_l2_mm2"),
        "chamfer_l2_sqrt_mm": _stats("chamfer_l2_sqrt_mm"),
    }

    df.to_csv(os.path.join(out_dir, "surface_distances.csv"), index=False)
    with open(os.path.join(out_dir, "surface_distances_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n== surface-distance summary ==")
    print(json.dumps(summary, indent=2))
    print(f"saved {out_dir}/surface_distances{{.csv,_summary.json}}")


# ─── main ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp_dir", "-e", required=True)
    parser.add_argument("--resume",  "-r", default="last")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--task", choices=["volume_distribution", "volume_timeseries",
                                            "hausdorff", "all"], default="all")
    parser.add_argument("--retrieval_res",   "-res", default=128, type=int)
    parser.add_argument("--vol_batch_size",  "-vb",  default=16, type=int)
    parser.add_argument("--opt_batch_size",  default=16, type=int,
                        help="Subjects per zr2 optimisation batch.")
    parser.add_argument("--opt_epochs",      default=400, type=int)
    parser.add_argument("--opt_lr",          default=5e-3, type=float)
    parser.add_argument("--opt_samples",     default=2000, type=int,
                        help="Random query points per timestep per epoch.")
    parser.add_argument("--decode_batch_size", default=8, type=int,
                        help="Subjects per SDF-grid decode batch for Hausdorff.")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")

    specs    = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    ckpt_dir = os.path.join(args.exp_dir, "checkpoints")
    resume   = (os.path.join(ckpt_dir, "last.ckpt") if args.resume == "last"
                else os.path.join(ckpt_dir, f"epoch={args.resume}.ckpt"))

    ModelClass = CombinedModelMLP if args.baseline else CombinedModelSCM
    print(f"Loading {ModelClass.__name__} from {resume}")
    model = ModelClass.load_from_checkpoint(resume).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cls          = specs["latent_specs"]["condition_latent_size"]
    shape_codes  = _load_shape_codes(args.exp_dir, cls)
    demography   = _load_demography(specs)
    test_split   = json.load(open(specs["TestSplit"]))
    test_ids     = test_split[specs["split_dataset"]][specs["split_class"]]
    node_order   = specs["scm_node_order"]
    female_idx   = node_order.index("female")
    use_te       = specs["data_specs"].get("time_encoding", True)
    clamp_value  = specs["latent_specs"]["clamp_value"]
    reg_lambda   = specs["latent_specs"]["CodeRegularizationLambda"]
    reg_warmup   = specs["optimizer_specs"]["reg_warmup_epochs"]
    grid_extent  = specs["reconstruction_specs"]["grid_extent"]
    timesteps    = list(range(specs["data_specs"]["time_start"],
                              specs["data_specs"]["time_end"],
                              specs["data_specs"]["time_step"]))

    dev = next(model.parameters()).device

    # Filter to GT males
    male_ids = [sid for sid in test_ids
                if sid in shape_codes
                and float(demography[sid][female_idx].item()) < 0.5]
    print(f"Selected {len(male_ids)} GT males with optimised latents")

    # ── Stack factual data ──────────────────────────────────────────────────
    factual_cond_batched = torch.stack([demography[sid] for sid in male_ids]).to(dev)      # (n, n_cond)
    zr_batched           = torch.stack([shape_codes[sid] for sid in male_ids]).to(dev)     # (n, shape_dim)

    # Factual obs as dict-of-tensors (one per node, length n)
    factual_obs = {n: factual_cond_batched[:, i] for i, n in enumerate(node_order)}

    # ── Factual condition latent ────────────────────────────────────────────
    with torch.no_grad():
        fac_cc = model.condition_encoder(factual_cond_batched)                              # (n, cond_latent)
    full_fac = [torch.cat([fac_cc[i], zr_batched[i]]) for i in range(len(male_ids))]

    # ── CF1: condition latent under do(female=1) ────────────────────────────
    print("\nBuilding CF1 condition latents …")
    with torch.no_grad():
        cf1_cc = model.condition_encoder.counterfactual_encode(
            factual_cond_batched, {"female": 1.0})                                          # (n, cond_latent)
    full_cf1 = [torch.cat([cf1_cc[i], zr_batched[i]]) for i in range(len(male_ids))]

    # ── Re-fit shape latent zr2 from CF1's own decoded SDF ──────────────────
    print(f"\nFitting zr2 against CF1's decoded SDF — "
          f"{args.opt_epochs} epochs × {args.opt_samples} pts × {len(timesteps)} t  …")
    zr2_pieces = []
    for start in range(0, len(male_ids), args.opt_batch_size):
        sub = slice(start, start + args.opt_batch_size)
        print(f"  ── subjects {start}–{start + (sub.stop - sub.start) - 1} ──")
        zr2_chunk = _optimise_zr2(
            model,
            cf1_cond_latents = cf1_cc[sub],
            zr_init          = zr_batched[sub],
            timesteps        = timesteps,
            n_samples_per_t  = args.opt_samples,
            n_epochs         = args.opt_epochs,
            lr               = args.opt_lr,
            reg_lambda       = reg_lambda,
            reg_warmup       = reg_warmup,
            clamp_value      = clamp_value,
            grid_extent      = grid_extent,
            use_te           = use_te,
        )
        zr2_pieces.append(zr2_chunk)
    zr2_batched = torch.cat(zr2_pieces, dim=0)                                              # (n, shape_dim)

    diff_norm = (zr2_batched - zr_batched).norm(dim=1)
    print(f"  ||zr2 − zr||  mean={diff_norm.mean().item():.4f}  "
          f"median={diff_norm.median().item():.4f}  max={diff_norm.max().item():.4f}")

    # ── CF2: re-abduct from CF1 obs, do(female=0), decode with zr2 ──────────
    print("\nBuilding CF2 condition latents (re-abduct from CF1, do(female=0)) …")
    with torch.no_grad():
        cf1_obs, cf2_obs = _round_trip_cond_natural(model, factual_obs, args.baseline, dev, node_order)
        cf2_cc = _encode_obs(model, cf2_obs, node_order, args.baseline)                     # (n, cond_latent)
    full_cf2 = [torch.cat([cf2_cc[i], zr2_batched[i]]) for i in range(len(male_ids))]

    # ── Output paths ────────────────────────────────────────────────────────
    out_dir = os.path.join(args.exp_dir, "counterfactual_analysis_full", "roundtrip_female_male")
    os.makedirs(out_dir, exist_ok=True)

    # Persist zr2 + factual cond + cf2 cond so shape-level analyses
    # (Hausdorff, Chamfer, mesh renders, …) can skip the expensive zr2 refit.
    np.savez(
        os.path.join(out_dir, "roundtrip_latents.npz"),
        subjects=np.array(male_ids),
        zr =zr_batched.detach().cpu().numpy(),
        zr2=zr2_batched.detach().cpu().numpy(),
        fac_cond_latent=fac_cc.detach().cpu().numpy(),
        cf1_cond_latent=cf1_cc.detach().cpu().numpy(),
        cf2_cond_latent=cf2_cc.detach().cpu().numpy(),
    )
    print(f"  saved roundtrip latents to {out_dir}/roundtrip_latents.npz")

    # ── volume_distribution (t=0) ───────────────────────────────────────────
    if args.task in ("volume_distribution", "all"):
        t = 0
        print(f"\n[t={t}] computing volumes for obs / CF1 / CF2 …")
        v_fac = _volumes_at_time(model, full_fac, t, args.retrieval_res, args.vol_batch_size)
        v_cf1 = _volumes_at_time(model, full_cf1, t, args.retrieval_res, args.vol_batch_size)
        v_cf2 = _volumes_at_time(model, full_cf2, t, args.retrieval_res, args.vol_batch_size)

        result = {
            "experiment": os.path.basename(os.path.normpath(args.exp_dir)),
            "baseline":   args.baseline,
            "n_subjects": len(male_ids),
            "opt_epochs": args.opt_epochs, "opt_samples_per_t": args.opt_samples,
            "groups": {
                "obs (male)":                       {"subjects": male_ids, "volumes": v_fac},
                "CF1: do(female=1) on obs":         {"subjects": male_ids, "volumes": v_cf1},
                "CF2: zr2 + do(female=0) on CF1":   {"subjects": male_ids, "volumes": v_cf2},
            },
        }
        with open(os.path.join(out_dir, "volume_distribution_roundtrip.json"), "w") as fh:
            json.dump(result, fh, indent=2)

        # Per-patient Δvol = CF2 − obs
        delta_ml = (np.array(v_cf2) - np.array(v_fac)) * TO_ML
        delta = {"experiment": os.path.basename(os.path.normpath(args.exp_dir)),
                 "subjects": male_ids,
                 "delta_vol_cf2_minus_obs_ml": delta_ml.tolist(),
                 "summary": {"mean": float(delta_ml.mean()),
                             "std":  float(delta_ml.std(ddof=1)),
                             "median": float(np.median(delta_ml)),
                             "abs_median": float(np.median(np.abs(delta_ml)))}}
        with open(os.path.join(out_dir, "delta_vol_obs_cf2.json"), "w") as fh:
            json.dump(delta, fh, indent=2)

        print("\nSummary at t=0:")
        _print_summary("obs (male)",                       v_fac)
        _print_summary("CF1: do(female=1)",                v_cf1)
        _print_summary("CF2: zr2 + do(female=0) on CF1",   v_cf2)
        print(f"  Δvol (CF2 − obs):  mean={delta_ml.mean():+.3f} ml   "
              f"median={np.median(delta_ml):+.3f}   "
              f"abs median={np.median(np.abs(delta_ml)):.3f}")

    # ── volume_timeseries ───────────────────────────────────────────────────
    if args.task in ("volume_timeseries", "all"):
        print(f"\n[volume_timeseries] {len(timesteps)} timesteps …")
        vbt = {"obs": {str(t): [] for t in timesteps},
               "cf1": {str(t): [] for t in timesteps},
               "cf2": {str(t): [] for t in timesteps}}
        for t in timesteps:
            vbt["obs"][str(t)] = _volumes_at_time(model, full_fac, t, args.retrieval_res, args.vol_batch_size)
            vbt["cf1"][str(t)] = _volumes_at_time(model, full_cf1, t, args.retrieval_res, args.vol_batch_size)
            vbt["cf2"][str(t)] = _volumes_at_time(model, full_cf2, t, args.retrieval_res, args.vol_batch_size)
            print(f"  t={t:>3}  done")

        result = {
            "experiment": os.path.basename(os.path.normpath(args.exp_dir)),
            "baseline":   args.baseline,
            "n_subjects": len(male_ids),
            "timesteps":  timesteps,
            "groups": {
                "obs (male)":                       {"subjects": male_ids, "volumes_by_time": vbt["obs"]},
                "CF1: do(female=1) on obs":         {"subjects": male_ids, "volumes_by_time": vbt["cf1"]},
                "CF2: zr2 + do(female=0) on CF1":   {"subjects": male_ids, "volumes_by_time": vbt["cf2"]},
            },
        }
        with open(os.path.join(out_dir, "volume_timeseries_roundtrip.json"), "w") as fh:
            json.dump(result, fh, indent=2)

    # ── Surface distances (Hausdorff / Chamfer) at t=0 ─────────────────────
    if args.task in ("hausdorff", "all"):
        _surface_distance_report(
            model, full_fac, full_cf2, male_ids,
            retrieval_res=args.retrieval_res,
            decode_batch=args.decode_batch_size,
            grid_extent=grid_extent,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()
