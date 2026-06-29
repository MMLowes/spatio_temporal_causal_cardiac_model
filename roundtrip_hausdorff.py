"""Round-trip male → female → male with surface-distance metrics.

Runs the same pipeline as `roundtrip_cf.py` (obs → CF1 = do(female=1) →
re-fit shape latent zr2 on CF1's decoded SDF → CF2 = do(female=0)
re-abducted from CF1) but reports geometric fidelity rather than volume.

If `<exp>/counterfactual_analysis_full/roundtrip_female_male/roundtrip_latents.npz`
exists (saved by `roundtrip_cf.py`), zr2 + cf2_cond_latent are loaded from
disk and the expensive optimisation is skipped.  Otherwise the optimisation
runs in-process before the metrics are computed.

Metrics reported per subject (in mm):
  • Symmetric Hausdorff distance
  • 95th-percentile Hausdorff (outlier-robust)
  • Mean / RMS bidirectional nearest-neighbour distance (Chamfer-L1)
  • Chamfer-L2 (mean squared NN distance, mm²) and its square root

Usage:
  python roundtrip_hausdorff.py --exp_dir experiments/experiment_final/
  python roundtrip_hausdorff.py --exp_dir experiments/experiment_baseline/ --baseline
"""
import argparse, os, json
import numpy as np
import torch
import skimage.measure as sk
from scipy.spatial import cKDTree
from scipy.spatial.distance import directed_hausdorff

from roundtrip_cf import (
    _round_trip_cond_natural, _encode_obs, _optimise_zr2,
    _load_shape_codes, _load_demography,
)
from counterfactual_analysis import _sdf_grid_batch
from models.causal.combined_model_scm import CombinedModelSCM
from models.causal.combined_model_mlp import CombinedModelMLP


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
    """Symmetric surface distances between two point clouds A and B, in mm.

    Reports:
      hausdorff_mm        : symmetric max nearest-neighbour distance
      hausdorff95_mm      : symmetric 95th-percentile NN distance (outlier-robust)
      mean_mm             : bidirectional mean NN distance (= Chamfer-L1)
      rms_mm              : bidirectional RMS NN distance
      chamfer_l2_mm2      : (mean_a NN²(a,B) + mean_b NN²(b,A)) / 2  in mm²
      chamfer_l2_sqrt_mm  : sqrt of above, expressed in mm
    """
    if A is None or B is None or len(A) == 0 or len(B) == 0:
        return None
    h_ab = directed_hausdorff(A, B)[0]
    h_ba = directed_hausdorff(B, A)[0]
    hausdorff = max(h_ab, h_ba) * mm_per_unit

    tA, tB = cKDTree(A), cKDTree(B)
    d_ab, _ = tB.query(A, k=1)        # for every a in A: dist to nearest b in B
    d_ba, _ = tA.query(B, k=1)
    d_ab_mm = d_ab * mm_per_unit
    d_ba_mm = d_ba * mm_per_unit
    all_d   = np.concatenate([d_ab_mm, d_ba_mm])

    # 95th-percentile NN distance, symmetric (max of the two directions)
    h95 = max(float(np.percentile(d_ab_mm, 95)),
              float(np.percentile(d_ba_mm, 95)))

    # Chamfer-L2: mean squared NN distance, symmetric average of the two directions
    chamfer_l2 = 0.5 * (float((d_ab_mm ** 2).mean()) + float((d_ba_mm ** 2).mean()))

    return dict(hausdorff_mm=float(hausdorff),
                hausdorff95_mm=h95,
                mean_mm=float(all_d.mean()),
                rms_mm=float(np.sqrt((all_d ** 2).mean())),
                chamfer_l2_mm2=chamfer_l2,
                chamfer_l2_sqrt_mm=float(np.sqrt(chamfer_l2)))


def _sdf_grids_at_t0(model, full_codes, retrieval_res, batch=8):
    """Decode SDF grid per subject at t=0; returns list of (res, res, res) np arrays.
    `_sdf_grid_batch` already returns a list of CPU tensors."""
    grids = []
    for start in range(0, len(full_codes), batch):
        chunk_codes = full_codes[start:start + batch]
        g_list = _sdf_grid_batch(model, chunk_codes, retrieval_res, t=0)
        grids.extend([t.numpy() for t in g_list])
    return grids


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exp_dir', '-e', required=True)
    p.add_argument('--resume',  '-r', default='last')
    p.add_argument('--baseline', action='store_true')
    p.add_argument('--retrieval_res',  '-res', default=128, type=int)
    p.add_argument('--opt_batch_size', default=12, type=int)
    p.add_argument('--opt_epochs',     default=400, type=int)
    p.add_argument('--opt_lr',         default=5e-3, type=float)
    p.add_argument('--opt_samples',    default=2000, type=int)
    p.add_argument('--decode_batch_size', default=8, type=int)
    args = p.parse_args()

    torch.set_float32_matmul_precision('high')

    cfg         = json.load(open('data/data_config.json'))
    align_scale = cfg['global_scale'] * cfg['scale_margin']
    MM_PER_UNIT = 1.0 / align_scale

    specs    = json.load(open(os.path.join(args.exp_dir, 'specs.json')))
    ckpt_dir = os.path.join(args.exp_dir, 'checkpoints')
    resume   = (os.path.join(ckpt_dir, 'last.ckpt') if args.resume == 'last'
                else os.path.join(ckpt_dir, f'epoch={args.resume}.ckpt'))

    ModelClass = CombinedModelMLP if args.baseline else CombinedModelSCM
    print(f'Loading {ModelClass.__name__} from {resume}')
    model = ModelClass.load_from_checkpoint(resume).cuda().eval()
    for pa in model.parameters(): pa.requires_grad_(False)

    cls         = specs['latent_specs']['condition_latent_size']
    shape_codes = _load_shape_codes(args.exp_dir, cls)
    demography  = _load_demography(specs)
    test_split  = json.load(open(specs['TestSplit']))
    test_ids    = test_split[specs['split_dataset']][specs['split_class']]
    node_order  = specs['scm_node_order']
    female_idx  = node_order.index('female')
    use_te      = specs['data_specs'].get('time_encoding', True)
    clamp_value = specs['latent_specs']['clamp_value']
    reg_lambda  = specs['latent_specs']['CodeRegularizationLambda']
    reg_warmup  = specs['optimizer_specs']['reg_warmup_epochs']
    grid_extent = specs['reconstruction_specs']['grid_extent']
    timesteps   = list(range(specs['data_specs']['time_start'],
                              specs['data_specs']['time_end'],
                              specs['data_specs']['time_step']))
    dev = next(model.parameters()).device

    male_ids = [sid for sid in test_ids
                if sid in shape_codes
                and float(demography[sid][female_idx].item()) < 0.5]
    print(f'Selected {len(male_ids)} GT males with optimised latents')

    fac_cond = torch.stack([demography[sid] for sid in male_ids]).to(dev)
    zr       = torch.stack([shape_codes[sid]  for sid in male_ids]).to(dev)
    fac_obs  = {n: fac_cond[:, i] for i, n in enumerate(node_order)}

    with torch.no_grad():
        fac_cc = model.condition_encoder(fac_cond)
    full_fac = [torch.cat([fac_cc[i], zr[i]]) for i in range(len(male_ids))]

    # ── Try to load cached zr2 + cf2_cond from a previous roundtrip_cf.py run ──
    cache_path = os.path.join(args.exp_dir, 'counterfactual_analysis_full',
                              'roundtrip_female_male', 'roundtrip_latents.npz')
    if os.path.exists(cache_path):
        print(f'Loading cached roundtrip latents from {cache_path}')
        ck = np.load(cache_path, allow_pickle=True)
        cached_ids = list(ck['subjects'])
        assert cached_ids == male_ids, (
            f'Cached subject order does not match current run: cached n={len(cached_ids)}, '
            f'current n={len(male_ids)}.  Re-run roundtrip_cf.py to regenerate.'
        )
        zr2    = torch.from_numpy(ck['zr2']).float().to(dev)
        cf2_cc = torch.from_numpy(ck['cf2_cond_latent']).float().to(dev)
    else:
        with torch.no_grad():
            cf1_cc = model.condition_encoder.counterfactual_encode(
                fac_cond, {'female': 1.0})
        print(f'No cached zr2 — fitting from CF1 decoded SDF '
              f'({args.opt_epochs} epochs × {args.opt_samples} pts × {len(timesteps)} t)')
        zr2_pieces = []
        for start in range(0, len(male_ids), args.opt_batch_size):
            sub = slice(start, start + args.opt_batch_size)
            print(f'  subjects {start}–{start + (sub.stop - sub.start) - 1}')
            zr2_pieces.append(_optimise_zr2(
                model,
                cf1_cond_latents=cf1_cc[sub], zr_init=zr[sub], timesteps=timesteps,
                n_samples_per_t=args.opt_samples, n_epochs=args.opt_epochs,
                lr=args.opt_lr, reg_lambda=reg_lambda, reg_warmup=reg_warmup,
                clamp_value=clamp_value, grid_extent=grid_extent, use_te=use_te,
            ))
        zr2 = torch.cat(zr2_pieces, dim=0)
        with torch.no_grad():
            _, cf2_obs = _round_trip_cond_natural(model, fac_obs, args.baseline, dev, node_order)
            cf2_cc     = _encode_obs(model, cf2_obs, node_order, args.baseline)

    full_cf2 = [torch.cat([cf2_cc[i], zr2[i]]) for i in range(len(male_ids))]

    # ── Decode SDF grids at t=0 ────────────────────────────────────────────
    print('\nDecoding SDF grids at t=0 (factual + CF2) ...')
    g_fac = _sdf_grids_at_t0(model, full_fac, args.retrieval_res, args.decode_batch_size)
    g_cf2 = _sdf_grids_at_t0(model, full_cf2, args.retrieval_res, args.decode_batch_size)

    # ── Marching cubes + surface metrics per subject ───────────────────────
    print('Marching cubes + surface metrics per subject ...')
    METRIC_KEYS = ['hausdorff_mm', 'hausdorff95_mm', 'mean_mm', 'rms_mm',
                   'chamfer_l2_mm2', 'chamfer_l2_sqrt_mm']
    rows = []
    for i, sid in enumerate(male_ids):
        A = _surface_from_sdf(g_fac[i], grid_extent)
        B = _surface_from_sdf(g_cf2[i], grid_extent)
        m = _surface_metrics_mm(A, B, MM_PER_UNIT)
        if m is None:
            rows.append(dict(sid=sid, **{k: np.nan for k in METRIC_KEYS}))
        else:
            rows.append(dict(sid=sid, **m))
        if (i + 1) % 10 == 0:
            done = rows[-10:]
            print(f'  {i+1}/{len(male_ids)}  Hausdorff(last10) median = '
                  f'{np.nanmedian([r["hausdorff_mm"] for r in done]):.2f} mm   '
                  f'H95 = {np.nanmedian([r["hausdorff95_mm"] for r in done]):.2f} mm')

    # ── Summarise + save ───────────────────────────────────────────────────
    import pandas as pd
    df = pd.DataFrame(rows)
    def stats_block(col):
        return {'mean':   float(df[col].mean()),
                'median': float(df[col].median()),
                'std':    float(df[col].std(ddof=1)),
                'iqr':    [float(df[col].quantile(0.25)),
                           float(df[col].quantile(0.75))]}
    summary = {
        'experiment': os.path.basename(os.path.normpath(args.exp_dir)),
        'baseline':   args.baseline,
        'n_subjects': len(df),
        'hausdorff_mm':       stats_block('hausdorff_mm'),
        'hausdorff95_mm':     stats_block('hausdorff95_mm'),
        'mean_surf_mm':       stats_block('mean_mm'),
        'rms_surf_mm':        stats_block('rms_mm'),
        'chamfer_l2_mm2':     stats_block('chamfer_l2_mm2'),
        'chamfer_l2_sqrt_mm': stats_block('chamfer_l2_sqrt_mm'),
    }
    out_dir = os.path.join(args.exp_dir, 'counterfactual_analysis_full', 'roundtrip_female_male')
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'surface_distances.csv'), index=False)
    with open(os.path.join(out_dir, 'surface_distances_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print('\n== summary ==')
    print(json.dumps(summary, indent=2))
    print(f"\nsaved {out_dir}/surface_distances{{.csv,_summary.json}}")


if __name__ == '__main__':
    main()
