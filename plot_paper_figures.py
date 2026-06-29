"""Generate the paper figures and tables from pre-computed CF outputs.

Inputs (consumed):
  --exp_dir       experiments/experiment_final/        (SCM)
  --baseline_dir  experiments/experiment_baseline/     (MLP comparator)

  Each must contain counterfactual_analysis_full/ with:
    volume_distribution_female_eq_1.json
    volume_timeseries_female_eq_1.json
    volume_distribution_age_eq_{40,50,60,70,80}.json
    volume_timeseries_age_eq_{40,50,60,70,80}.json

  Ground-truth meshes are read from
    /data/DTU-CFA-2-V2/LALAAPV/aligned_mesh/<sid>_<tt>.vtk

  Volume scaling (`TO_ML`) is derived from data/data_config.json — never hard-coded.

Outputs (produced under --out_dir):
  fig1_female.pdf / .png       two-panel: violin of do(female=1) at t=0  +
                               mean trajectory ±95 % CI over the cardiac cycle
  fig2_age.pdf   / .png       two-panel: LA volume + fractional change vs
                               intervened age (40–80 y) with GT ±5 y window
  table1_female_t0.csv / .tex  do(female=1) distributions at t=0
                               (n / mean / std / median / range)
  table2_age.csv  / .tex       pooled age dose-response
                               (Vol Baseline / SCM / GT, FC Baseline / SCM / GT)

Usage:
  python plot_paper_figures.py \
      --exp_dir experiments/experiment_final/ \
      --baseline_dir experiments/experiment_baseline/ \
      --out_dir figures/
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vtk


AGE_VALUES = [40, 50, 60, 70, 80]
ALL_TT     = [str(t).zfill(2) for t in range(0, 100, 5)]
ALIGN_BASE = '/data/DTU-CFA-2-V2/LALAAPV/aligned_mesh/'

COLORS = {
    'gt_high':  '#4C72B0',
    'gt_low':   '#DD8452',
    'scm':      '#55A868',
    'baseline': '#C44E52',
}

PAPER_RC = {
    'font.family': 'serif', 'mathtext.fontset': 'cm',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
}


# ─────────────────────────────────────────────────────────────────────────────
# Loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def to_ml_factor() -> float:
    """LA-volume conversion factor — never hard-code."""
    cfg = json.load(open('data/data_config.json'))
    align_scale = cfg['global_scale'] * cfg.get('scale_margin', 1.0)
    return (1.0 / align_scale) ** 3 / 1000.0


def mesh_volume_ml(path: str, to_ml: float) -> float:
    r = vtk.vtkPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    mp = vtk.vtkMassProperties()
    mp.SetInputData(r.GetOutput())
    mp.Update()
    return mp.GetVolume() * to_ml


def load_gt(exp_dir: str, to_ml: float):
    """Load GT VTK meshes for every test subject across the 20 cycle phases.

    Returns a dict of arrays (gt_age, gt_sex, gt_vol_t0, gt_ef) and the
    per-timepoint trajectory dicts (gt_ts_female / gt_ts_male)."""
    specs = json.load(open(os.path.join(exp_dir, 'specs.json')))
    test_files = json.load(open(specs['TestSplit']))[specs['split_dataset']][specs['split_class']]
    df_demo    = pd.read_csv(specs['demography_csv']).set_index(specs['subject_id_col'])
    cmap       = specs.get('column_mapping', {})
    female_col = cmap.get('female', 'female')
    age_col    = cmap.get('age',    'age')

    gt_age, gt_sex, gt_vol_t0, gt_ef = [], [], [], []
    gt_ts_female = {int(tt): [] for tt in ALL_TT}
    gt_ts_male   = {int(tt): [] for tt in ALL_TT}
    gt_female_t0, gt_male_t0 = [], []

    for sid in test_files:
        try:
            age = float(df_demo.loc[sid, age_col])
            sx  = 'female' if float(df_demo.loc[sid, female_col]) > 0.5 else 'male'
        except (KeyError, ValueError, TypeError):
            continue
        vols = {}
        for tt in ALL_TT:
            p = os.path.join(ALIGN_BASE, f'{sid}_{tt}.vtk')
            if not os.path.exists(p):
                vols = {}
                break
            vols[int(tt)] = mesh_volume_ml(p, to_ml)
        if len(vols) != len(ALL_TT):
            continue
        gt_age.append(age); gt_sex.append(sx)
        gt_vol_t0.append(vols[0])
        edv, esv = max(vols.values()), min(vols.values())
        gt_ef.append((edv - esv) / edv * 100 if edv > 0 else np.nan)
        for tt, v in vols.items():
            (gt_ts_female if sx == 'female' else gt_ts_male)[tt].append(v)
        (gt_female_t0 if sx == 'female' else gt_male_t0).append(vols[0])

    return dict(
        age=np.array(gt_age),
        sex=np.array(gt_sex),
        vol_t0=np.array(gt_vol_t0),
        ef=np.array(gt_ef),
        female_t0=np.array(gt_female_t0),
        male_t0=np.array(gt_male_t0),
        ts_female=gt_ts_female,
        ts_male=gt_ts_male,
    )


def load_cf_dist(exp: str, tag: str, to_ml: float) -> np.ndarray:
    p  = os.path.join(exp, 'counterfactual_analysis_full', f'volume_distribution_{tag}.json')
    d  = json.load(open(p))
    cf = d[list(k for k in d if k != 'intervention')[-1]]
    return np.array([v * to_ml for v in cf['volumes']])


def load_cf_ts(exp: str, tag: str, to_ml: float):
    p  = os.path.join(exp, 'counterfactual_analysis_full', f'volume_timeseries_{tag}.json')
    d  = json.load(open(p))
    cf = d[list(k for k in d if k not in ('intervention', 'timesteps'))[-1]]
    tps = sorted(int(t) for t in d['timesteps'])
    vbt = {t: np.array([v * to_ml for v in cf['volumes_by_time'][str(t)]]) for t in tps}
    return tps, vbt


def ef_from_vbt(vbt: dict) -> np.ndarray:
    """Per-subject fractional change (EDV − ESV) / EDV × 100."""
    tps_local = sorted(vbt.keys())
    n = len(vbt[tps_local[0]])
    out = []
    for i in range(n):
        v = [vbt[t][i] for t in tps_local]
        edv, esv = max(v), min(v)
        out.append((edv - esv) / edv * 100 if edv > 0 else np.nan)
    return np.array(out)


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def figure_1(exp_dir: str, baseline_dir: str, gt: dict, to_ml: float, out_dir: str):
    print('Figure 1: do(female=1) ...')
    cf_scm     = load_cf_dist(exp_dir,      'female_eq_1', to_ml)
    cf_base    = load_cf_dist(baseline_dir, 'female_eq_1', to_ml)
    tps, ts_scm  = load_cf_ts(exp_dir,      'female_eq_1', to_ml)
    _,   ts_base = load_cf_ts(baseline_dir, 'female_eq_1', to_ml)

    groups = {
        'Female':      gt['female_t0'],
        'Male':        gt['male_t0'],
        'Baseline CF': cf_base,
        'SCM CF':      cf_scm,
    }
    group_colors = [COLORS['gt_high'], COLORS['gt_low'],
                    COLORS['baseline'], COLORS['scm']]

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))

        # (a) Violin distribution at t=0
        ax = axes[0]
        pos = np.arange(len(groups))
        vp = ax.violinplot(list(groups.values()), positions=pos,
                           showmeans=True, showmedians=False,
                           showextrema=False, widths=0.85)
        for body, color in zip(vp['bodies'], group_colors):
            body.set_facecolor(color); body.set_alpha(0.55)
            body.set_edgecolor('black'); body.set_linewidth(0.4)
        vp['cmeans'].set_color('black')
        vp['cmeans'].set_linewidth(1.4)
        rng = np.random.default_rng(0)
        for i, vals in enumerate(groups.values()):
            ax.scatter(i + rng.uniform(-0.06, 0.06, len(vals)), vals,
                       color=group_colors[i], s=4, alpha=0.55,
                       edgecolors='none', zorder=3)
            ax.text(i, np.mean(vals) + 1.0, f'{np.mean(vals):.1f}',
                    ha='center', va='bottom', fontsize=6.5)
        ax.set_xticks(pos)
        ax.set_xticklabels(list(groups.keys()), rotation=14, ha='right')
        ax.set_ylabel('LA complex volume at t=0 (ml)')
        ax.text(0.02, 0.97, '(a)', transform=ax.transAxes,
                va='top', ha='left', fontweight='bold')

        # (b) Mean trajectory ±95 % CI
        ax = axes[1]
        for vbt, color, label, ls in [
            ({t: gt['ts_female'][t] for t in tps}, COLORS['gt_high'],  'Female',      '--'),
            ({t: gt['ts_male'][t]   for t in tps}, COLORS['gt_low'],   'Male',        '--'),
            ({t: ts_base[t]         for t in tps}, COLORS['baseline'], 'Baseline CF', '-'),
            ({t: ts_scm [t]         for t in tps}, COLORS['scm'],      'SCM CF',      '-'),
        ]:
            m  = np.array([np.mean(vbt[t]) for t in tps])
            ci = np.array([1.96 * np.std(vbt[t], ddof=1) / np.sqrt(len(vbt[t])) for t in tps])
            ax.plot(tps, m, color=color, linewidth=1.4, linestyle=ls, label=label)
            ax.fill_between(tps, m - ci, m + ci, color=color, alpha=0.20, linewidth=0)
        ax.set_xlabel('Time (% cardiac cycle)')
        ax.set_ylabel('LA complex volume (ml)')
        ax.text(0.02, 0.97, '(b)', transform=ax.transAxes,
                va='top', ha='left', fontweight='bold')
        ax.legend(loc='upper right', frameon=False, ncol=2, columnspacing=1.0,
                  handlelength=1.4, title='mean ± 95% CI', title_fontsize=6.5)

        fig.tight_layout(w_pad=1.5)
        fig.savefig(os.path.join(out_dir, 'fig1_female.pdf'))
        fig.savefig(os.path.join(out_dir, 'fig1_female.png'))
    print('  saved fig1_female.pdf/.png')


def gt_window_pooled(y: np.ndarray, gt_age: np.ndarray, age: int):
    if age == AGE_VALUES[0]:     m = gt_age <  AGE_VALUES[0] + 5
    elif age == AGE_VALUES[-1]:  m = gt_age >  AGE_VALUES[-1] - 5
    else:                        m = (gt_age >= age - 5) & (gt_age <= age + 5)
    m = m & np.isfinite(y)
    if m.sum() < 3:
        return np.nan, int(m.sum())
    return float(np.mean(y[m])), int(m.sum())


def figure_2(exp_dir: str, baseline_dir: str, gt: dict, to_ml: float, out_dir: str):
    print('Figure 2: age dose-response (pooled) ...')
    vol_pool_scm,  vol_pool_base = [], []
    ef_pool_scm,   ef_pool_base  = [], []
    for age in AGE_VALUES:
        v_s = load_cf_dist(exp_dir,      f'age_eq_{age}', to_ml)
        v_b = load_cf_dist(baseline_dir, f'age_eq_{age}', to_ml)
        _, ts_s = load_cf_ts(exp_dir,      f'age_eq_{age}', to_ml)
        _, ts_b = load_cf_ts(baseline_dir, f'age_eq_{age}', to_ml)
        vol_pool_scm .append(float(v_s.mean()))
        vol_pool_base.append(float(v_b.mean()))
        ef_pool_scm  .append(float(np.nanmean(ef_from_vbt(ts_s))))
        ef_pool_base .append(float(np.nanmean(ef_from_vbt(ts_b))))

    gt_pool_vol = [gt_window_pooled(gt['vol_t0'], gt['age'], a)[0] for a in AGE_VALUES]
    gt_pool_ef  = [gt_window_pooled(gt['ef'],     gt['age'], a)[0] for a in AGE_VALUES]

    def _tight_ylim(pool_scm, pool_base, gt_window, pad_frac=0.20):
        arr = np.asarray([v for v in pool_scm + pool_base + list(gt_window)
                          if v is not None and np.isfinite(v)])
        lo, hi = arr.min(), arr.max()
        pad = (hi - lo) * pad_frac
        return lo - pad, hi + pad

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
        for ax, gt_y, pool_scm, pool_base, gt_window, ylabel, letter in [
            (axes[0], gt['vol_t0'], vol_pool_scm, vol_pool_base, gt_pool_vol,
                'LA complex volume at t=0 (ml)', '(a)'),
            (axes[1], gt['ef'],     ef_pool_scm,  ef_pool_base,  gt_pool_ef,
                'LA fractional change (%)',      '(b)'),
        ]:
            ax.scatter(gt['age'], gt_y, color='grey', alpha=0.25, s=5, zorder=2,
                       edgecolors='none', label=f'GT subjects (n={len(gt["age"])})')
            ax.plot(AGE_VALUES, gt_window, color='black', linewidth=1.2, linestyle=':',
                    marker='x', markersize=5, alpha=0.95, label='GT mean within ±5y', zorder=4)
            ax.plot(AGE_VALUES, pool_scm,  color=COLORS['scm'],      linewidth=1.6,
                    marker='o', markersize=5, label='SCM CF',      zorder=5)
            ax.plot(AGE_VALUES, pool_base, color=COLORS['baseline'], linewidth=1.6,
                    marker='s', markersize=5, label='Baseline CF', zorder=5)
            ax.set_xlabel('Intervened age (years)')
            ax.set_ylabel(ylabel)
            ax.text(0.02, 0.97, letter, transform=ax.transAxes,
                    va='top', ha='left', fontweight='bold')
            ax.legend(loc='best', frameon=False, handlelength=1.6)
            ax.set_ylim(*_tight_ylim(pool_scm, pool_base, gt_window))
        fig.tight_layout(w_pad=1.5)
        fig.savefig(os.path.join(out_dir, 'fig2_age.pdf'))
        fig.savefig(os.path.join(out_dir, 'fig2_age.png'))
    print('  saved fig2_age.pdf/.png')


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────

def _summarise_dist(name: str, x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    return {
        'Group':   name,
        'n':       len(x),
        'Mean':    round(float(x.mean()),         2),
        'Std':     round(float(x.std(ddof=1)),    2),
        'Median':  round(float(np.median(x)),     2),
        'Range':   f'[{x.min():.2f}, {x.max():.2f}]',
    }


def table1_female_t0(exp_dir: str, baseline_dir: str, gt: dict, to_ml: float, out_dir: str):
    print('Table 1: do(female=1) distributions at t=0 ...')
    cf_scm  = load_cf_dist(exp_dir,      'female_eq_1', to_ml)
    cf_base = load_cf_dist(baseline_dir, 'female_eq_1', to_ml)

    rows = [
        _summarise_dist('GT male',               gt['male_t0']),
        _summarise_dist('GT female',             gt['female_t0']),
        _summarise_dist('Baseline $do(female=1)$', cf_base),
        _summarise_dist('SCM $do(female=1)$',      cf_scm),
    ]
    t1 = pd.DataFrame(rows)
    print(t1.to_string(index=False))

    t1.to_csv(os.path.join(out_dir, 'table1_female_t0.csv'), index=False)
    with open(os.path.join(out_dir, 'table1_female_t0.tex'), 'w') as fh:
        fh.write(t1.to_latex(
            index=False, escape=False, column_format='lrrrrl',
            caption=(r'LA-complex volume distributions at end-diastole (ml) for '
                     r'the two ground-truth subgroups and the two counterfactual '
                     r'models under \textit{do(female=1)}.  Counterfactuals are '
                     r'computed on the $n{=}85$ GT-male test subjects.  '
                     r'Range is the observed minimum and maximum.'),
            label='tab:female_cf_distributions',
        ))
    print('  saved table1_female_t0.csv/.tex')


def table2_age(exp_dir: str, baseline_dir: str, gt: dict, to_ml: float, out_dir: str):
    print('Table 2: pooled age dose-response ...')
    rows = []
    for age in AGE_VALUES:
        v_s = load_cf_dist(exp_dir,      f'age_eq_{age}', to_ml)
        v_b = load_cf_dist(baseline_dir, f'age_eq_{age}', to_ml)
        _, ts_s = load_cf_ts(exp_dir,      f'age_eq_{age}', to_ml)
        _, ts_b = load_cf_ts(baseline_dir, f'age_eq_{age}', to_ml)
        ef_s = ef_from_vbt(ts_s)
        ef_b = ef_from_vbt(ts_b)
        vol_gt, n_gt = gt_window_pooled(gt['vol_t0'], gt['age'], age)
        ef_gt,  _    = gt_window_pooled(gt['ef'],     gt['age'], age)
        rows.append({
            'Age':                  age,
            r'$n_{CF}$':            len(v_s),
            r'$n_{GT\pm 5y}$':      n_gt,
            'Vol Baseline (ml)':    f'{float(v_b.mean()):.1f}',
            'Vol SCM (ml)':         f'{float(v_s.mean()):.1f}',
            r'Vol GT$\pm$5y (ml)':  f'{vol_gt:.1f}' if np.isfinite(vol_gt) else '—',
            r'FC Baseline (\%)':    f'{float(np.nanmean(ef_b)):.1f}',
            r'FC SCM (\%)':         f'{float(np.nanmean(ef_s)):.1f}',
            r'FC GT$\pm$5y (\%)':   f'{ef_gt:.1f}' if np.isfinite(ef_gt) else '—',
        })

    t2 = pd.DataFrame(rows).set_index('Age')
    print(t2.to_string())

    t2.to_csv(os.path.join(out_dir, 'table2_age.csv'))
    with open(os.path.join(out_dir, 'table2_age.tex'), 'w') as fh:
        fh.write(t2.to_latex(
            index=True, escape=False, column_format='c' + 'c' * len(t2.columns),
            caption=(r'Pooled age dose-response counterfactuals.  Means are '
                     r'pooled over male and female CF subjects per intervened age; '
                     r'GT$\pm$5y is the mean over GT subjects with factual age '
                     r'within $\pm 5$ years of the intervened value '
                     r'(outer bins absorb the tails).'),
            label='tab:age_dose',
        ))
    print('  saved table2_age.csv/.tex')


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp_dir',      required=True,
                        help='SCM experiment directory (e.g. experiments/experiment_final/)')
    parser.add_argument('--baseline_dir', required=True,
                        help='Baseline MLP experiment directory (e.g. experiments/experiment_baseline/)')
    parser.add_argument('--out_dir',      default='figures/',
                        help='Output directory for figures and tables (default: figures/)')
    args = parser.parse_args()

    # All paths are interpreted relative to the repo root.
    repo_root = pathlib.Path(__file__).resolve().parent
    os.chdir(repo_root)
    os.makedirs(args.out_dir, exist_ok=True)

    to_ml = to_ml_factor()
    print(f'TO_ML = {to_ml:.4f}  (ml per normalised unit³)')

    print('Loading ground-truth meshes ...')
    gt = load_gt(args.exp_dir, to_ml)
    print(f'  n_GT = {len(gt["age"])}   female = {len(gt["female_t0"])}   '
          f'male = {len(gt["male_t0"])}')

    figure_1     (args.exp_dir, args.baseline_dir, gt, to_ml, args.out_dir)
    figure_2     (args.exp_dir, args.baseline_dir, gt, to_ml, args.out_dir)
    table1_female_t0(args.exp_dir, args.baseline_dir, gt, to_ml, args.out_dir)
    table2_age      (args.exp_dir, args.baseline_dir, gt, to_ml, args.out_dir)

    print(f'\nAll outputs written to {args.out_dir}/')


if __name__ == '__main__':
    main()
