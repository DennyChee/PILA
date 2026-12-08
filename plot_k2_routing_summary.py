#!/usr/bin/env python
# Usage:       python plot_k2_routing_summary.py [--fig-root figures/multisource_k2_routing]
# Description: Figures for the responsibility-routing test (option A, floor 0.1; generate_k2_basinhop_jobs.py arms
#              observe_route01 / slot_resid_route01) against the fresh 2026-12-08 baselines, SNR 12 album
#              E1_S3_K2_separated_n025, basin_best checkpoint. Reads compare_k2_basinhop.py's basinhop_runs.csv.
#                1. k2_routing_seeds.png           worst-source location error per seed, 2x2 panels (rows: warm-restart
#                                                  baseline / residual-guided slot move; cols: without / with routing);
#                                                  green = success, ringed = PILA's own pick (lowest album misfit of 16).
#                2. k2_routing_param_recovery.png  per-epoch parameters of each arm's own pick vs truth; rows = west /
#                                                  east source, cols = east, north, depth, dV.
#              Truth is used only for scoring and display. PNG only.
# Date:        2026-12-08

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAVE_ROOT = 'saved/multisource_k2_tune'
TRUTH = 'synthetic/multisource/pila_stacks_v2/albums_snr/E1_S3_K2_separated_n025_truth.json'
SUCCESS_LOC_KM = 1.5                      # same rule as compare_k2_keepbest.score_fit
# (compare arm label, short title, tag template, colour for the recovery figure)
ARMS = [
    ('observe_std (warm restarts, rerun)', 'warm restarts', 'k2tune_snrE1n025bh_observe_seed{seed}', '0.45'),
    ('observe_route01 (warm restarts + routing)', 'warm restarts + routing', 'k2tune_snrE1n025bh_observe_route01_seed{seed}', 'tab:purple'),
    ('bh_slot_resid', 'residual-guided slot move', 'k2tune_snrE1n025bh_slot_resid_seed{seed}', 'tab:orange'),
    ('bh_slot_resid_route01', 'residual-guided slot move + routing', 'k2tune_snrE1n025bh_slot_resid_route01_seed{seed}', 'tab:blue'),
]
# (param index in params_phys, column title, axis label, scale to display units)
PARAMS = [(0, 'East', 'East (km)', 1.0), (1, 'North', 'North (km)', 1.0),
          (2, 'Depth', 'Depth (km)', 1.0), (3, 'dV', 'dV (10$^6$ m$^3$)', 1e-6)]


def load_matched(seed_tag):
    """
    Per-epoch params of one run's basin_best fit, sources reordered to truth order.
    Input : seed_tag  run tag (one seed).
    Output: (dates datetime64 [n_epochs], params [n_epochs, 2, 4] in km, km, km, m^3).
    """
    paths = glob.glob(os.path.join(PROJECT_ROOT, SAVE_ROOT, seed_tag, '*', 'K2', '*', '*', 'models', 'basin_best', 'fit_K2.npz'))
    if len(paths) != 1:
        raise FileNotFoundError(f'{seed_tag}: expected 1 basin_best fit, found {len(paths)}')
    with np.load(paths[0]) as fit:
        params = fit['params_phys'].astype(np.float64)
        dates = fit['dates'].astype('datetime64[D]')
    # Match slots to truth on the stack-median horizontal position (same matching as score_fit).
    median_xy = np.median(params[:, :, :2], axis=0)
    rows, cols = linear_sum_assignment(np.linalg.norm(TRUTH_ARR[:, None, :2] - median_xy[None, :, :], axis=-1))
    order = cols[np.argsort(rows)]
    return dates, params[:, order, :]


def plot_seeds(runs, out_path):
    """2x2 panels: worst-source location error per seed; green = success, ringed = own pick."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for axis, (arm, title, _tag, _colour) in zip(axes.ravel(), ARMS):
        subset = runs[runs['arm'] == arm].set_index('seed').sort_index()
        colours = np.where(subset['success'], 'tab:green', 'tab:red')
        axis.scatter(subset.index, subset['loc_max_km'], c=colours, s=45, zorder=3)
        pick = subset['misfit'].idxmin()
        axis.scatter([pick], [subset.loc[pick, 'loc_max_km']], s=180, facecolors='none', edgecolors='k', lw=1.5, zorder=4)
        axis.axhline(SUCCESS_LOC_KM, color='k', ls=':', lw=1)
        axis.set_yscale('log')
        axis.set_title(f"{title}: {int(subset['success'].sum())}/{len(subset)} success, pick seed {pick}")
        axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel('Seed')
    for axis in axes[:, 0]:
        axis.set_ylabel('Worst-source location error (km)')
    fig.suptitle('K=2 SNR 12 (E1_S3_K2_separated_n025), basin_best checkpoint. Green = success '
                 '(<1.5 km, depth/dV <50 %), ring = own pick (lowest album misfit)', fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_recovery(runs, out_path):
    """Per-epoch params of each arm's own pick vs truth; rows west/east source, cols east/north/depth/dV."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
    for arm, title, tag, colour in ARMS:
        subset = runs[runs['arm'] == arm]
        pick = int(subset.loc[subset['misfit'].idxmin(), 'seed'])
        dates, params = load_matched(tag.format(seed=pick))
        for src in range(2):
            for col, (p_idx, _name, _label, scale) in enumerate(PARAMS):
                axes[src, col].plot(dates, params[:, src, p_idx] * scale, 'o-', ms=3, lw=1, color=colour,
                                    label=f'{title} (seed {pick})')
    for src, source_name in enumerate(['West source', 'East source']):
        for col, (p_idx, name, label, scale) in enumerate(PARAMS):
            axis = axes[src, col]
            axis.axhline(TRUTH_ARR[src, p_idx] * scale, color='k', lw=2, label='truth')
            axis.set_title(f'{source_name}: {name}')
            axis.set_ylabel(label)
            axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel('Date')
        axis.tick_params(axis='x', rotation=30)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=9)
    fig.suptitle("Parameter recovery of each arm's own pick (lowest album misfit of 16), basin_best checkpoint", fontsize=11)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    global TRUTH_ARR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fig-root', default='figures/multisource_k2_routing')
    args = parser.parse_args()
    fig_root = os.path.join(PROJECT_ROOT, args.fig_root)
    runs_csv = os.path.join(fig_root, 'basinhop_runs.csv')
    if not os.path.exists(runs_csv):
        raise FileNotFoundError(f'{runs_csv}: run compare_k2_basinhop.py --out-dir {args.fig_root} first')

    print("[1/3] Loading scores and truth...")
    runs = pd.read_csv(runs_csv)
    runs = runs[runs['checkpoint'] == 'basin_best']
    missing = [arm for arm, *_ in ARMS if arm not in set(runs['arm'])]
    if missing:
        raise ValueError(f'arms missing from {runs_csv}: {missing}')
    with open(os.path.join(PROJECT_ROOT, TRUTH)) as handle:
        TRUTH_ARR = np.array([[s['xcen_km'], s['ycen_km'], s['depth_km'], s['dV_m3']] for s in json.load(handle)['sources']])
    # West source first, as in the earlier K=2 figures.
    TRUTH_ARR = TRUTH_ARR[np.argsort(TRUTH_ARR[:, 0])]
    print(f"  runs: shape={runs.shape}; truth: shape={TRUTH_ARR.shape}, dtype={TRUTH_ARR.dtype}")

    print("[2/3] Writing k2_routing_seeds.png...")
    plot_seeds(runs, os.path.join(fig_root, 'k2_routing_seeds.png'))
    print("[3/3] Writing k2_routing_param_recovery.png...")
    plot_recovery(runs, os.path.join(fig_root, 'k2_routing_param_recovery.png'))
    print(f"Done. Output saved to {args.fig_root}/")


if __name__ == '__main__':
    main()
