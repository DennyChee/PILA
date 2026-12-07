#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python compare_k2_wide_cdvlx_before.py
#                  [--out-dir figures/multisource_k2_wide/cdvlx_before] [--skip-album-figs]
# Description: Arm A of the 2026-12-07 wide K=2 penalty follow-up, judged WITHOUT refinement (user: not convinced by
#              the refinement route). PILA's amortised encoder output ("before refinement", basin_best fit dump) for
#              three training recipes vs the per-date classical benchmark, on the 10 W1 albums at noise 0.25 / 0.5:
#                original         slot_resid                       (penalties off)
#                curv+dVL1 std    slot_resid_curv15000_dvl1u300    (curvature 15000 + dV-L1(u) 300)
#                curv+dVL1 x5/x8  slot_resid_curv75000_dvl1u2400   (curvature 75000 + dV-L1(u) 2400 = Arm A)
#              All scored by the SAME shared scorer (synthetic/multisource/nonstatic_scoring.py).
#              Best-of-8 pick is TRUTH-FREE: lowest summed own misfit sum_t sum_px (data - PILA reconstruction)^2.
#              Truth is used ONLY for scoring, jitter and drawing.
# Outputs:     <out-dir>/B1_success_before.png  % active source-dates correct: best-of-8 bar + per-seed dots
#              <out-dir>/B2_seeds_passing.png   seeds (of 8) whose whole run passes (>= 80 % of active source-dates)
#              <out-dir>/B3_jitter_before.png   date-to-date change of the location / dV ERROR (best-of-8 pick)
#              <out-dir>/B4_errors_before.png   median loc / |depth| / |dV| error of the best-of-8 pick
#              <out-dir>/<scenario>/<album>_param_recovery.png  truth vs 3 PILA recipes (before) vs classical
#              <out-dir>/runs.csv, bestof8.csv, classical.csv
# Notes:       Units: LOS mm (+ toward satellite), km, m^3. Jitter as compare_k2_wide_sweep.py (consecutive
#              acquisitions, 12-60 d gaps). Success = loc err < 1.5 km, |depth err| < 50 %, |dV err| < 50 %.
# Date:        2026-12-07

import argparse
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_k2_nonstatic import matched_fit
from compare_k2_wide_refine import (ALBUMS_DIR, CLASSICAL_ROOT, COLOR_CLASSICAL, PROJECT_ROOT, SCENARIOS, SEEDS,
                                    check_dates, load_truths, plot_param_recovery, run_models_dir)
from compare_k2_wide_sweep import SUMMARY_KEYS, temporal_jitter
from plot_k2_nonstatic_param_recovery import pinned_mask
from synthetic.multisource.nonstatic_scoring import score_run

NOISE_SCALES = [0.25, 0.5]
# training recipe (run-tag infix) -> (label, colour)
ARMS = {'slot_resid': ('original (no penalties)', 'tab:red'),
        'slot_resid_curv15000_dvl1u300': ('curv+dVL1 15000/300', 'tab:blue'),
        'slot_resid_curv75000_dvl1u2400': ('curv+dVL1 75000/2400 (Arm A)', 'tab:purple')}
METHODS = [('classical', 'classical per-date', COLOR_CLASSICAL)] + [(arm, label, color)
                                                                     for arm, (label, color) in ARMS.items()]


def load_before(album, seed, arm, truth, flat_album_mm):
    """Encoder output of one run: params [T, 2, 4] (x km, y km, depth km, dV m^3) and summed misfit (mm^2)."""
    with np.load(os.path.join(run_models_dir(album, seed, arm), 'basin_best', 'fit_K2.npz')) as fit:
        check_dates(fit['dates'], truth)                                 # same dates, same order as the truth
        mask = fit['mask'].astype(bool)
        if not mask.all():
            raise RuntimeError(f'{album} {arm} s{seed}: masked pixels (W1 albums are dense)')
        data_mm = fit['data_mm'].astype(np.float64)[:, mask]
        recon_mm = fit['xPB_mm'].astype(np.float64)[:, mask]
        params = fit['params_phys'].astype(np.float64)
    input_err_mm = float(np.abs(data_mm - flat_album_mm).max())
    if input_err_mm > 1e-3:
        raise RuntimeError(f'{album} {arm} s{seed}: PILA input differs from the album by {input_err_mm:.2e} mm')
    if not np.isfinite(params).all() or not np.isfinite(recon_mm).all():
        raise RuntimeError(f'{album} {arm} s{seed}: non-finite parameters or reconstruction')
    return params, float(((data_mm - recon_mm) ** 2).sum())


def grouped_panels(fig_title, ylabel, out_png, value_fn, dots_fn=None, ylim=None, log_y=False):
    """One panel per scenario; x groups = noise scale; one bar per method (+ optional per-seed dots)."""
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(4.0 * len(SCENARIOS), 4.6), sharey=True)
    width = 0.8 / len(METHODS)
    for axis, scenario in zip(axes, SCENARIOS):
        for m_index, (method, label, color) in enumerate(METHODS):
            for n_index, noise in enumerate(NOISE_SCALES):
                x_pos = n_index + (m_index - (len(METHODS) - 1) / 2) * width
                value = value_fn(scenario, noise, method)
                axis.bar(x_pos, value, width * 0.9, color=color, alpha=0.85,
                         label=label if (n_index == 0 and scenario == SCENARIOS[0]) else None)
                if dots_fn is not None and method != 'classical':
                    dots = dots_fn(scenario, noise, method)
                    axis.scatter(np.full(len(dots), x_pos) + np.linspace(-0.3, 0.3, len(dots)) * width, dots,
                                 s=10, color='k', alpha=0.55, zorder=4,
                                 label='per seed' if (n_index == 0 and m_index == 1 and scenario == SCENARIOS[0])
                                 else None)
        axis.set_xticks(range(len(NOISE_SCALES)))
        axis.set_xticklabels([f'noise x{noise:g}' for noise in NOISE_SCALES])
        axis.set_title(scenario)
        axis.set_xlabel('noise scale (E1 APS)')
        axis.grid(axis='y', alpha=0.3)
        if log_y:
            axis.set_yscale('log')
        if ylim is not None:
            axis.set_ylim(*ylim)
    axes[0].set_ylabel(ylabel)
    fig.legend(loc='lower center', ncol=len(METHODS) + 1, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(fig_title, fontsize=11)
    plt.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f'  saved {out_png}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default='figures/multisource_k2_wide/cdvlx_before')
    parser.add_argument('--skip-album-figs', action='store_true')
    args = parser.parse_args()
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    t_total = time.time()

    # --- Load truth + classical for the 10 subset albums ---
    print('[1/5] Loading truth and classical...')
    truths = {album: truth for album, truth in load_truths().items()
              if any(np.isclose(truth['noise_scale'], noise) for noise in NOISE_SCALES)}
    if len(truths) != len(SCENARIOS) * len(NOISE_SCALES):
        raise RuntimeError(f'expected {len(SCENARIOS) * len(NOISE_SCALES)} albums, found {len(truths)}')
    classical_rows, classical_params = [], {}
    for album, truth in truths.items():
        params = np.load(os.path.join(PROJECT_ROOT, CLASSICAL_ROOT, album, 'per_date_params.npy')).astype(np.float64)
        summary, _ = score_run(params, truth)
        classical_params[album] = params
        classical_rows.append(dict(album=album, scenario=truth['scenario'], noise_scale=truth['noise_scale'],
                                   method='classical', pct_correct=100 * summary['n_success'] / summary['n_active'],
                                   **temporal_jitter(params, truth), **{k: summary[k] for k in SUMMARY_KEYS}))
    classical = pd.DataFrame(classical_rows)
    print(f'  {len(truths)} albums, {len(classical)} classical runs')

    # --- Score every PILA run's encoder output ---
    print(f'[2/5] Scoring {len(ARMS) * len(truths) * len(SEEDS)} PILA runs (encoder output, no refinement)...')
    t0 = time.time()
    rows, kept = [], {}
    for album, truth in sorted(truths.items()):
        with np.load(os.path.join(PROJECT_ROOT, ALBUMS_DIR, f'{album}.npz')) as handle:
            flat_album_mm = handle['los_asc_m'].astype(np.float64).reshape(len(truth['dates']), -1) * 1e3
        for arm in ARMS:
            for seed in SEEDS:
                params, misfit_sum = load_before(album, seed, arm, truth, flat_album_mm)
                summary, _ = score_run(params, truth)
                rows.append(dict(album=album, scenario=truth['scenario'], noise_scale=truth['noise_scale'],
                                 method=arm, seed=seed, misfit_sum=misfit_sum,
                                 pct_correct=100 * summary['n_success'] / summary['n_active'],
                                 **temporal_jitter(params, truth), **{k: summary[k] for k in SUMMARY_KEYS}))
                kept[(album, arm, seed)] = params
        print(f'  {album}: {len(ARMS) * len(SEEDS)} runs ok ({time.time() - t0:.0f}s)')
    runs = pd.DataFrame(rows)

    # --- Truth-free best-of-8 picks ---
    print('[3/5] Best-of-8 picks (lowest summed own misfit) + CSVs...')
    best = runs.loc[runs.groupby(['album', 'method'])['misfit_sum'].idxmin()].rename(columns={'seed': 'best_seed'})
    passes = runs.groupby(['album', 'method'])['run_success'].agg(['sum', 'count']).reset_index()
    best = best.merge(passes.rename(columns={'sum': 'n_run_success', 'count': 'n_runs'}), on=['album', 'method'])
    if (best['n_runs'] != len(SEEDS)).any():
        raise RuntimeError('a method has != 8 seeds on some album')
    runs.to_csv(os.path.join(out_dir, 'runs.csv'), index=False, float_format='%.5g')
    best.to_csv(os.path.join(out_dir, 'bestof8.csv'), index=False, float_format='%.5g')
    classical.to_csv(os.path.join(out_dir, 'classical.csv'), index=False, float_format='%.5g')
    table = pd.concat([classical.assign(n_run_success=np.nan, seed_mean_pct=np.nan), best.assign(
        seed_mean_pct=[runs[(runs.album == a) & (runs.method == m)]['pct_correct'].mean()
                       for a, m in zip(best.album, best.method)])])
    print(f"  {'album':24s} {'method':32s} {'best%':>6s} {'seedmean%':>9s} {'seeds pass':>10s} "
          f"{'loc km':>7s} {'|dV| %':>7s} {'jit loc':>7s} {'jit dV%':>7s}")
    for album in sorted(truths):
        for method, label, _ in METHODS:
            row = table[(table.album == album) & (table.method == method)].iloc[0]
            seeds_text = '' if method == 'classical' else f"{int(row['n_run_success'])}/8"
            seed_mean = '' if method == 'classical' else f"{row['seed_mean_pct']:.0f}"
            print(f"  {album:24s} {label:32s} {row['pct_correct']:6.0f} {seed_mean:>9s} {seeds_text:>10s} "
                  f"{row['median_loc_err_km']:7.2f} {row['median_abs_dV_err_pct']:7.0f} "
                  f"{row['jitter_loc_km']:7.2f} {row['jitter_dv_pct']:7.1f}")

    # --- Summary figures ---
    print('[4/5] Summary figures...')

    def pick(scenario, noise, method, column):
        source = classical if method == 'classical' else best
        part = source[(source.scenario == scenario) & np.isclose(source.noise_scale, noise) & (source.method == method)]
        return float(part[column].iloc[0])

    def seed_values(scenario, noise, method, column='pct_correct'):
        part = runs[(runs.scenario == scenario) & np.isclose(runs.noise_scale, noise) & (runs.method == method)]
        return part[column].to_numpy()

    grouped_panels('B1  Encoder output, NO refinement: active source-dates correct; bar = truth-free best-of-8 pick, '
                   'dots = each seed',
                   'active source-dates correct (%)', os.path.join(out_dir, 'B1_success_before.png'),
                   lambda s, n, m: pick(s, n, m, 'pct_correct'), seed_values, ylim=(0, 103))
    grouped_panels('B2  Seeds (of 8) whose whole run passes (>= 80 % of active source-dates correct); '
                   'classical = 8 if it passes, 0 if not',
                   'seeds passing (of 8)', os.path.join(out_dir, 'B2_seeds_passing.png'),
                   lambda s, n, m: 8.0 * pick(s, n, m, 'run_success') if m == 'classical'
                   else pick(s, n, m, 'n_run_success'), ylim=(0, 8.5))
    for column, ylabel, tag in (('jitter_loc_km', 'median date-to-date change of location error (km)', 'location'),
                                ('jitter_dv_pct', 'median date-to-date change of dV error (% of max |true dV|)', 'dV')):
        grouped_panels(f'B3  Temporal jitter of the {tag} error between consecutive acquisitions (best-of-8 pick); '
                       '0 = smooth',
                       ylabel, os.path.join(out_dir, f'B3_jitter_before_{tag}.png'),
                       lambda s, n, m, c=column: pick(s, n, m, c), log_y=True)
    for column, ylabel, tag in (('median_loc_err_km', 'median location error (km)', 'location'),
                                ('median_abs_depth_err_pct', 'median |depth error| (%)', 'depth'),
                                ('median_abs_dV_err_pct', 'median |dV error| (%)', 'dV')):
        grouped_panels(f'B4  Median {tag} error over active source-dates (best-of-8 pick)', ylabel,
                       os.path.join(out_dir, f'B4_errors_before_{tag}.png'),
                       lambda s, n, m, c=column: pick(s, n, m, c), log_y=True)

    # --- Per-album parameter recovery (truth vs 3 recipes vs classical) ---
    if args.skip_album_figs:
        print('[5/5] per-album figures skipped')
    else:
        print('[5/5] Per-album parameter recovery figures...')
        styles = [dict(ls='-', lw=1.8, zorder=3), dict(ls='--', lw=1.8, zorder=3.5), dict(ls='-.', lw=1.8, zorder=3.7)]
        for album, truth in sorted(truths.items()):
            scenario_dir = os.path.join(out_dir, truth['scenario'])
            os.makedirs(scenario_dir, exist_ok=True)
            series, metrics, footer_items = [], {}, []
            for (arm, (label, color)), style in zip(ARMS.items(), styles):
                row = best[(best.album == album) & (best.method == arm)].iloc[0]
                matched = matched_fit(kept[(album, arm, int(row['best_seed']))], truth)
                series_label = f'PILA {label}, encoder output (seed {int(row["best_seed"])})'
                series.append((series_label, color, matched, pinned_mask(matched), style))
                metrics[arm] = row
                footer_items.append((arm, series_label))
            matched_c = matched_fit(classical_params[album], truth)
            series.append(('classical per-date', COLOR_CLASSICAL, matched_c, pinned_mask(matched_c),
                           dict(ls=':', lw=2.4, zorder=5)))
            metrics['classical'] = classical[classical.album == album].iloc[0]
            footer_items.append(('classical', 'classical per-date'))
            no_guard = np.zeros(len(truth['dates']), dtype=bool)          # no refinement -> no guard ticks
            plot_param_recovery(album, truth, series, metrics, no_guard,
                                os.path.join(scenario_dir, f'{album}_param_recovery.png'),
                                guard_series=[(no_guard, 'k', 'none')],
                                title_line='truth vs PILA encoder output (no refinement), 3 training recipes, each its '
                                           'own truth-free best-of-8 pick, vs classical per-date',
                                footer_items=footer_items)
        print(f'  {len(truths)} album figures')
    print(f'Done in {time.time() - t_total:.1f}s. Output saved to {args.out_dir}/')


if __name__ == '__main__':
    main()
