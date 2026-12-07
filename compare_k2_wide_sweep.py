#!/usr/bin/env python
# Usage:       python compare_k2_wide_sweep.py [--out-dir figures/multisource_k2_wide/sweep_compare]
#                  [--album W1_N4_moving_n0250] [--skip-maps] [--skip-album-figs] [--allow-missing] [--arms slot_resid]
# Description: Noise sweep of the wide K=2 albums (W1, two Mogi 20 km apart; 5 scenarios x 9 noise scales 0-0.5 E1):
#              PILA trained with two recipes (arms) x three stages vs the per-date classical benchmark, all scored by
#              the SAME shared scorer (synthetic/multisource/nonstatic_scoring.py). Figures agreed with the user
#              2026-12-03:
#                S1_success_vs_noise.png    : % active source-dates correct (best-of-8 pick) vs noise, 1 panel/scenario
#                S2_seed_grid.png           : seeds (of 8) whose whole run passes (>= 80 %), scenario x method x noise
#                S3_misfit_vs_classical.png : median over active dates of PILA / classical per-date RMS, like-for-like
#                                             (2 Mogi + own best per-date offset, PILA low-rank NOT used)
#                S4_temporal_jitter_location.png / _dV.png : date-to-date wobble of the parameter ERROR (fit - truth) of the pick
#                <scenario>/<album>_param_recovery.png : truth vs original refined free (red, solid) vs curv+dVL1
#                    refined free (blue, dashed) vs classical (green, dotted), real-date x axis, guard ticks per arm
#                <scenario>/<album>_recon_maps_<arm>.png : input / before / refined free / classical maps, one per arm
#              Methods (7 lines): classical; for arm in {original = slot_resid, curv+dVL1 = slot_resid_curv15000_dvl1u300}
#                x stage in {before refinement, refined + guard free offset, refined + guard no offset}.
#              Best-of-8 picks are TRUTH-FREE: lowest summed misfit of that stage's own objective.
#              Truth is used ONLY for scoring, jitter and drawing.
# Notes:       Jitter (S4) = median over consecutive date pairs (both dates source active, both finite) of
#                location: |delta (fit - truth)| over (x, y, depth), km;   dV: |delta (fit - truth)| / max|true dV| x 100 %.
#              Using the error removes the true trend (a linear ramp has zero jitter), so 0 = perfectly smooth error.
#              Pairs are consecutive ACQUISITIONS (12-60 day gaps), not per unit time. The curvature penalty is also
#              index-based (time-blind), the same convention.
#              Noise scale 0 has no SNR (no noise): the active threshold is the 1 mm floor and the SNR axis shows 'inf'.
#              Memory: runs are scored one at a time and only parameters / misfits are kept (720 runs).
#              Units: LOS mm (+ toward satellite), km, m^3.
# Date:        2026-12-03

import argparse
import os
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import classical_k2_floor as floor
from compare_k2_nonstatic import matched_fit
from compare_k2_wide_refine import (ALBUMS_DIR, CLASSICAL_ROOT, COLOR_CLASSICAL, MISFIT_CHECK_REL, PHYS_CHECK_MM,
                                    PROJECT_ROOT, QA_SHEETS_DIR, SCENARIOS, SEEDS, STAGES, classical_model_mm,
                                    load_run, load_truths, plot_param_recovery, plot_recon_maps, render_physics_mm,
                                    rms_mm)
from plot_k2_nonstatic_param_recovery import pinned_mask
from synthetic.multisource.make_pila_stack import load_ta69_geometry
from synthetic.multisource.nonstatic_scoring import active_threshold_mm, score_run, truth_arrays

NOISE_SCALES = [0.0, 0.06, 0.125, 0.18, 0.25, 0.3, 0.35, 0.42, 0.5]
# arm (training recipe in the run tag) -> (short label, colour)
ARMS = {'slot_resid': ('original', 'tab:red'),
        'slot_resid_curv15000_dvl1u300': ('curv+dVL1', 'tab:blue')}
# stage -> (short label, line style kwargs); STAGES (refine script) gives the npz arm + params suffix
SWEEP_STAGES = {'before': ('before refinement', dict(ls='--', marker='o', mfc='none', alpha=0.55, lw=1.4)),
                'refine_guard_free': ('refined, free offset', dict(ls='-', marker='s', lw=2.0)),
                'refine_guard_none': ('refined, no offset', dict(ls='-.', marker='^', lw=1.5))}
CLASSICAL_STYLE = dict(color=COLOR_CLASSICAL, ls=':', marker='D', lw=2.4, zorder=5)
MISFIT_FLOOR_MM = 1e-4          # misfit recompute checks also pass if the per-date RMS differs by < 1e-4 mm
SUMMARY_KEYS = ('n_success', 'n_active', 'success_frac', 'run_success', 'n_false_detection', 'median_loc_err_km',
                'median_abs_depth_err_pct', 'median_abs_dV_err_pct')


# --------------------------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------------------------
def misfits_agree(misfit_a, misfit_b, n_px):
    """Per-date summed squared misfits (mm^2) agree: relative diff < MISFIT_CHECK_REL OR RMS diff < MISFIT_FLOOR_MM.
    The RMS floor is needed on noise-free albums: residual ~0.2 mm on 56 mm fields stored as float32, so rounding
    alone gives a ~1e-4 relative misfit difference (= ~1e-5 mm RMS, 10x below the floor). NaN fails."""
    misfit_a, misfit_b = np.asarray(misfit_a, np.float64), np.asarray(misfit_b, np.float64)
    rel = np.abs(misfit_a - misfit_b) / np.maximum(np.maximum(np.abs(misfit_a), np.abs(misfit_b)), 1e-12)
    rms_diff_mm = np.abs(np.sqrt(np.abs(misfit_a) / n_px) - np.sqrt(np.abs(misfit_b) / n_px))
    ok = (rel < MISFIT_CHECK_REL) | (rms_diff_mm < MISFIT_FLOOR_MM)
    return bool(np.isfinite(rel).all() and ok.all())


def active_any(truth):
    """[T] True on dates where at least one source is detectable (own peak >= active threshold)."""
    _, peaks_mm = truth_arrays(truth)
    return (peaks_mm >= active_threshold_mm(truth)).any(axis=1)


def temporal_jitter(params, truth):
    """Date-to-date change of the parameter error (see Notes). Returns dict: median + 90th percentile of the
    location (km) and dV (%) jumps, and pair coverage = usable / possible pairs (pairs with a non-finite fit are
    dropped, so a method with many failed dates would look smoother; coverage exposes that)."""
    truth_params, peaks_mm = truth_arrays(truth)
    active = peaks_mm >= active_threshold_mm(truth)
    error = matched_fit(params, truth) - truth_params                    # [T, 2, 4]; NaN where the fit is NaN
    loc_jumps, dv_jumps, n_possible = [], [], 0
    for src in range(2):
        dv_scale_m3 = np.abs(truth_params[:, src, 3]).max()
        delta = error[1:, src] - error[:-1, src]                        # consecutive acquisitions
        both_active = active[1:, src] & active[:-1, src]
        n_possible += int(both_active.sum())
        usable = both_active & np.isfinite(delta).all(axis=1)
        loc_jumps.append(np.linalg.norm(delta[usable, :3], axis=1))
        if dv_scale_m3 > 0:
            dv_jumps.append(100.0 * np.abs(delta[usable, 3]) / dv_scale_m3)
    loc_jumps = np.concatenate(loc_jumps)
    dv_jumps = np.concatenate(dv_jumps) if dv_jumps else np.array([])
    stat = lambda values, q: float(np.percentile(values, q)) if values.size else np.nan
    return dict(jitter_loc_km=stat(loc_jumps, 50), jitter_loc_p90_km=stat(loc_jumps, 90),
                jitter_dv_pct=stat(dv_jumps, 50), jitter_dv_p90_pct=stat(dv_jumps, 90),
                jitter_pair_coverage=loc_jumps.size / n_possible if n_possible else np.nan)


def method_list():
    """[(method key, label, plot kwargs)] for the 6 PILA methods (classical handled separately)."""
    out = []
    for arm, (arm_label, color) in ARMS.items():
        for stage, (stage_label, style) in SWEEP_STAGES.items():
            out.append((f'{arm}|{stage}', f'{arm_label}, {stage_label}', dict(color=color, **style)))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------------------------
def add_snr_axis(axis, snr_by_noise):
    """Top x axis: album SNR (peak / noise RMS) at each noise scale of this scenario; 'inf' for noise-free."""
    top = axis.twiny()
    top.set_xlim(axis.get_xlim())
    scales = [s for s in NOISE_SCALES if s in snr_by_noise]
    top.set_xticks(scales)
    top.set_xticklabels(['inf' if snr_by_noise[s] is None or not np.isfinite(snr_by_noise[s]) else f'{snr_by_noise[s]:.0f}'
                         for s in scales], fontsize=7)
    top.set_xlabel('album SNR (peak / noise RMS)', fontsize=8)


def plot_lines(summary, classical, value_col, classical_col, ylabel, title, out_png, snr, log_y=False, ref_line=None,
               ylim=None):
    """One panel per scenario: value vs noise scale for the 6 PILA methods (+ classical if classical_col)."""
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(4.3 * len(SCENARIOS), 5.0), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        if classical_col is not None:
            part = classical[classical['scenario'] == scenario].sort_values('noise_scale')
            axis.plot(part['noise_scale'], part[classical_col], label='classical per-date (12 cold starts)',
                      **CLASSICAL_STYLE)
        for method, label, style in method_list():
            part = summary[(summary['scenario'] == scenario) & (summary['method'] == method)].sort_values('noise_scale')
            axis.plot(part['noise_scale'], part[value_col], label=label, ms=5, **style)
        if ref_line is not None:
            axis.axhline(ref_line, color='k', lw=1, ls='--', zorder=0)
        if log_y:
            axis.set_yscale('log')
            axis.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(   # readable plain-number ticks on log axis
                [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 1, 1.2, 1.5, 2, 3, 5, 10, 20, 50, 100,
                 200, 500, 1000]))
            axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
            axis.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if ylim is not None:
            axis.set_ylim(*ylim)
        axis.set_xlim(-0.03, 0.53)
        axis.set_xticks(NOISE_SCALES)
        axis.set_xticklabels([f'{s:g}' for s in NOISE_SCALES], rotation=45, fontsize=8)
        axis.set_xlabel('noise scale (x E1 APS + white)')
        axis.set_title(scenario, pad=28)
        axis.grid(alpha=0.3)
        add_snr_axis(axis, snr[scenario])
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9, framealpha=0.95)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0.11, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_seed_grid(best, classical, out_png):
    """Per scenario a heat grid: rows = methods, columns = noise scales, cell = seeds (of 8) whose run passes."""
    methods = method_list()
    fig, axes = plt.subplots(len(SCENARIOS), 1, figsize=(11.5, 2.9 * len(SCENARIOS)),
                             gridspec_kw={'hspace': 0.55})       # room for each scenario title below the x label
    cmap = plt.get_cmap('viridis', 9)
    for axis, scenario in zip(axes, SCENARIOS):
        grid = np.full((len(methods) + 1, len(NOISE_SCALES)), np.nan)
        text = np.full(grid.shape, '', dtype=object)
        for col, noise in enumerate(NOISE_SCALES):
            crow = classical[(classical['scenario'] == scenario) & (classical['noise_scale'] == noise)]
            if len(crow):
                passed = bool(crow['run_success'].iloc[0])
                grid[0, col], text[0, col] = (8 if passed else 0), ('pass' if passed else 'fail')
            for row, (method, _, _) in enumerate(methods, start=1):
                part = best[(best['scenario'] == scenario) & (best['method'] == method) & (best['noise_scale'] == noise)]
                if len(part):
                    grid[row, col] = part['n_run_success'].iloc[0]
                    text[row, col] = f"{int(part['n_run_success'].iloc[0])}"
        image = axis.imshow(grid, cmap=cmap, vmin=-0.5, vmax=8.5, aspect='auto')
        for (row, col), value in np.ndenumerate(grid):
            if np.isfinite(value):
                axis.text(col, row, text[row, col], ha='center', va='center', fontsize=8, zorder=3,
                          color=('w' if text[row, col] == 'pass' else 'k') if row == 0 else ('w' if value < 5 else 'k'))
        axis.set_yticks(range(len(methods) + 1))
        axis.set_yticklabels(['classical (1 run)'] + [label for _, label, _ in methods], fontsize=8)
        for tick, (_, _, style) in zip(axis.get_yticklabels()[1:], methods):
            tick.set_color(style['color'])
        for boundary in range(len(ARMS)):                      # white line above each arm's block of rows
            axis.axhline(0.5 + boundary * len(SWEEP_STAGES), color='w', lw=2)
        # classical row in its own colours (green pass / grey fail), so it is not read on the seed-count scale
        for col in range(len(NOISE_SCALES)):
            if text[0, col]:
                axis.add_patch(plt.Rectangle((col - 0.5, -0.5), 1, 1, zorder=2,
                                             color=COLOR_CLASSICAL if text[0, col] == 'pass' else '0.75'))
        axis.set_xticks(range(len(NOISE_SCALES)))
        axis.set_xticklabels([f'{s:g}' for s in NOISE_SCALES], fontsize=8)
        axis.set_xlabel('noise scale (x E1)')
        axis.set_title(scenario, fontsize=10, fontweight='bold')
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.4, ticks=range(9))
    colorbar.set_label('PILA seeds whose run passes (of 8)')
    fig.suptitle('Seed robustness: run PASS = >= 80 % of active source-dates correct '
                 '(classical: one run, shown as pass / fail)', fontsize=11, y=0.92)
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default='figures/multisource_k2_wide/sweep_compare')
    parser.add_argument('--album', help='per-album figures for this album only (S1-S4 always use all)')
    parser.add_argument('--skip-maps', action='store_true', help='skip the input/model/residual map figures')
    parser.add_argument('--skip-album-figs', action='store_true', help='skip all per-album figures')
    parser.add_argument('--allow-missing', action='store_true',
                        help='skip albums where any run or refinement is unfinished (testing only)')
    parser.add_argument('--arms', default=','.join(ARMS),
                        help='comma-separated training arms to include (default both; one arm = testing only)')
    parser.add_argument('--n-dates', type=int, default=6)
    args = parser.parse_args()
    requested = [a.strip() for a in args.arms.split(',') if a.strip()]
    unknown = [a for a in requested if a not in ARMS]
    if unknown or not requested:
        raise ValueError(f'unknown / empty --arms {unknown or args.arms}; choose from {list(ARMS)}')
    for arm in [a for a in ARMS if a not in requested]:
        del ARMS[arm]          # script entry point only: every figure / table iterates over the module ARMS
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    t_total = time.time()
    phys_errors = []

    print('[1/6] Loading truth, albums, classical...')
    truths = load_truths()
    expected = len(SCENARIOS) * len(NOISE_SCALES)
    if len(truths) != expected:
        raise RuntimeError(f'expected {expected} W1 albums, found {len(truths)}')
    found_scales = sorted({t['noise_scale'] for t in truths.values()})
    if not np.allclose(found_scales, NOISE_SCALES):
        raise RuntimeError(f'noise scales {found_scales} != {NOISE_SCALES}')
    geometry = load_ta69_geometry()
    mogi_model = floor.MogiK2(geometry)
    classical, classical_rows = {}, []
    for album, truth in truths.items():
        cdir = os.path.join(PROJECT_ROOT, CLASSICAL_ROOT, album)
        params = np.load(os.path.join(cdir, 'per_date_params.npy')).astype(np.float64)
        summary, _ = score_run(params, truth)
        rms = np.load(os.path.join(cdir, 'per_date_rms.npy')).astype(np.float64)
        n_bad = int((~np.isfinite(rms)).sum() + (~np.isfinite(params).all(axis=(1, 2))).sum())
        if n_bad:
            print(f'  WARNING {album}: classical non-finite on {n_bad} date entries (excluded from S3 median)')
        classical[album] = dict(params=params, rms=rms, summary=summary)
        classical_rows.append(dict(album=album, scenario=truth['scenario'], noise_scale=truth['noise_scale'],
                                   album_snr=truth['snr_peak_over_rms'], **temporal_jitter(params, truth),
                                   pct_correct=100 * summary['n_success'] / summary['n_active'],
                                   **{k: summary[k] for k in SUMMARY_KEYS}))
    classical_table = pd.DataFrame(classical_rows)
    snr = {s: {t['noise_scale']: t['snr_peak_over_rms'] for t in truths.values() if t['scenario'] == s}
           for s in SCENARIOS}
    print(f'  {len(truths)} albums, {len(classical)} classical runs')

    print(f'[2/6] Loading + scoring {len(ARMS) * len(truths) * len(SEEDS)} PILA runs (3 stages each)...')
    t0 = time.time()
    run_rows, date_rows, kept, skipped = [], [], {}, set()
    for album, truth in sorted(truths.items()):
        with np.load(os.path.join(PROJECT_ROOT, ALBUMS_DIR, f'{album}.npz')) as handle:
            flat_album = handle['los_asc_m'].astype(np.float64).reshape(len(truth['dates']), -1) * 1e3
        active_dates = active_any(truth)
        album_runs = {}
        try:
            for arm in ARMS:
                for seed in SEEDS:
                    album_runs[(arm, seed)] = load_run(album, seed, truth, arm=arm)
                    run = album_runs[(arm, seed)]
                    # --- Checks: input == album; MogiK2 reproduces PILA physics; misfits recompute ---
                    input_err = float(np.abs(run['data_mm'] - flat_album).max())
                    phys_diff = np.abs(render_physics_mm(mogi_model, run['params_dump']) - run['phys_mm'])
                    if not run['mask'].all() or not np.isfinite(phys_diff).all():
                        raise RuntimeError(f'{album} {arm} s{seed}: masked pixels or non-finite physics')
                    if input_err > 1e-3 or phys_diff.max() > PHYS_CHECK_MM:
                        raise RuntimeError(f'{album} {arm} s{seed}: input err {input_err:.2e} / physics err '
                                           f'{phys_diff.max():.2e} mm')
                    before_ms = ((run['data_mm'] - run['recon_mm']) ** 2).sum(axis=1)
                    if not misfits_agree(before_ms, run['none']['misfit_start'], run['data_mm'].shape[1]):
                        raise RuntimeError(f'{album} {arm} s{seed}: before misfit != refine misfit_start')
                    phys_errors.append(float(phys_diff.max()))
                    # drop the big cubes; keep only what the figures need (per-album maps reload the picks)
                    album_runs[(arm, seed)] = dict(params_dump=run['params_dump'], phys_mm=run['phys_mm'],
                                                   data_mm=run['data_mm'], lowrank_mm=run['lowrank_mm'],
                                                   none=run['none'], free=run['free'])
        except FileNotFoundError as error:
            if not args.allow_missing:
                raise
            print(f'  SKIP {album}: {error}')
            skipped.add(album)
            continue
        for (arm, seed), run in album_runs.items():
            n_px = run['data_mm'].shape[1]
            # refined-free misfit must recompute from the saved params / offset and the frozen low-rank
            refined_phys = render_physics_mm(mogi_model, run['free']['params_phys_best'])
            refined_res = run['data_mm'] - run['lowrank_mm'] - refined_phys - run['free']['offset_best_mm'][:, None]
            if not misfits_agree((refined_res ** 2).sum(axis=1), run['free']['misfit_best'], n_px):
                raise RuntimeError(f'{album} {arm} s{seed}: refined-free misfit does not recompute')
            none_phys = render_physics_mm(mogi_model, run['none']['params_phys_best'])
            if not misfits_agree(((run['data_mm'] - run['lowrank_mm'] - none_phys) ** 2).sum(axis=1),
                                 run['none']['misfit_best'], n_px):
                raise RuntimeError(f'{album} {arm} s{seed}: refined-none misfit does not recompute')
            for stage in SWEEP_STAGES:
                npz_arm, suffix = STAGES[stage][:2]
                params = run[npz_arm][f'params_phys_{suffix}'].astype(np.float64)
                misfit = run[npz_arm][f'misfit_{suffix}'].astype(np.float64)
                summary, _ = score_run(params, truth)
                # like-for-like with classical: 2 Mogi + own best per-date offset, no low-rank
                phys_stage = run['phys_mm'] if stage == 'before' else (
                    refined_phys if stage == 'refine_guard_free' else none_phys)
                if not np.isfinite(misfit).all():
                    raise RuntimeError(f'{album} {arm} s{seed} {stage}: non-finite saved misfit')
                if not np.isfinite(phys_stage).all():
                    raise RuntimeError(f'{album} {arm} s{seed} {stage}: non-finite params')
                phys_resid = run['data_mm'] - phys_stage
                rms_physoff = np.sqrt(((phys_resid - phys_resid.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
                ratio = rms_physoff / classical[album]['rms']      # NaN where classical failed on a date
                jitter = temporal_jitter(params, truth)
                method = f'{arm}|{stage}'
                run_rows.append(dict(album=album, scenario=truth['scenario'], noise_scale=truth['noise_scale'],
                                     album_snr=truth['snr_peak_over_rms'], arm=arm, stage=stage, method=method,
                                     seed=seed, misfit_sum=float(misfit.sum()),
                                     rms_own_median_mm=float(np.median(np.sqrt(misfit / n_px))),
                                     ratio_vs_classical_median=float(np.nanmedian(ratio[active_dates])),
                                     **jitter,
                                     pct_correct=100 * summary['n_success'] / summary['n_active'],
                                     **{k: summary[k] for k in SUMMARY_KEYS}))
                kept[(album, arm, seed, stage)] = params
                if stage == 'refine_guard_free':
                    kept[(album, arm, seed, 'guard')] = run['free']['chosen_start'] > 0
                for t in range(len(ratio)):
                    date_rows.append(dict(album=album, method=method, seed=seed, date_index=t,
                                          active=bool(active_dates[t]), rms_physoff_mm=rms_physoff[t],
                                          rms_classical_mm=classical[album]['rms'][t]))
        print(f'  {album}: {len(album_runs)} runs ok ({time.time() - t0:.0f}s)')
    runs_table = pd.DataFrame(run_rows)
    if runs_table.empty:
        raise RuntimeError('no complete album')
    print(f'  scored in {time.time() - t0:.1f}s; max MogiK2-vs-PILA physics diff {max(phys_errors):.2e} mm')

    print('[3/6] Best-of-8 picks (truth-free: lowest summed own misfit) + CSVs...')
    best = runs_table.loc[runs_table.groupby(['album', 'method'])['misfit_sum'].idxmin()].rename(
        columns={'seed': 'best_seed'})
    passes = runs_table.groupby(['album', 'method'])['run_success'].agg(['sum', 'count']).reset_index()
    best = best.merge(passes.rename(columns={'sum': 'n_run_success', 'count': 'n_runs'}), on=['album', 'method'])
    if (best['n_runs'] != len(SEEDS)).any():
        raise RuntimeError('a method has != 8 seeds on some album')
    runs_table.to_csv(os.path.join(out_dir, 'runs.csv'), index=False, float_format='%.5g')
    best.to_csv(os.path.join(out_dir, 'bestof8.csv'), index=False, float_format='%.5g')
    classical_table.to_csv(os.path.join(out_dir, 'classical.csv'), index=False, float_format='%.5g')
    pd.DataFrame(date_rows).to_csv(os.path.join(out_dir, 'per_date_rms.csv'), index=False, float_format='%.5g')
    classical_plot = classical_table[~classical_table['album'].isin(skipped)]
    for scenario in SCENARIOS:
        print(f'  {scenario}: % correct (best-of-8) per noise scale')
        cl = classical_plot[classical_plot.scenario == scenario].sort_values('noise_scale')
        print(f"    {'classical':38s} " + ' '.join(f'{v:5.0f}' for v in cl['pct_correct']))
        for method, label, _ in method_list():
            part = best[(best.scenario == scenario) & (best.method == method)].sort_values('noise_scale')
            print(f'    {label:38s} ' + ' '.join(f'{v:5.0f}' for v in part['pct_correct']))

    print('[4/6] S1-S4 figures...')
    plot_lines(best, classical_plot, 'pct_correct', 'pct_correct', 'active source-dates correct (%, best-of-8)',
               'S1  Success vs noise: best-of-8 PILA pick (truth-free) vs classical; success = loc < 1.5 km, '
               '|depth| < 50 %, |dV| < 50 %', os.path.join(out_dir, 'S1_success_vs_noise.png'), snr, ylim=(-3, 103))
    plot_seed_grid(best, classical_plot, os.path.join(out_dir, 'S2_seed_grid.png'))
    plot_lines(best, classical_plot, 'ratio_vs_classical_median', None,
               'median over active dates of RMS(PILA) / RMS(classical)',
               'S3  Misfit vs classical, like-for-like (2 Mogi + own per-date offset, PILA low-rank not used); < 1 = PILA '
               'fits better (= classical stuck in a local minimum).\nPick = lowest own objective (incl. low-rank), '
               'not lowest of this ratio. Both share the noise floor, so at high noise ratios compress toward 1.', os.path.join(out_dir, 'S3_misfit_vs_classical.png'), snr, log_y=True,
               ref_line=1.0)
    fig_path = os.path.join(out_dir, 'S4_temporal_jitter.png')
    plot_lines(best, classical_plot, 'jitter_loc_km', 'jitter_loc_km',
               'median date-to-date change of location error (km)',
               'S4a  Temporal jitter of the location error (x, y, depth) between consecutive acquisitions; 0 = smooth',
               fig_path.replace('.png', '_location.png'), snr, log_y=True)
    plot_lines(best, classical_plot, 'jitter_dv_pct', 'jitter_dv_pct',
               'median date-to-date change of dV error (% of max |true dV|)',
               'S4b  Temporal jitter of the dV error between consecutive acquisitions; 0 = smooth',
               fig_path.replace('.png', '_dV.png'), snr, log_y=True)

    if args.skip_album_figs:
        print('[5/6] per-album figures skipped (--skip-album-figs)')
        print('[6/6] skipped')
    else:
        print('[5/6] Per-album parameter recovery (red original, blue curv+dVL1, green classical)...')
        t0 = time.time()
        albums = [args.album] if args.album else sorted(set(truths) - skipped)
        for album in albums:
            truth = truths[album]
            scenario_dir = os.path.join(out_dir, truth['scenario'])
            os.makedirs(scenario_dir, exist_ok=True)
            series, metrics, guard_series, footer_items = [], {}, [], []
            for arm, (arm_label, color), style in zip(ARMS, ARMS.values(),
                                                      (dict(ls='-', lw=1.8, zorder=3), dict(ls='--', lw=1.8, zorder=3.5))):
                row = best[(best.album == album) & (best.method == f'{arm}|refine_guard_free')].iloc[0]
                seed = int(row['best_seed'])
                matched = matched_fit(kept[(album, arm, seed, 'refine_guard_free')], truth)
                label = f'PILA {arm_label}, refined + guard, free offset (seed {seed})'
                series.append((label, color, matched, pinned_mask(matched), style))
                metrics[arm] = row
                footer_items.append((arm, label))
                guard_series.append((kept[(album, arm, seed, 'guard')], color, f'guard start kept ({arm_label})'))
            matched = matched_fit(classical[album]['params'], truth)
            series.append(('classical per-date', COLOR_CLASSICAL, matched, pinned_mask(matched),
                           dict(ls=':', lw=2.4, zorder=4)))
            metrics['classical'] = classical_table[classical_table.album == album].iloc[0]
            footer_items.append(('classical', 'classical per-date'))
            plot_param_recovery(album, truth, series, metrics, None,
                                os.path.join(scenario_dir, f'{album}_param_recovery.png'), guard_series=guard_series,
                                title_line='truth vs PILA refined + guard, free offset: original (red) and curv+dVL1 '
                                           '(blue), each its own best-of-8 truth-free pick, vs classical per-date',
                                footer_items=footer_items)
            qa_sheet = os.path.join(PROJECT_ROOT, 'figures/multisource_k2_wide/data_qa_sweep/sheets', f'{album}.png')
            if not os.path.exists(qa_sheet):
                qa_sheet = os.path.join(PROJECT_ROOT, QA_SHEETS_DIR, f'{album}.png')
            if os.path.exists(qa_sheet):
                shutil.copy2(qa_sheet, os.path.join(scenario_dir, f'{album}_data_qa.png'))
            else:
                print(f'  MISSING data-QA sheet for {album}')
        print(f'  {len(albums)} figures in {time.time() - t0:.1f}s')

        print('[6/6] Per-album input / model / residual maps (one sheet per arm)...')
        t0 = time.time()
        if args.skip_maps:
            print('  skipped (--skip-maps)')
        for album in ([] if args.skip_maps else albums):
            truth = truths[album]
            with np.load(os.path.join(PROJECT_ROOT, ALBUMS_DIR, f'{album}.npz')) as handle:
                cube_mm = handle['los_asc_m'].astype(np.float64) * 1e3
            shape = cube_mm.shape
            data_flat = cube_mm.reshape(shape[0], -1)
            cl_model = classical_model_mm(mogi_model, classical[album]['params'], data_flat)
            for arm, (arm_label, color) in ARMS.items():
                seed_b = int(best[(best.album == album) & (best.method == f'{arm}|before')]['best_seed'].iloc[0])
                seed_f = int(best[(best.album == album) & (best.method == f'{arm}|refine_guard_free')]['best_seed'].iloc[0])
                run_b = load_run(album, seed_b, truth, arm=arm)
                run_f = load_run(album, seed_f, truth, arm=arm)
                before_phys_only = data_flat - run_b['phys_mm']
                before_phys_only = before_phys_only - before_phys_only.mean(axis=1, keepdims=True)   # own offset
                free_phys = render_physics_mm(mogi_model, run_f['free']['params_phys_best'])
                free_model = free_phys + run_f['free']['offset_best_mm'][:, None]
                free_phys_only = data_flat - free_model
                to_map = lambda flat: flat.reshape(shape)
                rows_spec = [
                    (f'PILA {arm_label} before (seed {seed_b})', STAGES['before'][3], to_map(run_b['phys_mm']),
                     to_map(data_flat - run_b['recon_mm']),
                     lambda t: f'(physics + mean offset only: {rms_mm(before_phys_only[t]):.1f} mm)',
                     run_b['params_dump']),
                    (f'PILA {arm_label} refined free (seed {seed_f})', color, to_map(free_model),
                     to_map(data_flat - run_f['lowrank_mm'] - free_model),
                     lambda t: f'(physics + offset only: {rms_mm(free_phys_only[t]):.1f} mm'
                               f'{"; guard" if run_f["free"]["chosen_start"][t] > 0 else ""})',
                     run_f['free']['params_phys_best']),
                    ('classical per-date', COLOR_CLASSICAL, to_map(cl_model), to_map(data_flat - cl_model), None,
                     classical[album]['params'])]
                plot_recon_maps(album, truth, run_b['x_km'], run_b['y_km'], cube_mm, rows_spec, args.n_dates,
                                os.path.join(out_dir, truth['scenario'], f'{album}_recon_maps_{arm_label.replace("+", "_")}.png'))
        print(f'  done in {time.time() - t0:.1f}s')

    print(f'Checks passed: PILA input == album (1e-3 mm); MogiK2 re-render == PILA physics (max {max(phys_errors):.1e} mm); '
          'before misfit == refine misfit_start; refined free + none misfits recompute (rel 1e-4 or 1e-4 mm RMS); '
          'finite misfits; 8 seeds per method; truth inside '
          'every parameter panel.')
    if skipped:
        print(f'WARNING: {len(skipped)} albums skipped (--allow-missing): figures are INCOMPLETE')
    print(f'Done in {time.time() - t_total:.1f}s. Output saved to {args.out_dir}/')


if __name__ == '__main__':
    main()
