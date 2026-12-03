#!/usr/bin/env python
# Usage:       python compare_k2_wide_refine.py [--out-dir figures/multisource_k2_wide/refine_compare]
#                  [--album W1_N1_staggered_n0250] [--skip-maps]
# Description: Compare PILA before / after offline per-date refinement (refine_k2_perdate.py) with the per-date
#              classical benchmark on the wide K=2 albums (W1, two Mogi 20 km apart), scored by the SAME shared scorer
#              (synthetic/multisource/nonstatic_scoring.py). Figures agreed with the user 2026-12-03:
#                fig1_success_summary_pct.png / _count.png : 5 bars per scenario (classical, PILA before refinement,
#                    refine only, refine + guard free offset, refine + guard no offset), bar = best-of-8 pick,
#                    dots = the 8 seeds; one panel per noise level.
#                fig2_misfit_vs_classical.png : per-date RMS of each method's OWN full model, PILA vs classical
#                    (before / refined free / refined none) and refined free vs truth (data - noise-free twin).
#                <scenario>/<album>_param_recovery.png : truth vs PILA refined + guard, free offset (red, solid) vs
#                    classical (green, dotted) on a real-date x axis; ticks on dates where the trap-guard start won.
#                <scenario>/<album>_recon_maps.png : input / model / residual maps (fixed-spaced dates).
#                <scenario>/<album>_data_qa.png : copy of the album data-QA sheet.
#                fig5_steps_100_vs_600.png : only when every refine100_offset*.npz exists (100-step rerun).
#              Best-of-8 picks are TRUTH-FREE: lowest summed misfit of that stage's own objective
#              (before: sum ||data - PILA physics - low-rank||^2; refined: the refinement objective).
#              Truth is used ONLY for scoring and for drawing.
# Notes:       Fig 2 panels 1-3 (like-for-like, review 2026-12-03): every method = 2 Mogi + its own best per-date
#              offset, PILA low-rank NOT used (classical has none). Panel 4 + CSV rms_* = each method's own objective:
#                PILA before      = data - (physics + low-rank)                            (fit_K2.npz xPB_mm)
#                PILA refined     = data - frozen low-rank - refined physics [- free offset] (sqrt(misfit / N_px))
#                classical        = data - (2 Mogi + offset)                               (per_date_rms.npy)
#                truth            = data - frozen low-rank - noise-free twin - best per-date offset
#                                   (truth under PILA's refinement objective, fair to the free-offset arm)
#              PILA's low-rank term holds only 0.35-1 mm RMS on these albums (residual check 2026-12-01), so it barely
#              helps PILA in this comparison. Refined physics maps are rendered with the classical Mogi forward model
#              (classical_k2_floor.MogiK2), after checking it reproduces PILA's own dumped physics fields.
#              Units: LOS mm (+ toward satellite), km, m^3.
# Date:        2026-12-03

import argparse
import glob
import json
import os
import re
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import classical_k2_floor as floor
from compare_k2_nonstatic import check_dates, find_models_dir, matched_fit
from plot_k2_nonstatic_param_recovery import (BOX, LOC_FLOOR_KM, PARAM_PANELS, loc_err_km,
                                              metric_text, pinned_mask)
from synthetic.multisource.make_pila_stack import load_ta69_geometry
from synthetic.multisource.nonstatic_scoring import LOC_TOL_KM, active_threshold_mm, score_run, truth_arrays

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ALBUMS_DIR = 'synthetic/multisource/pila_stacks_v2/albums_wide_k2'
PILA_ROOT = 'runs/multisource_k2_wide'
CLASSICAL_ROOT = 'runs/multisource_k2_wide_classical'
QA_SHEETS_DIR = 'figures/multisource_k2_wide/data_qa/sheets'
SCENARIOS = ['S3_static', 'N1_staggered', 'N2_opposite', 'N3_pulse', 'N4_moving']
SEEDS = list(range(1, 9))
# stage key -> (refine npz offset arm, params/misfit suffix, label, colour, hatch)
STAGES = {'before': ('none', 'start', 'PILA before refinement', 'tab:orange', None),
          'refine_only': ('free', 'A', 'PILA refine only (free offset)', '#f1948a', None),
          'refine_guard_free': ('free', 'best', 'PILA refine + guard, free offset', 'tab:red', None),
          'refine_guard_none': ('none', 'best', 'PILA refine + guard, no offset', 'tab:purple', '//')}
COLOR_CLASSICAL, COLOR_TRUTH = '#1e8449', 'k'
SNR_COLORS = {0.25: 'tab:blue', 0.5: 'tab:orange'}                          # noise scale -> colour (fig2)
PHYS_CHECK_MM = 1e-2            # MogiK2 re-render of PILA's own dumped physics must agree to 0.01 mm
MISFIT_CHECK_REL = 1e-4         # recomputed refined misfit vs saved misfit (relative)


# --------------------------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------------------------
def load_truths():
    """Noisy-album truth dicts keyed by album name."""
    truths = {}
    for path in sorted(glob.glob(os.path.join(PROJECT_ROOT, ALBUMS_DIR, 'W1_*_truth.json'))):
        if '_nonoise' not in path:
            with open(path) as handle:
                truth = json.load(handle)
            truths[truth['album']] = truth
    return truths


def run_models_dir(album, seed, arm='slot_resid'):
    """models/ dir of PILA run k2ns_<album>_<arm>_seed<seed> (arm = training recipe, e.g. slot_resid or
    slot_resid_curv15000_dvl1u300)."""
    run_root = os.path.join(PROJECT_ROOT, PILA_ROOT, f'k2ns_{album}_{arm}_seed{seed}')
    models = find_models_dir(run_root)
    if models is None:
        raise FileNotFoundError(f'no models dir under {run_root}')
    return models


def load_run(album, seed, truth, refine_name='refine', arm='slot_resid'):
    """One PILA run: fit dump + both refinement arms. Fields as flat [T, N] mm over the mask pixels."""
    basin = os.path.join(run_models_dir(album, seed, arm), 'basin_best')
    with np.load(os.path.join(basin, 'fit_K2.npz')) as fit:
        check_dates(fit['dates'], truth)                     # fit and truth on the same dates, same order
        mask = fit['mask'].astype(bool)
        run = {'params_dump': fit['params_phys'].astype(np.float64),
               'data_mm': fit['data_mm'].astype(np.float64)[:, mask],
               'phys_mm': fit['xP_src_mm'].astype(np.float64).sum(axis=1)[:, mask],
               'recon_mm': fit['xPB_mm'].astype(np.float64)[:, mask],
               'mask': mask, 'x_km': fit['xE_km'].astype(np.float64), 'y_km': fit['yN_km'].astype(np.float64)}
    run['lowrank_mm'] = run['recon_mm'] - run['phys_mm']        # frozen PILA residual (same as refine_k2_perdate)
    for offset_mode in ('none', 'free'):
        path = os.path.join(basin, f'{refine_name}_offset{offset_mode}.npz')
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with np.load(path) as ref:
            check_dates(ref['dates'], truth)
            run[offset_mode] = {key: ref[key] for key in ref.files if key not in ('dates', 'settings')}
    return run


# --------------------------------------------------------------------------------------------------------------------
# Per-run scoring
# --------------------------------------------------------------------------------------------------------------------
def stage_params(run, stage):
    arm, suffix = STAGES[stage][:2]
    return run[arm][f'params_phys_{suffix}'].astype(np.float64)


def stage_misfit(run, stage):
    """Per-date misfit [T] (mm^2) of the stage's own objective."""
    arm, suffix = STAGES[stage][:2]
    return run[arm][f'misfit_{suffix}'].astype(np.float64)


def date_all_correct(table):
    """Per date: True if every ACTIVE source that date succeeded, False if any failed, NaN if none active."""
    out = np.full(int(table['date_index'].max()) + 1, np.nan)
    for t, rows in table[table['active']].groupby('date_index'):
        out[t] = float(rows['success'].astype(bool).all())
    return out


# --------------------------------------------------------------------------------------------------------------------
# Figure 1: success summary
# --------------------------------------------------------------------------------------------------------------------
def plot_fig1(runs, best, classical, as_percent, out_png):
    """Bars = best-of-8 per stage (classical: its single run), dots = 8 seeds; one panel per noise level."""
    methods = [('classical', 'classical per-date', COLOR_CLASSICAL, None)] + \
              [(key, label, color, hatch) for key, (_, _, label, color, hatch) in STAGES.items()]
    noise_levels = sorted(runs['noise_scale'].unique())
    fig, axes = plt.subplots(1, len(noise_levels), figsize=(9.5 * len(noise_levels) + 3.5, 5.6), squeeze=False)
    width = 0.16
    for axis, noise in zip(axes[0], noise_levels):
        for s_index, scenario in enumerate(SCENARIOS):
            album = f'W1_{scenario}_n{int(round(noise * 1000)):04d}'
            crow = classical[classical['album'] == album].iloc[0]
            n_active = int(crow['n_active'])
            scale = 100.0 / n_active if as_percent else 1.0
            for m_index, (key, label, color, hatch) in enumerate(methods):
                x = s_index + (m_index - (len(methods) - 1) / 2) * width
                if key == 'classical':
                    n_ok = int(crow['n_success'])
                else:
                    n_ok = int(best[(best['album'] == album) & (best['stage'] == key)]['n_success'].iloc[0])
                    seeds = runs[(runs['album'] == album) & (runs['stage'] == key)]['n_success'].to_numpy()
                    jitter = np.linspace(-0.25, 0.25, len(seeds)) * width
                    axis.plot(x + jitter, seeds * scale, '.', color='0.15', ms=4, zorder=5)
                axis.bar(x, n_ok * scale, width, color=color, hatch=hatch, edgecolor='0.3', lw=0.5,
                         label=label if s_index == 0 else None)
                if as_percent:                                       # user asked for both: % axis + count label
                    axis.text(x, n_ok * scale + 1.5, f'{n_ok}/{n_active}', ha='center', va='bottom', fontsize=6.5,
                              rotation=90)
                else:
                    axis.text(x, n_ok + 0.5, f'{n_ok}', ha='center', va='bottom', fontsize=7)
            if not as_percent:
                axis.plot([s_index - 0.45, s_index + 0.45], [n_active] * 2, '-', color='0.3', lw=1.2,
                          label='n active source-dates' if s_index == 0 else None)
                axis.plot([s_index - 0.45, s_index + 0.45], [0.8 * n_active] * 2, ':', color='0.3', lw=1.2,
                          label='80 % run-success bar' if s_index == 0 else None)
        if as_percent:
            axis.axhline(80, color='0.3', ls=':', lw=1.2, label='80 % run-success bar')
            axis.set_ylim(0, 118)
            axis.set_ylabel('Active source-dates correct (%)')
        else:
            axis.set_ylabel('Active source-dates correct (count)')
        snr = runs[runs['noise_scale'] == noise]['album_snr'].median()
        axis.set_title(f'noise x{noise} E1  (album SNR ~{snr:.0f})')
        axis.set_xticks(range(len(SCENARIOS)))
        axis.set_xticklabels(SCENARIOS)
        axis.set_xlabel('Scenario (W1 wide layout, K=2 Mogi)')
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker='.', color='0.15', ls='none', ms=6))
    labels.append('one PILA seed (8 per bar)')
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.83, 0.5), fontsize=9)
    fig.suptitle('Wide K=2 albums: PILA before / after per-date refinement vs classical per-date\n'
                 'bar = PILA best-of-8 (lowest own misfit, truth-free pick); classical = one run (12 cold starts per date); '
                 'success = loc err < 1.5 km, '
                 '|depth err| < 50 %, |dV err| < 50 %', fontsize=11)
    plt.tight_layout(rect=[0, 0, 0.82, 0.93])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 2: misfit vs classical / truth
# --------------------------------------------------------------------------------------------------------------------
def plot_fig2(dates_table, out_png):
    """Per-date RMS scatter, best-of-8 picks coloured by noise level, all seeds faint grey behind."""
    panels = [('before', 'classical'), ('refine_guard_free', 'classical'), ('refine_guard_none', 'classical'),
              ('refine_guard_free', 'truth')]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8))
    all_rms = dates_table[[c for c in dates_table.columns if c.startswith(('rms_', 'physoff_'))]].to_numpy().ravel()
    low, high = np.nanpercentile(all_rms, 0.5) * 0.8, np.nanpercentile(all_rms, 99.8) * 1.2
    for axis, (stage, ref) in zip(axes, panels):
        x_col = f'rms_{ref}'
        y_col = f'physoff_{stage}' if ref == 'classical' else f'rms_{stage}'
        pool = dates_table[dates_table['stage'] == stage]
        others = pool[~pool['is_pick']]
        axis.plot(others[x_col], others[y_col], '.', color='0.8', ms=2.5, zorder=1)
        picks = pool[pool['is_pick']]
        for noise, color in SNR_COLORS.items():
            subset = picks[picks['noise_scale'] == noise]
            ok = subset['date_ok'] == 1.0
            bad = subset['date_ok'] == 0.0
            none = subset['date_ok'].isna()
            axis.plot(subset[x_col][ok], subset[y_col][ok], 'o', color=color, ms=4, zorder=3)
            axis.plot(subset[x_col][bad], subset[y_col][bad], 'o', mfc='none', mec=color, ms=4.5, mew=1.0, zorder=3)
            axis.plot(subset[x_col][none], subset[y_col][none], 's', color=color, ms=2, alpha=0.5, zorder=2)
        axis.plot([low, high], [low, high], 'k-', lw=1)
        ratio = picks[y_col] / picks[x_col]
        active_ratio = ratio[picks['date_ok'].notna()]                 # dates with >= 1 active source
        above = float((ratio > 1.0 + 1e-6).mean() * 100)
        word = 'PILA above 1:1 (fits worse)' if ref == 'classical' else 'PILA above 1:1'
        axis.text(0.03, 0.97, f'best-of-8 dates: {word} on {above:.0f} %\nmedian ratio PILA / {ref}: all dates '
                              f'{float(ratio.median()):.3f},\nactive-source dates {float(active_ratio.median()):.3f}',
                  transform=axis.transAxes, va='top', fontsize=8, bbox=dict(fc='white', ec='0.7'))
        axis.set_xscale('log')
        axis.set_yscale('log')
        axis.set_xlim(low, high)
        axis.set_ylim(low, high)
        axis.set_aspect('equal')
        # plain-number ticks (log axes otherwise print overlapping '3x10^0' labels)
        ticks = [t for t in (1, 2, 3, 4, 6, 10, 15, 20) if low <= t <= high]
        for sub_axis in (axis.xaxis, axis.yaxis):
            sub_axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            sub_axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
            sub_axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ref_label = 'classical per-date RMS (mm)' if ref == 'classical' else \
            'truth RMS (mm), same objective as PILA'
        axis.set_xlabel(ref_label)
        axis.set_ylabel(f'{STAGES[stage][2]} RMS (mm)' + ('\nphysics + own offset' if ref == 'classical'
                                                             else '\nown objective'))
        axis.set_title(f'{STAGES[stage][2]}\nvs {ref}' + ('\n(truth = data - low-rank - noise-free twin - offset)'
                       if ref == 'truth' else ''), fontsize=10)
    handles = [Line2D([], [], marker='o', color=c, ls='none', ms=5, label=f'best-of-8, noise x{n}: all active correct')
               for n, c in SNR_COLORS.items()]
    handles += [Line2D([], [], marker='o', mfc='none', mec=c, ls='none', ms=5, label=f'best-of-8, noise x{n}: a source failed')
                for n, c in SNR_COLORS.items()]
    handles += [Line2D([], [], marker='s', color='0.4', ls='none', ms=3, label='date with no active source'),
                Line2D([], [], marker='.', color='0.75', ls='none', ms=5, label='other seeds (not picked)'),
                Line2D([], [], color='k', label='1:1 line')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Per-date misfit RMS. Panels 1-3 like-for-like with classical: every method = 2 Mogi + its own best '
                 'per-date offset (PILA low-rank NOT used). Panel 4: refined PILA vs the TRUE sources under the same '
                 'objective\n(data - frozen low-rank - 2 Mogi - offset); below 1:1 = the fit absorbs noise better than '
                 'truth (not an error by itself; truth is not a floor)', fontsize=10)
    plt.tight_layout(rect=[0, 0.14, 1, 0.91])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 3: per-album parameter recovery (layout of plot_k2_nonstatic_param_recovery.py)
# --------------------------------------------------------------------------------------------------------------------
def clip_dv_to_truth(axis, dates, truth_values, series, src, index):
    """Zoom the dV panel on the truth range; fitted values off scale drawn as triangles on the panel edge."""
    span = truth_values.max() - truth_values.min()
    pad = max(0.5 * span, 0.5 * np.abs(truth_values).max(), 1.0)
    low, high = truth_values.min() - pad, truth_values.max() + pad
    axis.set_ylim(low, high)
    for _, color, matched, _, _ in series:
        values = matched[:, src, index]
        for side, marker, mask in ((high, '^', values > high), (low, 'v', values < low)):
            if mask.any():
                axis.plot(dates[mask], np.full(mask.sum(), side), marker, color=color, ms=6, ls='none', clip_on=False)


def snr_text(truth):
    """Album SNR for titles; noise-free albums (noise scale 0) have no SNR."""
    snr = truth.get('snr_peak_over_rms')
    return 'inf (noise-free)' if snr is None else f'{snr:.1f}'


def plot_param_recovery(album, truth, series, metrics, guard_dates, out_png, guard_series=None, title_line=None,
                        footer_items=None):
    """Truth vs PILA refined (free offset) vs classical against the REAL acquisition dates (irregular 12-60 day
    gaps: on an epoch-index axis a truth ramp that is linear in time looks kinked); ticks = guard-won dates.
    Optional (noise-sweep script): guard_series = [(mask [T], colour, label)] replaces guard_dates, title_line replaces
    the 2nd title line, footer_items = [(metrics key, name)] replaces the two default footer lines."""
    if guard_series is None:
        guard_series = [(guard_dates, STAGES['refine_guard_free'][3], 'guard start kept (refined free)')]
    truth_params, peaks_mm = truth_arrays(truth)
    active = peaks_mm >= active_threshold_mm(truth)
    epochs = np.array([np.datetime64(f'{d[:4]}-{d[4:6]}-{d[6:]}') for d in truth['dates']])
    n_cols = len(PARAM_PANELS) + 1
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'legend.fontsize': 8, 'lines.linewidth': 1.7})
    fig, axes = plt.subplots(2, n_cols, figsize=(4.6 * n_cols + 4.5, 7.6), squeeze=False)
    for src in range(2):
        for col, (index, name, unit) in enumerate(PARAM_PANELS):
            axis = axes[src][col]
            for label, color, matched, pinned, style in series:
                axis.plot(epochs, matched[:, src, index], color=color, label=label, **style)
                if pinned[:, src].any():
                    axis.plot(epochs[pinned[:, src]], matched[pinned[:, src], src, index], 'x', color=color, ms=5,
                              ls='none', label=f'{label}: pinned on box' if col == 0 else None)
            axis.plot(epochs, truth_params[:, src, index], '--', color=COLOR_TRUTH, lw=2.2, zorder=10, label='truth')
            if index == 3:
                axis.axhline(0.0, color='0.6', lw=0.8)
                clip_dv_to_truth(axis, epochs, truth_params[:, src, index], series, src, index)
            axis.set_title(f'source {src}: {name}')
            axis.set_ylabel(f'{name} ({unit})')
        axis = axes[src][n_cols - 1]
        for label, color, matched, _, style in series:
            axis.plot(epochs, np.maximum(loc_err_km(matched, truth_params)[:, src], LOC_FLOOR_KM), color=color,
                      label=label, **style)
        axis.axhline(LOC_TOL_KM, color='0.45', ls='-.', label=f'success limit {LOC_TOL_KM} km')
        axis.set_yscale('log')
        axis.set_ylim(0.5 * LOC_FLOOR_KM, 50.0)
        axis.set_title(f'source {src}: location error')
        axis.set_ylabel('location error (km)')
        for col in range(n_cols):
            axis = axes[src][col]
            limits = axis.get_ylim()
            axis.fill_between(epochs, *limits, where=active[:, src], color='0.88', zorder=0,
                              label='source active (detectable)' if col == 0 else None)
            axis.set_ylim(*limits)
            # guard ticks: short red marks just inside the bottom edge on dates where the guard start was kept
            for g_index, (g_mask, g_color, g_label) in enumerate(guard_series):
                if g_mask.any():                       # several series stack upwards so they do not overlap
                    axis.plot(epochs[g_mask], np.full(g_mask.sum(), 0.03 + 0.045 * g_index), '|', color=g_color,
                              ms=9, mew=1.6, transform=axis.get_xaxis_transform(), clip_on=False, zorder=11,
                              label=g_label if col == 0 else None)
            axis.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
            axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(axis.xaxis.get_major_locator()))
            axis.set_xlabel('Date')

    # --- Sanity check: truth line present, finite and inside the y-limits on every parameter panel ---
    problems = []
    for src in range(2):
        for col, (index, name, _) in enumerate(PARAM_PANELS):
            axis = axes[src][col]
            truth_lines = [line for line in axis.get_lines() if line.get_label() == 'truth']
            low, high = axis.get_ylim()
            values = truth_params[:, src, index]
            if len(truth_lines) != 1 or not np.isfinite(values).all() or values.min() < low or values.max() > high:
                problems.append(f'source {src} {name}')
    if problems:
        raise RuntimeError(f'{album}: truth line missing or outside axis on: {", ".join(problems)}')

    handles, labels = {}, []
    for axis in axes.ravel():
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
                labels.append(label)
    if any(line.get_marker() in ('^', 'v') for axis in axes.ravel() for line in axis.get_lines()):
        handles['fitted dV off scale (triangle on panel edge)'] = Line2D([], [], marker='^', ls='none', color='0.4')
        labels.append('fitted dV off scale (triangle on panel edge)')
    fig.legend([handles[label] for label in labels], labels, loc='center left', bbox_to_anchor=(0.835, 0.55),
               fontsize=9, framealpha=0.95)
    if title_line is None:
        title_line = ('truth vs PILA after per-date refinement + guard, free offset (best-of-8, truth-free pick) vs '
                      'classical per-date; slots matched to true sources per date; x = acquisition date')
    fig.suptitle(f"{album}   [K=2 Mogi, W1 wide, {truth['scenario']}]   album SNR {snr_text(truth)}, "
                 f"noise x{truth['noise_scale']} E1\n{title_line}", fontsize=12)
    if footer_items is None:
        footer_items = [('refine_guard_free', STAGES['refine_guard_free'][2]), ('classical', 'classical per-date')]
    footer = '\n'.join(f'{name}: {metric_text(metrics.get(key))}' for key, name in footer_items)
    footer += ('\nSuccess per active source-date = loc err < 1.5 km, |depth err| < 50 %, |dV err| < 50 %; '
               'run PASS = >= 80 % of active source-dates. Grey = source detectable (own peak >= '
               f'{active_threshold_mm(truth):.1f} mm). Ticks at the panel bottom = dates where the trap-guard start was kept.')
    fig.text(0.5, 0.01, footer, ha='center', va='bottom', fontsize=9, color='0.15')
    fig.tight_layout(rect=[0, 0.10, 0.83, 0.92])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 4: per-album input / model / residual maps (layout of plot_k2_nonstatic_recon_maps.py)
# --------------------------------------------------------------------------------------------------------------------
def render_physics_mm(mogi_model, params):
    """Sum of the two Mogi LOS fields [T, N] mm for params [T, 2, 4] (NaN rows for non-finite params)."""
    out = np.full((params.shape[0], mogi_model.xE_m.numel()), np.nan)
    for t in range(params.shape[0]):
        if np.isfinite(params[t]).all():
            out[t] = (mogi_model.unit_fields(params[t, :, :3].reshape(-1)) * params[t, :, 3][:, None]).sum(axis=0)
    return out


def classical_model_mm(mogi_model, params, data_mm):
    """Classical 2 Mogi + offset model [T, N] mm rebuilt with its own linear solve; dV checked against the saved dV."""
    model = np.full_like(data_mm, np.nan)
    for t in range(data_mm.shape[0]):
        if not np.isfinite(params[t]).all():
            continue
        coeffs, residual = mogi_model.solve_linear(params[t, :, :3].reshape(-1), data_mm[t])
        if not np.allclose(coeffs[:2], params[t, :, 3], rtol=1e-4, atol=1.0):
            raise RuntimeError(f'date {t}: rebuilt classical dV {coeffs[:2]} != saved {params[t, :, 3]}')
        model[t] = residual + data_mm[t]
    return model


def rms_mm(field_mm):
    return float(np.sqrt(np.nanmean(field_mm ** 2)))


def plot_recon_maps(album, truth, x_km, y_km, data_mm, rows_spec, n_dates, out_png):
    """rows_spec: list of (row label, colour, model [T,ny,nx], residual [T,ny,nx], extra-title fn, centres [T,2,4])."""
    n_epoch = data_mm.shape[0]
    dates = np.unique(np.linspace(0, n_epoch - 1, n_dates).round().astype(int))
    truth_params, _ = truth_arrays(truth)
    vmax_mm = max(float(np.nanpercentile(np.abs(data_mm[dates]), 99.9)), 1.0)
    rows = [('input (what PILA and classical see)', None, 'input')]
    for spec_index, spec in enumerate(rows_spec):
        rows += [(f'{spec[0]}: model', spec_index, 'model'), (f'{spec[0]}: residual', spec_index, 'residual')]
    fig, axes = plt.subplots(len(rows), len(dates), figsize=(2.55 * len(dates) + 3.6, 2.45 * len(rows)),
                             squeeze=False, gridspec_kw={'hspace': 0.6, 'wspace': 0.12, 'top': 0.92, 'bottom': 0.04})
    for col, t in enumerate(dates):
        for row, (row_name, spec_index, kind) in enumerate(rows):
            axis = axes[row, col]
            if kind == 'input':
                field, title = data_mm[t], f'input  RMS {rms_mm(data_mm[t]):.1f} mm'
            else:
                label, color, model, residual, extra, centres = rows_spec[spec_index]
                field = model[t] if kind == 'model' else residual[t]
                title = f'{kind}  RMS {rms_mm(field):.1f} mm'
                if kind == 'residual' and extra is not None:
                    title += '\n' + extra(t)
            if np.nanpercentile(np.abs(field), 99.9) > vmax_mm:
                title += f'\nSATURATED (peak {np.nanmax(np.abs(field)):.0f} mm)'
            image = axis.pcolormesh(x_km, y_km, field, cmap='RdBu_r', vmin=-vmax_mm, vmax=vmax_mm, shading='auto',
                                    rasterized=True)
            axis.set_aspect('equal')
            axis.set_title(f"{truth['dates'][t]}  {title}" if row == 0 else title, fontsize=7)
            axis.tick_params(labelsize=6)
            axis.plot(truth_params[t, :, 0], truth_params[t, :, 1], '+', color='k', ms=8, mew=1.4, ls='none')
            if spec_index is not None:
                centres = rows_spec[spec_index][5][t]
                axis.plot(centres[:, 0], centres[:, 1], 'o', mfc='none', mec=rows_spec[spec_index][1], ms=7, mew=1.4,
                          ls='none')
            if col == 0:
                axis.set_ylabel(f'{row_name}\nNorth (km)', fontsize=7)
            if row == len(rows) - 1:
                axis.set_xlabel('East (km)', fontsize=7)
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.5, pad=0.015, location='right')
    colorbar.set_label('LOS displacement (mm, + toward satellite)', fontsize=9)
    handles = [Line2D([], [], marker='+', color='k', ls='none', ms=8, mew=1.4, label='true source centre')]
    handles += [Line2D([], [], marker='o', mfc='none', mec=spec[1], ls='none', ms=7, mew=1.4, label=f'{spec[0]} centre')
                for spec in rows_spec]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.995, 0.92), fontsize=8, framealpha=0.95)
    fig.suptitle(f"{album}   [{truth['scenario']}]   album SNR {snr_text(truth)}\n"
                 f'input / model / residual per date; ONE colour scale for all panels (+-{vmax_mm:.0f} mm). '
                 'PILA before: model = physics, residual = input - low-rank - physics. PILA refined: model = physics + offset, '
                 'residual = input - frozen low-rank - physics - offset (what refinement minimised). '
                 'Classical: model = 2 Mogi + offset', fontsize=9, y=0.975)
    fig.savefig(out_png, dpi=130, bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 5: 100 vs 600 Adam steps
# --------------------------------------------------------------------------------------------------------------------
def plot_fig5(runs600, runs100, misfit_pairs, out_png):
    """Best-of-8 success 100 vs 600 steps per album + per-date misfit ratio histogram (all seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.4), gridspec_kw={'width_ratios': [2.2, 1]})
    axis = axes[0]
    albums = sorted(runs600['album'].unique())
    width = 0.2
    bars = [('refine_guard_free', 600, runs600, 'tab:red', None), ('refine_guard_free', 100, runs100, '#f1948a', None),
            ('refine_guard_none', 600, runs600, 'tab:purple', '//'), ('refine_guard_none', 100, runs100, '#d2b4de', '//')]
    for b_index, (stage, steps, table, color, hatch) in enumerate(bars):
        for a_index, album in enumerate(albums):
            rows = table[(table['album'] == album) & (table['stage'] == stage)]
            pick = rows.loc[rows['misfit_sum'].idxmin()]
            x = a_index + (b_index - 1.5) * width
            axis.bar(x, 100 * pick['n_success'] / pick['n_active'], width, color=color, hatch=hatch, edgecolor='0.3',
                     lw=0.5, label=f"{STAGES[stage][2]}, {steps} steps" if a_index == 0 else None)
    axis.set_xticks(range(len(albums)))
    axis.set_xticklabels([a.replace('W1_', '') for a in albums], rotation=30, ha='right', fontsize=8)
    axis.set_ylabel('Active source-dates correct (%, best-of-8)')
    axis.set_ylim(0, 122)                                            # headroom: legend above the bars
    axis.legend(fontsize=8, loc='upper center', ncol=2)
    axis.set_title('Success: 100 vs 600 Adam steps')
    axis = axes[1]
    for arm, color in (('free', 'tab:red'), ('none', 'tab:purple')):
        ratio = misfit_pairs[arm]
        axis.hist(np.log10(ratio), bins=60, histtype='step', color=color, lw=1.6,
                  label=f'offset {arm}: median {np.median(ratio):.4f}, >1 % worse on {100 * np.mean(ratio > 1.01):.0f} %')
    axis.axvline(0, color='k', lw=1)
    axis.set_xlabel('log10( misfit 100 steps / misfit 600 steps )  per date')
    axis.set_ylabel('Number of dates (all 80 runs)')
    axis.legend(fontsize=8, loc='upper right')
    axis.set_title('Per-date misfit after refinement + guard')
    fig.suptitle('Convergence check of the per-date refinement (same runs, same starts, 100 vs 600 Adam steps)')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default='figures/multisource_k2_wide/refine_compare')
    parser.add_argument('--album', help='per-album figures for this album only (fig1/2/5 always use all)')
    parser.add_argument('--skip-maps', action='store_true', help='skip the input/model/residual map figures')
    parser.add_argument('--n-dates', type=int, default=6)
    args = parser.parse_args()
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    t_total = time.time()
    checks = []

    print('[1/7] Loading truth, albums, classical...')
    truths = load_truths()
    if len(truths) != 10:
        raise RuntimeError(f'expected 10 W1 albums, found {len(truths)}')
    geometry = load_ta69_geometry()
    mogi_model = floor.MogiK2(geometry)
    album_mm, nonoise_mm, classical = {}, {}, {}
    for album, truth in truths.items():
        with np.load(os.path.join(PROJECT_ROOT, ALBUMS_DIR, f'{album}.npz')) as handle:
            album_mm[album] = handle['los_asc_m'].astype(np.float64) * 1e3
        with np.load(os.path.join(PROJECT_ROOT, ALBUMS_DIR, f'{album}_nonoise.npz')) as handle:
            nonoise_mm[album] = handle['los_asc_m'].astype(np.float64) * 1e3
        cdir = os.path.join(PROJECT_ROOT, CLASSICAL_ROOT, album)
        params = np.load(os.path.join(cdir, 'per_date_params.npy')).astype(np.float64)
        summary, table = score_run(params, truth)
        classical[album] = dict(params=params, rms=np.load(os.path.join(cdir, 'per_date_rms.npy')).astype(np.float64),
                                summary=summary, table=table)
    print(f'  {len(truths)} albums; album cube shape={album_mm[album].shape}, dtype={album_mm[album].dtype}')

    print('[2/7] Loading + scoring 80 PILA runs (4 stages each)...')
    t0 = time.time()
    run_rows, date_rows, runs = [], [], {}
    for album, truth in truths.items():
        flat_album = album_mm[album].reshape(album_mm[album].shape[0], -1)
        flat_nonoise = nonoise_mm[album].reshape(flat_album.shape)
        for seed in SEEDS:
            run = load_run(album, seed, truth)
            runs[(album, seed)] = run
            n_px = run['data_mm'].shape[1]
            # --- Checks: PILA input == album; MogiK2 reproduces PILA physics; misfits recompute ---
            if not run['mask'].all():
                raise RuntimeError(f'{album} s{seed}: masked pixels (W1 albums are dense; map code assumes it)')
            input_err = float(np.abs(run['data_mm'] - flat_album).max())
            phys_diff = np.abs(render_physics_mm(mogi_model, run['params_dump']) - run['phys_mm'])
            if not np.isfinite(phys_diff).all():
                raise RuntimeError(f'{album} s{seed}: non-finite PILA params or physics in the dump')
            phys_err = float(phys_diff.max())
            if input_err > 1e-3 or phys_err > PHYS_CHECK_MM:
                raise RuntimeError(f'{album} s{seed}: input err {input_err:.2e} mm / physics re-render err {phys_err:.2e} mm')
            if not np.allclose(run['none']['params_phys_start'], run['params_dump'], rtol=1e-4, atol=1e-3 * np.abs(
                    run['params_dump']).max(axis=(0, 1))):
                raise RuntimeError(f'{album} s{seed}: refine start params != dump params')
            before_ms = ((run['data_mm'] - run['recon_mm']) ** 2).sum(axis=1)
            rel = np.abs(before_ms - run['none']['misfit_start']) / np.maximum(before_ms, 1e-9)
            if not np.isfinite(rel).all() or rel.max() > MISFIT_CHECK_REL:
                raise RuntimeError(f'{album} s{seed}: before misfit != refine misfit_start (rel {rel.max():.1e})')
            refined_phys = render_physics_mm(mogi_model, run['free']['params_phys_best'])
            refined_res = run['data_mm'] - run['lowrank_mm'] - refined_phys - run['free']['offset_best_mm'][:, None]
            rel = np.abs((refined_res ** 2).sum(axis=1) - run['free']['misfit_best']) / run['free']['misfit_best']
            if not np.isfinite(rel).all() or rel.max() > MISFIT_CHECK_REL:
                raise RuntimeError(f'{album} s{seed}: refined-free misfit does not recompute (rel {rel.max():.1e})')
            checks.append(phys_err)
            # truth under PILA's refinement objective (fair to the free-offset arm): data - this run's frozen
            # low-rank - noise-free twin - best per-date constant offset. Without the offset, the APS per-date
            # mean (median |mean| ~0.5 x noise RMS) made truth look far worse than any fit.
            truth_resid = run['data_mm'] - run['lowrank_mm'] - flat_nonoise
            truth_resid = truth_resid - truth_resid.mean(axis=1, keepdims=True)
            truth_rms = np.sqrt(np.mean(truth_resid ** 2, axis=1))
            for stage in STAGES:
                summary, table = score_run(stage_params(run, stage), truth)
                misfit = stage_misfit(run, stage)
                run_rows.append(dict(album=album, scenario=truth['scenario'], noise_scale=truth['noise_scale'],
                                     album_snr=truth['snr_peak_over_rms'], seed=seed, stage=stage,
                                     misfit_sum=float(misfit.sum()), **{k: summary[k] for k in (
                                         'n_success', 'n_active', 'success_frac', 'run_success', 'n_false_detection',
                                         'median_loc_err_km', 'median_abs_depth_err_pct', 'median_abs_dV_err_pct')}))
                ok = date_all_correct(table)
                rms_stage = np.sqrt(misfit / n_px)               # own objective (incl. frozen low-rank)
                # like-for-like with classical (2 Mogi + free offset): physics only, own best per-date offset;
                # no low-rank term (classical has none) and an offset for every stage (classical has one)
                phys_stage = run['phys_mm'] if stage == 'before' else render_physics_mm(mogi_model, stage_params(run, stage))
                if not np.isfinite(phys_stage).all():
                    raise RuntimeError(f'{album} s{seed} {stage}: non-finite refined params')
                phys_resid = run['data_mm'] - phys_stage
                rms_physoff = np.sqrt(((phys_resid - phys_resid.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
                for t in range(len(misfit)):
                    date_rows.append(dict(album=album, noise_scale=truth['noise_scale'], seed=seed, stage=stage,
                                          date_index=t, rms_stage=rms_stage[t], rms_physoff=rms_physoff[t], rms_classical=classical[album]['rms'][t],
                                          rms_truth=truth_rms[t], date_ok=ok[t] if t < len(ok) else np.nan))
    runs_table = pd.DataFrame(run_rows)
    print(f'  {len(runs)} runs scored in {time.time() - t0:.1f}s; max MogiK2-vs-PILA physics diff {max(checks):.2e} mm')

    print('[3/7] Best-of-8 picks (truth-free: lowest summed own misfit)...')
    best = runs_table.loc[runs_table.groupby(['album', 'stage'])['misfit_sum'].idxmin()].copy()
    best = best.rename(columns={'seed': 'best_seed'})
    passes = runs_table.groupby(['album', 'stage'])['run_success'].agg(['sum', 'count']).reset_index()
    best = best.merge(passes.rename(columns={'sum': 'n_run_success', 'count': 'n_runs'}), on=['album', 'stage'])
    classical_table = pd.DataFrame([dict(album=a, **{k: c['summary'][k] for k in (
        'n_success', 'n_active', 'success_frac', 'run_success', 'n_false_detection', 'median_loc_err_km',
        'median_abs_depth_err_pct', 'median_abs_dV_err_pct')}) for a, c in classical.items()])
    runs_table.to_csv(os.path.join(out_dir, 'runs.csv'), index=False, float_format='%.5g')
    best.to_csv(os.path.join(out_dir, 'bestof8.csv'), index=False, float_format='%.5g')
    classical_table.to_csv(os.path.join(out_dir, 'classical.csv'), index=False, float_format='%.5g')
    for album in sorted(truths):
        line = ' '.join(f"{s}={int(best[(best.album == album) & (best.stage == s)].n_success.iloc[0])}" for s in STAGES)
        crow = classical_table[classical_table.album == album].iloc[0]
        print(f"  {album}: classical={int(crow.n_success)}/{int(crow.n_active)}  {line}")

    print('[4/7] Fig 1 (success summary, % and count) + Fig 2 (misfit)...')
    plot_fig1(runs_table, best, classical_table, True, os.path.join(out_dir, 'fig1_success_summary_pct.png'))
    plot_fig1(runs_table, best, classical_table, False, os.path.join(out_dir, 'fig1_success_summary_count.png'))
    dates_table = pd.DataFrame(date_rows)
    pick_keys = set(zip(best['album'], best['stage'], best['best_seed']))
    dates_table['is_pick'] = [(a, s, sd) in pick_keys for a, s, sd in
                              zip(dates_table['album'], dates_table['stage'], dates_table['seed'])]
    # wide form per (album, seed, date): rms of every stage on one row, so panels can pair stage vs classical/truth
    keys = ['album', 'noise_scale', 'seed', 'date_index']
    wide = dates_table.pivot_table(index=keys, columns='stage', values='rms_stage').add_prefix('rms_').reset_index()
    wide = wide.merge(dates_table.pivot_table(index=keys, columns='stage', values='rms_physoff')
                      .add_prefix('physoff_').reset_index(), on=keys)
    if len(wide) != len(dates_table) // len(STAGES):
        raise RuntimeError('fig2 table: pivot lost or duplicated rows')
    long_rows = []
    for stage in STAGES:
        part = dates_table[dates_table['stage'] == stage][['album', 'noise_scale', 'seed', 'date_index', 'stage',
                                                             'rms_classical', 'rms_truth', 'date_ok', 'is_pick']]
        long_rows.append(part.merge(wide, on=['album', 'noise_scale', 'seed', 'date_index']))
    fig2_table = pd.concat(long_rows, ignore_index=True)
    fig2_table.to_csv(os.path.join(out_dir, 'per_date_rms.csv'), index=False, float_format='%.5g')
    plot_fig2(fig2_table, os.path.join(out_dir, 'fig2_misfit_vs_classical.png'))

    print('[5/7] Per-album parameter-recovery figures + data-QA sheet copies...')
    t0 = time.time()
    albums = [args.album] if args.album else sorted(truths)
    for album in albums:
        truth = truths[album]
        scenario_dir = os.path.join(out_dir, truth['scenario'])
        os.makedirs(scenario_dir, exist_ok=True)
        series, metrics = [], {}
        # user 2026-12-03: only refined PILA (red, solid) and classical (green, dotted, drawn on top so it stays
        # visible where the two overlap)
        row = best[(best['album'] == album) & (best['stage'] == 'refine_guard_free')].iloc[0]
        matched = matched_fit(stage_params(runs[(album, int(row['best_seed']))], 'refine_guard_free'), truth)
        series.append((f"{STAGES['refine_guard_free'][2]} (seed {int(row['best_seed'])})",
                       STAGES['refine_guard_free'][3], matched, pinned_mask(matched), dict(ls='-', lw=1.8, zorder=3)))
        metrics['refine_guard_free'] = row
        matched = matched_fit(classical[album]['params'], truth)
        series.append(('classical per-date', COLOR_CLASSICAL, matched, pinned_mask(matched),
                       dict(ls=':', lw=2.4, zorder=4)))
        metrics['classical'] = classical_table[classical_table['album'] == album].iloc[0]
        free_seed = int(best[(best['album'] == album) & (best['stage'] == 'refine_guard_free')]['best_seed'].iloc[0])
        guard_dates = runs[(album, free_seed)]['free']['chosen_start'] > 0
        plot_param_recovery(album, truth, series, metrics, guard_dates,
                            os.path.join(scenario_dir, f'{album}_param_recovery.png'))
        qa_sheet = os.path.join(PROJECT_ROOT, QA_SHEETS_DIR, f'{album}.png')
        if os.path.exists(qa_sheet):
            shutil.copy2(qa_sheet, os.path.join(scenario_dir, f'{album}_data_qa.png'))
        else:
            print(f'  MISSING data-QA sheet {qa_sheet}')
    print(f'  {len(albums)} figures in {time.time() - t0:.1f}s')

    print('[6/7] Per-album input / model / residual maps...')
    t0 = time.time()
    if not args.skip_maps:
        for album in albums:
            truth = truths[album]
            shape = album_mm[album].shape
            data_flat = album_mm[album].reshape(shape[0], -1)
            seed_before = int(best[(best.album == album) & (best.stage == 'before')]['best_seed'].iloc[0])
            seed_free = int(best[(best.album == album) & (best.stage == 'refine_guard_free')]['best_seed'].iloc[0])
            run_b, run_f = runs[(album, seed_before)], runs[(album, seed_free)]
            x_km, y_km = run_b['x_km'], run_b['y_km']
            grid = geometry['grid']
            if not (np.allclose(np.asarray(grid['xE_m']).reshape(x_km.shape) / 1e3, x_km, atol=1e-3)
                    and np.allclose(np.asarray(grid['yN_m']).reshape(y_km.shape) / 1e3, y_km, atol=1e-3)):
                raise RuntimeError(f'{album}: fit grid != TA69 geometry grid')
            before_model = run_b['phys_mm']
            before_resid = data_flat - run_b['recon_mm']               # own objective: data - physics - low-rank
            before_phys_only = data_flat - before_model
            free_phys = render_physics_mm(mogi_model, run_f['free']['params_phys_best'])
            free_offset = run_f['free']['offset_best_mm'][:, None]
            free_model = free_phys + free_offset
            free_resid = data_flat - run_f['lowrank_mm'] - free_phys - free_offset
            free_phys_only = data_flat - free_model
            cl_model = classical_model_mm(mogi_model, classical[album]['params'], data_flat)
            to_map = lambda flat: flat.reshape(shape)
            rows_spec = [
                (f'PILA before (seed {seed_before})', STAGES['before'][3], to_map(before_model), to_map(before_resid),
                 lambda t: f'(without low-rank: {rms_mm(before_phys_only[t]):.1f} mm)', run_b['params_dump']),
                (f'PILA refined free (seed {seed_free})', STAGES['refine_guard_free'][3], to_map(free_model),
                 to_map(free_resid), lambda t: f'(without low-rank: {rms_mm(free_phys_only[t]):.1f} mm'
                                               f'{"; guard" if run_f["free"]["chosen_start"][t] > 0 else ""})',
                 run_f['free']['params_phys_best']),
                ('classical per-date', COLOR_CLASSICAL, to_map(cl_model), to_map(data_flat - cl_model), None,
                 classical[album]['params'])]
            plot_recon_maps(album, truth, x_km, y_km, album_mm[album], rows_spec, args.n_dates,
                            os.path.join(out_dir, truth['scenario'], f'{album}_recon_maps.png'))
        print(f'  {len(albums)} figures in {time.time() - t0:.1f}s')
    else:
        print('  skipped (--skip-maps)')

    print('[7/7] Fig 5 (100 vs 600 steps) if the 100-step rerun is complete...')
    paths100 = glob.glob(os.path.join(PROJECT_ROOT, PILA_ROOT, 'k2ns_W1_*', '**', 'basin_best', 'refine100_offset*.npz'),
                         recursive=True)
    if len(paths100) == 2 * len(runs):
        rows100, ratios = [], {'free': [], 'none': []}
        for (album, seed), run in runs.items():
            run100 = load_run(album, seed, truths[album], refine_name='refine100')
            for stage in ('refine_guard_free', 'refine_guard_none'):
                summary, _ = score_run(stage_params(run100, stage), truths[album])
                rows100.append(dict(album=album, seed=seed, stage=stage, n_success=summary['n_success'],
                                    n_active=summary['n_active'], misfit_sum=float(stage_misfit(run100, stage).sum())))
            for arm in ('free', 'none'):
                ratios[arm].append(run100[arm]['misfit_best'] / run[arm]['misfit_best'])
        runs100 = pd.DataFrame(rows100)
        runs100.to_csv(os.path.join(out_dir, 'runs_100steps.csv'), index=False, float_format='%.5g')
        plot_fig5(runs_table, runs100, {arm: np.concatenate(v) for arm, v in ratios.items()},
                  os.path.join(out_dir, 'fig5_steps_100_vs_600.png'))
    else:
        print(f'  skipped: {len(paths100)}/{2 * len(runs)} refine100 files present (rerun this script when PBS done)')

    print(f'Checks passed: PILA input == album (1e-3 mm); MogiK2 re-render == PILA physics (max {max(checks):.1e} mm); '
          'before misfit == refine misfit_start; refined-free misfit recomputes; truth inside every panel.')
    print(f'Done in {time.time() - t_total:.1f}s. Output saved to {args.out_dir}/')


if __name__ == '__main__':
    main()
