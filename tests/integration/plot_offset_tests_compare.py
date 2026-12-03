#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python tests/integration/plot_offset_tests_compare.py \
#                  [--out figures/vbica_offset_tests_compare] [--l1-root runs/_tests/vbica_offset_level1_mcmc] [--l2-root '']
# Description: Side-by-side version of plot_offset_tests_agung.py: ONE figure per (level, scenario, group, epoch)
#              with all offset arms together, so "with" vs "without" offset can be checked at a glance.
#                level 2 extra top row: true noise-free deformation (from the test cube) / noisy field vbICA
#                         decomposed / vbICA reconstruction minus the CENTRED truth (= vbICA shape error)
#                maps   : one row per arm (observed or vbICA reconstruction / best-fit model / residual); the
#                         residual colour scale is SHARED across rows, so a larger residual is directly visible
#                middle : parameter table, one line per (parameter, arm): median [95 % CI], best fit, truth, errors
#                bottom : posterior histograms, one ROW per arm and one COLUMN per parameter (not overlaid);
#                         x-range shared down each column, zoomed to the arms' 95 % CIs + truth; truth green dashed,
#                         median black, CI dotted/shaded; prior box in the column title.
#              Arms: level 1 = control (uncentred, no offset) / none (centred, no offset) / fit (centred + offset);
#                    level 2 = none / fit.  --l1-root selects the level-1 run dir (e.g. the 16-start Okada re-run).
# Date:        2026-11-26
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_offset_tests_agung import (DISPLAY, L1_SCENARIO_DIR, L2_MANIFEST, read_chain,  # noqa: E402
                                     to_grid)
from scenarios.manifest import load_manifest, resolve_row  # noqa: E402
from scenarios.schema import read_truth  # noqa: E402

ARM_ORDER = ['control', 'none', 'fit']
ARM_COLOR = {'control': '0.45', 'none': '#d62728', 'fit': '#1f77b4'}
ARM_LABEL = {1: {'control': 'control: exact field, not centred, no offset',
                 'none': 'centred (vbICA), NO offset',
                 'fit': 'centred (vbICA), free offset'},
             2: {'none': 'vbICA ICs, NO offset', 'fit': 'vbICA ICs, free offset'}}


def collect_jobs(l1_root, l2_root):
    """Group chain files by (level, scenario, group, epoch) -> {arm: chain_path}."""
    jobs = defaultdict(dict)
    for path in glob.glob(os.path.join(l1_root, '*/*/chains/*_result.mat')):
        arm_dir = os.path.dirname(os.path.dirname(path))
        scenario_id, arm = os.path.basename(os.path.dirname(arm_dir)), os.path.basename(arm_dir)
        epoch = os.path.basename(path).split('_')[-2]
        jobs[(1, scenario_id, '', epoch)][arm] = path
    for path in glob.glob(os.path.join(l2_root, '*/*/group_*/chains/*_result.mat')):
        group_dir = os.path.dirname(os.path.dirname(path))
        arm_dir = os.path.dirname(group_dir)
        scenario_id, arm = os.path.basename(os.path.dirname(arm_dir)), os.path.basename(arm_dir)
        epoch = os.path.basename(path).split('_')[-2]
        jobs[(2, scenario_id, os.path.basename(group_dir), epoch)][arm] = path
    return jobs


def n_starts_of(chain_path):
    """Number of random starts of the run a chain belongs to (export.json next to chains/)."""
    with open(os.path.join(os.path.dirname(os.path.dirname(chain_path)), 'export.json')) as handle:
        return len(json.load(handle)['seeds'])


def load_scene_fields(scene_path, epoch):
    """Level 2 only: the test cube at this epoch. Returns clean (noise-free source signal, as stored in the cube,
    i.e. referenced at the cube's ref pixel) and noisy (what vbICA decomposed) LOS in mm, as flat point arrays
    with their east/north coordinates in metres, so they go through the same to_grid() as the chain fields."""
    if not os.path.exists(scene_path):
        raise FileNotFoundError(scene_path)
    with np.load(scene_path, allow_pickle=True) as scene:
        t = [str(d) for d in scene['dates']].index(epoch)
        east_m, north_m = np.meshgrid(scene['x_m'], scene['y_m'])
        return dict(x_m=east_m.ravel(), y_m=north_m.ravel(),
                    clean_mm=scene['clean_los_asc_m'][t].ravel().astype(float) * 1e3,
                    noisy_mm=scene['los_asc_m'][t].ravel().astype(float) * 1e3)


def truth_at(truth, epoch, n_names):
    """True SI parameters of source 0 at this epoch, padded with NaN (offset has no truth)."""
    date_list = [d.replace('-', '') for d in truth['dates']]
    values = list(np.array(truth['sources'][0]['params'][date_list.index(epoch)], float))
    return np.array(values + [np.nan] * (n_names - len(values)))


def compare_figure(level, scenario_id, group, epoch, arm_paths, truth, out_png, scene=None):
    """Build one comparison figure for all arms of one (level, scenario, group, epoch)."""
    arms = [a for a in ARM_ORDER if a in arm_paths]
    runs = {a: read_chain(arm_paths[a]) for a in arms}
    model = runs[arms[0]]['model']
    all_names = max((runs[a]['names'] for a in arms), key=len)        # superset (the fit arm adds offset_m)
    n_arms, n_par = len(arms), len(all_names)
    n_map_rows = n_arms + (1 if scene is not None else 0)             # level 2: extra top row = the true signal
    starts = sorted({n_starts_of(arm_paths[a]) for a in arms})
    map_h, table_h, hist_h = 4.6, 0.155 * (n_par * (n_arms + 1) + 3), 2.2
    total_h = map_h * n_map_rows + table_h + hist_h * n_arms + 2.0

    figure = plt.figure(figsize=(max(20, 2.6 * n_par), total_h))
    figure.patch.set_facecolor('white')
    outer = GridSpec(3, 1, figure=figure, height_ratios=[map_h * n_map_rows, table_h, hist_h * n_arms],
                     hspace=0.12, top=1 - 1.5 / total_h, bottom=0.5 / total_h, left=0.05, right=0.97)

    # --- Maps: one row per arm; observed/model share a scale, residual scale shared ACROSS arms ---
    fields = {}
    for a in arms:
        obs_mm, mod_mm = runs[a]['obs_m'] * 1e3, runs[a]['mod_m'] * 1e3
        fields[a] = (obs_mm, mod_mm, obs_mm - mod_mm)
    vlim = max(np.nanmax(np.abs(np.r_[f[0], f[1]])) for f in fields.values())
    rlim = max(max(np.nanmax(np.abs(f[2])) for f in fields.values()), 1e-6)
    maps = outer[0].subgridspec(n_map_rows, 3, hspace=0.35, wspace=0.25)
    first_arm_row = 0
    if scene is not None:
        # --- Level 2 top row: what vbICA was given vs what it hands to the inverter ---
        # recon - centred clean = vbICA's own shape error (the per-date mean is removed from the clean field
        # because the reconstruction is centred; the offset question is shown by the arm rows below).
        recon_grid, xs_km, ys_km = to_grid(runs[arms[0]]['x_m'], runs[arms[0]]['y_m'], fields[arms[0]][0])
        clean_grid, xs2_km, ys2_km = to_grid(scene['x_m'], scene['y_m'], scene['clean_mm'])
        noisy_grid = to_grid(scene['x_m'], scene['y_m'], scene['noisy_mm'])[0]
        if recon_grid.shape != clean_grid.shape or not (np.allclose(xs_km, xs2_km) and np.allclose(ys_km, ys2_km)):
            raise ValueError(f'{scenario_id}: cube grid does not match the vbICA reconstruction grid')
        shape_err = recon_grid - (clean_grid - np.nanmean(clean_grid))
        err_rms = float(np.sqrt(np.nanmean(shape_err ** 2)))
        true_si = truth_at(truth, epoch, len(runs[arms[0]]['names']))
        top_lim = max(vlim, np.nanmax(np.abs(clean_grid)))
        panels = [(clean_grid, f'True deformation (noise-free, mean {np.nanmean(clean_grid):+.2f} mm)', top_lim),
                  (noisy_grid, 'Noisy input to vbICA (this date)', max(top_lim, np.nanmax(np.abs(noisy_grid)))),
                  (shape_err, f'vbICA recon - centred truth  RMS {err_rms:.2f} mm', rlim)]
        for col, (field, title, lim) in enumerate(panels):
            axis = figure.add_subplot(maps[0, col])
            image = axis.imshow(field, extent=[xs_km[0], xs_km[-1], ys_km[0], ys_km[-1]], origin='lower',
                                cmap='RdBu_r', vmin=-lim, vmax=lim)
            axis.plot(true_si[0] / 1e3, true_si[1] / 1e3, 'X', ms=11, mec='k', mfc='#2ca02c', label='true source')
            axis.set_title(title, fontsize=12, fontweight='bold')
            axis.set_xlabel('East (km)', fontsize=9)
            axis.set_ylabel('North (km)', fontsize=9)
            if col == 0:
                axis.text(-0.30, 0.5, 'truth / vbICA input', transform=axis.transAxes, rotation=90, ha='center',
                          va='center', fontsize=12, fontweight='bold', color='#2ca02c')
                axis.legend(loc='lower left', fontsize=8, framealpha=0.85)
            colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
            colorbar.set_label('LOS (mm, + toward sat.)', fontsize=9)
        first_arm_row = 1
    for row, a in enumerate(arms, start=first_arm_row):
        run = runs[a]
        true_si = truth_at(truth, epoch, len(run['names']))
        obs_mm, mod_mm, res_mm = fields[a]
        rmse = float(np.sqrt(np.mean(res_mm ** 2)))
        vr = 1 - np.var(res_mm) / np.var(obs_mm)
        titles = ['Observed (input field)' if level == 1 else 'vbICA reconstruction (input to MCMC)', 'Best-fit model' + (' (+ offset)' if run['fit_offset'] else ''),
                  f'Residual  RMSE {rmse:.2f} mm, VR {vr:.3f}']
        for col, (values, lim) in enumerate([(obs_mm, vlim), (mod_mm, vlim), (res_mm, rlim)]):
            axis = figure.add_subplot(maps[row, col])
            field, xs_km, ys_km = to_grid(run['x_m'], run['y_m'], values)
            image = axis.imshow(field, extent=[xs_km[0], xs_km[-1], ys_km[0], ys_km[-1]], origin='lower',
                                cmap='RdBu_r', vmin=-lim, vmax=lim)
            axis.plot(true_si[0] / 1e3, true_si[1] / 1e3, 'X', ms=11, mec='k', mfc='#2ca02c', label='true source')
            axis.plot(run['med'][0] / 1e3, run['med'][1] / 1e3, '*', ms=14, mec='k', mfc='yellow',
                      label='fitted (median)')
            axis.set_title(titles[col], fontsize=12, fontweight='bold', color=ARM_COLOR[a] if col == 2 else 'k')
            axis.set_xlabel('East (km)', fontsize=9)
            axis.set_ylabel('North (km)', fontsize=9)
            if col == 0:
                axis.text(-0.30, 0.5, ARM_LABEL[level][a], transform=axis.transAxes, rotation=90, ha='center',
                          va='center', fontsize=12, fontweight='bold', color=ARM_COLOR[a])
                axis.legend(loc='lower left', fontsize=8, framealpha=0.85)
            colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
            colorbar.set_label('LOS (mm, + toward sat.)', fontsize=9)

    # --- Parameter table: one line per (parameter, arm) ---
    axis_text = figure.add_subplot(outer[1])
    axis_text.axis('off')
    header = (f"{'parameter':9s} {'arm':8s} {'median':>10s}   {'[ 2.5 %, 97.5 % ]':>24s}   {'best fit':>10s}   "
              f"{'truth':>10s}   {'err(med)':>9s}   {'err(best)':>9s}   unit")
    lines = [header]
    for name in all_names:
        label, scale, unit = DISPLAY[name]
        for a in arms:
            run = runs[a]
            if name not in run['names']:
                continue
            k = run['names'].index(name)
            tv = truth_at(truth, epoch, len(run['names']))[k] * scale
            med, lo, hi, best = (run[key][k] * scale for key in ('med', 'lo', 'hi', 'm_best'))
            relative = name in ('volume_m3', 'opening_m')                 # amplitudes in %, the rest absolute
            err = lambda v: '' if not np.isfinite(tv) else (f'{100 * (v / tv - 1):+.1f} %' if relative else f'{v - tv:+.3g}')
            lines.append(f"{label:9s} {a:8s} {med:10.4g}   [{lo:10.4g}, {hi:10.4g} ]   {best:10.4g}   "
                         f"{'-' if not np.isfinite(tv) else f'{tv:10.4g}':>10s}   {err(med):>9s}   {err(best):>9s}   {unit}")
        lines.append('')
    lines.append('best fit = lowest-misfit MCMC sample (what the comparison scores); median/CI = posterior; '
                 f'each arm = winner of {"/".join(map(str, starts))} random starts (no truth start)')
    axis_text.text(0.5, 1.0, '\n'.join(lines), ha='center', va='top', family='monospace', fontsize=9.5,
                   transform=axis_text.transAxes, bbox=dict(fc='white', ec='0.6', boxstyle='round,pad=0.5'))

    # --- Histograms: one ROW per arm, one COLUMN per parameter (no overlap); x-range shared down each column ---
    hists = outer[2].subgridspec(n_arms, n_par, hspace=0.6, wspace=0.3)
    for p, name in enumerate(all_names):
        label, scale, unit = DISPLAY[name]
        lo_view, hi_view, walls, tv = [], [], None, np.nan
        for a in arms:
            run = runs[a]
            if name not in run['names']:
                continue
            k = run['names'].index(name)
            lo_view.append(run['lo'][k] * scale)
            hi_view.append(run['hi'][k] * scale)
            walls = run['bounds'][k] * scale
            tv = truth_at(truth, epoch, len(run['names']))[k] * scale
        if np.isfinite(tv):
            lo_view.append(tv)
            hi_view.append(tv)
        view_lo, view_hi = min(lo_view), max(hi_view)
        pad = max(0.3 * (view_hi - view_lo), 1e-3 * (walls[1] - walls[0]))
        view_lo, view_hi = max(view_lo - pad, walls[0] - 0.02 * (walls[1] - walls[0])), \
            min(view_hi + pad, walls[1] + 0.02 * (walls[1] - walls[0]))
        bins = np.linspace(view_lo, view_hi, 50)
        for row, a in enumerate(arms):
            axis = figure.add_subplot(hists[row, p])
            run = runs[a]
            if name not in run['names']:
                axis.axis('off')                                         # offset only exists in the fit arm
                continue
            k = run['names'].index(name)
            samples = run['chain'][k] * scale
            med, ci_lo, ci_hi = (run[key][k] * scale for key in ('med', 'lo', 'hi'))
            outside = np.mean((samples < view_lo) | (samples > view_hi))  # tail beyond the shared view
            axis.hist(samples[(samples >= view_lo) & (samples <= view_hi)], bins=bins, color=ARM_COLOR[a],
                      alpha=0.75, edgecolor='none')
            axis.axvspan(ci_lo, ci_hi, color=ARM_COLOR[a], alpha=0.12, zorder=0)
            axis.axvline(med, color='k', lw=1.8)
            axis.axvline(ci_lo, color='k', lw=0.9, ls=':')
            axis.axvline(ci_hi, color='k', lw=0.9, ls=':')
            if np.isfinite(tv):
                axis.axvline(tv, color='#2ca02c', lw=2.2, ls='--')
            for wall in walls:
                if view_lo <= wall <= view_hi:
                    axis.axvline(wall, color='#c0392b', lw=1.4, ls='--')
            axis.set_xlim(view_lo, view_hi)
            axis.set_yticks([])
            axis.tick_params(labelsize=8)
            note = f'{med:.3g} [{ci_lo:.3g}, {ci_hi:.3g}]'
            if outside > 0:
                note += f'\n{100 * outside:.0f} % outside view'
            axis.text(0.02, 0.97, note, transform=axis.transAxes, fontsize=7.5, va='top',
                      bbox=dict(fc='white', ec='none', alpha=0.85, pad=1))
            if row == 0:
                axis.set_title(f'{label} ({unit})\nprior [{walls[0]:.3g}, {walls[1]:.3g}]', fontsize=10)
            if row == n_arms - 1 or (name == 'offset_m'):
                axis.set_xlabel(f'{label} ({unit})', fontsize=9)
            if p == 0:
                axis.set_ylabel(a, fontsize=11, fontweight='bold', color=ARM_COLOR[a])

    group_text = f'  |  {group}' if group else ''
    figure.suptitle(f'Level {level}  |  {scenario_id}{group_text}  |  {model.upper()}  |  epoch {epoch}  |  '
                    f'offset comparison: ' + ' vs '.join(arms) + '\n'
                    'green dashed = truth, black = median, dotted/shaded = 95 % CI\n'
                    'residual colour scale shared across rows; '
                    'histogram x-range shared per column, zoomed to the CIs (prior box in column title)', fontsize=14, fontweight='bold')
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    figure.savefig(out_png, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description='Offset-test figures with all arms on one figure')
    parser.add_argument('--out', default='figures/vbica_offset_tests_compare')
    parser.add_argument('--l1-root', default='runs/_tests/vbica_offset_level1_mcmc')
    parser.add_argument('--l2-root', default='runs/_tests/vbica_offset_level2', help="'' to skip level 2")
    args = parser.parse_args()
    manifest = {r['scenario_id']: r for r in load_manifest(L2_MANIFEST)}
    jobs = collect_jobs(args.l1_root, args.l2_root) if args.l2_root else collect_jobs(args.l1_root, '/nonexistent')
    print(f'[1/2] {len(jobs)} (level, scenario, group, epoch) set(s) found')
    for count, key in enumerate(sorted(jobs), start=1):
        level, scenario_id, group, epoch = key
        arm_paths = jobs[key]
        if len(arm_paths) < 2:
            print(f'  [{count}/{len(jobs)}] {key}: only {list(arm_paths)} -> skipped (nothing to compare yet)')
            continue
        truth = read_truth(os.path.join(L1_SCENARIO_DIR, f'{scenario_id}_truth.json')) if level == 1 else \
            read_truth(resolve_row(manifest[scenario_id])['truth_path'])
        stem = f'{scenario_id}__{group + "__" if group else ""}{epoch}'
        out_png = os.path.join(args.out, f'L{level}', f'{stem}.png')
        scene = load_scene_fields(resolve_row(manifest[scenario_id])['scenario_path'], epoch) if level == 2 else None
        compare_figure(level, scenario_id, group, epoch, arm_paths, truth, out_png, scene=scene)
        print(f'  [{count}/{len(jobs)}] {out_png}  ({", ".join(a for a in ARM_ORDER if a in arm_paths)})')
    print(f'[2/2] Done. Output saved to {args.out}')


if __name__ == '__main__':
    main()
