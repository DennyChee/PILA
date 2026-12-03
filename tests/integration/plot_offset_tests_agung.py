#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python tests/integration/plot_offset_tests_agung.py \
#                  [--out figures/vbica_offset_tests_agung]
# Description: vbICA offset-test figures in the AGUNG COMBINED layout (plot_okada_combined.py conventions):
#              maps on top (observed / best-fit model / residual), the inverted-parameter box in the middle,
#              and one MCMC posterior histogram per parameter underneath, with the prior-box walls (red dashed),
#              median (black), 95 % credible interval (dotted + shaded), ZOOM inset when the 95 % CI covers
#              < 10 % of the box, and a PINNED flag when >= 5 % of the samples sit within 2 % of a wall.
#              Synthetic extra: the TRUE value is drawn in green on every histogram and marked on the maps.
#              One figure per chain file found:
#                level 1: runs/_tests/vbica_offset_level1_mcmc/<scenario>/<arm>/chains/*_result.mat
#                level 2: runs/_tests/vbica_offset_level2/<scenario>/<arm>/group_<g>/chains/*_result.mat
#              Chains come from methods/mcmc/rerun_with_chain.m (winning seed, identity-checked).
# Date:        2026-11-26
import argparse
import glob
import json
import os
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
from scenarios.manifest import load_manifest, resolve_row  # noqa: E402
from scenarios.schema import read_truth  # noqa: E402

# --- Agung conventions (plot_okada_combined.py / collect_icsrc_multiseed.py) ---
EDGE_TOL_FRAC = 0.02          # "near a wall" = within 2 % of the box width
PIN_MASS_THRESHOLD = 0.05     # >= 5 % of samples near a wall -> PINNED
INSET_CI_FRAC = 0.10          # 95 % CI narrower than 10 % of the box -> ZOOM inset
ICLASSIC_NAMES = {'mogi': ['xoff_m', 'yoff_m', 'depth_m', 'volume_m3'],
                  'sun69': ['xoff_m', 'yoff_m', 'depth_m', 'radius_m', 'volume_m3'],
                  'okada': ['xoff_m', 'yoff_m', 'depth_m', 'strike_deg', 'dip_deg', 'length_m', 'width_m', 'opening_m']}
DISPLAY = {'xoff_m': ('x centre', 1e-3, 'km'), 'yoff_m': ('y centre', 1e-3, 'km'), 'depth_m': ('depth', 1e-3, 'km'),
           'radius_m': ('radius', 1e-3, 'km'), 'volume_m3': ('dV', 1e-6, '1e6 m^3'), 'strike_deg': ('strike', 1.0, 'deg'),
           'dip_deg': ('dip', 1.0, 'deg'), 'length_m': ('length', 1e-3, 'km'), 'width_m': ('width', 1e-3, 'km'),
           'opening_m': ('opening', 1.0, 'm'), 'offset_m': ('offset', 1e3, 'mm')}
ARM_TEXT = {'control': 'LEVEL 1 control: exact field, NOT centred, no offset',
            'none': 'NO offset (current Phase 4 rule)', 'fit': 'free per-date offset fitted'}
L1_ARM_TEXT = {'none': 'LEVEL 1: exact field minus spatial mean (vbICA centring), NO offset',
               'fit': 'LEVEL 1: exact field minus spatial mean (vbICA centring), free offset'}
L2_MANIFEST = 'runs/_test_scenarios/manifest.csv'
L1_SCENARIO_DIR = 'runs/scenarios/phase4_v3'


def read_chain(path):
    """iclassic_multi result (-v7.3). Returns dict of arrays (MATLAB orientation restored)."""
    with h5py.File(path, 'r') as f:
        get = lambda k: np.array(f[k])
        cfg = f['config']
        text = lambda k: ''.join(map(chr, np.array(cfg[k]).ravel()))
        out = dict(chain=get('mBayClean'),                              # [P, S]
                   bounds=get('bounds'),                                # [P, 2]
                   m_best=get('m_best').ravel(), med=get('post_med').ravel(), lo=get('post_lo').ravel(),
                   hi=get('post_hi').ravel(), x_m=get('x_east_m').ravel(), y_m=get('y_north_m').ravel(),
                   obs_m=get('los_obs_valid').ravel(), mod_m=get('los_mod_valid').ravel(),
                   model=text('source_model'), epoch=text('epoch'), seed=int(np.array(cfg['seed']).ravel()[0]),
                   fit_offset=bool(np.array(cfg['fit_offset']).ravel()[0]), n_bay=int(np.array(cfg['n_bay']).ravel()[0]))
    out['names'] = ICLASSIC_NAMES[out['model']] + (['offset_m'] if out['fit_offset'] else [])
    if out['chain'].shape[0] != len(out['names']):
        raise ValueError(f"{path}: chain has {out['chain'].shape[0]} params, expected {out['names']}")
    return out


def to_grid(x_m, y_m, values):
    """Points on a regular grid -> [H, W] array (north up when drawn with origin='lower'), axes in km."""
    xs, ys = np.unique(x_m), np.unique(y_m)
    grid = np.full((ys.size, xs.size), np.nan)
    grid[np.searchsorted(ys, y_m), np.searchsorted(xs, x_m)] = values
    return grid, xs / 1e3, ys / 1e3


def plan_inset(samples, med, ci_lo, ci_hi, lo_wall, hi_wall):
    """Same rule as plot_okada_combined._plan_zoom_inset (display units)."""
    span = hi_wall - lo_wall
    if not np.isfinite(span) or span <= 0 or (ci_hi - ci_lo) / span >= INSET_CI_FRAC:
        return None
    half = max(3.0 * max(med - ci_lo, ci_hi - med), 1e-3 * span)
    w_lo, w_hi = max(med - half, lo_wall), min(med + half, hi_wall)
    inside = samples[(samples >= w_lo) & (samples <= w_hi)]
    if not (w_hi > w_lo) or inside.size < 20 or np.ptp(inside) <= 0:
        return None
    pad = 0.05 * (w_hi - w_lo)
    return dict(x_lo=w_lo - pad if w_lo <= lo_wall else w_lo, x_hi=w_hi + pad if w_hi >= hi_wall else w_hi,
                samples=inside, walls=[w for w in (lo_wall, hi_wall) if w_lo - pad <= w <= w_hi + pad])


def figure_for(chain_path, level, scenario_id, arm, truth, out_png):
    """Build one Agung-layout figure for one chain file."""
    run = read_chain(chain_path)
    model, names = run['model'], run['names']
    # --- Truth at this epoch (SI, iclassic order == scenarios.schema.PARAM_NAMES order) ---
    epoch = run['epoch']
    date_list = [d.replace('-', '') for d in truth['dates']]
    t = date_list.index(epoch)
    true_si = list(np.array(truth['sources'][0]['params'][t], float))
    if run['fit_offset']:
        true_si.append(np.nan)                                    # the offset has no "true" value
    true_si = np.array(true_si)

    obs_mm, mod_mm = run['obs_m'] * 1e3, run['mod_m'] * 1e3
    res_mm = obs_mm - mod_mm
    vr = 1 - np.var(res_mm) / np.var(obs_mm)
    rmse = float(np.sqrt(np.mean(res_mm ** 2)))
    n_par = len(names)
    n_hist_cols = 5
    n_hist_rows = int(np.ceil(n_par / n_hist_cols))

    figure = plt.figure(figsize=(20, 7.2 + 1.9 + 3.0 * n_hist_rows))
    grid = GridSpec(2 + n_hist_rows, n_hist_cols, figure=figure,
                    height_ratios=[7.2, 1.9] + [3.0] * n_hist_rows, hspace=0.45, wspace=0.35)
    figure.patch.set_facecolor('white')

    # --- Top: observed / best-fit model / residual ---
    vlim = np.nanmax(np.abs(np.r_[obs_mm, mod_mm]))
    rlim = max(np.nanmax(np.abs(res_mm)), 1e-6)
    top = [GridSpec(1, 3, figure=figure, left=0.05, right=0.97, top=0.93,
                    bottom=1 - (7.2 / (7.2 + 1.9 + 3.0 * n_hist_rows)) * 0.93 + 0.01, wspace=0.28)[0, c]
           for c in range(3)]
    x_true_km, y_true_km = true_si[0] / 1e3, true_si[1] / 1e3
    x_fit_km, y_fit_km = run['med'][0] / 1e3, run['med'][1] / 1e3
    for c, (values, title, lim) in enumerate([(obs_mm, 'Observed (input field)', vlim),
                                               (mod_mm, 'Best-fit model' + (' (+ offset)' if run['fit_offset'] else ''), vlim),
                                               (res_mm, f'Residual (RMSE {rmse:.2f} mm, VR {vr:.3f})', rlim)]):
        axis = figure.add_subplot(top[c])
        field, xs_km, ys_km = to_grid(run['x_m'], run['y_m'], values)
        image = axis.imshow(field, extent=[xs_km[0], xs_km[-1], ys_km[0], ys_km[-1]], origin='lower', cmap='RdBu_r',
                            vmin=-lim, vmax=lim)
        axis.plot(x_true_km, y_true_km, 'X', ms=13, mec='k', mfc='#2ca02c', label='true source')
        axis.plot(x_fit_km, y_fit_km, '*', ms=16, mec='k', mfc='yellow', label='fitted (median)')
        axis.set_title(title, fontsize=15, fontweight='bold')
        axis.set_xlabel('East (km)')
        axis.set_ylabel('North (km)')
        axis.legend(loc='lower left', fontsize=9, framealpha=0.85)
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
        colorbar.set_label('LOS (mm, + toward satellite)')

    # --- Middle: inverted-parameter box ---
    axis_text = figure.add_subplot(grid[1, :])
    axis_text.axis('off')
    lines = [f"{'parameter':10s} {'median':>10s}   {'[ 2.5 %, 97.5 % ]':>24s}   {'best fit':>10s}   {'truth':>10s}   "
             f"{'err(med)':>9s}   {'err(best)':>9s}   unit"]
    for k, name in enumerate(names):
        label, scale, unit = DISPLAY[name]
        med, lo, hi, tv = run['med'][k] * scale, run['lo'][k] * scale, run['hi'][k] * scale, true_si[k] * scale
        best = run['m_best'][k] * scale                     # lowest-misfit sample (= what params.npz / scoring use)
        relative = name in ('volume_m3', 'opening_m')       # amplitude errors in %, the rest in display units
        error_of = lambda v: '' if not np.isfinite(tv) else (f'{100 * (v / tv - 1):+.1f} %' if relative else f'{v - tv:+.3g}')
        lines.append(f"{label:10s} {med:10.4g}   [{lo:10.4g}, {hi:10.4g} ]   {best:10.4g}   "
                     f"{'-' if not np.isfinite(tv) else f'{tv:10.4g}':>10s}   {error_of(med):>9s}   {error_of(best):>9s}   {unit}")
    lines.append("best fit = lowest-misfit MCMC sample (what the comparison scores); median/CI = posterior summary")
    lines.append(f"seed {run['seed']} (winner of 4 random starts, lowest misfit; no truth start)   |   "
                 f"{run['chain'].shape[1]} MCMC samples (NBay {run['n_bay']})   |   {len(obs_mm)} points")
    axis_text.text(0.5, 1.0, '\n'.join(lines), ha='center', va='top', family='monospace', fontsize=10,
                   transform=axis_text.transAxes,
                   bbox=dict(fc='white', ec='0.6', boxstyle='round,pad=0.5'))

    # --- Bottom: posterior histograms ---
    inset_specs = []
    for k, name in enumerate(names):
        axis = figure.add_subplot(grid[2 + k // n_hist_cols, k % n_hist_cols])
        label, scale, unit = DISPLAY[name]
        samples = run['chain'][k] * scale
        lo_wall, hi_wall = run['bounds'][k] * scale
        med, ci_lo, ci_hi, tv = run['med'][k] * scale, run['lo'][k] * scale, run['hi'][k] * scale, true_si[k] * scale
        axis.hist(samples, bins=50, color='#6a8fd8', edgecolor='none')
        axis.axvspan(ci_lo, ci_hi, color='#6a8fd8', alpha=0.25, zorder=1)
        for wall in (lo_wall, hi_wall):
            axis.axvline(wall, color='#c0392b', lw=1.6, ls='--', zorder=5)
        axis.axvline(med, color='k', lw=2.0, zorder=6)
        axis.axvline(ci_lo, color='k', lw=1.0, ls=':', zorder=6)
        axis.axvline(ci_hi, color='k', lw=1.0, ls=':', zorder=6)
        if np.isfinite(tv):
            axis.axvline(tv, color='#2ca02c', lw=2.2, zorder=7)
        width = run['bounds'][k, 1] - run['bounds'][k, 0]
        raw = run['chain'][k]
        edge_mass = np.mean(raw <= run['bounds'][k, 0] + EDGE_TOL_FRAC * width) + \
            np.mean(raw >= run['bounds'][k, 1] - EDGE_TOL_FRAC * width)
        pinned = edge_mass >= PIN_MASS_THRESHOLD
        span = hi_wall - lo_wall
        axis.set_xlim(lo_wall - 0.04 * span, hi_wall + 0.04 * span)
        axis.set_title(f'{label} ({unit})', fontsize=12)
        axis.set_xlabel(f'{label} ({unit})', fontsize=9)
        axis.set_ylabel('MCMC samples', fontsize=9)
        sub = f'{med:.3g} [{ci_lo:.3g}, {ci_hi:.3g}]'
        if np.isfinite(tv):
            sub += f'\ntruth {tv:.3g}'
        if pinned:
            sub += f'\nPINNED {edge_mass:.2f}'
        axis.text(0.02, 0.97, sub, transform=axis.transAxes, ha='left', va='top', fontsize=8.5,
                  color='#c0392b' if pinned else '#222222', zorder=10,
                  bbox=dict(fc='white', ec='none', alpha=0.92, pad=1.5))
        axis.text(0.02, 0.02, f'prior [{lo_wall:.3g}, {hi_wall:.3g}]', transform=axis.transAxes, fontsize=8,
                  color='#c0392b', zorder=10)
        spec = plan_inset(samples, med, ci_lo, ci_hi, lo_wall, hi_wall)
        if spec:
            inset_specs.append((axis, spec, med, ci_lo, ci_hi, tv))

    for axis, spec, med, ci_lo, ci_hi, tv in inset_specs:
        left = 0.53 if med < np.mean(axis.get_xlim()) else 0.03
        inset = axis.inset_axes([left, 0.30, 0.44, 0.52], zorder=8)
        inset.hist(spec['samples'], bins=40, color='#6a8fd8', edgecolor='none')
        for wall in spec['walls']:
            inset.axvline(wall, color='#c0392b', lw=1.4, ls='--')
        inset.axvline(med, color='k', lw=1.6)
        inset.axvline(ci_lo, color='k', lw=0.9, ls=':')
        inset.axvline(ci_hi, color='k', lw=0.9, ls=':')
        if np.isfinite(tv) and spec['x_lo'] <= tv <= spec['x_hi']:
            inset.axvline(tv, color='#2ca02c', lw=1.8)
        inset.set_xlim(spec['x_lo'], spec['x_hi'])
        inset.tick_params(labelsize=7)
        inset.set_yticks([])
        inset.text(0.97, 0.94, 'ZOOM', transform=inset.transAxes, ha='right', va='top', fontsize=7, color='0.4')

    arm_text = (L1_ARM_TEXT.get(arm) if level == 1 else None) or ARM_TEXT.get(arm, arm)
    figure.suptitle(f'Level {level}  |  {scenario_id}  |  {model.upper()}  |  epoch {epoch}  |  {arm_text}\n'
                    f'green = truth, black = posterior median, dotted/shaded = 95 % CI, red dashed = prior box',
                    fontsize=15, fontweight='bold', y=0.995)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    figure.savefig(out_png, dpi=150)
    plt.close(figure)
    return out_png


def main():
    parser = argparse.ArgumentParser(description='Agung-layout figures for the vbICA offset tests')
    parser.add_argument('--out', default='figures/vbica_offset_tests_agung')
    args = parser.parse_args()
    manifest = {r['scenario_id']: r for r in load_manifest(L2_MANIFEST)}
    jobs = []
    for path in sorted(glob.glob('runs/_tests/vbica_offset_level1_mcmc/*/*/chains/*_result.mat')):
        arm_dir = os.path.dirname(os.path.dirname(path))
        scenario_id, arm = os.path.basename(os.path.dirname(arm_dir)), os.path.basename(arm_dir)
        truth = read_truth(os.path.join(L1_SCENARIO_DIR, f'{scenario_id}_truth.json'))
        jobs.append((path, 1, scenario_id, arm, truth))
    for path in sorted(glob.glob('runs/_tests/vbica_offset_level2/*/*/group_*/chains/*_result.mat')):
        arm_dir = os.path.dirname(os.path.dirname(os.path.dirname(path)))
        scenario_id, arm = os.path.basename(os.path.dirname(arm_dir)), os.path.basename(arm_dir)
        truth = read_truth(resolve_row(manifest[scenario_id])['truth_path'])
        jobs.append((path, 2, scenario_id, arm, truth))
    print(f'[1/2] {len(jobs)} chain file(s) found')
    for count, (path, level, scenario_id, arm, truth) in enumerate(jobs, start=1):
        epoch = os.path.basename(path).split('_')[-2]
        out_png = os.path.join(args.out, f'L{level}', scenario_id, f'{scenario_id}__{arm}__{epoch}.png')
        figure_for(path, level, scenario_id, arm, truth, out_png)
        print(f'  [{count}/{len(jobs)}] {out_png}')
    print(f'[2/2] Done. Output saved to {args.out}')


if __name__ == '__main__':
    main()
