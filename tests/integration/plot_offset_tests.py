#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python tests/integration/plot_offset_tests.py \
#                  [--out figures/vbica_offset_tests]
# Description: Figures for the vbICA centring / offset tests (2026-11-26). Plots whatever results exist:
#              Level 1 (tests/integration/test_vbica_centering_offset.py, noise-free mechanism test):
#                L1_mechanism__<scenario>__date<NN>.png  truth / centred field / fits / residuals per arm
#                L1_parameter_errors.png                 dV %, depth m, location m per arm
#              Level 2 (tests/integration/run_vbica_offset_level2.py, real vbICA ICs -> MCMC):
#                L2_errors_vs_date__<scenario>.png       dV / depth / location error + fitted offset vs date
#                L2_summary.png                          median errors per scenario, fit vs none
#                L2_ic_vs_truth__<scenario>.png          last-date vbICA group field vs true centred clean field
#              Errors are fitted minus truth; LOS + toward the satellite.
# Date:        2026-11-26
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.io import loadmat  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
from scenarios.manifest import load_manifest, resolve_row  # noqa: E402
from scenarios.schema import PARAM_NAMES, read_scenario, read_truth, source_los_m  # noqa: E402

L1_GLOB = 'runs/_tests/vbica_centering_offset*/results.json'
L2_GLOB = 'runs/_tests/vbica_offset_level2/*/level2_results.json'
L1_SCENARIO_DIR = 'runs/scenarios/phase4_v3'          # level 1 ran on v2 fixed-layout E1 scenes; identical in v3 (v2 deleted 2026-11-30)
L2_MANIFEST = 'runs/_test_scenarios/manifest.csv'
ARM_LABEL = {'control': 'uncentred, no offset (control)', 'none': 'centred, NO offset (current rule)',
             'free_offset': 'centred, free offset', 'mean_removed': 'centred, mean-removed model',
             'fit': 'offset fitted', }
ARM_COLOUR = {'control': '#7f7f7f', 'none': '#d62728', 'free_offset': '#1f77b4', 'mean_removed': '#2ca02c',
              'fit': '#1f77b4'}
L2_LABEL = {'fit': 'offset fitted', 'none': 'NO offset'}
L2_COLOUR = {'fit': '#1f77b4', 'none': '#d62728'}


def map_panel(axis, field_mm, x_km, y_km, title, vlim_mm):
    """One LOS map (mm) with a symmetric RdBu_r scale and its own colorbar."""
    image = axis.imshow(field_mm, extent=[x_km[0], x_km[-1], y_km[-1], y_km[0]], cmap='RdBu_r',
                        vmin=-vlim_mm, vmax=vlim_mm, origin='upper')
    axis.set_title(title, fontsize=9)
    axis.set_xlabel('East (km)')
    axis.set_ylabel('North (km)')
    axis.set_aspect('equal')
    plt.colorbar(image, ax=axis, shrink=0.8, label='LOS (mm)')


def level1(out_dir):
    """Mechanism maps + parameter-error bars from every level-1 results.json found."""
    rows = []
    for path in sorted(glob.glob(L1_GLOB)):
        with open(path) as handle:
            rows += json.load(handle)
    if not rows:
        print('  level 1: no results yet')
        return
    print(f'  level 1: {len(rows)} rows from {len(glob.glob(L1_GLOB))} file(s)')
    arms = ['control', 'none', 'free_offset', 'mean_removed']

    # --- Mechanism maps: last tested date of each scenario ---
    for scenario_id in sorted({r['scenario_id'] for r in rows}):
        sub = [r for r in rows if r['scenario_id'] == scenario_id]
        date_index = max(r['date_index'] for r in sub)
        by_arm = {r['arm']: r for r in sub if r['date_index'] == date_index}
        model = sub[0]['model']
        names = PARAM_NAMES[model]
        with np.load(os.path.join(L1_SCENARIO_DIR, f'{scenario_id}.npz'), allow_pickle=True) as scene:
            x_m, y_m = scene['x_m'], scene['y_m']
            inc, head = scene['incidence_deg'], float(scene['heading_asc_deg'])
        forward = lambda p: source_los_m(model, np.asarray(p, float), x_m, y_m, inc, head) * 1e3
        truth_mm = forward([by_arm['none'][f'{n}_true'] for n in names])
        centred_mm = truth_mm - truth_mm.mean()
        fits = {}
        for arm in ('none', 'free_offset', 'mean_removed'):
            model_mm = forward([by_arm[arm][f'{n}_fit'] for n in names])
            if arm == 'free_offset':
                model_mm = model_mm + by_arm[arm]['offset_mm']
            if arm == 'mean_removed':
                model_mm = model_mm - model_mm.mean()
            fits[arm] = model_mm
        x_km, y_km = x_m / 1e3, y_m / 1e3
        vlim = np.abs(truth_mm).max()
        rlim = max(np.abs(fits['none'] - centred_mm).max(), 1e-3)
        figure, axes = plt.subplots(2, 4, figsize=(18, 8.5))
        map_panel(axes[0, 0], truth_mm, x_km, y_km, 'true LOS field (uncentred)', vlim)
        map_panel(axes[0, 1], centred_mm, x_km, y_km,
                  f'what vbICA keeps: field - spatial mean ({truth_mm.mean():+.2f} mm)', vlim)
        map_panel(axes[0, 2], fits['none'], x_km, y_km, 'best fit, NO offset', vlim)
        map_panel(axes[0, 3], fits['free_offset'], x_km, y_km,
                  f"best fit, free offset ({by_arm['free_offset']['offset_mm']:+.2f} mm)", vlim)
        map_panel(axes[1, 2], fits['none'] - centred_mm, x_km, y_km,
                  f"residual NO offset (rms {by_arm['none']['rms_mm']:.3f} mm)", rlim)
        map_panel(axes[1, 3], fits['free_offset'] - centred_mm, x_km, y_km,
                  f"residual free offset (rms {by_arm['free_offset']['rms_mm']:.3f} mm)", rlim)
        # East-west profile through the true centre: shows the lowered far field directly
        row = int(np.argmin(np.abs(y_m - by_arm['none'][f'{names[1]}_true'])))
        axis = axes[1, 0]
        axis.plot(x_km, truth_mm[row], color='k', lw=2, label='true field')
        axis.plot(x_km, centred_mm[row], color='k', ls='--', label='centred (vbICA)')
        for arm in ('none', 'free_offset', 'mean_removed'):
            axis.plot(x_km, fits[arm][row], color=ARM_COLOUR[arm], lw=1.2, label=ARM_LABEL[arm])
        axis.axhline(0, color='0.6', lw=0.6)
        axis.set_xlabel('East (km)')
        axis.set_ylabel('LOS (mm)')
        axis.set_title('E-W profile through the true source', fontsize=9)
        axis.legend(fontsize=7)
        axis = axes[1, 1]
        axis.axis('off')
        lines = [f'{scenario_id}   date index {date_index}', f'model {model}, noise-free', '']
        for arm in arms:
            if arm in by_arm:
                r = by_arm[arm]
                lines.append(f"{ARM_LABEL[arm]}:")
                lines.append(f"   dV/opening {r['amp_err_pct']:+6.1f} %   depth {r['depth_err_m']:+6.0f} m   "
                             f"loc {r['loc_err_m']:5.0f} m")
        axis.text(0, 1, '\n'.join(lines), va='top', family='monospace', fontsize=8.5)
        figure.suptitle('Level 1: vbICA centring vs offset rule (exact field, least squares, 8 random starts, no truth start)')
        plt.tight_layout()
        path = os.path.join(out_dir, f'L1_mechanism__{scenario_id}__date{date_index:02d}.png')
        figure.savefig(path, dpi=150)
        plt.close(figure)
        print(f'    wrote {path}')

    # --- Parameter-error bars, every scenario x tested date ---
    keys = sorted({(r['scenario_id'], r['date_index']) for r in rows})
    figure, axes = plt.subplots(1, 3, figsize=(18, 0.5 * len(keys) + 3))
    for axis, metric, unit in zip(axes, ('amp_err_pct', 'depth_err_m', 'loc_err_m'),
                                  ('dV / opening error (%)', 'depth error (m)', 'location error (m)')):
        for j, arm in enumerate(arms):
            values = [next((r[metric] for r in rows if (r['scenario_id'], r['date_index']) == key and r['arm'] == arm),
                           np.nan) for key in keys]
            axis.barh(np.arange(len(keys)) + (j - 1.5) * 0.2, values, height=0.2, color=ARM_COLOUR[arm],
                      label=ARM_LABEL[arm])
        axis.set_yticks(np.arange(len(keys)))
        axis.set_yticklabels([f'{k[0]}  d{k[1]}' for k in keys], fontsize=7)
        axis.axvline(0, color='k', lw=0.6)
        axis.set_xlabel(unit)
    axes[0].legend(fontsize=7, loc='lower left')
    figure.suptitle('Level 1: parameter error by arm (fitted - truth), noise-free')
    plt.tight_layout()
    path = os.path.join(out_dir, 'L1_parameter_errors.png')
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f'    wrote {path}')


def level2(out_dir):
    """Per-date error curves, cross-scenario summary and IC-vs-truth maps from level-2 results."""
    paths = sorted(glob.glob(L2_GLOB))
    if not paths:
        print('  level 2: no results yet')
        return
    print(f'  level 2: {len(paths)} scenario(s)')
    manifest = {r['scenario_id']: r for r in load_manifest(L2_MANIFEST)}
    summary = {}
    for path in paths:
        scenario_id = os.path.basename(os.path.dirname(path))
        with open(path) as handle:
            rows = [r for r in json.load(handle) if 'amp_err_pct' in r]
        figure, axes = plt.subplots(1, 4, figsize=(19, 4.2))
        for axis, metric, unit in zip(axes, ('amp_err_pct', 'depth_err_m', 'loc_err_m', 'offset_mm'),
                                      ('dV / opening error (%)', 'depth error (m)', 'location error (m)',
                                       'fitted offset (mm)')):
            for arm in ('none', 'fit'):
                sub = sorted((r for r in rows if r['arm'] == arm), key=lambda r: r['date'])
                axis.plot([r['date'] for r in sub], [r[metric] for r in sub], 'o-', color=L2_COLOUR[arm],
                          label=L2_LABEL[arm])
                summary.setdefault(scenario_id, {}).setdefault(arm, {})[metric] = float(np.median([r[metric] for r in sub]))
            axis.axhline(0, color='k', lw=0.6)
            axis.set_xlabel('Date index (1-based)')
            axis.set_ylabel(unit)
        axes[0].legend(fontsize=8)
        figure.suptitle(f'Level 2: {scenario_id} - real vbICA ICs -> per-date MCMC (4 starts, NBay 2000), only the offset rule differs')
        plt.tight_layout()
        out = os.path.join(out_dir, f'L2_errors_vs_date__{scenario_id}.png')
        figure.savefig(out, dpi=150)
        plt.close(figure)
        print(f'    wrote {out}')

        # --- IC group field vs the true centred clean field, last date ---
        run_dir = os.path.join(os.path.dirname(path), 'fit')
        ic_files = glob.glob(os.path.join(run_dir, 'ic_fields_N*.mat'))
        grouping = glob.glob(os.path.join(run_dir, 'grouping_N*.json'))
        if not ic_files or not grouping:
            continue
        mat = loadmat(ic_files[0])
        with open(grouping[0]) as handle:
            members = json.load(handle)['groups'][0]
        group_mm = mat['ic_fields'][np.atleast_1d(members)].sum(axis=0) * 1e3        # [T, M]
        scene = read_scenario(resolve_row(manifest[scenario_id])['scenario_path'])
        truth = read_truth(resolve_row(manifest[scenario_id])['truth_path'])
        x_m, y_m = scene['x_m'], scene['y_m']
        cols = np.array([np.argmin(np.abs(x_m - v)) for v in mat['llh'][:, 0]])
        rows_px = np.array([np.argmin(np.abs(y_m - v)) for v in mat['llh'][:, 1]])
        t = group_mm.shape[0] - 1
        source = truth['sources'][0]
        clean_mm = source_los_m(source['model'], np.array(source['params'][t]), x_m, y_m, scene['incidence_deg'],
                                float(scene['heading_asc_deg'])) * 1e3
        clean_pts = clean_mm[rows_px, cols]
        centred_pts = clean_pts - clean_pts.mean()
        grid = lambda v: np.full(clean_mm.shape, np.nan) if v is None else _scatter(v, rows_px, cols, clean_mm.shape)
        design = np.c_[centred_pts, np.ones_like(centred_pts)]
        coef, *_ = np.linalg.lstsq(design, group_mm[t], rcond=None)
        resid = group_mm[t] - design @ coef
        vlim = np.abs(centred_pts).max()
        figure, axes = plt.subplots(1, 4, figsize=(21, 4.8))
        x_km, y_km = x_m / 1e3, y_m / 1e3
        map_panel(axes[0], grid(centred_pts), x_km, y_km, 'true clean field - spatial mean', vlim)
        map_panel(axes[1], grid(group_mm[t]), x_km, y_km, f'vbICA group field (ICs {members})', vlim)
        map_panel(axes[2], grid(group_mm[t] - centred_pts), x_km, y_km, 'vbICA - true centred', vlim / 4)
        axes[3].plot(centred_pts, group_mm[t], ',', color='#1f77b4', alpha=0.5)
        line = np.array([centred_pts.min(), centred_pts.max()])
        axes[3].plot(line, line, 'k-', lw=0.8, label='1:1')
        axes[3].plot(line, coef[0] * line + coef[1], 'r--', lw=0.8,
                     label=f'fit: {coef[0]:.3f} x + {coef[1]:+.2f} mm\nshape misfit rms {resid.std():.2f} mm')
        axes[3].set_xlabel('true centred LOS (mm)')
        axes[3].set_ylabel('vbICA group LOS (mm)')
        axes[3].legend(fontsize=8)
        axes[3].set_title('pixel scatter (includes noise for noisy scenes)', fontsize=9)
        figure.suptitle(f'Level 2: {scenario_id} last date - how close is the vbICA field to the true source signal?')
        plt.tight_layout()
        out = os.path.join(out_dir, f'L2_ic_vs_truth__{scenario_id}.png')
        figure.savefig(out, dpi=150)
        plt.close(figure)
        print(f'    wrote {out}')

    # --- Cross-scenario summary ---
    scenarios = sorted(summary)
    figure, axes = plt.subplots(1, 3, figsize=(16, 0.6 * len(scenarios) + 3))
    for axis, metric, unit in zip(axes, ('amp_err_pct', 'depth_err_m', 'loc_err_m'),
                                  ('median dV / opening error (%)', 'median depth error (m)',
                                   'median location error (m)')):
        for j, arm in enumerate(('none', 'fit')):
            values = [summary[s].get(arm, {}).get(metric, np.nan) for s in scenarios]
            axis.barh(np.arange(len(scenarios)) + (j - 0.5) * 0.35, values, height=0.35, color=L2_COLOUR[arm],
                      label=L2_LABEL[arm])
        axis.set_yticks(np.arange(len(scenarios)))
        axis.set_yticklabels(scenarios, fontsize=8)
        axis.axvline(0, color='k', lw=0.6)
        axis.set_xlabel(unit)
    axes[0].legend(fontsize=8)
    figure.suptitle('Level 2: median error over 12 dates, real vbICA ICs, offset fitted vs not')
    plt.tight_layout()
    out = os.path.join(out_dir, 'L2_summary.png')
    figure.savefig(out, dpi=150)
    plt.close(figure)
    print(f'    wrote {out}')


def _scatter(values, rows, cols, shape):
    """Put point values back on the [H, W] grid (NaN elsewhere)."""
    out = np.full(shape, np.nan)
    out[rows, cols] = values
    return out


def main():
    parser = argparse.ArgumentParser(description='Figures for the vbICA offset tests')
    parser.add_argument('--out', default='figures/vbica_offset_tests')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print('[1/2] Level 1 figures ...')
    level1(args.out)
    print('[2/2] Level 2 figures ...')
    level2(args.out)
    print(f'Done. Output saved to {args.out}')


if __name__ == '__main__':
    main()
