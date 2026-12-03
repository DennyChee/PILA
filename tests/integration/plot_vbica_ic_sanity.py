#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python tests/integration/plot_vbica_ic_sanity.py \
#                  --scenario t4_okada_k1_noisy \
#                  [--vbica-run runs/_test_matrix/20261123_135820/runs/vbica/t4_okada_k1_noisy/test] \
#                  [--manifest runs/_test_scenarios/manifest.csv] [--out figures/vbica_ic_sanity]
# Description: Sanity sheets for ONE vbICA decomposition, to check (a) that the IC handed to the per-date MCMC is
#              the right one and (b) that N components were enough. Sheet 1 = overview (truth, every IC's map and
#              time course, selection numbers, data singular values, residual RMS vs noise RMS per date).
#              Sheet 2 = per-date montage (centred truth / kept-IC field / kept-IC minus centred truth /
#              data minus ALL ICs). Truth is used ONLY for display here, never by the pipeline.
# Date:        2026-11-30
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
from scenarios.manifest import load_manifest, resolve_row  # noqa: E402

M_TO_MM = 1e3


def to_grid(vector_m, n_rows, n_cols):
    """MATLAB-ordered (column-major) vector [M] in metres -> map [n_rows, n_cols] in mm.
    Verified on t4: obs[t] == los[t].T.ravel() (corr 1.0), i.e. Fortran order."""
    return np.asarray(vector_m, float).reshape(n_cols, n_rows).T * M_TO_MM


def ic_map_and_timecourse(ic_field_m):
    """Split one IC's per-date field [T, M] (metres; rank 1 by construction = u_t * v) into a spatial map and
    a time course. Map is scaled to the date of largest |time course| so its colour scale is in real mm.
    Returns (map_m [M], timecourse_rel [T], peak_date_index)."""
    u, s, vt = np.linalg.svd(ic_field_m, full_matrices=False)
    timecourse = u[:, 0] * s[0]                                  # per-date scale (arbitrary units)
    spatial = vt[0]
    peak = int(np.argmax(np.abs(timecourse)))
    if timecourse[peak] < 0:                                     # sign convention: positive at the peak date
        timecourse, spatial = -timecourse, -spatial
    rank1_check = s[1] / s[0] if len(s) > 1 else 0.0
    return spatial * timecourse[peak], timecourse / timecourse[peak], peak, rank1_check


def lag1(series):
    """Lag-1 autocorrelation of a 1-D series (same definition as the grouping rule's smoothness test)."""
    centred = series - series.mean()
    return float(np.sum(centred[1:] * centred[:-1]) / np.sum(centred ** 2))


def main():
    parser = argparse.ArgumentParser(description='vbICA IC choice + N sufficiency sanity sheets')
    parser.add_argument('--scenario', default='t4_okada_k1_noisy')
    parser.add_argument('--vbica-run', default='runs/_test_matrix/20261123_135820/runs/vbica/t4_okada_k1_noisy/test')
    parser.add_argument('--manifest', default='runs/_test_scenarios/manifest.csv')
    parser.add_argument('--out', default='figures/vbica_ic_sanity')
    args = parser.parse_args()
    t0 = time.time()

    # --- Load decomposition, grouping decision and scenario ---
    print(f'[1/4] Loading vbICA run {args.vbica_run} and scenario {args.scenario}...')
    ic_files = sorted(f for f in os.listdir(args.vbica_run) if f.startswith('ic_fields_N') and f.endswith('.mat'))
    if not ic_files:
        raise FileNotFoundError(f'no ic_fields_N*.mat in {args.vbica_run}')
    ic_mat = sio.loadmat(os.path.join(args.vbica_run, ic_files[-1]))
    ic_fields_m = np.asarray(ic_mat['ic_fields'], float)                  # [N, T, M] metres
    obs_m = np.asarray(ic_mat['obs'], float)                              # [T, M] data vbICA saw (centred)
    ard = np.ravel(ic_mat['ard'])
    n_comp, n_dates, n_pix = ic_fields_m.shape
    grouping = json.load(open(os.path.join(args.vbica_run, f'grouping_N{n_comp:02d}.json')))
    kept = [i for g in grouping['groups'] for i in g]
    row = {r['scenario_id']: r for r in load_manifest(args.manifest)}[args.scenario]
    scen = np.load(resolve_row(row)['scenario_path'], allow_pickle=True)
    noisy_m = np.asarray(scen['los_asc_m'], float)                       # [T, ny, nx] metres
    clean_m = np.asarray(scen['clean_los_asc_m'], float)
    dates = [str(d) for d in scen['dates']]
    ny, nx = noisy_m.shape[1:]
    x_km, y_km = np.asarray(scen['x_m']) / 1e3, np.asarray(scen['y_m']) / 1e3
    extent = [x_km.min(), x_km.max(), y_km.min(), y_km.max()]
    print(f'  Loaded: ic_fields shape={ic_fields_m.shape}, obs shape={obs_m.shape}, scene {noisy_m.shape}, '
          f'kept ICs={kept}, converged={float(np.ravel(ic_mat["converged"])[0])}')

    # vectorise truth in the same (column-major) order as vbICA, then centre per date exactly like vbICA does
    clean_vec_m = np.stack([clean_m[t].T.ravel() for t in range(n_dates)])
    noisy_vec_m = np.stack([noisy_m[t].T.ravel() for t in range(n_dates)])
    clean_centred_m = clean_vec_m - clean_vec_m.mean(1, keepdims=True)
    noise_rms_mm = np.sqrt(((noisy_vec_m - clean_vec_m) ** 2).mean(1)) * M_TO_MM

    # --- Per-IC diagnostics ---
    print('[2/4] Computing per-IC maps, time courses and residuals...')
    total_energy = np.sum(ic_fields_m ** 2)
    ic_info = []
    for i in range(n_comp):
        spatial_m, timecourse, peak, rank1 = ic_map_and_timecourse(ic_fields_m[i])
        ic_info.append(dict(map_m=spatial_m, tc=timecourse, peak=peak, rank1=rank1,
                            energy=np.sum(ic_fields_m[i] ** 2) / total_energy, lag1=lag1(timecourse),
                            corr_truth=np.corrcoef(spatial_m, clean_centred_m[-1])[0, 1]))
        print(f'  IC{i}: energy {ic_info[-1]["energy"]*100:.2f} %, lag1 {ic_info[-1]["lag1"]:+.3f}, '
              f'ARD {ard[i]:.3f}, map corr with centred truth (last date) {ic_info[-1]["corr_truth"]:+.3f}, '
              f's2/s1 {rank1:.1e}')
    kept_field_m = ic_fields_m[kept].sum(0)                               # [T, M] what the MCMC inverted
    resid_all_m = obs_m - ic_fields_m.sum(0)                              # data minus ALL ICs
    resid_rms_mm = np.sqrt((resid_all_m ** 2).mean(1)) * M_TO_MM
    shape_err_rms_mm = np.sqrt(((kept_field_m - clean_centred_m) ** 2).mean(1)) * M_TO_MM
    # true time course: projection of the centred truth onto its own last-date pattern (normalised to 1 at max)
    truth_pattern = clean_centred_m[-1] / np.linalg.norm(clean_centred_m[-1])
    truth_tc = clean_centred_m @ truth_pattern
    truth_tc = truth_tc / truth_tc[np.argmax(np.abs(truth_tc))]
    # singular values: noise-free centred truth vs centred noisy data (how many components carry signal?)
    sv_obs = np.linalg.svd(obs_m, compute_uv=False) * M_TO_MM
    sv_truth = np.linalg.svd(clean_centred_m, compute_uv=False) * M_TO_MM
    noisy_centred_m = noisy_vec_m - noisy_vec_m.mean(1, keepdims=True)
    sv_noise = np.linalg.svd(noisy_centred_m - clean_centred_m, compute_uv=False) * M_TO_MM

    os.makedirs(args.out, exist_ok=True)

    # --- Sheet 1: overview ---
    print('[3/4] Drawing overview sheet...')
    fig = plt.figure(figsize=(6 * max(n_comp, 3), 17))
    n_cols = max(n_comp, 3)
    grid = fig.add_gridspec(4, n_cols, height_ratios=[1, 1, 0.75, 0.75], hspace=0.45, wspace=0.3)
    last = n_dates - 1
    vmax_mm = np.abs(clean_m[last]).max() * M_TO_MM
    top_panels = [(clean_m[last] * M_TO_MM, f'True deformation, noise-free ({dates[last]})'),
                  (noisy_m[last] * M_TO_MM, f'Noisy input to vbICA ({dates[last]})'),
                  (to_grid(clean_centred_m[last], ny, nx), 'True deformation, CENTRED like vbICA')]
    for col, (field_mm, title) in enumerate(top_panels):
        ax = fig.add_subplot(grid[0, col])
        image = ax.imshow(field_mm, origin='lower', extent=extent, cmap='RdBu_r', vmin=-vmax_mm, vmax=vmax_mm)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)')
        fig.colorbar(image, ax=ax, label='LOS (mm, + toward sat.)')
    for i, info in enumerate(ic_info):
        ax = fig.add_subplot(grid[1, i])
        ic_vmax = np.abs(info['map_m']).max() * M_TO_MM
        image = ax.imshow(to_grid(info['map_m'], ny, nx), origin='lower', extent=extent, cmap='RdBu_r',
                          vmin=-ic_vmax, vmax=ic_vmax)
        status = 'KEPT -> MCMC' if i in kept else 'dropped'
        ax.set_title(f'IC{i} map at its peak date ({dates[info["peak"]]}) [{status}]\n'
                     f'energy {info["energy"]*100:.2f} %, lag-1 {info["lag1"]:+.2f}, ARD {ard[i]:.2f}, '
                     f'corr w/ centred truth {info["corr_truth"]:+.2f}', fontsize=10,
                     color='tab:blue' if i in kept else '0.3')
        ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)')
        fig.colorbar(image, ax=ax, label='LOS (mm, + toward sat.)')
    # time courses
    ax = fig.add_subplot(grid[2, :2])
    date_index = np.arange(1, n_dates + 1)
    ax.plot(date_index, truth_tc, 'g--', lw=2.5, label='truth (centred, normalised)')
    for i, info in enumerate(ic_info):
        ax.plot(date_index, info['tc'], '-o', lw=2 if i in kept else 1, label=f'IC{i}' + (' (kept)' if i in kept else ''))
    ax.axhline(0, color='0.6', lw=0.8)
    ax.set_xlabel('Date index'); ax.set_ylabel('Time course (normalised to 1 at peak)')
    ax.set_title('IC time courses vs true time course'); ax.legend(fontsize=9)
    # singular values
    ax = fig.add_subplot(grid[2, 2:]) if n_cols > 2 else fig.add_subplot(grid[2, -1])
    k = np.arange(1, len(sv_obs) + 1)
    ax.semilogy(k, sv_obs, 'k-o', label='centred noisy data (what vbICA saw)')
    ax.semilogy(k, np.maximum(sv_truth, 1e-6), 'g--s', label='centred noise-free truth')
    ax.semilogy(k, sv_noise, ':', color='tab:red', marker='^', label='centred noise alone')
    ax.axvline(n_comp + 0.5, color='tab:blue', lw=1, ls='--', label=f'N = {n_comp}')
    ax.set_xlabel('Singular value index'); ax.set_ylabel('Singular value (mm)')
    ax.set_title('How many components carry signal above noise?'); ax.legend(fontsize=9)
    # residual RMS per date
    ax = fig.add_subplot(grid[3, :])
    ax.plot(date_index, noise_rms_mm, 'r-^', label='added noise RMS (noisy - clean)')
    ax.plot(date_index, resid_rms_mm, 'k-o', label=f'data - ALL {n_comp} ICs (unexplained by vbICA)')
    ax.plot(date_index, shape_err_rms_mm, 'b-s', label=f'kept IC{kept} - centred truth (shape error passed to MCMC)')
    ax.set_xticks(date_index); ax.set_xticklabels(dates, rotation=30, fontsize=8)
    ax.set_xlabel('Date'); ax.set_ylabel('RMS (mm)')
    ax.set_title('N sufficiency: if "data - all ICs" stays at the noise level with no structure, N is enough')
    ax.legend(fontsize=9)
    conv = float(np.ravel(ic_mat['converged'])[0])
    fig.suptitle(f'vbICA IC sanity  |  {args.scenario}  |  N = {n_comp}, converged = {conv:g}, '
                 f'NFE = {float(np.ravel(ic_mat["nfe"])[0]):.1f}  |  grouping rule {grouping["rule"]} '
                 f'(min energy {grouping["min_energy"]}, min lag-1 {grouping["min_lag1"]})  ->  kept {kept}',
                 fontsize=13, fontweight='bold')
    out_overview = os.path.join(args.out, f'{args.scenario}__overview.png')
    fig.savefig(out_overview, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {out_overview}')

    # --- Sheet 2: per-date montage ---
    print('[4/4] Drawing per-date montage...')
    rows = [('centred truth', clean_centred_m, 'sig'),
            (f'kept IC{kept} (MCMC input)', kept_field_m, 'sig'),
            (f'kept IC - centred truth', kept_field_m - clean_centred_m, 'res'),
            (f'data - ALL {n_comp} ICs', resid_all_m, 'res')]
    res_vmax_mm = np.percentile(np.abs(np.concatenate([(kept_field_m - clean_centred_m).ravel(),
                                                       resid_all_m.ravel()])), 99.5) * M_TO_MM
    fig, axes = plt.subplots(len(rows), n_dates, figsize=(2.3 * n_dates + 1.5, 2.4 * len(rows) + 1.2),
                             squeeze=False)
    for r, (label, data_m, kind) in enumerate(rows):
        for t in range(n_dates):
            ax = axes[r, t]
            vmax = vmax_mm if kind == 'sig' else res_vmax_mm
            image = ax.imshow(to_grid(data_m[t], ny, nx), origin='lower', extent=extent, cmap='RdBu_r',
                              vmin=-vmax, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(dates[t], fontsize=9)
            if kind == 'res':
                ax.text(0.03, 0.03, f'{np.sqrt((data_m[t] ** 2).mean()) * M_TO_MM:.1f} mm', transform=ax.transAxes,
                        fontsize=7, bbox=dict(fc='white', alpha=0.7, lw=0))
            if t == 0:
                ax.set_ylabel(label, fontsize=9)
        fig.colorbar(image, ax=axes[r, :].tolist(), fraction=0.012, pad=0.01,
                     label='LOS (mm)' + (' [signal scale]' if kind == 'sig' else ' [residual scale]'))
    fig.suptitle(f'{args.scenario}: per-date check (each map {x_km.max()-x_km.min():.0f} km wide; RMS in corner)',
                 fontsize=12, fontweight='bold')
    out_montage = os.path.join(args.out, f'{args.scenario}__per_date.png')
    fig.savefig(out_montage, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {out_montage}')
    print(f'  Done in {time.time() - t0:.1f}s')
    print(f'Done. Output saved to {args.out}')


if __name__ == '__main__':
    main()
