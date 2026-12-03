#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python diagnose_k2_residual_share.py
#                  [--pila-root runs/multisource_k2_wide] [--albums synthetic/multisource/pila_stacks_v2/albums_wide_k2]
#                  [--out figures/multisource_k2_wide/residual_check]
# Description: Pre-refinement check: how much of each TRUE source's signal sits in PILA's low-rank residual (which the
#              per-date refinement freezes and subtracts) versus in PILA's Mogi physics. Per run, date and true source,
#              the frozen residual R = x_PB - sum(x_P_src) is regressed jointly on the two true referenced noise-free
#              source fields plus a constant: R ~ a0*S0 + a1*S1 + c. a_k = fraction of source k carried by the residual
#              (1 = all of it). Same for PILA physics (b_k) and, as a chance baseline, for the true noise (data - twin).
#              Writes a CSV, a summary figure and per-album map sheets (best seed by own misfit, no truth used to pick).
# Notes:       Truth is used ONLY for this diagnosis, never to fit. Shares use all pixels (mask is all True on W1).
#              Only "active" source-dates (own peak >= scorer activity threshold) enter the summary.
# Date:        2026-12-01

import argparse
import glob
import json
import os
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthetic.forward_numpy import mogi
from synthetic.multisource.nonstatic_scoring import active_threshold_mm, truth_arrays
from synthetic.multisource.qa_nonstatic_albums import load_like_pila

RUN_PATTERN = re.compile(r'k2ns_(W1_\w+?_n0\d+)_slot_resid_seed(\d+)$')


def true_source_fields_mm(album, truth):
    """
    Per-source true LOS fields on the album grid, referenced to the album's reference pixel like the data.

    Inputs : album = load_like_pila(...) object (points in row-major grid order), truth dict.
    Output : array [2, T, H, W] in mm (+ toward satellite).
    """
    x_m, y_m = album.xE_pts.astype(np.float64) * 1e3, album.yN_pts.astype(np.float64) * 1e3
    los = [album.losE_pts.astype(np.float64), album.losN_pts.astype(np.float64), album.losU_pts.astype(np.float64)]
    n_dates, height, width = album.los_mm.shape
    ref_flat = truth['ref_pixel_flat']
    fields = np.zeros((2, n_dates, height * width))
    for index, src in enumerate(truth['sources_per_date']):
        for t in range(n_dates):
            uE, uN, uU = mogi(x_m, y_m, src['xcen_km'][t] * 1e3, src['ycen_km'][t] * 1e3, src['depth_km'][t] * 1e3,
                              src['dV_m3'][t])
            field = los[0] * uE + los[1] * uN + los[2] * uU
            fields[index, t] = field - field[ref_flat]          # MintPy-style reference, same as the album
    return fields.reshape(2, n_dates, height, width)


def joint_share(target, basis_fields):
    """
    Least-squares weights of target on [S0, S1, 1] (one date). Inputs: target [H, W] mm, basis_fields [2, H, W] mm.
    Output: (a0, a1) dimensionless; weight of 1 means the target contains that whole source field.
    """
    design = np.column_stack([basis_fields[0].ravel(), basis_fields[1].ravel(), np.ones(target.size)])
    coeffs, *_ = np.linalg.lstsq(design, target.ravel().astype(np.float64), rcond=None)
    return coeffs[0], coeffs[1]


def pick_dates(true_peaks_mm, threshold_mm):
    """Up to 4 informative dates: each source's strongest date, the last date, and a middle active date."""
    n_dates = true_peaks_mm.shape[0]
    chosen = [int(np.argmax(true_peaks_mm[:, 0])), int(np.argmax(true_peaks_mm[:, 1])), n_dates - 1]
    active_dates = np.nonzero((true_peaks_mm >= threshold_mm).any(axis=1))[0]
    if active_dates.size:
        chosen.append(int(active_dates[active_dates.size // 2]))
        for index in np.linspace(0, active_dates.size - 1, 6).astype(int):   # top up when peaks share a date
            if len(set(chosen)) >= 4:
                break
            chosen.append(int(active_dates[index]))
    return sorted(set(chosen))[:4]


def map_sheet(path, title, fit, fields_true, truth, dates_idx, shares):
    """One map sheet: rows = dates, cols = data | true signal | PILA physics | PILA residual | signal - physics | misfit."""
    params_true, _ = truth_arrays(truth)
    data_mm = fit['data_mm'].astype(np.float64)
    physics_mm = fit['xP_src_mm'].astype(np.float64).sum(axis=1)
    residual_mm = fit['xPB_mm'].astype(np.float64) - physics_mm
    signal_mm = fields_true.sum(axis=0)
    extent = [fit['xE_km'].min(), fit['xE_km'].max(), fit['yN_km'].min(), fit['yN_km'].max()]
    vmax_mm = float(np.percentile(np.abs(signal_mm), 99.9))       # one colour scale per sheet (mm)
    columns = [('data', data_mm), ('true signal (noise-free)', signal_mm), ('PILA physics (2 Mogis)', physics_mm),
               ('PILA residual (frozen)', residual_mm), ('true signal - PILA physics', signal_mm - physics_mm),
               ('data - physics - residual', data_mm - physics_mm - residual_mm)]
    fig, axes = plt.subplots(len(dates_idx), len(columns), figsize=(3.3 * len(columns), 3.0 * len(dates_idx)),
                             squeeze=False)
    for row, t in enumerate(dates_idx):
        for col, (name, cube) in enumerate(columns):
            ax = axes[row, col]
            image = ax.imshow(cube[t], cmap='RdBu_r', vmin=-vmax_mm, vmax=vmax_mm, extent=extent, origin='upper')
            for k in range(2):
                ax.plot(params_true[t, k, 0], params_true[t, k, 1], 'kx', ms=8, mew=2)
                ax.plot(fit['params_phys'][t, k, 0], fit['params_phys'][t, k, 1], 'o', mfc='none', mec='g', ms=8, mew=1.5)
            label = name
            if name.startswith('PILA residual'):
                label += f"\nshare src0 {shares[t]['res'][0]:+.2f}, src1 {shares[t]['res'][1]:+.2f}"
            if name.startswith('PILA physics'):
                label += f"\nshare src0 {shares[t]['phys'][0]:+.2f}, src1 {shares[t]['phys'][1]:+.2f}"
            ax.set_title(f"{fit['dates'][t]}  {label}", fontsize=8)
            ax.set_xlabel('East (km)', fontsize=7); ax.set_ylabel('North (km)', fontsize=7)
            ax.tick_params(labelsize=6)
            plt.colorbar(image, ax=ax, fraction=0.046).set_label('LOS (mm)', fontsize=7)
    fig.suptitle(f"{title}\nx = true source, green o = PILA slot; share = joint LS weight on the true source field",
                 fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pila-root', default='runs/multisource_k2_wide')
    parser.add_argument('--albums', default='synthetic/multisource/pila_stacks_v2/albums_wide_k2')
    parser.add_argument('--out', default='figures/multisource_k2_wide/residual_check')
    args = parser.parse_args()
    os.makedirs(f'{args.out}/maps', exist_ok=True)
    t0 = time.time()

    # --- Find runs ---
    print(f"[1/4] Finding basin_best dumps under {args.pila_root}...")
    runs = {}
    for run_dir in sorted(glob.glob(f'{args.pila_root}/k2ns_*')):
        match = RUN_PATTERN.search(os.path.basename(run_dir))
        dumps = glob.glob(f'{run_dir}/*/K2/*/*/models/basin_best/fit_K2.npz')
        if match is None or len(dumps) != 1:
            raise RuntimeError(f'{run_dir}: unexpected name or {len(dumps)} basin_best dumps')
        runs.setdefault(match.group(1), []).append((int(match.group(2)), dumps[0]))
    print(f"  {sum(len(v) for v in runs.values())} runs over {len(runs)} albums")

    # --- Shares per run / date / source ---
    print("[2/4] Regressing residual, physics and noise on the true source fields...")
    rows, best_by_album = [], {}
    for album_name, seed_dumps in runs.items():
        album_path = f'{args.albums}/{album_name}.npz'
        twin_path = f'{args.albums}/{album_name}_nonoise.npz'
        for path in (album_path, twin_path, album_path.replace('.npz', '_truth.json')):
            if not os.path.exists(path):
                raise FileNotFoundError(path)
        with open(album_path.replace('.npz', '_truth.json')) as f:
            truth = json.load(f)
        album = load_like_pila(album_path)
        twin_mm = load_like_pila(twin_path).los_mm.astype(np.float64)
        fields_true = true_source_fields_mm(album, truth)
        # Self-check: our referenced per-source truth must add up to the noise-free twin
        render_err_mm = float(np.abs(fields_true.sum(axis=0) - twin_mm).max())
        assert render_err_mm < 1e-2, f'{album_name}: truth re-render error {render_err_mm:.3g} mm'
        noise_mm = album.los_mm.astype(np.float64) - twin_mm
        _, true_peaks_mm = truth_arrays(truth)
        threshold_mm = active_threshold_mm(truth)
        print(f"  {album_name}: render err {render_err_mm:.1e} mm, {len(seed_dumps)} seeds, "
              f"active threshold {threshold_mm:.1f} mm")

        misfits = []
        for seed, dump_path in sorted(seed_dumps):
            with np.load(dump_path) as f:
                fit = {key: f[key] for key in f.files}
            assert fit['mask'].all(), f'{dump_path}: mask not all True (dump has NaN off-mask)'
            assert np.abs(fit['data_mm'] - album.los_mm).max() < 1e-3, f'{dump_path}: data differs from album'
            physics_mm = fit['xP_src_mm'].astype(np.float64).sum(axis=1)
            residual_mm = fit['xPB_mm'].astype(np.float64) - physics_mm
            misfit_mm2 = float(np.mean((fit['data_mm'].astype(np.float64) - fit['xPB_mm']) ** 2))
            misfits.append((misfit_mm2, seed, dump_path))
            for t in range(fit['data_mm'].shape[0]):
                basis = fields_true[:, t]
                res_share = joint_share(residual_mm[t], basis)
                phys_share = joint_share(physics_mm[t], basis)
                noise_share = joint_share(noise_mm[t], basis)
                source_corr = float(np.corrcoef(basis[0].ravel(), basis[1].ravel())[0, 1])   # collinearity flag
                for k in range(2):
                    rows.append(dict(album=album_name, scenario=truth['scenario'], noise_scale=truth['noise_scale'],
                                     seed=seed, date=str(fit['dates'][t]), date_index=t, source=k,
                                     own_peak_mm=float(true_peaks_mm[t, k]),
                                     active=bool(true_peaks_mm[t, k] >= threshold_mm),
                                     residual_share=float(res_share[k]), physics_share=float(phys_share[k]),
                                     noise_share=float(noise_share[k]),
                                     residual_plus_physics=float(res_share[k] + phys_share[k]),
                                     source_field_corr=source_corr,
                                     residual_rms_mm=float(np.sqrt(np.mean(residual_mm[t] ** 2))),
                                     run_misfit_mm2=misfit_mm2))
        best_by_album[album_name] = (min(misfits), truth, fields_true, true_peaks_mm, threshold_mm)

    table = pd.DataFrame(rows)
    table.to_csv(f'{args.out}/residual_share.csv', index=False)
    active = table[table.active]

    # --- Console summary ---
    print("[3/4] Summary over active source-dates (median [10th, 90th pct]); share 1 = whole source")
    summary = []
    for album_name, group in active.groupby('album', sort=True):
        line = dict(album=album_name, n=len(group))
        for name in ('residual_share', 'physics_share', 'noise_share'):
            q = np.percentile(group[name], [10, 50, 90])
            line[name] = f"{q[1]:+.2f} [{q[0]:+.2f},{q[2]:+.2f}]"
        line['frac_residual_gt_0.5'] = f"{np.mean(group.residual_share > 0.5):.2f}"
        line['max_abs_source_corr'] = f"{np.abs(group.source_field_corr).max():.2f}"
        summary.append(line)
    summary = pd.DataFrame(summary)
    summary.to_csv(f'{args.out}/residual_share_summary.csv', index=False)
    print(summary.to_string(index=False))

    # --- Figures ---
    print("[4/4] Writing figures...")
    albums = sorted(active.album.unique())
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for ax, name, label in ((axes[0], 'residual_share', 'share of true source in PILA residual'),
                            (axes[1], 'physics_share', 'share of true source in PILA physics')):
        for k, colour in ((0, 'tab:blue'), (1, 'tab:orange')):
            values = [active[(active.album == a) & (active.source == k)][name].values for a in albums]
            positions = np.arange(len(albums)) + (k - 0.5) * 0.35
            parts = ax.boxplot(values, positions=positions, widths=0.3, patch_artist=True, showfliers=True,
                               flierprops=dict(ms=2))
            for box in parts['boxes']:
                box.set_facecolor(colour); box.set_alpha(0.6)
            ax.plot([], [], 's', color=colour, label=f'source {k}')
        noise = [active[active.album == a]['noise_share'].values for a in albums]
        ax.fill_between(np.arange(len(albums)), [np.percentile(v, 5) for v in noise],
                        [np.percentile(v, 95) for v in noise], color='gray', alpha=0.25, label='noise 5-95 % (chance)')
        ax.axhline(0, color='k', lw=0.6); ax.axhline(1, color='k', ls='--', lw=0.6)
        clipped = np.mean((active[name] < -0.6) | (active[name] > 1.4))
        ax.set_ylabel(f'{label}\n(1 = whole source)'); ax.legend(fontsize=8); ax.set_ylim(-0.6, 1.4)
        ax.text(0.01, 0.97, f'{clipped * 100:.1f} % of points outside the y-range (see CSV)', transform=ax.transAxes,
                va='top', fontsize=8)
    axes[1].set_xticks(np.arange(len(albums))); axes[1].set_xticklabels(albums, rotation=30, ha='right', fontsize=8)
    axes[1].set_xlabel('Album')
    axes[0].set_title(f'W1 PILA basin_best, {table.groupby("album").seed.nunique().max()} seeds per album, '
                      'active source-dates only: where does each true source go?')
    plt.tight_layout()
    fig.savefig(f'{args.out}/residual_share_summary.png', dpi=150)
    plt.close(fig)

    for album_name, ((misfit_mm2, seed, dump_path), truth, fields_true, true_peaks_mm, threshold_mm) \
            in best_by_album.items():
        with np.load(dump_path) as f:
            fit = {key: f[key] for key in f.files}
        rows_run = table[(table.album == album_name) & (table.seed == seed)]
        shares = {t: dict(res=rows_run[rows_run.date_index == t].sort_values('source').residual_share.values,
                          phys=rows_run[rows_run.date_index == t].sort_values('source').physics_share.values)
                  for t in range(fit['data_mm'].shape[0])}
        map_sheet(f'{args.out}/maps/{album_name}_best_seed{seed}.png',
                  f'{album_name}, seed {seed} (lowest own total misfit {misfit_mm2:.1f} mm^2 of '
                  f'{table[table.album == album_name].seed.nunique()} seeds; physics panels not re-referenced)',
                  fit, fields_true, truth, pick_dates(true_peaks_mm, threshold_mm), shares)
    print(f"  Done in {time.time() - t0:.1f}s")
    print(f"Done. Output saved to {args.out}/")


if __name__ == '__main__':
    main()
