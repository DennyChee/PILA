#!/usr/bin/env python
# Usage:       python diagnose_k2_cancel.py [--fig-root figures/multisource_k2_cancel]
# Description: Why did (or didn't) the dipole-cancellation penalty (option B) change the K=2 outcome?
#              For every run of the warm-restart baseline and the three cancel arms (SNR 12 album
#              E1_S3_K2_separated_n025, basin_best checkpoint) it measures
#                (a) the cancelled fraction C and field correlation rho of the two slots on every date of the
#                    saved fit (same C formula and eps as the training penalty, but on full dumped fields), and
#                (b) from the training log: how often the penalty was non-zero and its size relative to rec_loss
#                    (weighted penalty = weight * logged dipole_cancel_penalty; the log stores it unweighted).
#              Failure mode per run: 'dipole' if median C > threshold 0.7 (penalised zone), 'success' or
#              'other' otherwise. Reads compare_k2_basinhop.py's basinhop_runs.csv for success / misfit.
# Output:      k2_cancel_diagnostics.csv, k2_cancel_failure_modes.csv, k2_cancel_C_vs_locerr.png (PNG only)
# Date:        2026-12-09

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAVE_ROOT = 'saved/multisource_k2_tune'
CANCEL_THRESHOLD = 0.7          # training threshold of all three arms (generate_k2_basinhop_jobs.py)
EPS_MM = 0.5                    # training eps_mm (eps = n_valid * eps_mm^2, mm^2)
# (compare arm label, short title, tag template, penalty weight; 0 = penalty off)
ARMS = [
    ('observe_std (warm restarts, rerun)', 'baseline', 'k2tune_snrE1n025bh_observe_seed{seed}', 0.0),
    ('observe_cancel3e3 (warm restarts + cancel w3e3)', 'cancel w=3e3', 'k2tune_snrE1n025bh_observe_cancel3e3_seed{seed}', 3e3),
    ('observe_cancel1e4 (warm restarts + cancel w1e4)', 'cancel w=1e4', 'k2tune_snrE1n025bh_observe_cancel1e4_seed{seed}', 1e4),
    ('observe_cancel3e4 (warm restarts + cancel w3e4)', 'cancel w=3e4', 'k2tune_snrE1n025bh_observe_cancel3e4_seed{seed}', 3e4),
]
LOG_FIELD = re.compile(r'-\s+(epoch|rec_loss|dipole_cancel_penalty|cancel_frac_max)\s*:\s*([-+0-9.eE]+)\s*$')


def run_dir(tag):
    """The single run directory (…/K2/<name>/<timestamp>) of a tag."""
    dirs = glob.glob(os.path.join(PROJECT_ROOT, SAVE_ROOT, tag, '*', 'K2', '*', '*'))
    if len(dirs) != 1:
        raise FileNotFoundError(f'{tag}: expected 1 run dir, found {len(dirs)}')
    return dirs[0]


def fit_cancellation(fit_path):
    """
    Per-date cancelled fraction and correlation of the two slot fields of a fit_K2.npz.
    Output: dict with median / max C over dates, median rho, and whether the slot dV have opposite sign
            on the majority of dates.
    """
    with np.load(fit_path) as fit:
        mask = fit['mask'].astype(bool)
        fields_mm = fit['xP_src_mm'][:, :, mask].astype(np.float64)           # [dates, 2, n_valid] mm
        dv_m3 = fit['params_phys'][:, :, 3].astype(np.float64)                 # [dates, 2] m^3
    if fields_mm.shape[1] != 2:
        raise ValueError(f'{fit_path}: expected K=2, got {fields_mm.shape[1]} slots')
    eps_mm2 = mask.sum() * EPS_MM ** 2
    energy_mm2 = (fields_mm ** 2).sum(axis=-1)                                 # [dates, 2]
    sum_energy_mm2 = ((fields_mm[:, 0] + fields_mm[:, 1]) ** 2).sum(axis=-1)    # [dates]
    cancel_frac = 1.0 - (sum_energy_mm2 + eps_mm2) / (energy_mm2.sum(axis=1) + eps_mm2)
    # rho: Pearson correlation of the two slot fields over valid pixels (amplitude-blind; for comparison with
    # the 2026-12-08 dipole diagnostic). A dead slot gives NaN, ignored by nanmedian.
    centred = fields_mm - fields_mm.mean(axis=-1, keepdims=True)
    norms = np.sqrt((centred ** 2).sum(axis=-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        rho = (centred[:, 0] * centred[:, 1]).sum(axis=-1) / (norms[:, 0] * norms[:, 1])
    return {'C_median': float(np.median(cancel_frac)), 'C_max': float(cancel_frac.max()),
            'rho_median': float(np.nanmedian(rho)),
            'opposite_dV_frac': float(np.mean(np.sign(dv_m3[:, 0]) != np.sign(dv_m3[:, 1])))}


def log_penalty_stats(log_path, weight):
    """
    Penalty activity from a training info.log (per-epoch train metrics).
    Output: dict with fraction of epochs where the penalty was non-zero, epoch-max of cancel_frac_max,
            and max / mean over epochs of weight * penalty / rec_loss.
    """
    epochs, current = [], {}
    with open(log_path) as handle:
        for line in handle:
            match = LOG_FIELD.search(line)
            if not match:
                continue
            key, value = match.group(1), float(match.group(2))
            if key == 'epoch':
                if current:
                    epochs.append(current)
                current = {}
            current.setdefault(key, value)          # first occurrence per epoch = the train metric
    if current:
        epochs.append(current)
    table = pd.DataFrame(epochs)
    if 'dipole_cancel_penalty' not in table:
        if weight > 0:
            raise KeyError(f'{log_path}: penalty arm but no dipole_cancel_penalty metric logged')
        # baseline runs were trained before the metric existed: no log stats (their C comes from the fit)
        return {'n_epochs': len(table), 'frac_epochs_penalty_on': np.nan, 'cancel_frac_max_logged': np.nan,
                'weighted_pen_over_rec_max': np.nan, 'weighted_pen_over_rec_mean': np.nan}
    ratio = weight * table['dipole_cancel_penalty'] / table['rec_loss']
    return {'n_epochs': len(table), 'frac_epochs_penalty_on': float((table['dipole_cancel_penalty'] > 0).mean()),
            'cancel_frac_max_logged': float(table['cancel_frac_max'].max()),
            'weighted_pen_over_rec_max': float(ratio.max()), 'weighted_pen_over_rec_mean': float(ratio.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fig-root', default='figures/multisource_k2_cancel')
    args = parser.parse_args()
    fig_root = os.path.join(PROJECT_ROOT, args.fig_root)
    runs_csv = os.path.join(fig_root, 'basinhop_runs.csv')
    if not os.path.exists(runs_csv):
        raise FileNotFoundError(f'{runs_csv}: run compare_k2_basinhop.py --out-dir {args.fig_root} first')

    print("[1/4] Loading scores...")
    scores = pd.read_csv(runs_csv)
    scores = scores[scores['checkpoint'] == 'basin_best']
    if 'noise_tag' in scores:                  # one album only (SNR 12), or (arm, seed) is not unique
        scores = scores[scores['noise_tag'] == 'n025']
    scores = scores.set_index(['arm', 'seed'])
    if not scores.index.is_unique:
        raise ValueError(f'{runs_csv}: duplicate (arm, seed) rows')
    print(f"  scores: shape={scores.shape}")

    print("[2/4] Measuring slot cancellation (fits) and penalty activity (logs)...")
    rows = []
    for arm, title, template, weight in ARMS:
        for seed in range(1, 17):
            directory = run_dir(template.format(seed=seed))
            row = {'arm': title, 'seed': seed, 'weight': weight,
                   **fit_cancellation(os.path.join(directory, 'models', 'basin_best', 'fit_K2.npz')),
                   **log_penalty_stats(os.path.join(directory, 'log', 'info.log'), weight),
                   **scores.loc[(arm, seed), ['success', 'loc_max_km', 'misfit']].to_dict()}
            row['mode'] = ('success' if row['success'] else
                           'dipole' if row['C_median'] > CANCEL_THRESHOLD else 'other')
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(fig_root, 'k2_cancel_diagnostics.csv'), index=False, float_format='%.4g')

    print("[3/4] Failure modes and penalty size per arm:")
    modes = (table.groupby('arm', sort=False)
             .agg(success=('mode', lambda m: int((m == 'success').sum())),
                  dipole=('mode', lambda m: int((m == 'dipole').sum())),
                  other=('mode', lambda m: int((m == 'other').sum())),
                  C_median_fail=('C_median', lambda c: float(np.median(fails)) if len(
                      fails := c[~table.loc[c.index, 'success'].astype(bool)]) else np.nan),
                  frac_epochs_on=('frac_epochs_penalty_on', 'median'),
                  pen_over_rec_max=('weighted_pen_over_rec_max', 'median')).reset_index())
    modes.to_csv(os.path.join(fig_root, 'k2_cancel_failure_modes.csv'), index=False, float_format='%.4g')
    print(modes.round(4).to_string(index=False))

    print("[4/4] Writing k2_cancel_C_vs_locerr.png...")
    fig, axes = plt.subplots(1, len(ARMS), figsize=(16, 4.5), sharex=True, sharey=True)
    for axis, (_arm, title, _template, _weight) in zip(axes, ARMS):
        subset = table[table['arm'] == title]
        colours = np.where(subset['success'].astype(bool), 'tab:green', 'tab:red')
        axis.scatter(subset['C_median'], subset['loc_max_km'], c=colours, s=40)
        pick = subset.loc[subset['misfit'].idxmin()]
        axis.scatter([pick['C_median']], [pick['loc_max_km']], s=170, facecolors='none', edgecolors='k', lw=1.5)
        axis.axvline(CANCEL_THRESHOLD, color='k', ls='--', lw=1, label='penalty threshold 0.7')
        axis.axhline(1.5, color='k', ls=':', lw=1, label='success 1.5 km')
        axis.set_yscale('log')
        axis.set_title(f"{title}: {int(subset['success'].sum())}/16 success")
        axis.set_xlabel('Median cancelled fraction C of the two slots (-)')
        axis.grid(alpha=0.3)
    axes[0].set_ylabel('Worst-source location error (km)')
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('K=2 SNR 12, basin_best checkpoint: slot cancellation vs location error '
                 '(green = success, red = fail, ring = own pick by lowest album misfit)', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_root, 'k2_cancel_C_vs_locerr.png'), dpi=150)
    plt.close(fig)
    print(f"Done. Output saved to {args.fig_root}/")


if __name__ == '__main__':
    main()
