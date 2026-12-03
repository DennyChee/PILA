#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python -m synthetic.multisource.plot_wide_vs_g1_layout
#                  [--out figures/multisource_k2_wide/data_qa/W1_vs_G1_layout.png]
# Description: Sanity figure for the wide-separation K=2 albums: the old G1 layout (12 km apart, the non-static
#              campaign) next to the new W1 layout (20 km apart) for the static scenario, last date. Rows: noise-free
#              field, SNR ~12 album, SNR ~6 album, and an E-W profile through y = 0 of the noise-free field with each
#              source's own contribution (shows how much the two lobes overlap).
# Date:        2026-12-01

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from synthetic.forward_numpy import mogi
from synthetic.multisource.qa_nonstatic_albums import load_like_pila

STACKS = 'synthetic/multisource/pila_stacks_v2'
CASES = [('G1 (old, 12 km apart)', f'{STACKS}/albums_nonstatic_v2', 'G1_S3_static'),
         ('W1 (new, 20 km apart)', f'{STACKS}/albums_wide_k2', 'W1_S3_static')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='figures/multisource_k2_wide/data_qa/W1_vs_G1_layout.png')
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("[1/2] Loading albums...")
    fig, axes = plt.subplots(4, 2, figsize=(12, 17))
    vmax_mm = 65.0                                      # common colour scale for every map (mm)
    for col, (label, folder, stem) in enumerate(CASES):
        paths = [f'{folder}/{stem}_n0250_nonoise.npz', f'{folder}/{stem}_n0250.npz', f'{folder}/{stem}_n0500.npz']
        for path in paths:
            if not os.path.exists(path):
                raise FileNotFoundError(path)
        with open(f'{folder}/{stem}_n0250_truth.json') as f:
            truth = json.load(f)
        with open(f'{folder}/{stem}_n0500_truth.json') as f:
            truth_lo = json.load(f)
        titles = ['noise-free', f"SNR {truth['snr_peak_over_rms']:.1f} (noise x0.25)",
                  f"SNR {truth_lo['snr_peak_over_rms']:.1f} (noise x0.5)"]
        for row, (path, title) in enumerate(zip(paths, titles)):
            data = load_like_pila(path)
            print(f"  {os.path.basename(path)}: shape={data.los_mm.shape}, dtype={data.los_mm.dtype}")
            extent = [data.xE_grid.min(), data.xE_grid.max(), data.yN_grid.min(), data.yN_grid.max()]
            ax = axes[row, col]
            image = ax.imshow(data.los_mm[-1], cmap='RdBu_r', vmin=-vmax_mm, vmax=vmax_mm, extent=extent, origin='upper')
            for index, src in enumerate(truth['sources_per_date']):
                ax.plot(src['xcen_km'][-1], src['ycen_km'][-1], 'kx', ms=9, mew=2)
                ax.annotate(f"src{index}: {src['depth_km'][-1]:.0f} km", (src['xcen_km'][-1], src['ycen_km'][-1] + 2),
                            ha='center', fontsize=8)
            ax.add_patch(plt.Rectangle((-15, -15), 30, 30, fill=False, ls='--', color='k', lw=0.8))   # prior box
            ax.set_title(f'{label}\n{title}, {data.dates[-1]}  (dashed = +-15 km prior box)', fontsize=10)
            ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)')
            plt.colorbar(image, ax=ax, label='LOS (mm, + toward satellite)', fraction=0.046)

        # --- E-W profile through y = 0: total and per-source (independent numpy Mogi) ---
        x_km = np.linspace(-24, 24, 481)
        for comp in (data.losE_pts, data.losN_pts, data.losU_pts):          # profile uses one LOS vector: must be uniform
            assert np.std(comp) < 1e-6, 'LOS unit vector varies over the grid'
        los = data.losE_pts.mean(), data.losN_pts.mean(), data.losU_pts.mean()
        ax = axes[3, col]
        total_mm = np.zeros_like(x_km)
        for index, src in enumerate(truth['sources_per_date']):
            uE, uN, uU = mogi(x_km * 1e3, np.zeros_like(x_km), src['xcen_km'][-1] * 1e3, src['ycen_km'][-1] * 1e3,
                              src['depth_km'][-1] * 1e3, src['dV_m3'][-1])
            own_mm = los[0] * uE + los[1] * uN + los[2] * uU          # forward_numpy.mogi already returns mm
            total_mm += own_mm
            ax.plot(x_km, own_mm, '--', label=f'source {index} alone')
        ax.plot(x_km, total_mm, 'k-', lw=1.5, label='sum (unreferenced)')
        ax.axhline(truth['noise_rms_mm'], color='gray', ls=':', label=f"noise RMS, SNR {truth['snr_peak_over_rms']:.1f}")
        ax.axhline(truth_lo['noise_rms_mm'], color='gray', ls='-.', label=f"noise RMS, SNR {truth_lo['snr_peak_over_rms']:.1f}")
        ax.set_xlabel('East (km), profile at North = 0'); ax.set_ylabel('LOS (mm)')
        ax.set_title(f"{label}: d/shallower depth = {truth['separation_dshallow_start']:.1f}", fontsize=10)
        ax.legend(fontsize=8); ax.set_ylim(-10, 70)

    print("[2/2] Saving figure...")
    plt.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Done. Output saved to {args.out}")


if __name__ == '__main__':
    main()
