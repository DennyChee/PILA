#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python -m synthetic.multisource.make_wide_k2_albums
#                  [--out synthetic/multisource/pila_stacks_v2/albums_wide_k2]
# Description: EASIER K=2 Mogi test albums for the per-date refinement study: the same design as the non-static
#              campaign (make_nonstatic_albums.py: TA69 grid, E1 Marapi noise, 30 dates, each source's largest own
#              peak = 4 x sigma_ref, same five time scenarios) but with the two sources 20 km apart instead of 12 km.
#              Layout W1 (fixed, no random draws):
#                source 0: x -10 km, y 0, depth 4 km        source 1: x +10 km, y 0, depth 5 km
#                N4_moving: source 0 moves x -12 -> -8 km, depth 5 -> 3 km (same 4 km move / 40 % shallowing as G1,
#                shifted 4 km west, so the minimum separation stays 18 km)
#              Noise scales 0.25 (SNR ~12, where static K=2 PILA works) and 0.5 (SNR ~6, where it fails); every album
#              has a noise-free twin (<name>_nonoise.npz) for scoring.
# Notes:       Everything except the layout is imported from make_nonstatic_albums.py, so W1 differs from G1 ONLY in
#              source positions. Files are never overwritten (write_album keeps identical files, raises otherwise).
#              Units: LOS mm in memory, metres in npz (+ toward satellite); km and m^3 in truth JSON.
# Date:        2026-12-01 (2026-12-03: noise-sweep scales added to W1_SCALES)

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np

from synthetic.multisource.generate_multisource import separation_dshallow
from synthetic.multisource.make_nonstatic_albums import (NOISE_SET, PEAK_RATIO, PROFILES, SCENARIOS, SCENARIO_PROFILES,
                                                          STACKS, move_track, ref_leak, render, source_tracks)
from synthetic.multisource.make_pila_stack import load_ta69_geometry, write_album

# --- Fixed W1 design (chosen before any inversion; not tuned to PILA) ---
W1_LAYOUT = [dict(xcen_km=-10.0, ycen_km=0.0, depth_km=4.0), dict(xcen_km=10.0, ycen_km=0.0, depth_km=5.0)]
W1_MOVE = dict(x_start_km=-12.0, x_end_km=-8.0, depth_start_km=5.0, depth_end_km=3.0)   # N4 source 0
# noise multipliers on E1. 0.25 / 0.5 = the original W1 pair (2026-12-01); the rest = noise sweep (user 2026-12-03:
# 'fine below 0.5'), album SNR ~inf, 44, 22, 15, 11, 9, 8, 6.6, 6. Existing albums are re-rendered and must match.
W1_SCALES = [0.0, 0.06, 0.125, 0.18, 0.25, 0.3, 0.35, 0.42, 0.5]
REF_LEAK_MAX = 0.05                         # unit field at the reference pixel must be < 5 % of own peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=f'{STACKS}/albums_wide_k2')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # --- Load geometry, E1 noise and reference pixel (same as the non-static campaign) ---
    print("[1/3] Loading TA69 geometry and the E1 noise set...")
    geom = load_ta69_geometry()
    noise_dir = f'{STACKS}/noise_sets'
    for path in (f'{noise_dir}/{NOISE_SET}.npz', f'{noise_dir}/{NOISE_SET}.json', f'{noise_dir}/noise_summary.json'):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with np.load(f'{noise_dir}/{NOISE_SET}.npz') as f:
        noise_mm = f['noise_mm'].astype(np.float64)                  # [T, H, W], unreferenced
    with open(f'{noise_dir}/{NOISE_SET}.json') as f:
        meta = json.load(f)
    with open(f'{noise_dir}/noise_summary.json') as f:
        sigma_ref_mm = json.load(f)['sigma_ref_mm']
    ref_flat, dates = meta['ref_pixel_flat'], meta['acq_dates']
    print(f"  Loaded noise: shape={noise_mm.shape}, dtype={noise_mm.dtype}; sigma_ref {sigma_ref_mm:.3f} mm, "
          f"ref pixel {ref_flat}, ref date {meta['ref_date']}")
    day = lambda s: datetime.strptime(s, '%Y%m%d')
    days = np.array([(day(d) - day(meta['ref_date'])).days for d in dates], dtype=np.float64)
    tau = days / days[-1]                                             # 0 on the reference day, 1 on the last date
    n_dates = len(dates)
    reference = lambda cube: cube - cube.reshape(n_dates, -1)[:, ref_flat][:, None, None]   # MintPy ref-pixel step
    noise_rms_full_mm = float(np.sqrt(np.mean(reference(noise_mm) ** 2)))
    print(f"  referenced noise RMS at scale 1 = {noise_rms_full_mm:.2f} mm")

    # --- Render and write every album ---
    print(f"[2/3] Rendering {len(SCENARIOS) * len(W1_SCALES)} albums (+ noise-free twins) to {args.out}/...")
    step = 0
    for scenario in SCENARIOS:
        tracks = source_tracks(scenario, W1_LAYOUT, None, n_dates)
        move = None
        if scenario == 'N4_moving':
            move = dict(x_end_km=W1_MOVE['x_end_km'], y_end_km=0.0, depth_end_km=W1_MOVE['depth_end_km'])
            tracks[0] = move_track(dict(xcen_km=W1_MOVE['x_start_km'], ycen_km=0.0, depth_km=W1_MOVE['depth_start_km']),
                                   move, tau)
        leaks = [ref_leak(geom, track, ref_flat) for track in tracks]
        if max(leaks) > REF_LEAK_MAX:                                 # design guard: ref pixel must not see a source
            raise RuntimeError(f'{scenario}: reference-pixel leak {max(leaks):.3f} > {REF_LEAK_MAX}')
        sep_km = np.hypot(tracks[0]['x_km'] - tracks[1]['x_km'], tracks[0]['y_km'] - tracks[1]['y_km'])
        signal_mm, sources = render(geom, scenario, tracks, tau, sigma_ref_mm)
        for src, leak in zip(sources, leaks):
            src['unit_field_at_ref_over_peak'] = leak
        signal_ref_mm = reference(signal_mm)
        start = [dict(xcen_km=t['x_km'][0], ycen_km=t['y_km'][0], depth_km=t['depth_km'][0]) for t in tracks]
        end = [dict(xcen_km=t['x_km'][-1], ycen_km=t['y_km'][-1], depth_km=t['depth_km'][-1]) for t in tracks]
        pascal = [separation_dshallow(*start), separation_dshallow(*end)]

        for scale in W1_SCALES:
            step += 1
            name = f'W1_{scenario}_n{int(round(scale * 1000)):04d}'
            album_path = os.path.join(args.out, f'{name}.npz')
            nonoise_path = os.path.join(args.out, f'{name}_nonoise.npz')
            obs_mm = reference(signal_mm + scale * noise_mm)
            write_album(album_path, obs_mm, geom, dates)
            write_album(nonoise_path, signal_ref_mm, geom, dates)

            # Built-in round-trip checks (the independent QA gate is qa_nonstatic_albums.py --layout-set W1)
            with np.load(album_path) as f:
                back_obs_mm = f['los_asc_m'].astype(np.float64) * 1e3
            with np.load(nonoise_path) as f:
                back_sig_mm = f['los_asc_m'].astype(np.float64) * 1e3
            assert np.allclose(back_obs_mm - back_sig_mm, scale * reference(noise_mm), atol=1e-3), 'noise round trip'
            for src in sources:
                assert abs(max(src['own_peak_mm']) / (PEAK_RATIO * sigma_ref_mm) - 1) < 1e-9, 'peak normalisation'
                assert src['profile'] == 'constant' or abs(PROFILES[src['profile']](np.array([0.0]))[0]) < 1e-12

            noise_rms_mm = scale * noise_rms_full_mm
            album_peak_mm = float(np.abs(signal_ref_mm).max())
            truth = dict(album=name, layout_set='W1', draw=None, scenario=scenario,
                         profiles=list(SCENARIO_PROFILES[scenario]), noise_set=NOISE_SET, noise_scale=scale,
                         noise_rms_mm=noise_rms_mm, album_peak_mm=album_peak_mm,
                         snr_peak_over_rms=album_peak_mm / noise_rms_mm if scale > 0 else None,   # clean: no SNR
                         sigma_ref_mm=sigma_ref_mm,
                         peak_ratio=PEAK_RATIO, ref_date=meta['ref_date'], dates=dates, tau=tau.tolist(),
                         ref_pixel_flat=ref_flat, n_sources=2, sources_per_date=sources,
                         separation_dshallow_start=float(pascal[0]), separation_dshallow_end=float(pascal[1]),
                         min_separation_km=float(sep_km.min()), pascal_flag=bool(min(pascal) < 1.6),
                         random_layout_seed=None, layout_draw_tries=0, move=move,
                         convention='N4 snapshot: each date = one Mogi at the current position with the current cumulative dV',
                         units='km, m^3, LOS mm (+ toward satellite); npz in metres')
            for path, payload in ((album_path.replace('.npz', '_truth.json'), truth),
                                  (nonoise_path.replace('.npz', '_truth.json'),
                                   dict(truth, album=name + '_nonoise', noise_scale=0.0, noise_rms_mm=0.0,
                                        snr_peak_over_rms=None))):
                text = json.dumps(payload, indent=1)
                if os.path.exists(path):
                    with open(path) as f:
                        if f.read() != text:
                            raise FileExistsError(f'{path} exists with DIFFERENT content; not overwriting')
                else:
                    with open(path, 'w') as f:
                        f.write(text)
            print(f"  ({step}/{len(SCENARIOS) * len(W1_SCALES)}) {name}: peak {album_peak_mm:.1f} mm, "
                  f"noise RMS {noise_rms_mm:.2f} mm, SNR {truth['snr_peak_over_rms'] or float('inf'):.1f}, "
                  f"min sep {sep_km.min():.1f} km, d/shallow {min(pascal):.2f}, ref leak {max(leaks) * 100:.2f} %")

    print(f"[3/3] Done in {time.time() - t0:.1f}s")
    print(f"Done. Output saved to {args.out}/")


if __name__ == '__main__':
    main()
