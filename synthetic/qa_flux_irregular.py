#!/usr/bin/env python
# Usage:       python -m synthetic.qa_flux_irregular \
#                  --clean synthetic/cubes/marapi_mogi_flux_irregular_clean \
#                  --noisy synthetic/cubes/marapi_mogi_flux_irregular \
#                  --out-dir figures/flux_irregular_qa
# Description: Independent QA gate for the irregular-sampling magma-flux synthetic cubes
#              (clean + noisy) built for the dV flux-band penalty test. Re-derives every
#              quantity from first principles WITHOUT importing the generator's helpers
#              (own calendar, own daily flux integration, own Mogi + LOS projection, own
#              SNR), loads both cubes through PILA's own loaders, and writes visual QA
#              sheets. Exits non-zero if any check FAILS -> hard gate before inversion.
# Scientific conventions checked:
#   * Mogi (nu = 0.25): u = (1-nu)/pi * dV * (dx, dy, d) / R^3 (E, N, U), metres.
#   * LOS (MintPy enu2los): e_E = -sin(inc) sin(az), e_N = sin(inc) cos(az), e_U = cos(inc);
#     positive LOS = motion toward the satellite.
#   * dV is CUMULATIVE chamber volume change referenced to epoch 0 (dV[0] = 0).
#   * Year = 365.25 days (matches the trainer's t_years).
# Date:        2026-12-01

import argparse
import datetime
import json
import os
import sys
import time

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

DAYS_PER_YEAR = 365.25
POISSON_RATIO = 0.25


# --- Design intent (written out here independently of the spec, then cross-checked) ---
EXPECTED_START = '20200101'
EXPECTED_SEGMENTS = [(24, 12), (20, 6), (1, 90), (15, 24), (15, 12)]     # (n_steps, step_days)
EXPECTED_GEOMETRY_M = {'xcen': 3000.0, 'ycen': 3000.0, 'd': 3000.0}
EXPECTED_FLUX = [(0.0, 600.0, 3.0e7), (850.0, 1038.0, 3.0e7)]            # (start_day, end_day, m^3/yr)
EXPECTED_SNR_DB = 13.0

N_FAILED = 0


def check(condition, message):
    """Print PASS/FAIL for one check and count failures."""
    global N_FAILED
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        N_FAILED += 1


def load_cube(cube_dir):
    """Load <dir>/<name>.h5 + <name>_truth.json. Returns (cube_m, dates, attrs, truth, h5_path)."""
    name = os.path.basename(os.path.normpath(cube_dir))
    h5_path = os.path.join(cube_dir, f'{name}.h5')
    truth_path = os.path.join(cube_dir, f'{name}_truth.json')
    for path in (h5_path, truth_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with h5py.File(h5_path, 'r') as h5_handle:
        cube_m = np.array(h5_handle['timeseries'], dtype=np.float64)
        dates = [date.decode() for date in h5_handle['date'][:]]
        attrs = {key: (value.decode() if isinstance(value, bytes) else value)
                 for key, value in h5_handle.attrs.items()}
    with open(truth_path, 'r') as truth_handle:
        truth = json.load(truth_handle)
    print(f"  Loaded {h5_path}: shape={cube_m.shape}, dtype={cube_m.dtype}")
    return cube_m, dates, attrs, truth, h5_path


def independent_dv_daily(t_days):
    """Cumulative dV (m^3) by DAILY summation of the flux history (independent of the helper)."""
    n_days = int(np.max(t_days))
    daily_rate_m3 = np.zeros(n_days)
    for start_day, end_day, rate_m3_per_yr in EXPECTED_FLUX:
        daily_rate_m3[int(start_day):int(end_day)] += rate_m3_per_yr / DAYS_PER_YEAR
    cumulative_m3 = np.concatenate([[0.0], np.cumsum(daily_rate_m3)])     # value at day k
    return cumulative_m3[np.asarray(t_days, dtype=int)]


def independent_los_render(geometry_h5, lat0, lon0, dv_series_m3):
    """Own Mogi + LOS projection on the scene grid -> clean LOS cube (m) [n_epoch, L, W]."""
    with h5py.File(geometry_h5, 'r') as h5_handle:
        incidence_rad = np.deg2rad(np.array(h5_handle['incidenceAngle'], dtype=np.float64))
        azimuth_rad = np.deg2rad(np.array(h5_handle['azimuthAngle'], dtype=np.float64))
        attrs = dict(h5_handle.attrs)
    n_rows, n_cols = incidence_rad.shape
    lon_deg = float(attrs['X_FIRST']) + float(attrs['X_STEP']) * np.arange(n_cols)
    lat_deg = float(attrs['Y_FIRST']) + float(attrs['Y_STEP']) * np.arange(n_rows)
    lon_grid, lat_grid = np.meshgrid(lon_deg, lat_deg)
    # Local ENU about (lat0, lon0) from the WGS84 meridional (M) and prime-vertical (N) radii
    # at lat0 -- closed form, deliberately NOT the generator's pyproj AEQD. (A spherical
    # radius was tried first and is too crude: ~0.6 % scale error in north = ~110 m at 20 km.)
    wgs84_a_m, wgs84_e2 = 6378137.0, 6.69437999014e-3
    sin_lat0 = np.sin(np.deg2rad(lat0))
    meridional_radius_m = wgs84_a_m * (1 - wgs84_e2) / (1 - wgs84_e2 * sin_lat0 ** 2) ** 1.5
    prime_vertical_radius_m = wgs84_a_m / np.sqrt(1 - wgs84_e2 * sin_lat0 ** 2)
    east_m = prime_vertical_radius_m * np.cos(np.deg2rad(lat0)) * np.deg2rad(lon_grid - lon0)
    north_m = meridional_radius_m * np.deg2rad(lat_grid - lat0)
    los_east = -np.sin(incidence_rad) * np.sin(azimuth_rad)
    los_north = np.sin(incidence_rad) * np.cos(azimuth_rad)
    los_up = np.cos(incidence_rad)
    dx_m = east_m - EXPECTED_GEOMETRY_M['xcen']
    dy_m = north_m - EXPECTED_GEOMETRY_M['ycen']
    depth_m = EXPECTED_GEOMETRY_M['d']
    radius_cubed_m3 = (dx_m ** 2 + dy_m ** 2 + depth_m ** 2) ** 1.5
    # LOS displacement per unit dV (m per m^3); scales linearly with dV for a fixed source.
    los_per_m3 = ((1.0 - POISSON_RATIO) / np.pi) * (
        los_east * dx_m + los_north * dy_m + los_up * depth_m) / radius_cubed_m3
    return np.asarray(dv_series_m3)[:, None, None] * los_per_m3[None, :, :]


def main():
    parser = argparse.ArgumentParser(description="Independent QA gate for the irregular-sampling flux cubes.")
    parser.add_argument('--clean', default='synthetic/cubes/marapi_mogi_flux_irregular_clean')
    parser.add_argument('--noisy', default='synthetic/cubes/marapi_mogi_flux_irregular')
    parser.add_argument('--out-dir', default='figures/flux_irregular_qa')
    args = parser.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    # --- [1] Files, shapes, attributes ---------------------------------------
    print("[1/9] Files, shapes, attributes")
    clean_m, clean_dates, clean_attrs, clean_truth, clean_h5 = load_cube(args.clean)
    noisy_m, noisy_dates, noisy_attrs, noisy_truth, noisy_h5 = load_cube(args.noisy)
    check(clean_m.shape == noisy_m.shape == (76, 128, 128), f"both cubes (76,128,128): {clean_m.shape}, {noisy_m.shape}")
    check(clean_dates == noisy_dates, "clean and noisy share the same calendar")
    for label, attrs in (('clean', clean_attrs), ('noisy', noisy_attrs)):
        check(attrs.get('REF_DATE') == EXPECTED_START and attrs.get('UNIT') == 'm'
              and attrs.get('FILE_TYPE') == 'timeseries',
              f"{label}: REF_DATE={attrs.get('REF_DATE')}, UNIT={attrs.get('UNIT')}, FILE_TYPE={attrs.get('FILE_TYPE')}")
    check(clean_attrs.get('SYNTH_NOISE_TYPE') == 'none' and noisy_attrs.get('SYNTH_NOISE_TYPE') == 'marapi',
          "noise-type provenance labels: clean='none', noisy='marapi'")
    check(np.all(np.isfinite(clean_m)) and np.all(np.isfinite(noisy_m)), "no NaN/Inf in either cube")

    # --- [2] Calendar --------------------------------------------------------
    print("[2/9] Acquisition calendar")
    start_date = datetime.datetime.strptime(EXPECTED_START, '%Y%m%d')
    expected_gaps_days = [step for n_steps, step in EXPECTED_SEGMENTS for _ in range(n_steps)]
    expected_t_days = np.concatenate([[0], np.cumsum(expected_gaps_days)])
    expected_dates = [(start_date + datetime.timedelta(days=int(day))).strftime('%Y%m%d') for day in expected_t_days]
    check(clean_dates == expected_dates, f"h5 dates == independent calendar ({clean_dates[0]} -> {clean_dates[-1]})")
    t_days = np.array([(datetime.datetime.strptime(date, '%Y%m%d') - start_date).days for date in clean_dates], float)
    gap_values, gap_counts = np.unique(np.diff(t_days), return_counts=True)
    print(f"    gaps (days): {dict(zip(gap_values.astype(int).tolist(), gap_counts.tolist()))}")
    check(dict(zip(gap_values.astype(int).tolist(), gap_counts.tolist())) == {6: 20, 12: 39, 24: 15, 90: 1},
          "gap census 6d x20, 12d x39, 24d x15, 90d x1")
    gap_index = int(np.argmax(np.diff(t_days)))
    print(f"    90-day gap between epoch {gap_index} ({clean_dates[gap_index]}) and {gap_index + 1} ({clean_dates[gap_index + 1]})")
    for label, truth in (('clean', clean_truth), ('noisy', noisy_truth)):
        truth_dates = [date.replace('-', '') for date in truth['epochs']]
        check(truth_dates == clean_dates and np.allclose(truth['t_days'], t_days),
              f"{label} truth sidecar epochs/t_days match the h5")

    # --- [3] Truth trajectory -----------------------------------------------
    print("[3/9] Ground-truth trajectory (independent daily integration)")
    names = clean_truth['param_names']
    params = np.array(clean_truth['params_per_epoch'])
    check(names == ['xcen', 'ycen', 'd', 'dV'], f"param order {names}")
    check(np.array_equal(params, np.array(noisy_truth['params_per_epoch'])), "clean and noisy truths identical")
    for j, key in enumerate(['xcen', 'ycen', 'd']):
        check(np.all(params[:, j] == EXPECTED_GEOMETRY_M[key]), f"{key} constant at {EXPECTED_GEOMETRY_M[key]:.0f} m")
    dv_truth_m3 = params[:, 3]
    dv_independent_m3 = independent_dv_daily(t_days)
    max_dv_error_m3 = np.max(np.abs(dv_truth_m3 - dv_independent_m3))
    check(max_dv_error_m3 < 1.0, f"truth dV == daily-integrated flux (max err {max_dv_error_m3:.2e} m^3)")
    check(dv_truth_m3[0] == 0.0, "dV[0] = 0 (cumulative, referenced to epoch 0)")
    print(f"    final dV = {dv_truth_m3[-1]:.4e} m^3")
    with open(clean_truth['paras'], 'r') as paras_handle:
        dv_bounds = json.load(paras_handle)['dV']
    check(dv_bounds['min'] <= dv_truth_m3.min() and dv_truth_m3.max() <= dv_bounds['max'],
          f"dV inside PILA prior box [{dv_bounds['min']:.1e}, {dv_bounds['max']:.1e}] ({clean_truth['paras']})")

    # --- [4] Scenario intent per interval -----------------------------------
    print("[4/9] Scenario intent per interval")
    dt_days = np.diff(t_days)
    dv_change_m3 = np.diff(dv_truth_m3)
    rate_m3_per_yr = dv_change_m3 / (dt_days / DAYS_PER_YEAR)
    inside_inflation = np.array([any(t_days[i] >= s and t_days[i + 1] <= e for s, e, _ in EXPECTED_FLUX)
                                 for i in range(len(dt_days))])
    inside_pause = np.array([t_days[i] >= 600 and t_days[i + 1] <= 850 for i in range(len(dt_days))])
    boundary = ~(inside_inflation | inside_pause)
    check(np.allclose(rate_m3_per_yr[inside_inflation], 3.0e7, rtol=1e-9),
          f"{inside_inflation.sum()} inflation intervals at exactly 3.0e7 m^3/yr")
    check(np.all(dv_change_m3[inside_pause] == 0.0), f"{inside_pause.sum()} pause intervals with zero dV change")
    # Guard against the boundary check going vacuous if the calendar ever changes.
    check(inside_inflation.sum() == 64 and inside_pause.sum() == 9 and boundary.sum() == 2,
          f"interval census inflation/pause/boundary = {inside_inflation.sum()}/{inside_pause.sum()}/{boundary.sum()} (expect 64/9/2)")
    # Flux-band files used for training: truth max rate must sit inside the
    # plausible and loose bands and above the (deliberately wrong) tight band.
    flux_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', 'magma_flux')
    band_max = {}
    for arm in ('plausible', 'loose', 'tight'):
        band_path = os.path.join(flux_dir, f'synthetic_flux_irregular_{arm}.json')
        if os.path.exists(band_path):
            with open(band_path, 'r') as band_handle:
                band_max[arm] = json.load(band_handle)['q_max_magma_m3_per_yr']
    if len(band_max) == 3:
        true_max_rate = rate_m3_per_yr.max()
        check(band_max['plausible'] >= true_max_rate and band_max['loose'] >= true_max_rate
              and band_max['tight'] < true_max_rate and rate_m3_per_yr.min() >= 0.0,
              f"truth rate [{rate_m3_per_yr.min():.2e}, {true_max_rate:.2e}] inside plausible/loose, above tight "
              f"(q_max = {band_max})")
    check(np.all((rate_m3_per_yr[boundary] > 0) & (rate_m3_per_yr[boundary] < 3.0e7)),
          f"{boundary.sum()} boundary intervals with partial rate {np.round(rate_m3_per_yr[boundary] / 1e7, 3)} x1e7")
    gap_dv_expected_m3 = 3.0e7 * 90.0 / DAYS_PER_YEAR
    check(abs(dv_change_m3[gap_index] - gap_dv_expected_m3) < 1.0,
          f"gap interval dV = {dv_change_m3[gap_index]:.4e} m^3 (= 7.5x a 12-day step)")
    check(np.all(dv_change_m3 >= 0.0), "no deflation step anywhere (monotone inflation/pause)")
    # Motivation for the flux band: what the index-based curvature sees at the gap.
    second_diff_m3 = dv_truth_m3[2:] - 2 * dv_truth_m3[1:-1] + dv_truth_m3[:-2]
    print(f"    index-curvature |d2 dV| at gap = {np.abs(second_diff_m3[gap_index - 1:gap_index + 1]).max():.3e} m^3 "
          f"vs median over inflation = {np.median(np.abs(second_diff_m3)):.3e} m^3 "
          f"(true rate is constant across the gap)")

    # --- [5] Independent forward re-render ----------------------------------
    print("[5/9] Independent Mogi + LOS re-render of the clean cube")
    base = clean_truth['base_scene']
    render_m = independent_los_render(base['geometry'], base['lat0'], base['lon0'], dv_truth_m3)
    peak_los_m = np.max(np.abs(clean_m))
    max_render_error_m = np.max(np.abs(render_m - clean_m))
    check(max_render_error_m / peak_los_m < 5e-3,
          f"max |own - clean| = {max_render_error_m * 1000:.3f} mm ({100 * max_render_error_m / peak_los_m:.3f}% of peak "
          f"{peak_los_m * 1000:.1f} mm)")
    check(np.max(np.abs(clean_m[0])) == 0.0, "clean epoch 0 is exactly zero")
    peak_row, peak_col = np.unravel_index(np.argmax(np.abs(clean_m[-1])), clean_m.shape[1:])
    check(clean_m[-1, peak_row, peak_col] > 0, f"inflation gives POSITIVE LOS (toward satellite) at peak pixel "
          f"({clean_m[-1, peak_row, peak_col] * 1000:.1f} mm)")

    # --- [6] Noise -----------------------------------------------------------
    print("[6/9] Noise realisation and SNR")
    noise_m = noisy_m - clean_m
    check(np.max(np.abs(noise_m[0])) < 1e-6, "noise referenced to epoch 0 (noise[0] = 0)")
    from synthetic.noise import load_marapi_noise                    # raw Marapi realisations (data, not generator logic)
    raw_noise_m = load_marapi_noise(('combined',))
    raw_noise_m = raw_noise_m - raw_noise_m[0]
    noise_scale = float(noisy_truth['noise']['scale'])
    max_noise_error_m = np.max(np.abs(noise_m - noise_scale * raw_noise_m))
    check(max_noise_error_m < 1e-5, f"noise == {noise_scale:.4f} x (Marapi combined - epoch0), max err {max_noise_error_m:.1e} m")
    with h5py.File(base['mask'], 'r') as mask_handle:
        mask = np.array(mask_handle[list(mask_handle.keys())[0]]).astype(bool)
    print(f"    mask: {mask.sum()} / {mask.size} valid px")
    signal_rms_m = np.array([np.sqrt(np.mean(clean_m[i][mask] ** 2)) for i in range(clean_m.shape[0])])
    noise_rms_m = np.mean([np.sqrt(np.mean(noise_m[i][mask] ** 2)) for i in range(noise_m.shape[0])])
    snr_db = 20 * np.log10(signal_rms_m.max() / noise_rms_m)
    check(abs(snr_db - EXPECTED_SNR_DB) < 0.05 and abs(noisy_truth['noise']['realized_snr_db'] - snr_db) < 0.05,
          f"SNR recomputed {snr_db:.3f} dB (label {noisy_truth['noise']['realized_snr_db']:.3f} dB) at epoch {np.argmax(signal_rms_m)}")
    per_epoch_snr_db = 20 * np.log10(np.maximum(signal_rms_m[1:], 1e-12) / noise_rms_m)
    print(f"    per-epoch SNR: epoch 1 {per_epoch_snr_db[0]:.1f} dB, epoch {gap_index} {per_epoch_snr_db[gap_index - 1]:.1f} dB, "
          f"final {per_epoch_snr_db[-1]:.1f} dB; noise RMS {noise_rms_m * 1000:.1f} mm")
    interval_signal_mm = np.abs(np.diff(clean_m[:, peak_row, peak_col])) * 1000
    print(f"    peak-pixel LOS change per interval: 6d {interval_signal_mm[np.diff(t_days) == 6].mean():.1f} mm, "
          f"12d {interval_signal_mm[(np.diff(t_days) == 12) & inside_inflation].mean():.1f} mm, "
          f"gap {interval_signal_mm[gap_index]:.1f} mm")

    # --- [7] PILA loader (production path) -----------------------------------
    print("[7/9] Load through PILA's own loaders")
    from datasets.displacementGPS import DisplacementInSARSeqh5
    from datasets.preprocessing.insar_mintpy import load_insar_mintpy
    for label, h5_path, cube_m in (('clean', clean_h5, clean_m), ('noisy', noisy_h5, noisy_m)):
        insar_args = {'timeseries': h5_path, 'geometry': base['geometry'], 'mask': base['mask'],
                      'lat0': base['lat0'], 'lon0': base['lon0'], 'multilook': 1,
                      'coh_valid_frac': 0.5, 'verbose': False}
        dataset = DisplacementInSARSeqh5(insar_args, seq_len=7, mode='inference')
        loader_gaps_days = np.diff(dataset.t_years) * DAYS_PER_YEAR
        check(np.allclose(loader_gaps_days, np.diff(t_days), atol=1e-6),
              f"{label}: loader t_years gaps == calendar (incl. 90 d gap)")
        sample = dataset[gap_index // 7]                           # window containing / near the gap
        check('t_years' in sample and sample['t_years'].dtype.is_floating_point, f"{label}: batch carries t_years")
        insar_data = load_insar_mintpy(h5_path, base['geometry'], base['mask'], base['lat0'], base['lon0'],
                                       multilook=1, coh_valid_frac=0.5, verbose=False)
        loaded_mm = np.asarray(insar_data.los_points_mm, dtype=np.float64)
        expected_mm = cube_m.reshape(cube_m.shape[0], -1)[:, mask.ravel()] * 1000.0
        check(loaded_mm.shape == expected_mm.shape and np.allclose(loaded_mm, expected_mm, atol=1e-3),
              f"{label}: loader LOS (mm) == cube x 1000 at {loaded_mm.shape[1]} points "
              f"(max diff {np.max(np.abs(loaded_mm - expected_mm)) if loaded_mm.shape == expected_mm.shape else float('nan'):.2e} mm)")

    # --- [8] Visual QA sheet 1: time behaviour --------------------------------
    print("[8/9] QA figure: time behaviour")
    date_objects = [datetime.datetime.strptime(date, '%Y%m%d') for date in clean_dates]
    pause_start = start_date + datetime.timedelta(days=600)
    pause_end = start_date + datetime.timedelta(days=850)
    fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=True)
    axes[0].plot(date_objects, dv_truth_m3 / 1e6, 'o-', ms=3, color='C0', label='truth dV (acquisitions)')
    axes[0].set_ylabel('Cumulative dV (10$^6$ m$^3$)')
    # negative width: each bar spans BACK from the interval's end date over the interval itself
    axes[1].bar(date_objects[1:], dt_days, width=-np.maximum(dt_days * 0.8, 2), align='edge', color='grey')
    axes[1].set_ylabel('Interval $\\Delta t$ (days)')
    axes[2].bar(date_objects[1:], dv_change_m3 / 1e6, width=-np.maximum(dt_days * 0.8, 2), align='edge',
                color='C2', label='truth interval dV change')
    axes[2].plot(date_objects[1:], 3.0e7 * dt_days / DAYS_PER_YEAR / 1e6, 'k_', ms=10, mew=2,
                 label='Q x $\\Delta t$ if inflating (Q = 3e7 m$^3$/yr)')
    axes[2].set_ylabel('Interval dV change (10$^6$ m$^3$)')
    axes[3].plot(date_objects, noisy_m[:, peak_row, peak_col] * 1000, '.', color='C3', alpha=0.7, label='noisy')
    axes[3].plot(date_objects, clean_m[:, peak_row, peak_col] * 1000, '-', color='k', label='clean')
    axes[3].set_ylabel('LOS at peak pixel (mm)')
    axes[3].set_xlabel('Date')
    for ax in axes:
        ax.axvspan(pause_start, pause_end, color='orange', alpha=0.15, label='pause (Q = 0)')
        ax.axvspan(date_objects[gap_index], date_objects[gap_index + 1], color='purple', alpha=0.12, label='90-day gap')
        ax.grid(alpha=0.3)
    for ax in (axes[0], axes[2], axes[3]):
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=9, loc='upper left')
    fig.suptitle('Irregular-sampling flux cube: truth trajectory, sampling and peak-pixel LOS', y=0.995)
    plt.tight_layout()
    time_fig = os.path.join(args.out_dir, 'flux_irregular_qa_time.png')
    fig.savefig(time_fig, dpi=150)
    plt.close(fig)
    print(f"    saved {time_fig}")

    # --- [9] Visual QA sheet 2: maps -----------------------------------------
    print("[9/9] QA figure: maps")
    show_epochs = [1, gap_index, gap_index + 1, 59, 75]
    los_limit_mm = np.max(np.abs(clean_m[show_epochs])) * 1000
    fig, axes = plt.subplots(3, len(show_epochs), figsize=(3.4 * len(show_epochs), 10))
    for column, epoch in enumerate(show_epochs):
        for row, (field_m, title) in enumerate(((clean_m, 'clean'), (noisy_m, 'noisy'), (noise_m, 'noise'))):
            # Noise row gets its own symmetric scale (3x noise RMS) -- on the +-1.5 m signal
            # scale the ~33 mm noise would be invisible.
            limit_mm = 3.0 * noise_rms_m * 1000 if title == 'noise' else los_limit_mm
            image = axes[row, column].imshow(field_m[epoch] * 1000, cmap='RdBu_r', vmin=-limit_mm, vmax=limit_mm)
            axes[row, column].set_title(f'{title} ep{epoch} {clean_dates[epoch]}\n'
                                        f'dV={dv_truth_m3[epoch] / 1e6:.1f}e6 m$^3$', fontsize=9)
            axes[row, column].set_xticks([]); axes[row, column].set_yticks([])
            plt.colorbar(image, ax=axes[row, column], fraction=0.046, label='LOS (mm)')
    fig.suptitle(f'LOS maps (positive = toward satellite); epochs {gap_index}->{gap_index + 1} span the 90-day gap, '
                 f'59 = end of pause', y=0.995)
    plt.tight_layout()
    map_fig = os.path.join(args.out_dir, 'flux_irregular_qa_maps.png')
    fig.savefig(map_fig, dpi=150)
    plt.close(fig)
    print(f"    saved {map_fig}")

    print(f"Done in {time.time() - t0:.1f}s. {N_FAILED} check(s) failed. Figures in {args.out_dir}/")
    sys.exit(1 if N_FAILED else 0)


if __name__ == '__main__':
    main()
