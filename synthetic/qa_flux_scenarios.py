#!/usr/bin/env python
# Usage:       python -m synthetic.qa_flux_scenarios --out-dir figures/flux_scenarios_qa
#              (optional: --scenarios acceldecay pulse deflation moving)
# Description: Independent QA gate + sanity-check figures for the four extra magma-flux
#              synthetic scenarios (clean + noisy each). Design intent is written out HERE as
#              continuous rate functions and integrated numerically (0.01-day midpoint rule), NOT
#              via the generator's analytic helper; Mogi + LOS re-rendered with own code; noise
#              checked to be the identical field used in the original flux cube; cubes loaded
#              through PILA's production loaders. Exits non-zero if any check FAILS.
# Conventions: Mogi nu = 0.25; MintPy enu2los (e_E = -sin(inc)sin(az), e_N = sin(inc)cos(az),
#              e_U = cos(inc)); positive LOS = toward satellite; dV cumulative chamber volume
#              referenced to epoch 0; 1 yr = 365.25 d; LOS shown in mm (cube stored in m).
# Date:        2026-12-09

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
END_DAY = 1038.0
CUBE_ROOT = 'synthetic/cubes'
ORIGINAL_CLEAN = 'marapi_mogi_flux_irregular_clean'
ORIGINAL_NOISY = 'marapi_mogi_flux_irregular'
PLAUSIBLE_BAND_FILE = 'configs/magma_flux/synthetic_flux_irregular_plausible.json'
EXPECTED_NOISE_SCALE = 0.7238224054496892


# --- Design intent, written independently of the spec builder -----------------
def rate_acceldecay(day):
    """Chamber rate (m^3/yr): linear 0 -> 9e7 over days 0-400, then 9e7*exp(-(t-400)/200)."""
    return np.where(day < 400, 9.0e7 * day / 400.0, 9.0e7 * np.exp(-(day - 400.0) / 200.0))


def rate_pulse(day):
    """3e7 background plus +3e8 between days 300 and 336."""
    return 3.0e7 + np.where((day >= 300) & (day < 336), 3.0e8, 0.0)


def rate_deflation(day):
    """+4e7 (0-500), -6e7 (500-700), +2e7 (700-1038)."""
    return np.select([day < 500, day < 700], [4.0e7, -6.0e7], 2.0e7)


def rate_moving(day):
    """Same as original cube: 3e7 except a pause between days 600 and 850."""
    return np.where((day >= 600) & (day < 850), 0.0, 3.0e7)


SCENARIO_INTENT = {
    'acceldecay': {'rate': rate_acceldecay, 'start': (3000., 3000., 3000.), 'end': (3000., 3000., 3000.),
                   'title': 'Accelerating then exponentially decaying flux (static source)'},
    'pulse':      {'rate': rate_pulse, 'start': (3000., 3000., 3000.), 'end': (3000., 3000., 3000.),
                   'title': 'Steady flux + 36-day pulse: +3e8 on top (total 3.3e8 = 11x background)'},
    'deflation':  {'rate': rate_deflation, 'start': (3000., 3000., 3000.), 'end': (3000., 3000., 3000.),
                   'title': 'Inflation -> withdrawal (deflation) -> re-inflation (static source)'},
    'irregular':  {'rate': rate_moving, 'start': (3000., 3000., 3000.), 'end': (3000., 3000., 3000.),
                   'title': 'ORIGINAL cube: steady 3e7 with pause 600-850 d (static source)'},
    'moving':     {'rate': rate_moving, 'start': (2000., 3000., 3500.), 'end': (4500., 3000., 2500.),
                   'title': 'Original flux history (pause 600-850 d) + migrating, shallowing source\n'
                            '(parametrisation: cumulative dV re-placed at current location -> LOS changes in the pause)'},
}

N_FAILED = 0


def check(condition, message):
    """Print PASS/FAIL for one check, count failures; return the bool for the summary list."""
    global N_FAILED
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        N_FAILED += 1
    return bool(condition)


def load_cube(cube_name):
    """Load synthetic/cubes/<name>/<name>.h5 + _truth.json -> (cube_m float64, dates, attrs, truth, h5_path)."""
    cube_dir = os.path.join(CUBE_ROOT, cube_name)
    h5_path = os.path.join(cube_dir, f'{cube_name}.h5')
    truth_path = os.path.join(cube_dir, f'{cube_name}_truth.json')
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


def integrate_rate(rate_function, t_days, step_days=0.01):
    """
    Cumulative volume (m^3) at t_days by fine MIDPOINT-rule integration of rate (m^3/yr).
    Midpoint (not trapezoid) so rate steps on whole days are integrated exactly; a trapezoid
    smears each step over one sub-step (error = jump * step/2 / 365.25, ~4e3 m^3 for the pulse).
    """
    fine_days = np.arange(0.0, float(np.max(t_days)) + step_days, step_days)
    midpoint_rate = rate_function(0.5 * (fine_days[1:] + fine_days[:-1]))
    cumulative = np.concatenate([[0.0], np.cumsum(midpoint_rate * step_days)])
    return np.interp(t_days, fine_days, cumulative) / DAYS_PER_YEAR


def scene_geometry(geometry_h5, lat0, lon0):
    """Own local ENU (m) + LOS unit vectors on the scene grid (WGS84 radii at lat0, not pyproj)."""
    with h5py.File(geometry_h5, 'r') as h5_handle:
        incidence_rad = np.deg2rad(np.array(h5_handle['incidenceAngle'], dtype=np.float64))
        azimuth_rad = np.deg2rad(np.array(h5_handle['azimuthAngle'], dtype=np.float64))
        attrs = dict(h5_handle.attrs)
    n_rows, n_cols = incidence_rad.shape
    lon_deg = float(attrs['X_FIRST']) + float(attrs['X_STEP']) * np.arange(n_cols)
    lat_deg = float(attrs['Y_FIRST']) + float(attrs['Y_STEP']) * np.arange(n_rows)
    lon_grid, lat_grid = np.meshgrid(lon_deg, lat_deg)
    wgs84_a_m, wgs84_e2 = 6378137.0, 6.69437999014e-3
    sin_lat0 = np.sin(np.deg2rad(lat0))
    meridional_radius_m = wgs84_a_m * (1 - wgs84_e2) / (1 - wgs84_e2 * sin_lat0 ** 2) ** 1.5
    prime_vertical_radius_m = wgs84_a_m / np.sqrt(1 - wgs84_e2 * sin_lat0 ** 2)
    east_m = prime_vertical_radius_m * np.cos(np.deg2rad(lat0)) * np.deg2rad(lon_grid - lon0)
    north_m = meridional_radius_m * np.deg2rad(lat_grid - lat0)
    los_vectors = (-np.sin(incidence_rad) * np.sin(azimuth_rad),
                   np.sin(incidence_rad) * np.cos(azimuth_rad),
                   np.cos(incidence_rad))
    return east_m, north_m, los_vectors, float(np.nanmean(np.rad2deg(incidence_rad))), \
        float(np.nanmean(np.rad2deg(azimuth_rad)))


def render_mogi_los(east_m, north_m, los_vectors, xcen_m, ycen_m, depth_m, dv_m3):
    """Own Mogi LOS (m) for per-epoch params (arrays [n_epoch]) -> [n_epoch, L, W]."""
    los_east, los_north, los_up = los_vectors
    out = np.zeros((len(dv_m3),) + east_m.shape)
    for epoch_index in range(len(dv_m3)):
        dx_m = east_m - xcen_m[epoch_index]
        dy_m = north_m - ycen_m[epoch_index]
        radius_cubed_m3 = (dx_m ** 2 + dy_m ** 2 + depth_m[epoch_index] ** 2) ** 1.5
        out[epoch_index] = dv_m3[epoch_index] * ((1.0 - POISSON_RATIO) / np.pi) * (
            los_east * dx_m + los_north * dy_m + los_up * depth_m[epoch_index]) / radius_cubed_m3
    return out


def multiplier_tag(noise_multiplier):
    """Filename tag (same rule as make_flux_scenario_specs): 0.5 -> 'n0p5x', 2 -> 'n2x'; 1 -> ''."""
    return '' if noise_multiplier == 1.0 else 'n' + f"{noise_multiplier:g}".replace('.', 'p') + 'x'


def qa_one_scenario(scenario_key, original, geometry_info, band_qmax_m3_per_yr, out_dir, noise_multiplier=1.0):
    """Run all checks for one scenario (clean + noisy) and write its sanity-check sheet."""
    intent = SCENARIO_INTENT[scenario_key]
    tag = multiplier_tag(noise_multiplier)
    clean_name = f'marapi_mogi_flux_{scenario_key}_clean'
    noisy_name = f'marapi_mogi_flux_{scenario_key}' + (f'_{tag}' if tag else '')
    expected_scale = EXPECTED_NOISE_SCALE * noise_multiplier
    print(f"\n=== Scenario '{scenario_key}': {intent['title']}")
    results = []
    clean_m, clean_dates, clean_attrs, clean_truth, clean_h5 = load_cube(clean_name)
    noisy_m, noisy_dates, noisy_attrs, noisy_truth, noisy_h5 = load_cube(noisy_name)
    original_clean_m, original_noisy_m, original_dates = original

    # --- [a] Files, calendar -----------------------------------------------
    results.append(check(clean_m.shape == noisy_m.shape == original_clean_m.shape,
                         f"shapes match original {clean_m.shape}"))
    results.append(check(np.all(np.isfinite(clean_m)) and np.all(np.isfinite(noisy_m)), "no NaN/Inf"))
    results.append(check(clean_dates == noisy_dates == original_dates, "calendar identical to original flux cube"))
    results.append(check(clean_attrs.get('UNIT') == 'm' and clean_attrs.get('REF_DATE') == original_dates[0]
                         and clean_attrs.get('SYNTH_NOISE_TYPE') == 'none'
                         and noisy_attrs.get('SYNTH_NOISE_TYPE') == 'marapi',
                         "attrs UNIT=m, REF_DATE=first date, noise labels clean/noisy"))
    start_date = datetime.datetime.strptime(clean_dates[0], '%Y%m%d')
    t_days = np.array([(datetime.datetime.strptime(date, '%Y%m%d') - start_date).days for date in clean_dates], float)

    # --- [b] Truth trajectory vs independent intent ------------------------
    params = np.array(clean_truth['params_per_epoch'])
    results.append(check(clean_truth['param_names'] == ['xcen', 'ycen', 'd', 'dV']
                         and np.array_equal(params, np.array(noisy_truth['params_per_epoch'])),
                         "param order xcen,ycen,d,dV; clean/noisy truth identical"))
    time_fraction = t_days / t_days[-1]
    expected_geometry = [np.array(intent['start'][k]) + (intent['end'][k] - intent['start'][k]) * time_fraction
                         for k in range(3)]
    geometry_error_m = max(np.max(np.abs(params[:, k] - expected_geometry[k])) for k in range(3))
    results.append(check(geometry_error_m < 1e-6, f"geometry == intent (linear in real time) max err {geometry_error_m:.1e} m"))
    dv_expected_m3 = integrate_rate(intent['rate'], t_days)
    dv_error_m3 = np.max(np.abs(params[:, 3] - dv_expected_m3))
    results.append(check(dv_error_m3 < 1e3, f"dV == numerically integrated intent (max err {dv_error_m3:.1f} m^3 "
                                            f"of {np.max(np.abs(params[:, 3])):.2e})"))
    with open(clean_truth['paras'], 'r') as paras_handle:
        paras = json.load(paras_handle)
    # Convert SI dV to paras (z) units with the file's own affine map (scale/shift; legacy 1e5/-1e7).
    dv_scale, dv_shift = float(paras['dV'].get('scale', 1e5)), float(paras['dV'].get('shift', -1e7))
    dv_paras = (params[:, 3] - dv_shift) / dv_scale
    in_box = (paras['dV']['min'] <= dv_paras.min() and dv_paras.max() <= paras['dV']['max']
              and all(paras[k]['min'] <= params[:, j].min() / 1000 and params[:, j].max() / 1000 <= paras[k]['max']
                      for j, k in enumerate(['xcen', 'ycen', 'd'])))
    results.append(check(in_box, f"all truth inside PILA prior box ({clean_truth['paras']})"))

    # --- [c] Scenario-specific intent --------------------------------------
    dt_days = np.diff(t_days)
    interval_rate_m3_per_yr = np.diff(params[:, 3]) / (dt_days / DAYS_PER_YEAR)
    if scenario_key == 'acceldecay':
        peak_interval = int(np.argmax(interval_rate_m3_per_yr))
        results.append(check(abs(t_days[peak_interval] - 400) < 30,
                             f"fastest interval near day 400 (starts day {t_days[peak_interval]:.0f}, "
                             f"{interval_rate_m3_per_yr[peak_interval]:.2e} m^3/yr)"))
        results.append(check(np.all(interval_rate_m3_per_yr > 0), "rate positive throughout (no pause/deflation)"))
    elif scenario_key == 'pulse':
        inside_pulse = (t_days[:-1] >= 300) & (t_days[1:] <= 336)
        results.append(check(inside_pulse.sum() >= 5 and np.allclose(interval_rate_m3_per_yr[inside_pulse], 3.3e8, rtol=1e-3),
                             f"{inside_pulse.sum()} intervals fully inside pulse at 3.3e8 m^3/yr"))
        results.append(check(interval_rate_m3_per_yr.max() > 5 * band_qmax_m3_per_yr,
                             f"pulse rate {interval_rate_m3_per_yr.max():.2e} >> original band Q_max {band_qmax_m3_per_yr:.1e}"))
    elif scenario_key == 'deflation':
        inside_withdrawal = (t_days[:-1] >= 500) & (t_days[1:] <= 700)
        results.append(check(inside_withdrawal.sum() >= 5 and np.all(interval_rate_m3_per_yr[inside_withdrawal] < 0),
                             f"{inside_withdrawal.sum()} intervals fully inside withdrawal, all negative dV steps"))
        results.append(check(params[-1, 3] > 0, f"net dV positive at end ({params[-1, 3]:.2e} m^3)"))
    elif scenario_key == 'moving':
        results.append(check(np.all(np.diff(params[:, 0]) > 0) and np.all(np.diff(params[:, 2]) < 0),
                             "xcen increases and depth decreases monotonically"))
        original_truth = json.load(open(os.path.join(CUBE_ROOT, ORIGINAL_NOISY, f'{ORIGINAL_NOISY}_truth.json')))
        results.append(check(np.allclose(params[:, 3], np.array(original_truth['params_per_epoch'])[:, 3]),
                             "dV series identical to original flux cube"))

    # --- [d] Clean cube == own render; noise == original noise -------------
    base = clean_truth['base_scene']
    with h5py.File(base['mask'], 'r') as mask_handle:
        mask = np.array(mask_handle[list(mask_handle.keys())[0]]).astype(bool)
    east_m, north_m, los_vectors, mean_inc_deg, mean_az_deg = geometry_info
    render_m = render_mogi_los(east_m, north_m, los_vectors, params[:, 0], params[:, 1], params[:, 2], params[:, 3])
    peak_los_m = np.max(np.abs(clean_m[:, mask]))
    render_error_m = np.max(np.abs(render_m - clean_m))
    # Per-epoch relative error (epoch 0 skipped: zero field) so weak early epochs cannot hide.
    per_epoch_rel_error = np.array([np.max(np.abs(render_m[e] - clean_m[e])) / np.max(np.abs(clean_m[e]))
                                    for e in range(1, len(t_days)) if np.max(np.abs(clean_m[e])) > 0])
    results.append(check(per_epoch_rel_error.max() < 1e-3,
                         f"clean == own render PER EPOCH: worst relative err {per_epoch_rel_error.max():.2e}"))
    # Hard-coded analytic anchor (convention-free): Mogi vertical at the surface point above the
    # source = (1-nu)/pi * dV / d^2; projected to LOS with cos(inc) at that pixel (dx=dy~0 there).
    _, _, (los_e_vec, los_n_vec, los_u_vec), _, _ = geometry_info
    last = len(t_days) - 1
    above_row, above_col = np.unravel_index(np.argmin((east_m - params[last, 0]) ** 2 + (north_m - params[last, 1]) ** 2), east_m.shape)
    pixel_offset_m = np.hypot(east_m[above_row, above_col] - params[last, 0], north_m[above_row, above_col] - params[last, 1])
    radius_m = np.hypot(pixel_offset_m, params[last, 2])
    anchor_up_m = (1 - POISSON_RATIO) / np.pi * params[last, 3] * params[last, 2] / radius_m ** 3
    anchor_los_m = anchor_up_m * los_u_vec[above_row, above_col]
    anchor_rel = abs(clean_m[last, above_row, above_col] - anchor_los_m) / abs(anchor_los_m)
    # Horizontal terms are ~offset/d of vertical (pixel within ~150 m of 3 km depth) -> allow 10 %.
    results.append(check(anchor_rel < 0.10,
                         f"analytic anchor: last-epoch LOS above source {clean_m[last, above_row, above_col] * 1000:.0f} mm vs "
                         f"(1-nu)/pi*dV/d^2*cos(inc) {anchor_los_m * 1000:.0f} mm (pixel {pixel_offset_m:.0f} m off; rel {anchor_rel:.3f})"))
    results.append(check(render_error_m / peak_los_m < 5e-3,
                         f"clean == own Mogi/LOS render: max err {render_error_m * 1000:.3f} mm "
                         f"({100 * render_error_m / peak_los_m:.3f} % of peak {peak_los_m * 1000:.0f} mm)"))
    noise_m = noisy_m - clean_m
    original_noise_m = original_noisy_m - original_clean_m
    # Expected noise = multiplier x the original cube's noise field (same realisation).
    noise_diff_m = np.max(np.abs(noise_m - noise_multiplier * original_noise_m))
    results.append(check(noise_diff_m < 1e-5 * max(noise_multiplier, 1.0),
                         f"noise field == {noise_multiplier:g} x original flux-cube noise (max diff {noise_diff_m * 1000:.4f} mm)"))
    results.append(check(np.all(noise_m[0] == 0) and np.all(clean_m[0] == 0), "epoch 0 is zero in clean and noise (reference)"))
    results.append(check(abs(noisy_truth['noise'].get('scale', np.nan) - expected_scale) < 1e-9,
                         f"noise scale recorded = {noisy_truth['noise'].get('scale')}"))

    # --- [e] PILA production loaders ---------------------------------------
    from datasets.displacementGPS import DisplacementInSARSeqh5
    from datasets.preprocessing.insar_mintpy import load_insar_mintpy
    for label, h5_path, cube_m in (('clean', clean_h5, clean_m), ('noisy', noisy_h5, noisy_m)):
        insar_args = {'timeseries': h5_path, 'geometry': base['geometry'], 'mask': base['mask'],
                      'lat0': base['lat0'], 'lon0': base['lon0'], 'multilook': 1,
                      'coh_valid_frac': 0.5, 'verbose': False}
        dataset = DisplacementInSARSeqh5(insar_args, seq_len=7, mode='inference')
        results.append(check(np.allclose(np.diff(dataset.t_years) * DAYS_PER_YEAR, dt_days, atol=1e-6),
                             f"{label}: loader t_years gaps == calendar"))
        insar_data = load_insar_mintpy(h5_path, base['geometry'], base['mask'], base['lat0'], base['lon0'],
                                       multilook=1, coh_valid_frac=0.5, verbose=False)
        loaded_mm = np.asarray(insar_data.los_points_mm, dtype=np.float64)
        expected_mm = cube_m.reshape(cube_m.shape[0], -1)[:, mask.ravel()] * 1000.0
        results.append(check(loaded_mm.shape == expected_mm.shape and np.allclose(loaded_mm, expected_mm, atol=1e-3),
                             f"{label}: loader LOS (mm) == cube x 1000 at {loaded_mm.shape[1]} px"))

    # --- [f] Signal / noise summary numbers --------------------------------
    signal_rms_mm = np.sqrt(np.mean(clean_m[:, mask] ** 2, axis=1)) * 1000
    noise_rms_mm = np.sqrt(np.mean(noise_m[:, mask] ** 2, axis=1)) * 1000
    per_epoch_snr_db = 20 * np.log10(np.maximum(signal_rms_mm[1:], 1e-9) / noise_rms_mm[1:])
    masked_abs_clean = np.where(mask[None], np.abs(clean_m), 0.0)   # peak only over pixels PILA sees
    peak_epoch = int(np.argmax(masked_abs_clean.reshape(len(t_days), -1).max(axis=1)))
    peak_row, peak_col = np.unravel_index(np.argmax(masked_abs_clean[peak_epoch]), clean_m.shape[1:])
    interval_los_mm = np.diff(clean_m[:, peak_row, peak_col]) * 1000
    interval_noise_mm = np.diff(noise_m[:, peak_row, peak_col]) * 1000
    summary = {
        'scenario': scenario_key, 'title': intent['title'],
        'final_dV_m3': params[-1, 3], 'max_dV_m3': params[:, 3].max(), 'min_dV_m3': params[:, 3].min(),
        'max_rate': interval_rate_m3_per_yr.max(), 'min_rate': interval_rate_m3_per_yr.min(),
        'peak_los_mm': peak_los_m * 1000, 'peak_epoch': peak_epoch,
        'realized_snr_db': noisy_truth['noise'].get('realized_snr_db'),
        'snr_epoch': noisy_truth['noise'].get('snr_epoch'),
        'noise_rms_mean_mm': float(np.mean(noise_rms_mm[1:])),
        'noise_rms_range_mm': (float(noise_rms_mm[1:].min()), float(noise_rms_mm[1:].max())),
        'median_step_mm': float(np.median(np.abs(interval_los_mm))),
        'median_step_noise_mm': float(np.median(np.abs(interval_noise_mm))),
        'frac_steps_above_band': float(np.mean(interval_rate_m3_per_yr > band_qmax_m3_per_yr)),
        'frac_steps_below_zero': float(np.mean(interval_rate_m3_per_yr < 0)),
        'n_pass': int(np.sum(results)), 'n_checks': len(results),
        'mean_inc_deg': mean_inc_deg, 'mean_az_deg': mean_az_deg,
    }
    print(f"  final dV {summary['final_dV_m3']:.3e} m^3, peak |LOS| {summary['peak_los_mm']:.0f} mm @ ep {peak_epoch}, "
          f"SNR {summary['realized_snr_db']:.2f} dB, checks {summary['n_pass']}/{summary['n_checks']}")

    # --- [g] Sanity-check sheet --------------------------------------------
    date_objects = [start_date + datetime.timedelta(days=float(day)) for day in t_days]
    fine_days = np.arange(0.0, END_DAY + 0.5, 0.5)
    fine_dates = [start_date + datetime.timedelta(days=float(day)) for day in fine_days]
    bar_width = -np.maximum(dt_days * 0.8, 2)   # bar spans back from interval end date

    fig = plt.figure(figsize=(20, 22))
    grid = fig.add_gridspec(6, 4, height_ratios=[1, 1, 1, 1, 1.25, 1.25], hspace=0.45, wspace=0.42,
                          top=0.95, bottom=0.04)
    fig.suptitle(f"Sanity check: {noisy_name} (+ _clean)   [noise x{noise_multiplier:g}]\n{intent['title']}", fontsize=16, fontweight='bold', y=0.985)

    # (1) cumulative dV
    ax = fig.add_subplot(grid[0, :3])
    ax.plot(fine_dates, integrate_rate(intent['rate'], fine_days) / 1e6, '-', color='0.6', lw=1, label='truth, continuous')
    ax.plot(date_objects, params[:, 3] / 1e6, 'o', ms=3.5, color='C0', label='truth at acquisitions (76)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel('Cumulative chamber dV (10$^6$ m$^3$)')
    ax.set_title('(1) Cumulative volume change (referenced to first date)')
    ax.legend(loc='upper left', fontsize=9)

    # (2) flux rate
    ax = fig.add_subplot(grid[1, :3], sharex=fig.axes[0])
    ax.bar(date_objects[1:], interval_rate_m3_per_yr / 1e6, width=bar_width, align='edge', color='C2', alpha=0.6,
           label='interval-average rate (what the band sees)')
    ax.plot(fine_dates, intent['rate'](fine_days) / 1e6, '-', color='k', lw=1.2, label='instantaneous truth rate')
    ax.axhline(band_qmax_m3_per_yr / 1e6, color='C3', ls='--',
               label=f'original plausible band Q_max = {band_qmax_m3_per_yr / 1e6:.0f}e6 (reference only; new bands TBD)')
    ax.axhline(0, color='C3', ls=':', label='original band Q_min = 0')
    ax.set_ylabel('Volume rate (10$^6$ m$^3$/yr)')
    ax.set_title('(2) Chamber flux: truth vs interval averages')
    ax.legend(loc='upper right', fontsize=8)

    # (3) geometry
    ax = fig.add_subplot(grid[2, :3], sharex=fig.axes[0])
    for j, (label, color) in enumerate([('xcen (east)', 'C0'), ('ycen (north)', 'C1'), ('depth d', 'C4')]):
        ax.plot(date_objects, params[:, j] / 1000, 'o-', ms=2.5, color=color, label=label)
    ax.set_ylabel('Position (km, local ENU about lat0/lon0)')
    ax.set_title('(3) Source geometry (truth)')
    ax.legend(loc='best', fontsize=9)

    # (4) per-interval detectability at peak pixel + per-epoch SNR
    ax = fig.add_subplot(grid[3, :3], sharex=fig.axes[0])
    ax.bar(date_objects[1:], interval_los_mm, width=bar_width, align='edge', color='C0', alpha=0.7,
           label=f'clean LOS step at peak pixel (row {peak_row}, col {peak_col})')
    ax.plot(date_objects[1:], interval_noise_mm, 'x', color='C3', ms=4, label='noise step at same pixel')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel('Per-interval LOS change (mm)')
    ax.set_xlabel('Date')
    ax.set_title('(4) Per-interval signal vs noise at the peak pixel (right axis: per-epoch scene SNR)')
    ax2 = ax.twinx()
    ax2.plot(date_objects[1:], per_epoch_snr_db, '-', color='0.3', lw=1, label='per-epoch SNR (dB, masked RMS)')
    ax2.set_ylabel('Per-epoch SNR (dB)')
    lines_a, labels_a = ax.get_legend_handles_labels()
    lines_b, labels_b = ax2.get_legend_handles_labels()
    ax.legend(lines_a + lines_b, labels_a + labels_b, loc='upper left', fontsize=8)

    # (5) text panel
    ax = fig.add_subplot(grid[0:4, 3])
    ax.axis('off')
    text = (
        f"QA checks: {summary['n_pass']}/{summary['n_checks']} PASS\n\n"
        f"Forward model: Mogi, nu = 0.25\n"
        f"Grid: 128 x 128 Marapi, 76 dates\n"
        f"  {clean_dates[0]} -> {clean_dates[-1]} ({t_days[-1]:.0f} d)\n"
        f"  gaps: 12 d x39, 6 d x20, 24 d x15, 90 d x1\n"
        f"Track: descending, mean inc {mean_inc_deg:.1f} deg,\n  mean az {mean_az_deg:.1f} deg\n"
        f"LOS sign: + = toward satellite\n\n"
        f"Geometry start (km): x {params[0, 0] / 1e3:.2f}, y {params[0, 1] / 1e3:.2f}, d {params[0, 2] / 1e3:.2f}\n"
        f"Geometry end   (km): x {params[-1, 0] / 1e3:.2f}, y {params[-1, 1] / 1e3:.2f}, d {params[-1, 2] / 1e3:.2f}\n\n"
        f"dV final {summary['final_dV_m3'] / 1e6:.1f}e6 m^3\n"
        f"dV range [{summary['min_dV_m3'] / 1e6:.1f}, {summary['max_dV_m3'] / 1e6:.1f}]e6 m^3\n"
        f"  prior box [{paras['dV']['min'] * dv_scale + dv_shift:.0e}, {paras['dV']['max'] * dv_scale + dv_shift:.0e}] m^3\n"
        f"Interval rate range [{summary['min_rate'] / 1e6:.1f}, {summary['max_rate'] / 1e6:.1f}]e6 m^3/yr\n"
        f"  frac intervals > orig Q_max: {summary['frac_steps_above_band']:.2f}\n"
        f"  frac intervals < 0:         {summary['frac_steps_below_zero']:.2f}\n\n"
        f"Peak |LOS| (clean) {summary['peak_los_mm']:.0f} mm @ epoch {peak_epoch}\n"
        f"Noise: SAME Marapi 'combined' field,\n  scale {expected_scale:.4f} = {noise_multiplier:g} x original\n"
        f"  per-epoch RMS mean {summary['noise_rms_mean_mm']:.1f} mm\n"
        f"  (range {summary['noise_rms_range_mm'][0]:.0f}-{summary['noise_rms_range_mm'][1]:.0f} mm)\n"
        f"Realised SNR {summary['realized_snr_db']:.2f} dB @ epoch {summary['snr_epoch']}\n"
        f"  (SNR is an OUTCOME here: noise fixed,\n   signal varies; orig cube 13.0 dB @ 75)\n"
        f"Median |step| at peak px: signal {summary['median_step_mm']:.1f} mm\n"
        f"  vs noise {summary['median_step_noise_mm']:.1f} mm\n"
    )
    ax.text(0.0, 1.0, text, va='top', ha='left', family='monospace', fontsize=10.5,
            bbox=dict(boxstyle='round', facecolor='#f4f4f4', edgecolor='0.6'))

    # (6) maps: epochs = key moments
    key_epochs = {'acceldecay': [int(np.argmin(np.abs(t_days - 400))), peak_epoch],
                  'pulse': [int(np.argmin(np.abs(t_days - 336))), peak_epoch],
                  'deflation': [int(np.argmax(params[:, 3])), int(np.argmin(np.abs(t_days - 700)))],
                  'moving': [int(np.argmin(np.abs(t_days - 600))), peak_epoch],
                  'irregular': [int(np.argmin(np.abs(t_days - 600))), peak_epoch]}[scenario_key]
    extent_km = [east_m.min() / 1e3, east_m.max() / 1e3, north_m.min() / 1e3, north_m.max() / 1e3]
    vlim_mm = np.max(np.abs(clean_m[key_epochs])) * 1000
    panels = []
    for row_offset, epoch_index in enumerate(key_epochs):
        row = 4 + row_offset
        for col, (field_m, label) in enumerate([(clean_m, 'clean'), (noisy_m, 'noisy'), (noise_m, 'noise only')]):
            ax = fig.add_subplot(grid[row, col])
            field_mm = np.where(mask, field_m[epoch_index] * 1000, np.nan)
            this_vlim = vlim_mm if label != 'noise only' else max(3 * noise_rms_mm[epoch_index], 1)
            image = ax.imshow(field_mm, origin='upper' if north_m[0, 0] > north_m[-1, 0] else 'lower',
                              extent=extent_km, cmap='RdBu_r', vmin=-this_vlim, vmax=this_vlim)
            ax.plot(params[:, 0] / 1e3, params[:, 1] / 1e3, '-', color='k', lw=1)
            ax.plot(params[epoch_index, 0] / 1e3, params[epoch_index, 1] / 1e3, 'k+', ms=12, mew=2)
            ax.set_title(f"{label}, epoch {epoch_index} ({clean_dates[epoch_index]}, day {t_days[epoch_index]:.0f})\n"
                         f"dV = {params[epoch_index, 3] / 1e6:.1f}e6 m$^3$", fontsize=9)
            ax.set_xlabel('East (km)')
            ax.set_ylabel('North (km)')
            fig.colorbar(image, ax=ax, label='LOS (mm)', shrink=0.85)
        # LOS time series at peak pixel next to the maps
        if row_offset == 0:
            ax = fig.add_subplot(grid[4:6, 3])
            ax.plot(date_objects, clean_m[:, peak_row, peak_col] * 1000, 'o-', ms=3, color='C0', label='clean')
            ax.plot(date_objects, noisy_m[:, peak_row, peak_col] * 1000, '.', color='C3', alpha=0.7, label='noisy')
            for key_epoch in key_epochs:
                ax.axvline(date_objects[key_epoch], color='0.5', ls=':')
            ax.set_ylabel('LOS (mm)')
            ax.set_xlabel('Date')
            ax.set_title(f'LOS time series at peak pixel\n(row {peak_row}, col {peak_col}); dotted = map epochs', fontsize=10)
            ax.legend(fontsize=9)
            ax.tick_params(axis='x', rotation=30)
    fig.text(0.5, 0.005, "Maps: black line = source track, + = source at that epoch. Clean/noisy share a colour scale; "
             "noise-only scaled to +-3x its RMS. Masked pixels blank.", ha='center', fontsize=10)
    out_path = os.path.join(out_dir, f'sanity_{scenario_key}' + (f'_{tag}' if tag else '') + '.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out_path}")
    summary['noise_multiplier'] = noise_multiplier
    summary['peak_pixel_clean_mm'] = clean_m[:, peak_row, peak_col] * 1000
    summary['peak_pixel_noisy_mm'] = noisy_m[:, peak_row, peak_col] * 1000
    summary['dates'] = date_objects
    summary['params'] = params
    summary['t_days'] = t_days
    summary['interval_rate'] = interval_rate_m3_per_yr
    summary['signal_rms_mm'] = signal_rms_mm
    summary['noise_rms_mm'] = noise_rms_mm
    return summary


def overview_figure(summaries, original_truth, band_qmax_m3_per_yr, out_dir):
    """All scenarios (+ original) side by side: dV, interval rate, geometry, per-epoch SNR."""
    start_date = datetime.datetime.strptime(original_truth['epochs'][0].replace('-', ''), '%Y%m%d')
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    original_params = np.array(original_truth['params_per_epoch'])
    original_t_days = np.array(original_truth['t_days'], float)
    entries = [('original (static, pause)', original_t_days, original_params, 'k', '--')]
    scenario_colors = {'acceldecay': 'C0', 'pulse': 'C1', 'deflation': 'C2', 'moving': 'C4'}
    summaries = [s for s in summaries if s['scenario'] in scenario_colors]   # 'irregular' = the 'original' entry
    entries += [(s['scenario'], s['t_days'], s['params'], scenario_colors[s['scenario']], '-') for s in summaries]
    for label, t_days, params, color, style in entries:
        dates = [start_date + datetime.timedelta(days=float(day)) for day in t_days]
        rate = np.diff(params[:, 3]) / (np.diff(t_days) / DAYS_PER_YEAR)
        axes[0].plot(dates, params[:, 3] / 1e6, style, marker='o', ms=2, color=color, label=label)
        axes[1].step(dates[1:], rate / 1e6, where='pre', color=color, ls=style, label=label)
        axes[2].plot(dates, params[:, 0] / 1e3, style, color=color, label=f'{label} xcen')
        axes[2].plot(dates, params[:, 2] / 1e3, ':', color=color, label=f'{label} depth')
    for s, color in zip(summaries, [scenario_colors[s['scenario']] for s in summaries]):
        dates = [start_date + datetime.timedelta(days=float(day)) for day in s['t_days']]
        axes[3].plot(dates[1:], 20 * np.log10(np.maximum(s['signal_rms_mm'][1:], 1e-9) / s['noise_rms_mm'][1:]),
                     color=color, label=s['scenario'])
    axes[1].axhline(band_qmax_m3_per_yr / 1e6, color='C3', ls='--', lw=1, label='original plausible Q_max')
    axes[1].axhline(0, color='k', lw=0.5)
    axes[0].set_ylabel('Cumulative dV (10$^6$ m$^3$)')
    axes[1].set_ylabel('Interval rate (10$^6$ m$^3$/yr)')
    axes[1].set_yscale('symlog', linthresh=10)
    axes[2].set_ylabel('xcen (solid) / depth (dotted) (km)')
    axes[3].set_ylabel('Per-epoch scene SNR (dB)')
    axes[3].set_xlabel('Date')
    axes[0].set_title('Flux scenarios overview: same calendar + same noise field; only the signal differs\n'
                      "(original dV/rate identical to 'moving' -> hidden under the purple 'moving' line; "
                      "original geometry = static 3/3/3 km like acceldecay/pulse/deflation)")
    for ax in axes:
        ax.legend(fontsize=8, ncol=3)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'overview_all_scenarios.png')
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def sweep_figure(sweep_summaries, out_dir):
    """Grid: rows = scenarios, cols = noise multipliers; peak-pixel LOS (clean vs noisy) + SNR/noise."""
    scenario_keys = list(dict.fromkeys(s['scenario'] for s in sweep_summaries))
    multipliers = sorted(set(s['noise_multiplier'] for s in sweep_summaries))
    lookup = {(s['scenario'], s['noise_multiplier']): s for s in sweep_summaries}
    fig, axes = plt.subplots(len(scenario_keys), len(multipliers), figsize=(4.6 * len(multipliers), 3.2 * len(scenario_keys)),
                             sharex=True, squeeze=False)
    for row, key in enumerate(scenario_keys):
        for col, multiplier in enumerate(multipliers):
            ax = axes[row, col]
            s = lookup.get((key, multiplier))
            if s is None:
                ax.axis('off')
                continue
            ax.plot(s['dates'], s['peak_pixel_noisy_mm'], '.', color='C3', ms=3, label='noisy')
            ax.plot(s['dates'], s['peak_pixel_clean_mm'], '-', color='C0', lw=1.2, label='clean')
            ax.set_title(f"{key}, noise x{multiplier:g}\nSNR {s['realized_snr_db']:.1f} dB @ ep {s['snr_epoch']}; "
                         f"noise RMS {s['noise_rms_mean_mm']:.0f} mm; {s['n_pass']}/{s['n_checks']} PASS", fontsize=9)
            if col == 0:
                ax.set_ylabel('LOS at peak pixel (mm)')
            if row == len(scenario_keys) - 1:
                ax.set_xlabel('Date')
                ax.tick_params(axis='x', rotation=30)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle('SNR sweep: same noise field x 0.5 / 1 / 2 / 4 (absolute noise scale; signal unchanged)\n'
                 'noise RMS = mean over dates of masked per-date RMS; SNR = MATLAB convention at the SNR epoch',
                 fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.96))   # leave room for the two-line suptitle
    out_path = os.path.join(out_dir, 'snr_sweep_overview.png')
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="QA gate + sanity figures for the extra flux scenarios.")
    parser.add_argument('--scenarios', nargs='+', default=list(SCENARIO_INTENT))
    parser.add_argument('--out-dir', default='figures/flux_scenarios_qa')
    parser.add_argument('--noise-multipliers', type=float, nargs='+', default=[1.0],
                        help='Noise multiples of the original scale to QA (SNR sweep: 0.5 1 2 4).')
    args = parser.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    print("[1/3] Loading original flux cubes (calendar + noise reference)")
    original_clean_m, original_dates, _, original_truth, _ = load_cube(ORIGINAL_CLEAN)
    original_noisy_m, _, _, _, _ = load_cube(ORIGINAL_NOISY)
    base = original_truth['base_scene']
    geometry_info = scene_geometry(base['geometry'], base['lat0'], base['lon0'])
    with open(PLAUSIBLE_BAND_FILE, 'r') as band_handle:
        band_qmax_m3_per_yr = float(json.load(band_handle)['q_max_magma_m3_per_yr'])

    print("[2/3] Per-scenario QA + sanity sheets")
    all_summaries = [qa_one_scenario(key, (original_clean_m, original_noisy_m, original_dates),
                                     geometry_info, band_qmax_m3_per_yr, args.out_dir, multiplier)
                     for key in args.scenarios for multiplier in args.noise_multipliers]

    print("[3/3] Overview figures")
    unit_summaries = [s for s in all_summaries if s['noise_multiplier'] == 1.0]
    if unit_summaries:
        overview_figure(unit_summaries, original_truth, band_qmax_m3_per_yr, args.out_dir)
    if len(args.noise_multipliers) > 1:
        sweep_figure(all_summaries, args.out_dir)
    print(f"  Done in {time.time() - t0:.1f}s")
    print(f"\nQA RESULT: {'ALL PASS' if N_FAILED == 0 else f'{N_FAILED} FAILED'}")
    print(f"Done. Output saved to {os.path.abspath(args.out_dir)}")
    sys.exit(1 if N_FAILED else 0)


if __name__ == '__main__':
    main()
