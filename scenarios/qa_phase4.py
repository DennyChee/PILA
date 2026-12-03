#!/usr/bin/env python
# Usage:       python -m scenarios.qa_phase4 [--scenarios runs/scenarios/phase4_v3] [--ids id1,id2] [--max N]
# Description: INDEPENDENT QA gate for the Phase 4 catalogue (scenarios/generate_phase4.py). No inversion is
#              submitted until every scenario passes and the user has seen the result. Deliberately does NOT reuse
#              the generator's code path: scenes are read through PILA's own loader (load_insar_mintpy, the call
#              PILA's configs make), the truth is re-rendered with PILA's PyTorch physics decoders (pila/physics:
#              Mogi, Sun69, OkadaDike) on the loader's coordinates and LOS unit vectors, the raw noise sets and the
#              COMSOL maps are re-read from their source files, and the expected time profile / motion of every
#              source is derived from the BEHAVIOUR NAME (not from the generator's specs). Checks per scenario:
#                schema     npz + truth pass the schema validators
#                bookkeep   manifest row present, sha256 matches the file, id <-> truth catalogue fields
#                loader     PILA loader: shape, dates, all-valid mask, finite, loaded cube = npz x 1000
#                forward    PILA-physics re-render of the per-date truth, referenced = noise-free twin (<= 0.01 mm)
#                peak       each source's own peak |LOS| (max over dates) = 56.9 mm (+-0.1 %); = truth label
#                intent     amplitude follows the named profile (linear / sigmoid / step / pulse / deflate);
#                           position / depth / radius / length move as named (4 km, -2 km, 1 -> 2.5 km, ...);
#                           everything else constant
#                noise      noise-free: data = twin; noisy: data - twin = scale x the referenced raw noise set
#                           (re-read); RMS and SNR labels match; dates / ref date / ref pixel = the noise set
#                prior      truth inside the prior box with the 10 % margin; Okada top >= 300 m; Sun69 H/A >= 2
#                layout     random layouts: rules (|x|,|y| <= 11 km, pair separation 6-15 km, reference-pixel
#                           leak < 5 % with PILA physics) and all R1..R6 + G of a behaviour DIFFERENT geometries
#                comsol     D: data = COMSOL map (re-read) x tau, same axes, LOS asc
#              Outputs: <scenarios>/qa/qa_report.csv (one row per scenario, one column per check), qa_summary.json.
#              Exit code 1 if any check fails.
# Date:        2026-11-24
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from methods.priors import prior_bounds_si  # noqa: E402  (the prior files themselves are the reference)
from pila.datasets.preprocessing import insar_mintpy  # noqa: E402
from pila.physics.mogi.mogi import Mogi  # noqa: E402
from pila.physics.okada.okada_dike import OkadaDike  # noqa: E402
from pila.physics.sun69.sun69 import Sun69  # noqa: E402
from scenarios.schema import validate_scenario, validate_truth  # noqa: E402

CHECKS = ['schema', 'bookkeep', 'loader', 'forward', 'peak', 'intent', 'noise', 'prior', 'layout', 'comsol']
PEAK_MM = 4.0 * 14.228681022622785          # 4 x sigma_ref (noise_summary.json)
NOISE_DIR = 'synthetic/multisource/pila_stacks_v2/noise_sets'
# Stated HERE independently of the generator (user decision 2026-11-26): E3 is referenced at (124, 3), not at its
# MintPy reference. QA re-references the raw E3 cube itself at this pixel and requires the npz to use it.
REF_PIXEL_OVERRIDE = {'E3': (124, 3)}
COMSOL_MAPS = {'flat': 'data/comsol/wk6_chambers_inversion_20260928/maps/wk6_surface_maps_flat.npz',
               'cone': 'data/comsol/wk6_chambers_inversion_20260928/maps/wk6_surface_maps_cone.npz'}
PRIOR_FILES = {'mogi': 'configs/mogi_paras_symdV.json', 'sun69': 'configs/sierranegra_sun69_paras_symdV.json',
               'okada': 'configs/okada_dike_paras.json'}
AMPLITUDE_INDEX = {'mogi': 3, 'sun69': 4, 'okada': 7}
# Expected per-source (profile, moves) from the behaviour NAME. moves = {param index: change over tau 0 -> 1 (SI)}
MOTION_MOVES = {
    'mogi': {'static': {}, 'horizontal': {'xy': 4000.0}, 'vertical': {2: -2000.0},
             'horizvert': {'xy': 4000.0, 2: -2000.0}},
    'sun69': {'static': {}, 'radius': {3: 1500.0}},
    'okada': {'static': {}, 'propagate': {2: -1000.0, 5: 4000.0}, 'lowdipsill': {}},
}
MULTI_EXPECTED = {   # behaviour: [(profile, moves) per source]
    'b2_static': [('linear', {}), ('linear', {})],
    'b2_staggered': [('linear', {}), ('sigmoid@0.5', {})],
    'b2_opposite': [('linear', {}), ('deflate', {})],
    'b2_pulse': [('linear', {}), ('pulse', {})],
    'b2_moving': [('linear', {'xy': 4000.0, 2: -2000.0}), ('linear', {})],
    'b3_static': [('linear', {})] * 3,
    'b3_staggered': [('linear', {}), ('sigmoid@0.333', {}), ('sigmoid@0.667', {})],
    'b3_mixed': [('linear', {}), ('deflate', {}), ('linear', {'xy': 4000.0})],
}
PROFILE_NAME = {'linear': 'linear', 'sigmoid': 'sigmoid@0.5', 'step': 'step@0.5', 'pulse': 'pulse', 'deflate': 'deflate'}


# --- Helpers --------------------------------------------------------------------------------------------------------
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_like_pila(npz_path):
    """Load a scene exactly as the PILA configs do (npz path, asc track, multilook 1); cache cleared after."""
    data = insar_mintpy.load_insar_mintpy(os.path.abspath(npz_path), 'asc', None, 0.0, 0.0, multilook=1,
                                          coh_valid_frac=0.5, verbose=False)
    insar_mintpy._CACHE.clear()                     # the loader memoises; 561 scenes would fill memory
    return data


def pila_render_mm(model, params, x_m, y_m, los):
    """[T, N] LOS (mm, + toward satellite) of one source from PILA's PyTorch physics. params [T, P] SI."""
    x = torch.tensor(x_m, dtype=torch.float64)
    y = torch.tensor(y_m, dtype=torch.float64)
    columns = [torch.tensor(params[:, j], dtype=torch.float64) for j in range(params.shape[1])]
    forward = {'mogi': Mogi, 'sun69': Sun69, 'okada': OkadaDike}[model](x, y)
    with torch.no_grad():
        enu = forward.run(*columns).numpy()                       # [T, 3N] mm, [East | North | Up]
    n = x_m.size
    return los[0] * enu[:, :n] + los[1] * enu[:, n:2 * n] + los[2] * enu[:, 2 * n:]


def expected_sources(catalogue):
    """[(profile, moves)] per source from the behaviour NAME."""
    behaviour = catalogue['behaviour']
    if behaviour in MULTI_EXPECTED:
        return MULTI_EXPECTED[behaviour]
    model, profile, motion = behaviour.split('_')
    return [(PROFILE_NAME[profile], MOTION_MOVES[model][motion])]


def profile_problems(name, amplitude, tau):
    """Check an amplitude series against a named profile (shape only; the scale is the peak check)."""
    problems = []
    peak = np.max(np.abs(amplitude))
    if peak <= 0:
        return [f'{name}: amplitude all zero']
    if name in ('linear', 'deflate'):
        ratio = amplitude / tau
        sign = 1 if name == 'linear' else -1
        if np.any(np.sign(ratio) != sign) or np.ptp(ratio) > 1e-6 * np.abs(ratio).max():
            problems.append(f'{name}: amplitude not proportional to tau with sign {sign:+d}')
    elif name.startswith('step@'):
        centre = float(name.split('@')[1])
        before, after = amplitude[tau < centre], amplitude[tau >= centre]
        if np.any(before != 0) or np.ptp(after) > 1e-9 * peak or np.any(after <= 0) or len(before) < 3 or len(after) < 3:
            problems.append(f'{name}: not 0 before tau {centre} and constant > 0 after (or < 3 dates a side)')
    elif name.startswith('sigmoid@'):
        centre = float(name.split('@')[1])
        if np.any(np.diff(amplitude) < -1e-9 * peak) or amplitude[0] > 0.05 * peak or amplitude[-1] < 0.999 * peak:
            problems.append(f'{name}: not a monotonic 0 -> max switch-on')
        crossing = tau[np.argmax(amplitude >= 0.5 * peak)]
        if abs(crossing - centre) > 0.1:
            problems.append(f'{name}: half-max at tau {crossing:.2f}, expected ~{centre}')
    elif name == 'pulse':
        tau_peak = tau[np.argmax(amplitude)]
        if not 0.35 <= tau_peak <= 0.65 or amplitude[-1] > 0.05 * peak or amplitude[0] > 0.1 * peak or amplitude.min() < -1e-9:
            problems.append(f'{name}: peak at tau {tau_peak:.2f}, start {amplitude[0] / peak:.2f}, end {amplitude[-1] / peak:.2f}')
    else:
        problems.append(f'unknown profile {name}')
    return problems


def motion_problems(model, params, tau, moves):
    """Every non-amplitude parameter either constant or linear in tau with the named total change."""
    problems = []
    amp_index = AMPLITUDE_INDEX[model]
    span = tau[-1] - tau[0]
    for j in range(params.shape[1]):
        if j == amp_index:
            continue
        series = params[:, j]
        if j in (0, 1) and 'xy' in moves:
            continue
        change = moves.get(j, 0.0)
        implied = (series[-1] - series[0]) / span
        linear_fit = series[0] + implied * (tau - tau[0])
        if abs(implied - change) > 1.0 or np.max(np.abs(series - linear_fit)) > 1e-6 * max(1.0, abs(series).max()):
            problems.append(f'param {j}: change over tau 0-1 = {implied:.1f}, expected {change:.1f} (linear in tau)')
    if 'xy' in moves:
        xy = params[:, :2]
        implied = np.hypot(*(xy[-1] - xy[0])) / span
        steps = np.hypot(*np.diff(xy, axis=0).T)
        direction_ok = np.allclose(steps / np.diff(tau), implied, rtol=1e-6)
        if abs(implied - moves['xy']) > 1.0 or not direction_ok:
            problems.append(f'horizontal move {implied:.1f} m over tau 0-1, expected {moves["xy"]:.0f} (straight line)')
    return problems


def margin_problems(model, params, bounds):
    """Independent re-statement of the box rule: 10 % of the width inside each edge (strike exempt; amplitude only
    on its non-zero side and never below 0 for opening)."""
    problems = []
    for j in range(params.shape[1]):
        low, high = bounds[:, j]
        if model == 'okada' and j == 3:
            continue
        margin = 0.1 * (high - low)
        values = params[:, j]
        if j == AMPLITUDE_INDEX[model]:
            nonzero = values[values != 0]
            lower = low + margin if low < 0 else low
            bad = np.any(nonzero > high - margin) or np.any(nonzero < lower)
        else:
            bad = np.any(values < low + margin) or np.any(values > high - margin)
        if bad:
            problems.append(f'{model} param {j} [{values.min():.4g}, {values.max():.4g}] vs box [{low:.4g}, {high:.4g}]')
    if model == 'okada':
        top = params[:, 2] - 0.5 * params[:, 6] * np.sin(np.deg2rad(params[:, 4]))
        if np.any(top < 300.0):
            problems.append(f'okada top {top.min():.0f} m < 300 m')
    if model == 'sun69' and np.any(params[:, 2] / params[:, 3] < 2.0):
        problems.append('sun69 depth / radius < 2')
    return problems


# --- One scenario -----------------------------------------------------------------------------------------------------
def check_scenario(scenario_dir, row, manifest_rows, noise_cache, comsol_cache, bounds, layout_store):
    """Run every check on one scenario. Returns {check: 'PASS' | 'n/a' | 'FAIL: ...'}."""
    sid = row['scenario_id']
    result = {check: 'n/a' for check in CHECKS}
    fail = lambda check, msgs: result.__setitem__(check, 'FAIL: ' + '; '.join(msgs)) if msgs else \
        result.__setitem__(check, 'PASS')
    npz_path = os.path.join(scenario_dir, f'{sid}.npz')
    truth_path = os.path.join(scenario_dir, f'{sid}_truth.json')

    # schema
    problems = list(validate_scenario(npz_path))
    with open(truth_path) as handle:
        truth = json.load(handle)
    problems += validate_truth(truth)
    fail('schema', problems)
    catalogue = truth['catalogue']

    # bookkeeping
    problems = []
    manifest = manifest_rows.get(sid)
    if manifest is None:
        problems.append('not in manifest')
    else:
        if manifest['sha256'] != sha256_file(npz_path):
            problems.append('sha256 mismatch')
        if os.path.basename(manifest['truth_path']) != os.path.basename(truth_path):
            problems.append('manifest truth path')
        if int(manifest['n_sources']) != (len(truth['sources']) or 1):
            problems.append('manifest n_sources')
    if truth['scenario_id'] != sid or not sid.startswith(catalogue['family'] + '_'):
        problems.append('id / family')
    if catalogue['family'] != 'D' and catalogue['behaviour'] not in sid:
        problems.append('id / behaviour')
    noise_set = truth['noise'].get('set', 'none')
    if noise_set != 'none' and not sid.endswith(noise_set):
        problems.append('id / noise set')
    fail('bookkeep', problems)

    # loader
    problems = []
    with np.load(npz_path) as handle:
        npz = {key: handle[key] for key in handle.files}
    data = load_like_pila(npz_path)
    # PILA's loader returns rows NORTH-FIRST; a south-first grid (COMSOL) is flipped by the loader, so the npz
    # cubes are put in the loader's orientation before any comparison.
    flip_rows = npz['y_m'][0] < npz['y_m'][-1]
    if flip_rows:
        for key in ('los_asc_m', 'clean_los_asc_m'):
            npz[key] = npz[key][:, ::-1, :]
    n_dates, n_rows, n_cols = npz['los_asc_m'].shape
    if data.los_mm.shape != (n_dates, n_rows, n_cols):
        problems.append(f'loader shape {data.los_mm.shape}')
    if len(data.dates) != n_dates or [d.replace('-', '') for d in data.dates] != list(truth['dates']):
        problems.append('loader dates')
    if not data.mask_d.all() or data.n_points != n_rows * n_cols:
        problems.append('mask not all valid')
    if not np.all(np.isfinite(data.los_points_mm)):
        problems.append('non-finite LOS')
    if np.max(np.abs(data.los_points_mm - npz['los_asc_m'].reshape(n_dates, -1).astype(np.float64) * 1e3)) > 1e-3:
        problems.append('loaded cube != npz x 1000')
    fail('loader', problems)
    x_m, y_m = data.xE_pts.astype(np.float64) * 1e3, data.yN_pts.astype(np.float64) * 1e3
    los = [data.losE_pts.astype(np.float64), data.losN_pts.astype(np.float64), data.losU_pts.astype(np.float64)]
    clean_mm = npz['clean_los_asc_m'].reshape(n_dates, -1).astype(np.float64) * 1e3
    obs_mm = data.los_points_mm.astype(np.float64)
    tau = np.asarray(catalogue['tau'])

    if catalogue['family'] == 'D':                              # COMSOL path
        problems = []
        topo = catalogue['behaviour'].split('_')[1]
        if topo not in comsol_cache:
            with np.load(COMSOL_MAPS[topo]) as handle:
                comsol_cache[topo] = {key: handle[key] for key in handle.files}
        maps = comsol_cache[topo]
        index = int(np.where(maps['cid'] == truth['comsol_reference']['cid'])[0][0])
        final_map = maps['los_asc_m'][index].astype(np.float64)
        if flip_rows:
            final_map = final_map[::-1, :]
        expected = final_map[None] * tau[:, None, None] * 1e3
        if np.max(np.abs(expected.reshape(n_dates, -1) - obs_mm)) > 1e-3:
            problems.append('data != COMSOL map x tau')
        if not (np.allclose(npz['x_m'], maps['x_m']) and np.allclose(npz['y_m'], maps['y_m'])):
            problems.append('axes differ from the COMSOL map')
        if np.max(np.abs(obs_mm - clean_mm)) > 1e-3:          # float32 storage: ~1e-6 mm rounding
            problems.append('noise-free but data != twin')
        fail('comsol', problems)
        return result

    # forward + peak + intent + prior
    ref_row, ref_col = (int(v) for v in npz['ref_pixel'])
    ref_index = ref_row * n_cols + ref_col
    total_mm = np.zeros_like(clean_mm)
    peak_problems, intent_problems, prior_problems = [], [], []
    expected = expected_sources(catalogue)
    if len(expected) != len(truth['sources']):
        intent_problems.append(f'{len(truth["sources"])} sources, name implies {len(expected)}')
    rendered = []
    for k, source in enumerate(truth['sources']):
        model = source['model']
        params = np.asarray(source['params'], dtype=np.float64)
        field = pila_render_mm(model, params, x_m, y_m, los)
        rendered.append((model, params, field))
        total_mm += field
        own_peak = np.abs(field).max(axis=1)
        if abs(own_peak.max() / PEAK_MM - 1) > 1e-3:
            peak_problems.append(f'src {k + 1} own peak {own_peak.max():.2f} mm != {PEAK_MM:.2f}')
        if np.max(np.abs(own_peak - np.asarray(source['peak_los_mm']))) > 1e-3 * PEAK_MM:
            peak_problems.append(f'src {k + 1} peak label differs from PILA re-render')
        if k < len(expected):
            profile_name, moves = expected[k]
            intent_problems += [f'src {k + 1} ' + p for p in profile_problems(profile_name,
                                                                                params[:, AMPLITUDE_INDEX[model]], tau)]
            intent_problems += [f'src {k + 1} ' + p for p in motion_problems(model, params, tau, moves)]
        prior_problems += margin_problems(model, params, bounds[model])
    referenced = total_mm - total_mm[:, [ref_index]]
    error_mm = np.max(np.abs(referenced - clean_mm))
    fail('forward', [] if error_mm <= 0.01 else [f'PILA re-render differs from twin by {error_mm:.3g} mm'])
    fail('peak', peak_problems)
    fail('intent', intent_problems)
    fail('prior', prior_problems)

    # noise
    problems = []
    noise = truth['noise']
    if noise['set'] == 'none':
        if np.max(np.abs(obs_mm - clean_mm)) > 1e-3:          # float32 storage: ~1e-6 mm rounding
            problems.append('noise-free but data != twin')
        noise_ref_set = noise_cache['E1']                       # dates / reference come from E1
    else:
        noise_ref_set = noise_cache[noise['set']]
        raw = noise_ref_set['noise_mm'].reshape(n_dates, -1)
        raw_referenced = raw - raw[:, [noise_ref_set['ref_index']]]
        expected_noise = noise['scale'] * raw_referenced
        if np.max(np.abs((obs_mm - clean_mm) - expected_noise)) > 2e-3:
            problems.append('data - twin != scale x referenced noise set')
        rms = float(np.sqrt(np.mean(expected_noise ** 2)))
        if abs(rms - noise['rms_mm']) > 1e-3 * rms:
            problems.append(f'noise RMS {rms:.3f} != label {noise["rms_mm"]:.3f}')
        if abs(PEAK_MM / rms - noise['snr_target']) > 5e-3 * noise['snr_target']:
            problems.append(f'SNR {PEAK_MM / rms:.3f} != label {noise["snr_target"]}')
    if list(truth['dates']) != noise_ref_set['dates'] or truth['ref_date'] != noise_ref_set['ref_date']:
        problems.append('dates / ref date differ from the noise set')
    if ref_index != noise_ref_set['ref_index']:
        problems.append('reference pixel differs from the noise set')
    day = lambda s: datetime.strptime(s, '%Y%m%d')
    days = np.array([(day(d) - day(truth['ref_date'])).days for d in truth['dates']], dtype=np.float64)
    if np.max(np.abs(days / days[-1] - tau)) > 1e-9:
        problems.append('tau != (date - ref) / (last - ref)')
    fail('noise', problems)

    # layout (random draws: rules here; distinctness across the behaviour after all scenarios)
    problems = []
    # geometry at tau = 0 (linear extrapolation): the first DATE differs between noise sets, the geometry must not
    start_positions = []
    for (_, params, _) in rendered:
        slope = (params[-1, :3] - params[0, :3]) / (tau[-1] - tau[0])
        start_positions.append(params[0, :3] - slope * tau[0])
    first_positions = tuple(round(float(v), 0) for start in start_positions for v in start)
    layout_store.setdefault((catalogue['family'], catalogue['behaviour'] + (f"_sep{catalogue['separation_km']:g}km" if 'separation_km' in catalogue else '')), []).append(
        (catalogue['layout'], first_positions))
    # Reference-pixel leak for EVERY layout (fixed G too): own reference pixel, every date
    for model, params, field in rendered:
        peaks = np.abs(field).max(axis=1)
        active = peaks > 0
        if active.any():
            own_leak = np.abs(field[active][:, ref_index]) / peaks[active]
            if own_leak.max() >= 0.05:
                problems.append(f'{model} reference-pixel leak {own_leak.max():.3f} at own reference pixel')
    if catalogue['layout'].startswith('R'):
        positions = []
        for model, params, field in rendered:
            if np.any(np.abs(params[:, :2]) > 11000.0 + 1e-6):
                problems.append(f'{model} position outside +-11 km')
            peaks = np.abs(field).max(axis=1)
            for ref in noise_cache.values():
                active = peaks > 0
                leak = np.abs(field[active][:, ref['ref_index']]) / peaks[active]
                if leak.max() >= 0.05:
                    problems.append(f'{model} reference-pixel leak {leak.max():.3f} (noise set {ref["set_id"]})')
            positions.append(params[:, :2] / 1e3)
        if catalogue['family'] != 'E':
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    separation = np.hypot(*(positions[i] - positions[j]).T)
                    if separation.min() < 6.0 - 1e-6 or separation.max() > 15.0 + 1e-6:
                        problems.append(f'separation {separation.min():.1f}-{separation.max():.1f} km outside 6-15')
    if catalogue['family'] == 'E':                                # separation sweep: starting separation = label
        start_sep_km = np.hypot(*(start_positions[0][:2] - start_positions[1][:2])) / 1e3
        if abs(start_sep_km - catalogue['separation_km']) > 1e-3:
            problems.append(f'start separation {start_sep_km:.3f} km != {catalogue["separation_km"]} km')
        closest_km = np.hypot(*(rendered[0][1][:, :2] - rendered[1][1][:, :2]).T).min() / 1e3
        if closest_km < max(3.0, catalogue['separation_km'] / 2.0) - 1e-6:
            problems.append(f'pair closest approach {closest_km:.2f} km < max(3, d/2)')
        if not all(2000.0 - 1e-6 <= p[2] <= 8000.0 + 1e-6 for p in start_positions):
            problems.append(f'start depths {[round(p[2]) for p in start_positions]} outside 2-8 km')
    fail('layout', problems)
    return result


def main():
    parser = argparse.ArgumentParser(description='Independent QA gate for the Phase 4 scenario catalogue')
    parser.add_argument('--scenarios', default='runs/scenarios/phase4_v3')
    parser.add_argument('--ids', default='', help='comma list of scenario ids (default: all)')
    parser.add_argument('--max', type=int, default=0, help='check only the first N scenarios (smoke test)')
    args = parser.parse_args()
    scenario_dir = args.scenarios if os.path.isabs(args.scenarios) else os.path.join(REPO_ROOT, args.scenarios)
    index_path = os.path.join(scenario_dir, 'catalogue_index.json')
    manifest_path = os.path.join(scenario_dir, 'manifest.csv')
    for path in (index_path, manifest_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    t_start = time.time()

    print('[1/4] Reading catalogue, manifest, noise sets and prior boxes...')
    with open(index_path) as handle:
        rows = json.load(handle)['scenarios']
    with open(manifest_path) as handle:
        manifest_rows = {r['scenario_id']: r for r in csv.DictReader(handle)}
    if len(manifest_rows) != len(rows):
        print(f'  WARNING: manifest has {len(manifest_rows)} rows, index {len(rows)}')
    noise_cache = {}
    for set_id in ('E1', 'E2', 'E3'):
        with np.load(os.path.join(REPO_ROOT, NOISE_DIR, f'{set_id}.npz')) as handle:
            noise_mm = handle['noise_mm'].astype(np.float64)
        meta = json.load(open(os.path.join(REPO_ROOT, NOISE_DIR, f'{set_id}.json')))
        ref_index = int(meta['ref_pixel_flat'])
        if set_id in REF_PIXEL_OVERRIDE:
            ref_index = REF_PIXEL_OVERRIDE[set_id][0] * noise_mm.shape[2] + REF_PIXEL_OVERRIDE[set_id][1]
        noise_cache[set_id] = dict(set_id=set_id, noise_mm=noise_mm, dates=list(meta['acq_dates']),
                                   ref_date=meta['ref_date'], ref_index=ref_index)
        print(f'  {set_id}: noise {noise_mm.shape} {noise_mm.dtype}, ref pixel index {ref_index} '
              f'(MintPy {meta["ref_pixel_flat"]})')
    bounds = {model: prior_bounds_si(model, path) for model, path in PRIOR_FILES.items()}
    if args.ids:
        wanted = set(args.ids.split(','))
        rows = [r for r in rows if r['scenario_id'] in wanted]
    if args.max:
        rows = rows[:args.max]

    print(f'[2/4] Checking {len(rows)} scenarios...')
    results, layout_store, comsol_cache = [], {}, {}
    for count, row in enumerate(rows, start=1):
        try:
            result = check_scenario(scenario_dir, row, manifest_rows, noise_cache, comsol_cache, bounds, layout_store)
        except Exception as error:                                   # a crash is a FAIL, reported, not hidden
            result = {check: 'n/a' for check in CHECKS}
            result['schema'] = f'FAIL: crashed: {type(error).__name__}: {error}'
        results.append(dict(scenario_id=row['scenario_id'], family=row['family'], **result))
        if count % 50 == 0 or count == len(rows):
            print(f'  {count}/{len(rows)}  ({time.time() - t_start:.0f}s)')

    print('[3/4] Random layouts: every geometry of a behaviour must be different...')
    distinct_failures = []
    for (family, behaviour), entries in layout_store.items():
        geometries = {}
        for layout, positions in entries:
            geometries.setdefault(layout, set()).add(positions)
        if any(len(v) != 1 for v in geometries.values()):
            distinct_failures.append(f'{family}-{behaviour}: one layout with several geometries')
        firsts = [next(iter(v)) for v in geometries.values()]
        if len(set(firsts)) != len(firsts):
            distinct_failures.append(f'{family}-{behaviour}: two layouts share a geometry')
    print(f'  {len(layout_store)} behaviours checked; {len(distinct_failures)} problems')
    for problem in distinct_failures:
        print(f'  FAIL {problem}')

    print('[4/4] Writing report...')
    qa_dir = os.path.join(scenario_dir, 'qa')
    os.makedirs(qa_dir, exist_ok=True)
    report_path = os.path.join(qa_dir, 'qa_report.csv')
    with open(report_path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['scenario_id', 'family'] + CHECKS)
        writer.writeheader()
        writer.writerows(results)
    summary = {check: dict(PASS=sum(r[check] == 'PASS' for r in results),
                           FAIL=sum(r[check].startswith('FAIL') for r in results),
                           na=sum(r[check] == 'n/a' for r in results)) for check in CHECKS}
    failed = [r for r in results if any(r[c].startswith('FAIL') for c in CHECKS)]
    with open(os.path.join(qa_dir, 'qa_summary.json'), 'w') as handle:
        json.dump(dict(created=datetime.now().isoformat(timespec='seconds'), n_scenarios=len(results),
                       n_failed=len(failed), per_check=summary, layout_distinct_problems=distinct_failures,
                       failed_ids=[r['scenario_id'] for r in failed]), handle, indent=1)
    print(f"  {'check':10s} {'PASS':>5s} {'FAIL':>5s} {'n/a':>5s}")
    for check in CHECKS:
        print(f"  {check:10s} {summary[check]['PASS']:5d} {summary[check]['FAIL']:5d} {summary[check]['na']:5d}")
    for r in failed[:20]:
        print(f"  FAIL {r['scenario_id']}: " + ' | '.join(f'{c}: {r[c]}' for c in CHECKS if r[c].startswith('FAIL')))
    ok = not failed and not distinct_failures
    print(f"{'ALL PASS' if ok else 'QA FAILED'}: {len(results) - len(failed)}/{len(results)} scenarios clean "
          f"({time.time() - t_start:.0f}s). Report: {report_path}")
    print(f'Done. Output saved to {qa_dir}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
