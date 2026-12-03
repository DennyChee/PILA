#!/usr/bin/env python
# Usage:       python -m scenarios.generate_phase4 [--out runs/scenarios/phase4_v3] [--seed 20261124] [--only A,B,C,D]
#                  [--dry-run]
# Description: Phase 4 synthetic scenario catalogue (docs/PHASE4_CATALOGUE_DRAFT.md, decisions 2026-11-23/24) in the
#              common scenario format (scenarios/schema.py), registered in <out>/manifest.csv, plus
#              <out>/catalogue_index.json (one row per scenario: family, behaviour, layout, noise set, SNR, vbICA plan).
#                A  single source, time profile x motion (user 2026-11-24, 'Mogi full, others reduced'):
#                     Mogi  5 profiles (linear, sigmoid, step, pulse, deflate) x 4 motions (static, horizontal 4 km,
#                           vertical 5 -> 3 km, horizontal + vertical)                                   20 behaviours
#                     Sun69 5 profiles x {static, radius 1 -> 2.5 km}                                    10 behaviours
#                     Okada dike 4 profiles (no deflation: opening must stay in the 0-10 m prior box) x
#                           {static, propagating}  + low-dip sill (linear)                               9 behaviours
#                B  multi-source Mogi, K = 2 (5 behaviours) and K = 3 (3)                                8 behaviours
#                   Every A/B behaviour: fixed layout G x noise E1/E2/E3 + 6 random layouts R1..R6, EACH ITS OWN
#                   draw (option 2, user 2026-11-24), noise cycling E1, E2, E3, E1, E2, E3; all at SNR 4
#                                                                       -> A 39 x 9 = 351, B 8 x 9 = 72
#                C  SNR ladder on the G layout of mogi_linear_static, sun69_linear_static, okada_linear_static,
#                   b2_static:
#                   SNR 8, 2, 1, 0.5 x E1/E2/E3 + one noise-free each (SNR 4 = the A/B G scenes)         -> 52
#                D  COMSOL: all 40 chambers x {flat, cone}, noise-free, asc LOS, linear growth          -> 80
# Conventions (READ -- these affect interpretation):
#   * Grid = TA69 128 x 128 separable grid, ascending, scalar incidence/heading (as the PILA npz reader); D = the
#     COMSOL 201 x 201 grid (100 m pixels, +-10 km), never resampled.
#   * Dates and reference: each noise realisation is a real Marapi TA69 ERA5 + turbulence noise set (E1, E2, E3:
#     synthetic/multisource/pila_stacks_v2/noise_sets) with its own 30 acquisition dates, reference date and
#     reference pixel. Signal and noise are both referenced to that pixel on every date (MintPy style), and
#     tau = (date - ref_date) / (last - ref_date), so every field is 0 on the reference date.
#   * Amplitude: each source's own peak |LOS| (unreferenced, max over dates) = 4 x sigma_ref = 56.9 mm
#     (sigma_ref = 14.23 mm, noise_summary.json); LOS is linear in dV / opening, so this is exact.
#   * SNR = own peak / RMS of the referenced noise over all dates and pixels. The noise cube is scaled to hit the
#     target SNR (A and B: SNR 4 -> noise RMS = 14.23 mm). The referenced noise sets have RMS 21.8 / 15.8 /
#     20.1 mm (E1/E2/E3), i.e. they are scaled by 0.65 / 0.90 / 0.71 for SNR 4. Per-date RMS varies a lot
#     (real APS); recorded per date in the truth.
#   * Moving sources use the snapshot convention (each date = one source at the current position with the
#     current amplitude), as synthetic/trajectories.py.
#   * Okada depth = CENTROID depth; random layouts draw strike uniformly in [0, 360) (user 2026-11-24).
#   * Truth is never used by any method; random layouts are drawn with rules fixed in advance (below). Every random
#     scenario has its OWN draw (position, depth, move direction, Okada strike), so R1..R6 sample the geometry;
#     the fixed layout x E1/E2/E3 isolates the effect of the noise on one geometry.
#   * Units: SI in files (m, m^3, deg); LOS metres in the npz, + = toward the satellite.
#   * Nothing is overwritten: the output directory must not exist yet.
# Date:        2026-11-24
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from methods.priors import prior_bounds_si  # noqa: E402
from scenarios.manifest import add_scenario  # noqa: E402
from scenarios.schema import PARAM_NAMES, make_source, source_los_m, write_scenario, write_truth  # noqa: E402

# --- Fixed inputs --------------------------------------------------------------------------------------------------
NOISE_DIR = 'synthetic/multisource/pila_stacks_v2/noise_sets'
NOISE_SETS = ['E1', 'E2', 'E3']
# Reference pixel (row, col) used INSTEAD of the noise set's own MintPy reference (user decision 2026-11-26).
# E3's MintPy reference (89, 15) = (-18.6, -8.2) km sat close enough to some fixed layouts that up to 14 % of a
# source's peak leaked into it (57/339 fixed scenes > 5 %). (124, 3) = (-23.1, -19.7) km: worst leak over every
# catalogue source 4.7 % (E1/E2: 4.8/4.7 %), E3 pixel std typical (33.4 vs median 34.7 mm), referenced RMS 19.7 vs
# 20.1 mm. Re-referencing real noise to another pixel = MintPy reference_point.py; the raw noise files are untouched.
REF_PIXEL_OVERRIDE = {'E3': (124, 3)}
GRID_H5_NOTE = 'TA69 separable grid via synthetic.multisource.make_pila_stack.load_ta69_geometry'
COMSOL_MAPS = {'flat': 'data/comsol/wk6_chambers_inversion_20260928/maps/wk6_surface_maps_flat.npz',
               'cone': 'data/comsol/wk6_chambers_inversion_20260928/maps/wk6_surface_maps_cone.npz'}
COMSOL_TRUTH_CSV = 'data/comsol/wk6_chambers_inversion_20260928/metadata/wk6_truth.csv'
PRIOR_FILES = {'mogi': 'configs/mogi_paras_symdV.json', 'sun69': 'configs/sierranegra_sun69_paras_symdV.json',
               'okada': 'configs/okada_dike_paras.json'}      # = methods/pila/make_config.py MODEL_TABLE
PEAK_RATIO = 4.0                 # own peak |LOS| = 4 x sigma_ref
SNR_MAIN = 4.0                   # families A and B
SNR_LADDER = [8.0, 2.0, 1.0, 0.5]   # family C (SNR 4 = the A/B G scenes, noise-free added separately)
LADDER_BASES = [('A', 'mogi_linear_static'), ('A', 'sun69_linear_static'), ('A', 'okada_linear_static'),
                ('B', 'b2_static')]
N_RANDOM = 6                     # random layouts per A/B behaviour, each its own draw (option 2)
# Noise-free fixed-layout copies of the multi-source behaviours whose sources differ in time (user 2026-11-24):
# separates method limits from noise effects; vbICA S- and T-mode both apply (different temporal evolutions).
B_NONOISE = ['b2_staggered', 'b2_opposite', 'b2_pulse', 'b2_moving', 'b3_staggered', 'b3_mixed']
# Family E, separation sweep (user 2026-11-24, v2): K = 2 Mogi, starting (horizontal) separation d. Per
# (behaviour, d): a fixed pair centred on the origin with its own orientation and depths (not all on one line)
# x noise E1/E2/E3 + 3 random draws (random centre within +-8 km, orientation, depths 2-8 km each, move direction;
# noise cycling) + 1 noise-free fixed copy. Moving: source 1 moves 4 km and shallows 2 km; fixed layout: 60 deg off
# 'straight away from source 2'; random: any direction; the pair never closer than max(3 km, d / 2).
# Own random stream (seed + 5) so the A/B draws are unchanged.
E_SEPARATIONS_KM = [4.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0]
E_FIXED_ORIENTATION_DEG = {4.0: 35.0, 6.0: 125.0, 9.0: 70.0, 12.0: 160.0, 15.0: 20.0, 18.0: 110.0, 21.0: 55.0}
E_FIXED_DEPTHS_M = {4.0: (6000.0, 3000.0), 6.0: (5000.0, 3500.0), 9.0: (4000.0, 7000.0), 12.0: (6000.0, 4000.0),
                    15.0: (5500.0, 3500.0), 18.0: (7000.0, 4500.0), 21.0: (4500.0, 6500.0)}   # source 1 >= 4 km
# Fixed moving direction relative to 'straight away from source 2' (+-60 deg, sign chosen to stay inside +-11 km)
E_FIXED_MOVE_OFFSET_DEG = {4.0: 60.0, 6.0: 60.0, 9.0: 60.0, 12.0: 60.0, 15.0: 60.0, 18.0: 60.0, 21.0: -60.0}
E_DEPTH_RANGE_KM = (2.0, 8.0)
E_BEHAVIOURS = ['b2_static', 'b2_staggered', 'b2_opposite', 'b2_pulse', 'b2_moving']
E_N_RANDOM = 3
E_CENTRE_KM = 8.0
E_MIN_SEP_KM = 3.0

# --- Random-layout draw rules (fixed in advance, not tuned to any method) ----------------------------------------
R_XY_KM = 10.0                   # start position uniform in +-10 km (prior box +-15 km)
R_XY_LIMIT_KM = 11.0             # every date's position within +-11 km
R_DEPTH_KM = {'mogi': (2.0, 8.0), 'sun69': (3.0, 8.0), 'okada': (2.5, 6.0)}
R_SEP_KM = (6.0, 15.0)           # every pair of sources, every date (B family)
REF_LEAK_MAX = 0.05              # |unit field at the reference pixel| / own peak, every date, all 3 noise sets
OKADA_TOP_MIN_M = 300.0          # Okada top edge at least 300 m below the surface (no breach)
BOX_MARGIN_FRAC = 0.10           # truth >= 10 % of the box width inside every edge (strike exempt; amplitude only
                                 # checked on its non-zero side, since a source may grow from ~0)


# --- Time profiles (dimensionless amplitude multipliers of tau in (0, 1]) ------------------------------------------
def profile(name, tau):
    """Amplitude multiplier per date: linear / deflate / const / pulse / step@<c> / sigmoid@<c> (0 at tau 0)."""
    tau = np.asarray(tau, dtype=np.float64)
    if name == 'linear':
        return tau.copy()
    if name == 'deflate':
        return -tau
    if name == 'const':
        return np.ones_like(tau)
    if name.startswith('step@'):                          # abrupt onset: 0 before tau = c, 1 from tau = c on
        return (tau >= float(name.split('@')[1])).astype(np.float64)
    if name == 'pulse':                                   # Gaussian at tau 0.5, width 0.15, minus its tau-0 value
        gauss = lambda t: np.exp(-0.5 * ((t - 0.5) / 0.15) ** 2)
        return gauss(tau) - gauss(0.0)
    if name.startswith('sigmoid@'):                       # logistic(16 (tau - c)), renormalised to 0 at 0, 1 at 1
        centre = float(name.split('@')[1])
        logistic = lambda t: 1.0 / (1.0 + np.exp(-16.0 * (t - centre)))
        return (logistic(tau) - logistic(0.0)) / (logistic(1.0) - logistic(0.0))
    raise ValueError(f'unknown profile {name!r}')


# --- Behaviour specs (G layout). Each source: model, static params (SI), moving params {name: (start, end)},
#     amplitude profile. The amplitude parameter (dV / opening) is set later from the peak rule. --------------------
def mogi(x, y, d, prof, move=None):
    return dict(model='mogi', static=dict(xcen=x, ycen=y, d=d), move=move or {}, profile=prof)


def sun69(x, y, depth, radius, prof, move=None):
    return dict(model='sun69', static=dict(xcen=x, ycen=y, depth=depth, radius=radius), move=move or {}, profile=prof)


def okada(x, y, depth, strike, dip, length, width, prof, move=None):
    return dict(model='okada', static=dict(xoff=x, yoff=y, depth=depth, strike=strike, dip=dip, length=length,
                                           width=width), move=move or {}, profile=prof)


PROFILES_ALL = {'linear': 'linear', 'sigmoid': 'sigmoid@0.5', 'step': 'step@0.5', 'pulse': 'pulse',
                'deflate': 'deflate'}


def single_source_behaviours():
    """Family A grid (fixed layout G): Mogi profile x motion; Sun69 profile x {static, radius}; Okada profile x
    {static, propagating} (no deflation) + a low-dip sill."""
    table = {}
    for tag, prof in PROFILES_ALL.items():
        table[f'mogi_{tag}_static'] = [mogi(2000, -1500, 4000, prof)]
        table[f'mogi_{tag}_horizontal'] = [mogi(-2000, -1500, 4000, prof, move=dict(xcen=(-2000, 2000)))]
        table[f'mogi_{tag}_vertical'] = [mogi(2000, -1500, 5000, prof, move=dict(d=(5000, 3000)))]
        table[f'mogi_{tag}_horizvert'] = [mogi(-2000, -1500, 5000, prof,
                                               move=dict(xcen=(-2000, 2000), d=(5000, 3000)))]
    for tag, prof in PROFILES_ALL.items():
        table[f'sun69_{tag}_static'] = [sun69(-1000, 2000, 5000, 1500, prof)]
        table[f'sun69_{tag}_radius'] = [sun69(-1000, 2000, 6000, 1000, prof, move=dict(radius=(1000, 2500)))]
    for tag, prof in PROFILES_ALL.items():
        if tag == 'deflate':
            continue                                  # closing dike = negative opening, outside the 0-10 m prior box
        table[f'okada_{tag}_static'] = [okada(1000, -1000, 3000, 30, 80, 6000, 3000, prof)]
        table[f'okada_{tag}_propagate'] = [okada(1000, -1000, 4000, 30, 80, 3000, 3000, prof,
                                                 move=dict(depth=(4000, 3000), length=(3000, 7000)))]
    table['okada_linear_lowdipsill'] = [okada(1000, -1000, 3000, 30, 30, 6000, 5000, 'linear')]
    return table


BEHAVIOURS = {
    'A': single_source_behaviours(),
    'B': {
        'b2_static':    [mogi(-6000, 0, 4000, 'linear'), mogi(6000, 0, 5000, 'linear')],
        'b2_staggered': [mogi(-6000, 0, 4000, 'linear'), mogi(6000, 0, 5000, 'sigmoid@0.5')],
        'b2_opposite':  [mogi(-6000, 0, 4000, 'linear'), mogi(6000, 0, 5000, 'deflate')],
        'b2_pulse':     [mogi(-6000, 0, 4000, 'linear'), mogi(6000, 0, 5000, 'pulse')],
        'b2_moving':    [mogi(-8000, 0, 5000, 'linear', move=dict(xcen=(-8000, -4000), d=(5000, 3000))),
                         mogi(6000, 0, 5000, 'linear')],
        'b3_static':    [mogi(-7000, -4000, 4000, 'linear'), mogi(6000, -3000, 5000, 'linear'),
                         mogi(0, 7000, 3500, 'linear')],
        'b3_staggered': [mogi(-7000, -4000, 4000, 'linear'), mogi(6000, -3000, 5000, 'sigmoid@0.333'),
                         mogi(0, 7000, 3500, 'sigmoid@0.667')],
        'b3_mixed':     [mogi(-7000, -4000, 4000, 'linear'), mogi(6000, -3000, 5000, 'deflate'),
                         mogi(-2000, 7000, 3500, 'linear', move=dict(xcen=(-2000, 2000)))],
    },
}
AMPLITUDE = {'mogi': 'dV', 'sun69': 'dV', 'okada': 'opening'}
XY_NAMES = {'mogi': ('xcen', 'ycen'), 'sun69': ('xcen', 'ycen'), 'okada': ('xoff', 'yoff')}
DEPTH_NAME = {'mogi': 'd', 'sun69': 'depth', 'okada': 'depth'}


# --- Geometry and noise --------------------------------------------------------------------------------------------
def load_geometry():
    """TA69 separable grid (x_m [W], y_m [H], north-up), scalar incidence / heading (deg)."""
    from synthetic.multisource.make_pila_stack import load_ta69_geometry
    geometry = load_ta69_geometry()
    return dict(x_m=np.asarray(geometry['x_m']), y_m=np.asarray(geometry['y_m']), inc_deg=float(geometry['inc_deg']),
                heading_deg=float(geometry['heading_deg']))


def load_noise_set(set_id):
    """Raw noise cube [T, H, W] (mm, not referenced), dates, ref date, ref pixel (row, col), tau [T]."""
    npz_path, json_path = f'{NOISE_DIR}/{set_id}.npz', f'{NOISE_DIR}/{set_id}.json'
    for path in (npz_path, json_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with np.load(npz_path) as handle:
        noise_mm = handle['noise_mm'].astype(np.float64)
    meta = json.load(open(json_path))
    n_cols = noise_mm.shape[2]
    ref_pixel_mintpy = divmod(int(meta['ref_pixel_flat']), n_cols)
    ref_pixel = REF_PIXEL_OVERRIDE.get(set_id, ref_pixel_mintpy)      # see REF_PIXEL_OVERRIDE
    day = lambda s: datetime.strptime(s, '%Y%m%d')
    days = np.array([(day(d) - day(meta['ref_date'])).days for d in meta['acq_dates']], dtype=np.float64)
    if np.any(np.diff(days) <= 0) or days[0] <= 0:
        raise ValueError(f'{set_id}: dates not strictly increasing after the reference date')
    noise_ref_mm = reference(noise_mm, ref_pixel)
    return dict(set_id=set_id, noise_ref_mm=noise_ref_mm, dates=list(meta['acq_dates']), ref_date=meta['ref_date'],
                ref_pixel=ref_pixel, ref_pixel_mintpy=ref_pixel_mintpy, tau=days / days[-1], rms_mm=float(np.sqrt(np.mean(noise_ref_mm ** 2))),
                window_kind=meta.get('window_kind', ''))


def reference(cube, ref_pixel):
    """Subtract the reference-pixel value on every date (MintPy-style spatial reference)."""
    return cube - cube[:, ref_pixel[0], ref_pixel[1]][:, None, None]


# --- Source rendering ----------------------------------------------------------------------------------------------
def params_per_date(source, tau, amplitude):
    """[T, P] SI params (PARAM_NAMES order): static values, linear moves in tau, amplitude x profile(tau)."""
    model = source['model']
    table = np.zeros((len(tau), len(PARAM_NAMES[model])))
    for j, name in enumerate(PARAM_NAMES[model]):
        if name == AMPLITUDE[model]:
            table[:, j] = amplitude * profile(source['profile'], tau)
        elif name in source['move']:
            start, end = source['move'][name]
            table[:, j] = start + (end - start) * tau
        else:
            table[:, j] = source['static'][name]
    return table


def render_source(source, tau, geometry, peak_mm):
    """
    Per-date params and LOS field [T, H, W] (mm, unreferenced) of one source, amplitude set so that its largest
    own peak |LOS| over the dates = peak_mm. Geometry changes only with 'move', so unit fields are cached by date.
    """
    unit_table = params_per_date(source, tau, 1.0)
    model = source['model']
    amp_index = PARAM_NAMES[model].index(AMPLITUDE[model])
    fields = np.zeros((len(tau), len(geometry['y_m']), len(geometry['x_m'])))
    cache = {}
    for t in range(len(tau)):
        geometry_key = tuple(np.delete(unit_table[t], amp_index))
        if geometry_key not in cache:
            unit_params = unit_table[t].copy()
            unit_params[amp_index] = 1.0
            cache[geometry_key] = 1e3 * source_los_m(model, unit_params, geometry['x_m'], geometry['y_m'],
                                                     geometry['inc_deg'], geometry['heading_deg'])
        fields[t] = cache[geometry_key] * unit_table[t, amp_index]     # LOS linear in the amplitude parameter
    raw_peak_mm = np.abs(fields).reshape(len(tau), -1).max(axis=1)
    amplitude = peak_mm / raw_peak_mm.max()
    return params_per_date(source, tau, amplitude), fields * amplitude, raw_peak_mm * amplitude


def ref_leak(source, tau, geometry, ref_pixels):
    """Largest |unit field at a reference pixel| / own peak over the dates and the given reference pixels."""
    table = params_per_date(source, tau, 1.0)
    model = source['model']
    amp_index = PARAM_NAMES[model].index(AMPLITUDE[model])
    worst = 0.0
    for t in sorted({0, len(tau) // 2, len(tau) - 1}):                 # geometry is linear in tau: ends + middle
        unit_params = table[t].copy()
        unit_params[amp_index] = 1.0
        field = source_los_m(model, unit_params, geometry['x_m'], geometry['y_m'], geometry['inc_deg'],
                             geometry['heading_deg'])
        peak = np.abs(field).max()
        for row, col in ref_pixels:
            worst = max(worst, abs(field[row, col]) / peak)
    return worst


# --- Prior-box margin check ------------------------------------------------------------------------------------------
def margin_problems(model, table, bounds):
    """List of params closer than BOX_MARGIN_FRAC x box width to a prior edge (strike exempt)."""
    problems = []
    for j, name in enumerate(PARAM_NAMES[model]):
        if name == 'strike':
            continue
        low, high = bounds[:, j]
        margin = BOX_MARGIN_FRAC * (high - low)
        values = table[:, j]
        if name == AMPLITUDE[model]:
            nonzero = values[np.abs(values) > 0]
            bad = np.any(nonzero > high - margin) or np.any(nonzero < low + margin) if low < 0 else \
                np.any(nonzero > high - margin) or np.any(nonzero < low)
        else:
            bad = np.any(values < low + margin) or np.any(values > high - margin)
        if bad:
            problems.append(f'{model}.{name} range [{values.min():.4g}, {values.max():.4g}] vs box [{low:.4g}, {high:.4g}]')
    if model == 'okada':
        top_m = table[:, 2] - 0.5 * table[:, 6] * np.sin(np.deg2rad(table[:, 4]))
        if np.any(top_m < OKADA_TOP_MIN_M):
            problems.append(f'okada top edge {top_m.min():.0f} m < {OKADA_TOP_MIN_M:.0f} m')
    if model == 'sun69' and np.any(table[:, 2] / table[:, 3] < 2.0):
        problems.append('sun69 depth / radius < 2')
    return problems


# --- Random layouts ---------------------------------------------------------------------------------------------------
def draw_random_layout(g_sources, rng, tau, geometry, ref_pixels, max_tries=20000):
    """
    One random layout for a behaviour: every source keeps its model, profile, shape params and move SIZE, but gets a
    random start position (+-R_XY_KM), depth (R_DEPTH_KM), move direction and (Okada) strike in [0, 360).
    Rules: positions within +-R_XY_LIMIT_KM on every date; pair separations in R_SEP_KM; Okada top >= 300 m;
    Sun69 depth/radius >= 2; reference-pixel leak < REF_LEAK_MAX. Returns (sources, tries).
    """
    for tries in range(1, max_tries + 1):
        drawn = []
        for source in g_sources:
            model = source['model']
            x_name, y_name = XY_NAMES[model]
            depth_name = DEPTH_NAME[model]
            static = dict(source['static'])
            static[x_name] = float(rng.uniform(-R_XY_KM, R_XY_KM)) * 1e3
            static[y_name] = float(rng.uniform(-R_XY_KM, R_XY_KM)) * 1e3
            static[depth_name] = float(rng.uniform(*R_DEPTH_KM[model])) * 1e3
            if model == 'okada':
                static['strike'] = float(rng.uniform(0.0, 360.0))
            move = {}
            g_move = source['move']
            if x_name in g_move or y_name in g_move:          # same move distance, random direction
                dx = g_move.get(x_name, (0, 0))[1] - g_move.get(x_name, (0, 0))[0]
                dy = g_move.get(y_name, (0, 0))[1] - g_move.get(y_name, (0, 0))[0]
                distance, angle = np.hypot(dx, dy), float(rng.uniform(0.0, 2 * np.pi))
                move[x_name] = (static[x_name], static[x_name] + distance * np.cos(angle))
                move[y_name] = (static[y_name], static[y_name] + distance * np.sin(angle))
            if depth_name in g_move:                          # same depth change (G: shallowing)
                change = g_move[depth_name][1] - g_move[depth_name][0]
                move[depth_name] = (static[depth_name], static[depth_name] + change)
            for name, value in g_move.items():                # shape moves (radius, length) unchanged
                if name not in (x_name, y_name, depth_name):
                    move[name] = value
            drawn.append(dict(model=model, static=static, move=move, profile=source['profile']))
        if layout_ok(drawn, tau, geometry, ref_pixels):
            return drawn, tries
    raise RuntimeError(f'no valid random layout in {max_tries} tries')


_BOUNDS_CACHE = {}


def prior_bounds_cached(model):
    """Prior box [2, P] (SI) of one model, read once from PRIOR_FILES."""
    if model not in _BOUNDS_CACHE:
        _BOUNDS_CACHE[model] = prior_bounds_si(model, PRIOR_FILES[model])
    return _BOUNDS_CACHE[model]


def layout_ok(sources, tau, geometry, ref_pixels, sep_range_km=R_SEP_KM):
    """Apply the fixed draw rules (cheap geometric checks first, the reference-pixel leak last)."""
    positions = []
    for source in sources:
        model = source['model']
        table = params_per_date(source, tau, 1.0)
        x_index, y_index = (PARAM_NAMES[model].index(n) for n in XY_NAMES[model])
        xy_km = table[:, [x_index, y_index]] / 1e3
        if np.any(np.abs(xy_km) > R_XY_LIMIT_KM):
            return False
        depth_km = table[:, PARAM_NAMES[model].index(DEPTH_NAME[model])] / 1e3
        if np.any(depth_km < 1.5) or np.any(depth_km > 10.0):
            return False
        if model == 'okada':
            top_m = table[:, 2] - 0.5 * table[:, 6] * np.sin(np.deg2rad(table[:, 4]))
            if np.any(top_m < OKADA_TOP_MIN_M):
                return False
        if model == 'sun69' and np.any(table[:, 2] / table[:, 3] < 2.0):
            return False
        if margin_problems(model, table, prior_bounds_cached(model)):   # same prior-margin rule as write_one
            return False
        positions.append(xy_km)
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            separation_km = np.hypot(*(positions[i] - positions[j]).T)
            if sep_range_km is not None and (np.any(separation_km < sep_range_km[0]) or
                                             np.any(separation_km > sep_range_km[1])):
                return False
    return all(ref_leak(source, tau, geometry, ref_pixels) < REF_LEAK_MAX for source in sources)


# --- Writing one synthetic scenario ---------------------------------------------------------------------------------
def write_one(out_dir, scenario_id, family, behaviour, layout, sources_spec, noise, snr, geometry, sigma_ref_mm,
              bounds, manifest_path, extra_notes='', vbica_plan='run', duplicate_of='', catalogue_extra=None):
    """Render, reference, add scaled noise, write npz + truth, check, register. Returns the index row."""
    tau = noise['tau']
    n_dates = len(tau)
    peak_mm = PEAK_RATIO * sigma_ref_mm
    shape = (n_dates, len(geometry['y_m']), len(geometry['x_m']))
    signal_mm = np.zeros(shape)
    truth_sources, problems = [], []
    for source in sources_spec:
        table, field_mm, own_peak_mm = render_source(source, tau, geometry, peak_mm)
        signal_mm += field_mm
        truth_sources.append(make_source(source['model'], table, own_peak_mm))
        problems += margin_problems(source['model'], table, bounds[source['model']])
        # Reference-pixel leak, EVERY layout (fixed G included) and EVERY date, against this scenario's own
        # reference pixel: a source signal c at the reference becomes a -c floor after referencing that no
        # offset-free model can fit. Noise-free scenes are referenced too, so they are checked as well.
        date_peaks_mm = np.abs(field_mm).reshape(n_dates, -1).max(axis=1)
        active = date_peaks_mm > 0
        leak = np.abs(field_mm[active, noise['ref_pixel'][0], noise['ref_pixel'][1]]) / date_peaks_mm[active]
        if leak.size and leak.max() >= REF_LEAK_MAX:
            problems.append(f"{source['model']} reference-pixel leak {leak.max():.3f} >= {REF_LEAK_MAX}")
    if problems:
        raise ValueError(f'{scenario_id}: truth too close to the prior box or reference pixel: {problems}')
    clean_mm = reference(signal_mm, noise['ref_pixel'])
    if snr is None:                                       # noise-free
        scale, noise_rms_mm = 0.0, 0.0
        obs_mm = clean_mm.copy()
    else:
        scale = (peak_mm / snr) / noise['rms_mm']
        noise_rms_mm = scale * noise['rms_mm']
        obs_mm = clean_mm + scale * noise['noise_ref_mm']
    npz_path = os.path.join(out_dir, f'{scenario_id}.npz')
    truth_path = os.path.join(out_dir, f'{scenario_id}_truth.json')
    write_scenario(npz_path, geometry['x_m'], geometry['y_m'], {'asc': obs_mm / 1e3}, geometry['inc_deg'],
                   {'asc': geometry['heading_deg']}, noise['dates'], clean_los_m_by_track={'asc': clean_mm / 1e3},
                   ref_date=noise['ref_date'], ref_pixel=noise['ref_pixel'])
    per_date_rms = np.sqrt(np.mean((obs_mm - clean_mm).reshape(n_dates, -1) ** 2, axis=1))
    noise_info = dict(set=noise['set_id'] if snr is not None else 'none', window_kind=noise['window_kind'],
                      scale=float(scale), rms_mm=float(noise_rms_mm), snr_target=None if snr is None else float(snr),
                      sigma_ref_mm=float(sigma_ref_mm), peak_ratio=PEAK_RATIO,
                      per_date_rms_mm=[float(v) for v in per_date_rms],
                      definition='SNR = each source own peak |LOS| (max over dates) / RMS of the referenced noise '
                                 '(all dates and pixels)')
    extra = dict(catalogue=dict(version='phase4_v2', family=family, behaviour=behaviour, layout=layout,
                                profiles=[s['profile'] for s in sources_spec], moves=[s['move'] for s in sources_spec],
                                tau=[float(v) for v in tau], ref_pixel=[int(v) for v in noise['ref_pixel']],
                                vbica_plan=vbica_plan, duplicate_of=duplicate_of,
                                convention='snapshot: each date = the source at its current position and amplitude',
                                **(catalogue_extra or {})))
    write_truth(truth_path, scenario_id, ['asc'], noise['dates'], truth_sources, ref_date=noise['ref_date'],
                noise=noise_info, notes=extra_notes, extra=extra)

    # Built-in round-trip checks (the independent QA is a separate script)
    with np.load(npz_path) as handle:
        back_obs_mm = handle['los_asc_m'].astype(np.float64) * 1e3
        back_clean_mm = handle['clean_los_asc_m'].astype(np.float64) * 1e3
    assert np.allclose(back_obs_mm, obs_mm, atol=1e-3), 'obs round trip'
    assert np.allclose(back_clean_mm, clean_mm, atol=1e-3), 'clean round trip'
    assert np.all(np.abs(back_clean_mm[:, noise['ref_pixel'][0], noise['ref_pixel'][1]]) < 1e-6), 'reference pixel'
    for source in truth_sources:
        assert abs(max(source['peak_los_mm']) / peak_mm - 1.0) < 1e-9, 'peak normalisation'

    models = sorted({s['model'] for s in sources_spec})
    add_scenario(dict(scenario_id=scenario_id, kind='synthetic', family=f'{family}_{behaviour}', models='+'.join(models),
                      n_sources=len(sources_spec), tracks='asc', split='test',
                      scenario_path=os.path.relpath(npz_path, REPO_ROOT), truth_path=os.path.relpath(truth_path, REPO_ROOT),
                      ref_date=noise['ref_date'],
                      notes=f"layout {layout}; noise {noise_info['set']}; SNR {'inf' if snr is None else f'{snr:g}'}; "
                            f"vbica {vbica_plan}" + (f'; duplicate_of {duplicate_of}' if duplicate_of else '')),
                 path=manifest_path)
    return dict(scenario_id=scenario_id, family=family, behaviour=behaviour, layout=layout, noise_set=noise_info['set'],
                snr=None if snr is None else float(snr), n_sources=len(sources_spec), models='+'.join(models),
                vbica_plan=vbica_plan, noise_rms_mm=float(noise_rms_mm), scale=float(scale), **(catalogue_extra or {}))


# --- COMSOL (family D) -------------------------------------------------------------------------------------------------
def write_comsol(out_dir, topo, index, maps, truth_rows, noise_e1, manifest_path):
    """Noise-free COMSOL time series: field(date) = final field x tau (linear growth), on the native 201 x 201 grid."""
    cid = int(maps['cid'][index])
    scenario_id = f'D_comsol_cid{cid}_{topo}'
    tau = noise_e1['tau']
    final_m = maps['los_asc_m'][index].astype(np.float64)
    if not np.all(np.isfinite(final_m)):
        raise ValueError(f'{scenario_id}: non-finite COMSOL field')
    cube_m = final_m[None] * tau[:, None, None]
    # COMSOL maps are row 0 = SOUTH (y increasing); keep the native axes (the npz schema stores the axes explicitly).
    npz_path = os.path.join(out_dir, f'{scenario_id}.npz')
    truth_path = os.path.join(out_dir, f'{scenario_id}_truth.json')
    write_scenario(npz_path, maps['x_m'], maps['y_m'], {'asc': cube_m}, float(maps['incidence_deg']),
                   {'asc': float(maps['heading_asc_deg'])}, noise_e1['dates'], clean_los_m_by_track={'asc': cube_m},
                   ref_date=noise_e1['ref_date'], ref_pixel=(-1, -1))
    row = truth_rows[(cid, topo)]
    reference_info = dict(cid=cid, topo=topo, kind=row['kind'], axis_xy_m=[0.0, 0.0],
                          z_centroid_m=float(row['z_centroid_m']), z_top_m=float(row['z_top_m']),
                          z_bot_m=float(row['z_bot_m']), width_max_m=float(row['width_max_m']),
                          dV_cavity_m3_final=float(row['dV_cavity_m3']),
                          dV_cavity_m3_per_date=[float(row['dV_cavity_m3']) * float(v) for v in tau],
                          w_max_m_final=float(row['w_max_m']),
                          peak_los_mm_final=float(1e3 * np.abs(final_m).max()))
    extra = dict(catalogue=dict(version='phase4_v2', family='D', behaviour=f'comsol_{topo}', layout='native',
                                profiles=['linear'], tau=[float(v) for v in tau], ref_pixel=[-1, -1],
                                vbica_plan='skip_rank1', fit_models=['mogi'], fit_n_sources=1),
                 comsol_reference=reference_info)
    write_truth(truth_path, scenario_id, ['asc'], noise_e1['dates'], [], ref_date=noise_e1['ref_date'],
                noise=dict(set='none', rms_mm=0.0, snr_target=None),
                notes='COMSOL non-analytic source: NO analytic truth params (sources = []); score against '
                      'comsol_reference (axis at 0,0; centroid depth; cavity dV). Methods fit K = 1 Mogi.',
                extra=extra)
    add_scenario(dict(scenario_id=scenario_id, kind='synthetic', family=f'D_comsol_{topo}', models='mogi',
                      n_sources=1, tracks='asc', split='test', scenario_path=os.path.relpath(npz_path, REPO_ROOT),
                      truth_path=os.path.relpath(truth_path, REPO_ROOT), ref_date=noise_e1['ref_date'],
                      notes='COMSOL noise-free; fit K=1 Mogi; vbica skip_rank1'), path=manifest_path)
    return dict(scenario_id=scenario_id, family='D', behaviour=f'comsol_{topo}', layout='native', noise_set='none',
                snr=None, n_sources=1, models='mogi', vbica_plan='skip_rank1', noise_rms_mm=0.0, scale=0.0)


def write_b_nonoise(out_dir, behaviour, sources, noises, geometry, sigma_ref_mm, bounds, manifest_path):
    """Noise-free fixed-layout copy of a multi-source behaviour (dates / reference pixel of E1)."""
    scenario_id = f'B_{behaviour}_G_nonoise'
    row = write_one(out_dir, scenario_id, 'B', behaviour, 'G', sources, noises['E1'], None, geometry, sigma_ref_mm,
                    bounds, manifest_path, vbica_plan='run_S_and_T_Ncapped',
                    extra_notes='noise-free; dates and reference pixel of E1; sources differ in time -> vbICA S + T')
    print(f'  wrote {scenario_id}')
    return row


def append_b_nonoise(out_dir, manifest_path, layouts, noises, geometry, sigma_ref_mm, bounds):
    """Append the B_NONOISE scenes to an existing catalogue without touching any other scenario."""
    import shutil
    index_path = os.path.join(out_dir, 'catalogue_index.json')
    for path in (index_path, manifest_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with open(index_path) as handle:
        catalogue = json.load(handle)
    existing = {r['scenario_id'] for r in catalogue['scenarios']}
    backup = index_path + '.bak'
    if os.path.exists(backup):
        raise FileExistsError(f'{backup} exists; refusing to overwrite the backup')
    shutil.copy2(index_path, backup)
    print(f'[3/3] Appending {len(B_NONOISE)} noise-free multi-source scenes (index backup {backup})...')
    for behaviour in B_NONOISE:
        if f'B_{behaviour}_G_nonoise' in existing:
            raise ValueError(f'B_{behaviour}_G_nonoise already in the catalogue')
        catalogue['scenarios'].append(write_b_nonoise(out_dir, behaviour, layouts[('B', behaviour)]['G'], noises,
                                                      geometry, sigma_ref_mm, bounds, manifest_path))
    catalogue['b_nonoise'] = B_NONOISE
    catalogue['appended'] = datetime.now().isoformat(timespec='seconds')
    with open(index_path, 'w') as handle:
        json.dump(catalogue, handle, indent=1)
    print(f"Done. {len(catalogue['scenarios'])} scenarios in {index_path}")


def separation_pair(behaviour, separation_m, centre_m, angle_rad, depths_m, move_angle_rad):
    """Two Mogi sources separated by separation_m (horizontal) along direction angle_rad, centred at centre_m, at
    depths_m; profiles from the family-B behaviour of the same name. Moving: source 1 moves 4 km in direction
    move_angle_rad (absolute) and shallows 2 km."""
    profiles = [source['profile'] for source in BEHAVIOURS['B'][behaviour]]
    unit = np.array([np.cos(angle_rad), np.sin(angle_rad)])
    p1 = np.asarray(centre_m, dtype=float) - unit * separation_m / 2.0
    p2 = np.asarray(centre_m, dtype=float) + unit * separation_m / 2.0
    move = {}
    if behaviour == 'b2_moving':
        end = p1 + 4000.0 * np.array([np.cos(move_angle_rad), np.sin(move_angle_rad)])
        move = dict(xcen=(float(p1[0]), float(end[0])), ycen=(float(p1[1]), float(end[1])),
                    d=(float(depths_m[0]), float(depths_m[0]) - 2000.0))
    return [mogi(float(p1[0]), float(p1[1]), float(depths_m[0]), profiles[0], move=move),
            mogi(float(p2[0]), float(p2[1]), float(depths_m[1]), profiles[1])]


def min_separation_ok(sources, separation_m, tau):
    """The pair never comes closer than max(E_MIN_SEP_KM, d / 2) on any date (moving source)."""
    xy = [params_per_date(source, tau, 1.0)[:, :2] for source in sources]
    closest_m = np.hypot(*(xy[0] - xy[1]).T).min()
    return closest_m >= max(E_MIN_SEP_KM * 1e3, separation_m / 2.0) - 1e-6


def fixed_separation_pair(behaviour, separation_km):
    """The fixed layout of one separation: own orientation and depths; moving 60 deg off 'away from source 2'."""
    angle = np.deg2rad(E_FIXED_ORIENTATION_DEG[separation_km])
    away = angle + np.pi                                  # source 1 sits at -unit: away from source 2 = angle + pi
    return separation_pair(behaviour, separation_km * 1e3, (0.0, 0.0), angle, E_FIXED_DEPTHS_M[separation_km],
                           away + np.deg2rad(E_FIXED_MOVE_OFFSET_DEG[separation_km]))


def draw_separation_layout(behaviour, separation_m, rng, tau, geometry, ref_pixels, max_tries=50000):
    """Random centre (+-E_CENTRE_KM), orientation, depths (E_DEPTH_RANGE_KM each) and move direction for one
    (behaviour, separation); same rules as the A/B draws except the separation range, plus the closest-approach rule."""
    for tries in range(1, max_tries + 1):
        centre = rng.uniform(-E_CENTRE_KM, E_CENTRE_KM, size=2) * 1e3
        angle = float(rng.uniform(0.0, 2 * np.pi))
        depths = rng.uniform(*E_DEPTH_RANGE_KM, size=2) * 1e3
        move_angle = float(rng.uniform(0.0, 2 * np.pi))
        sources = separation_pair(behaviour, separation_m, centre, angle, depths, move_angle)
        if min_separation_ok(sources, separation_m, tau) and \
                layout_ok(sources, tau, geometry, ref_pixels, sep_range_km=None):
            return sources, tries, [float(v) for v in centre], angle
    raise RuntimeError(f'no valid separation layout for {behaviour} at {separation_m} m')


def write_family_e(out_dir, manifest_path, noises, geometry, sigma_ref_mm, bounds, ref_pixels, seed):
    """Family E (separation sweep). Returns the index rows."""
    rng = np.random.default_rng(seed + 5)
    tau_draw = np.linspace(0.0, 1.0, 31)[1:]
    rows = []
    for behaviour in E_BEHAVIOURS:
        for separation_km in E_SEPARATIONS_KM:
            tag = f'{behaviour}_sep{separation_km:g}km'
            extra = dict(separation_km=separation_km)
            fixed = fixed_separation_pair(behaviour, separation_km)
            fixed_problems = []
            if not min_separation_ok(fixed, separation_km * 1e3, tau_draw):
                fixed_problems.append('closest approach')
            for source in fixed:
                fixed_problems += margin_problems('mogi', params_per_date(source, tau_draw, 1.0), bounds['mogi'])
            if fixed_problems:
                raise ValueError(f'fixed layout {behaviour} at {separation_km} km: {fixed_problems}')
            for set_id in NOISE_SETS:
                rows.append(write_one(out_dir, f'E_{tag}_G_{set_id}', 'E', behaviour, 'G', fixed, noises[set_id],
                                      SNR_MAIN, geometry, sigma_ref_mm, bounds, manifest_path,
                                      extra_notes=f'separation {separation_km:g} km, fixed pair orientation '
                                                  f'{E_FIXED_ORIENTATION_DEG[separation_km]:g} deg',
                                      catalogue_extra=extra))
            for k in range(E_N_RANDOM):
                sources, tries, centre, angle = draw_separation_layout(behaviour, separation_km * 1e3, rng, tau_draw,
                                                                       geometry, ref_pixels)
                set_id = NOISE_SETS[k % len(NOISE_SETS)]
                rows.append(write_one(out_dir, f'E_{tag}_R{k + 1}_{set_id}', 'E', behaviour, f'R{k + 1}', sources,
                                      noises[set_id], SNR_MAIN, geometry, sigma_ref_mm, bounds, manifest_path,
                                      extra_notes=f'separation {separation_km:g} km, random draw {k + 1} (tries {tries}, '
                                                  f'centre {centre[0] / 1e3:.1f},{centre[1] / 1e3:.1f} km, '
                                                  f'orientation {np.degrees(angle):.0f} deg)',
                                      catalogue_extra=extra))
            plan = 'smode_only_N1' if behaviour == 'b2_static' else 'run_S_and_T_Ncapped'
            rows.append(write_one(out_dir, f'E_{tag}_G_nonoise', 'E', behaviour, 'G', fixed, noises['E1'], None,
                                  geometry, sigma_ref_mm, bounds, manifest_path, vbica_plan=plan,
                                  extra_notes=f'separation {separation_km:g} km, noise-free; dates / reference of E1',
                                  catalogue_extra=extra))
            print(f'  wrote E_{tag}: G x 3 + R x {E_N_RANDOM} + noise-free')
    return rows


def append_family_e(out_dir, manifest_path, noises, geometry, sigma_ref_mm, bounds, ref_pixels, seed):
    """Append family E to an existing catalogue without touching any other scenario (index backed up first)."""
    import shutil
    index_path = os.path.join(out_dir, 'catalogue_index.json')
    for path in (index_path, manifest_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with open(index_path) as handle:
        catalogue = json.load(handle)
    if any(r['family'] == 'E' for r in catalogue['scenarios']):
        raise ValueError('family E already in the catalogue')
    backup = index_path + '.before_family_E.bak'
    if os.path.exists(backup):
        raise FileExistsError(f'{backup} exists; refusing to overwrite the backup')
    shutil.copy2(index_path, backup)
    print(f'[3/3] Appending family E (separation sweep; index backup {backup})...')
    catalogue['scenarios'] += write_family_e(out_dir, manifest_path, noises, geometry, sigma_ref_mm, bounds,
                                             ref_pixels, seed)
    catalogue['family_E'] = dict(separations_km=E_SEPARATIONS_KM, behaviours=E_BEHAVIOURS, n_random=E_N_RANDOM,
                                 fixed_orientation_deg={str(k): v for k, v in E_FIXED_ORIENTATION_DEG.items()},
                                 fixed_depths_m={str(k): list(v) for k, v in E_FIXED_DEPTHS_M.items()},
                                 depth_range_km=list(E_DEPTH_RANGE_KM), centre_km=E_CENTRE_KM, min_sep_km=E_MIN_SEP_KM,
                                 fixed_move_offset_deg={str(k): v for k, v in E_FIXED_MOVE_OFFSET_DEG.items()},
                                 seed=seed + 5)
    with open(index_path, 'w') as handle:
        json.dump(catalogue, handle, indent=1)
    print(f"Done. {len(catalogue['scenarios'])} scenarios in {index_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('# Description:')[0] if __doc__ else None)
    parser.add_argument('--out', default='runs/scenarios/phase4_v3')
    parser.add_argument('--seed', type=int, default=20261124, help='random-layout seed (fixed in advance)')
    parser.add_argument('--only', default='A,B,C,D,E', help='comma list of families to generate')
    parser.add_argument('--dry-run', action='store_true', help='draw layouts and list scenarios, write nothing')
    parser.add_argument('--append-family-e', action='store_true',
                        help='write ONLY family E (separation sweep) into an EXISTING --out catalogue')
    parser.add_argument('--append-b-nonoise', action='store_true',
                        help='write ONLY the B_NONOISE scenes into an EXISTING --out catalogue (manifest + index '
                             'appended; the old index is kept as catalogue_index.json.bak); nothing else is touched')
    args = parser.parse_args()
    families = set(args.only.split(','))
    out_dir = os.path.join(REPO_ROOT, args.out) if not os.path.isabs(args.out) else args.out
    if os.path.exists(out_dir) and not (args.dry_run or args.append_b_nonoise or args.append_family_e):
        raise FileExistsError(f'{out_dir} exists; refusing to overwrite (choose a new --out)')
    manifest_path = os.path.join(out_dir, 'manifest.csv')
    t_start = time.time()

    print('[1/5] Loading geometry, noise sets and prior boxes...')
    geometry = load_geometry()
    print(f"  grid {len(geometry['y_m'])} x {len(geometry['x_m'])}, inc {geometry['inc_deg']:.2f} deg, "
          f"heading {geometry['heading_deg']:.2f} deg")
    sigma_ref_mm = json.load(open(f'{NOISE_DIR}/noise_summary.json'))['sigma_ref_mm']
    noises = {set_id: load_noise_set(set_id) for set_id in NOISE_SETS}
    for set_id, noise in noises.items():
        print(f"  {set_id}: {noise['noise_ref_mm'].shape}, ref date {noise['ref_date']}, ref pixel {noise['ref_pixel']}, "
              f"raw referenced RMS {noise['rms_mm']:.2f} mm -> scale {PEAK_RATIO * sigma_ref_mm / SNR_MAIN / noise['rms_mm']:.3f} at SNR 4")
    bounds = {model: prior_bounds_si(model, path) for model, path in PRIOR_FILES.items()}
    ref_pixels = [noise['ref_pixel'] for noise in noises.values()]
    tau_all = [noise['tau'] for noise in noises.values()]

    print(f'[2/5] Drawing random layouts ({N_RANDOM} independent draws per behaviour)...')
    rng = np.random.default_rng(args.seed)
    layouts = {}
    for family in ('A', 'B'):
        for behaviour, g_sources in BEHAVIOURS[family].items():
            # Check the G layout against the same rules (report only: G is fixed by design)
            g_leak = max(ref_leak(s, tau_all[0], geometry, ref_pixels) for s in g_sources)
            draws = [draw_random_layout(g_sources, rng, np.linspace(0.0, 1.0, 31)[1:], geometry, ref_pixels)
                     for _ in range(N_RANDOM)]
            layouts[(family, behaviour)] = dict(G=g_sources, R=[d[0] for d in draws], tries=[d[1] for d in draws],
                                                g_leak=g_leak)
            first = draws[0][0]
            summary = '; '.join(f"{s['model']} x {s['static'][XY_NAMES[s['model']][0]] / 1e3:+.1f} "
                                f"y {s['static'][XY_NAMES[s['model']][1]] / 1e3:+.1f} "
                                f"z {s['static'][DEPTH_NAME[s['model']]] / 1e3:.1f} km"
                                + (f" strike {s['static']['strike']:.0f}" if s['model'] == 'okada' else '')
                                for s in first)
            print(f'  {family}-{behaviour}: tries {[d[1] for d in draws]}; R1 [{summary}]; G ref leak {g_leak:.3f}')
    if args.append_b_nonoise:
        append_b_nonoise(out_dir, manifest_path, layouts, noises, geometry, sigma_ref_mm, bounds)
        return
    if args.append_family_e:
        append_family_e(out_dir, manifest_path, noises, geometry, sigma_ref_mm, bounds, ref_pixels, args.seed)
        return
    if args.dry_run:
        print('Dry run: nothing written.')
        return
    os.makedirs(out_dir)
    index_rows = []

    print(f'[3/5] Families A and B (G x E1/E2/E3 + R1..R{N_RANDOM} each with its own draw, SNR 4)...')
    for family in ('A', 'B'):
        if family not in families:
            continue
        for behaviour in BEHAVIOURS[family]:
            entry = layouts[(family, behaviour)]
            jobs = [('G', entry['G'], set_id, '') for set_id in NOISE_SETS]
            jobs += [(f'R{k + 1}', entry['R'][k], NOISE_SETS[k % len(NOISE_SETS)],
                      f"random draw {k + 1} (tries {entry['tries'][k]})") for k in range(N_RANDOM)]
            for layout, sources, set_id, note in jobs:
                scenario_id = f'{family}_{behaviour}_{layout}_{set_id}'
                index_rows.append(write_one(out_dir, scenario_id, family, behaviour, layout, sources, noises[set_id],
                                            SNR_MAIN, geometry, sigma_ref_mm, bounds, manifest_path, extra_notes=note))
            print(f'  wrote {family}_{behaviour}: G x 3 + R x {N_RANDOM}')
            if family == 'B' and behaviour in B_NONOISE:
                index_rows.append(write_b_nonoise(out_dir, behaviour, entry['G'], noises, geometry, sigma_ref_mm,
                                                  bounds, manifest_path))

    print('[4/5] Family C (SNR ladder on the G layouts)...')
    if 'C' in families:
        for base_family, behaviour in LADDER_BASES:
            sources = layouts[(base_family, behaviour)]['G']
            n_sources = len(sources)
            for snr in SNR_LADDER:
                for set_id in NOISE_SETS:
                    scenario_id = f"C_{behaviour}_G_snr{str(snr).replace('.', 'p')}_{set_id}"
                    index_rows.append(write_one(out_dir, scenario_id, 'C', behaviour, 'G', sources, noises[set_id],
                                                snr, geometry, sigma_ref_mm, bounds, manifest_path))
                    print(f'  wrote {scenario_id}')
            # Noise-free: K = 1 single static field x one profile -> vbICA skipped; K = 2 static -> S-mode with N = 1
            plan = 'smode_only_N1' if n_sources > 1 else 'skip_rank1'
            scenario_id = f'C_{behaviour}_G_nonoise'
            index_rows.append(write_one(out_dir, scenario_id, 'C', behaviour, 'G', sources, noises['E1'], None,
                                        geometry, sigma_ref_mm, bounds, manifest_path, vbica_plan=plan,
                                        extra_notes='noise-free; dates and reference pixel of E1'))
            print(f'  wrote {scenario_id}  (vbica {plan}; SNR 4 rows = {base_family}_{behaviour}_G_E1/E2/E3)')

    print('[5/5] Family D (COMSOL, noise-free, all chambers)...')
    if 'D' in families:
        import csv
        truth_rows = {}
        with open(COMSOL_TRUTH_CSV) as handle:
            for row in csv.DictReader(handle):
                truth_rows[(int(row['cid']), row['surface'])] = row
        for topo, path in COMSOL_MAPS.items():
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            with np.load(path) as handle:
                maps = {key: handle[key] for key in handle.files}
            print(f"  {topo}: {maps['los_asc_m'].shape} {maps['los_asc_m'].dtype}")
            for index in range(len(maps['cid'])):
                index_rows.append(write_comsol(out_dir, topo, index, maps, truth_rows, noises['E1'], manifest_path))
            print(f"  wrote {len(maps['cid'])} {topo} scenarios")

    if 'E' in families:
        print('[5b] Family E (separation sweep)...')
        index_rows += write_family_e(out_dir, manifest_path, noises, geometry, sigma_ref_mm, bounds, ref_pixels,
                                     args.seed)

    with open(os.path.join(out_dir, 'catalogue_index.json'), 'w') as handle:
        json.dump(dict(version=os.path.basename(os.path.normpath(out_dir)), ref_pixel_override={k: list(v) for k, v in REF_PIXEL_OVERRIDE.items()}, n_random=N_RANDOM, b_nonoise=B_NONOISE, seed=args.seed, sigma_ref_mm=sigma_ref_mm, peak_ratio=PEAK_RATIO,
                       snr_main=SNR_MAIN, snr_ladder=SNR_LADDER, noise_sets=NOISE_SETS,
                       draw_rules=dict(R_XY_KM=R_XY_KM, R_XY_LIMIT_KM=R_XY_LIMIT_KM, R_DEPTH_KM=R_DEPTH_KM,
                                       R_SEP_KM=R_SEP_KM, REF_LEAK_MAX=REF_LEAK_MAX, OKADA_TOP_MIN_M=OKADA_TOP_MIN_M,
                                       BOX_MARGIN_FRAC=BOX_MARGIN_FRAC),
                       created=datetime.now().isoformat(timespec='seconds'), scenarios=index_rows), handle, indent=1)
    counts = {}
    for row in index_rows:
        counts[row['family']] = counts.get(row['family'], 0) + 1
    print(f'  counts per family: {counts}  (total {len(index_rows)})  in {time.time() - t_start:.1f}s')
    print(f'Done. Output saved to {out_dir}')


if __name__ == '__main__':
    main()
