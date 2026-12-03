#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python tests/integration/test_vbica_centering_offset.py \
#                  [--scenarios A_mogi_linear_static_G_E1 A_okada_linear_static_G_E1] [--n-starts 8] \
#                  [--out runs/_tests/vbica_centering_offset]
# Description: Level-1 MECHANISM test for the vbICA offset question (no vbICA, no MCMC). vbICA removes each
#              date's spatial mean before decomposing and never adds it back to the IC fields. Here we build the
#              clean, UNREFERENCED truth LOS field, remove its per-date spatial mean (= vbICA centring) and invert it
#              four ways with bounded least squares from random starts inside the PILA prior box (never truth):
#                0 control      : uncentred field,  plain model,               no offset
#                1 none         : centred field,    plain model,               no offset   (current Phase 4 rule)
#                2 free_offset  : centred field,    plain model + 1 constant,  per date
#                3 mean_removed : centred field,    model - spatial mean(model), no extra parameter
#              Expected if the reasoning is right: 0, 2, 3 recover truth; 1 is biased (dV / depth).
#              Noise-free on purpose: any error left is model/centring bias, not noise.
# Date:        2026-11-26
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)
from methods.priors import prior_bounds_si  # noqa: E402
from scenarios.schema import PARAM_NAMES, read_truth, source_los_m  # noqa: E402

PRIOR_FILES = {'mogi': 'configs/mogi_paras_symdV.json', 'sun69': 'configs/sierranegra_sun69_paras_symdV.json',
               'okada': 'configs/okada_dike_paras.json'}        # same boxes the generator and methods use
ARMS = ('control', 'none', 'free_offset', 'mean_removed')


def forward_mm(model, params_si, grid):
    """LOS field (mm, + toward satellite) of one source on the scenario grid, flattened [H*W]."""
    return source_los_m(model, params_si, grid['x_m'], grid['y_m'], grid['inc_deg'], grid['heading_deg']).ravel() * 1e3


def invert(model, data_mm, grid, bounds_si, arm, n_starts, rng):
    """
    Best-of-n bounded least-squares fit of one source (+ optional constant) to one date.

    Inputs:  data_mm [H*W] mm; bounds_si [2, P]; arm in ARMS; rng numpy Generator (random starts in the box).
    Output:  (best params_si [P], offset_mm, rms_mm).
    """
    lower, upper = bounds_si
    span = upper - lower
    fit_offset = arm == 'free_offset'
    offset_span_mm = 50.0                                       # +-50 mm constant: generous vs the 7-14 mm seen

    def residual(u):
        params = lower + u[:len(lower)] * span                  # optimise in the unit box so all params scale alike
        model_mm = forward_mm(model, params, grid)
        if arm == 'mean_removed':
            model_mm = model_mm - model_mm.mean()               # match vbICA centring exactly, no free parameter
        if fit_offset:
            model_mm = model_mm + (u[-1] - 0.5) * 2 * offset_span_mm
        return model_mm - data_mm

    n_par = len(lower) + (1 if fit_offset else 0)
    best = None
    for _ in range(n_starts):
        start = rng.uniform(0.05, 0.95, n_par)                  # random start strictly inside the box (no truth)
        result = least_squares(residual, start, bounds=(np.zeros(n_par), np.ones(n_par)), x_scale=1.0,
                               xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=3000)
        if best is None or result.cost < best.cost:
            best = result
    params = lower + best.x[:len(lower)] * span
    offset_mm = (best.x[-1] - 0.5) * 2 * offset_span_mm if fit_offset else 0.0
    rms_mm = float(np.sqrt(np.mean(best.fun ** 2)))
    return params, offset_mm, rms_mm


def main():
    parser = argparse.ArgumentParser(description='vbICA centring vs offset mechanism test (noise-free)')
    parser.add_argument('--scenarios', nargs='+', default=['A_mogi_linear_static_G_E1', 'A_okada_linear_static_G_E1'])
    parser.add_argument('--scenario-dir', default='runs/scenarios/phase4_v3')
    parser.add_argument('--date-index', type=int, nargs='+', default=[4, 14, 29], help='dates to invert (0-based)')
    parser.add_argument('--n-starts', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', default='runs/_tests/vbica_centering_offset')
    args = parser.parse_args()
    out_dir = os.path.join(REPO_ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    for scenario_id in args.scenarios:
        # --- Load grid + truth (truth only builds the test field and scores; it never seeds the fit) ---
        npz_path = os.path.join(REPO_ROOT, args.scenario_dir, f'{scenario_id}.npz')
        truth_path = npz_path.replace('.npz', '_truth.json')
        for path in (npz_path, truth_path):
            if not os.path.exists(path):
                raise FileNotFoundError(path)
        print(f"[1/3] {scenario_id}: loading grid + truth ...")
        with np.load(npz_path, allow_pickle=True) as scene:
            grid = dict(x_m=scene['x_m'], y_m=scene['y_m'], inc_deg=scene['incidence_deg'],
                        heading_deg=float(scene['heading_asc_deg']))
        truth = read_truth(truth_path)
        if len(truth['sources']) != 1:
            raise ValueError(f'{scenario_id}: test expects K=1, got {len(truth["sources"])}')
        source = truth['sources'][0]
        model = source['model']
        names = PARAM_NAMES[model]
        bounds_si = prior_bounds_si(model, PRIOR_FILES[model])
        print(f"  model={model}, grid {grid['y_m'].size}x{grid['x_m'].size}, dates tested {args.date_index}")

        for date_index in args.date_index:
            true_params = np.array(source['params'][date_index], float)
            raw_mm = forward_mm(model, true_params, grid)              # clean, UNREFERENCED field
            mean_mm = raw_mm.mean()                                    # what vbICA centring removes
            centred_mm = raw_mm - mean_mm
            print(f"[2/3] date {date_index}: peak {np.abs(raw_mm).max():.1f} mm, removed spatial mean {mean_mm:+.2f} mm")
            for arm in ARMS:
                t0 = time.time()
                data_mm = raw_mm if arm == 'control' else centred_mm
                rng = np.random.default_rng(args.seed + date_index)    # same starts for every arm
                params, offset_mm, rms_mm = invert(model, data_mm, grid, bounds_si, arm, args.n_starts, rng)
                row = dict(scenario_id=scenario_id, model=model, date_index=date_index, arm=arm,
                           removed_mean_mm=float(mean_mm), peak_mm=float(np.abs(raw_mm).max()),
                           rms_mm=rms_mm, offset_mm=float(offset_mm), seconds=time.time() - t0)
                for name, value, true_value in zip(names, params, true_params):
                    row[f'{name}_fit'], row[f'{name}_true'] = float(value), float(true_value)
                amp = {'mogi': 'dV', 'sun69': 'dV', 'okada': 'opening'}[model]
                depth = {'mogi': 'd', 'sun69': 'depth', 'okada': 'depth'}[model]
                row['amp_err_pct'] = 100 * (row[f'{amp}_fit'] / row[f'{amp}_true'] - 1)
                row['depth_err_m'] = row[f'{depth}_fit'] - row[f'{depth}_true']
                xy = names[:2]
                row['loc_err_m'] = float(np.hypot(row[f'{xy[0]}_fit'] - row[f'{xy[0]}_true'],
                                                  row[f'{xy[1]}_fit'] - row[f'{xy[1]}_true']))
                rows.append(row)
                print(f"    {arm:13s} amp {row['amp_err_pct']:+7.2f} %  depth {row['depth_err_m']:+8.1f} m  "
                      f"loc {row['loc_err_m']:7.1f} m  offset {offset_mm:+6.2f} mm  rms {rms_mm:.3f} mm  "
                      f"({row['seconds']:.0f}s)")

    print("[3/3] Writing results ...")
    out_json = os.path.join(out_dir, 'results.json')
    with open(out_json, 'w') as handle:
        json.dump(rows, handle, indent=1)
    print(f"Done. Output saved to {out_json}")


if __name__ == '__main__':
    main()
