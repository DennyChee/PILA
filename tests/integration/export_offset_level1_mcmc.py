#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python tests/integration/export_offset_level1_mcmc.py \
#                  --scenario A_mogi_linear_static_G_E1 [--dates 1 15 30] [--n-starts 4] [--n-bay 2000]
# Description: Level 1 of the vbICA offset test, re-done with the PRODUCTION inverter (iclassic_multi SA + MCMC)
#              so it has posteriors. Builds the exact, noise-free, UNREFERENCED truth LOS field of a K=1 scenario,
#              and writes three MCMC run directories (same format as methods/mcmc/export.py):
#                control : uncentred field,                    no offset
#                none    : field - per-date spatial mean (vbICA centring), no offset   (current Phase 4 rule)
#                fit     : field - per-date spatial mean,      free per-date offset
#              Then: matlab run_iclassic_perdate(<arm dir>) and rerun_with_chain(<arm dir>) for each arm.
#              Truth only builds the field; starts are random in the prior box (start_mode 'random').
# Date:        2026-11-26
import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
from methods.mcmc.export import write_perdate_mats  # noqa: E402
from methods.priors import prior_bounds_si  # noqa: E402
from scenarios.schema import los_unit_vectors, read_truth, source_los_m  # noqa: E402

PRIOR_FILES = {'mogi': 'configs/mogi_paras_symdV.json', 'sun69': 'configs/sierranegra_sun69_paras_symdV.json',
               'okada': 'configs/okada_dike_paras.json'}       # = generator + methods/pila/make_config.py
ARMS = {'control': (False, False), 'none': (True, False), 'fit': (True, True)}   # arm -> (centred, fit_offset)


def main():
    parser = argparse.ArgumentParser(description='Export level-1 offset test fields for iclassic_multi')
    parser.add_argument('--scenario', required=True)
    parser.add_argument('--scenario-dir', default='runs/scenarios/phase4_v3')
    parser.add_argument('--dates', type=int, nargs='+', default=[1, 15, 30], help='1-based dates to export')
    parser.add_argument('--n-starts', type=int, default=4)
    parser.add_argument('--n-bay', type=int, default=2000)
    parser.add_argument('--out', default='runs/_tests/vbica_offset_level1_mcmc')
    args = parser.parse_args()

    # --- Load grid + truth ---
    npz_path = os.path.join(args.scenario_dir, f'{args.scenario}.npz')
    truth_path = npz_path.replace('.npz', '_truth.json')
    for path in (npz_path, truth_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    print(f'[1/3] {args.scenario}: loading grid + truth ...')
    with np.load(npz_path, allow_pickle=True) as scene:
        x_m, y_m = scene['x_m'], scene['y_m']
        inc_deg, heading_deg = scene['incidence_deg'], float(scene['heading_asc_deg'])
    truth = read_truth(truth_path)
    if len(truth['sources']) != 1:
        raise ValueError('level 1 expects K = 1')
    source = truth['sources'][0]
    model = source['model']
    east_m, north_m = np.meshgrid(x_m, y_m)
    los_e, los_n, los_u = (np.broadcast_to(c, east_m.shape).ravel() for c in los_unit_vectors(inc_deg, heading_deg))
    dates = [truth['dates'][d - 1] for d in args.dates]
    raw_m = np.stack([source_los_m(model, np.array(source['params'][d - 1]), x_m, y_m, inc_deg, heading_deg).ravel()
                      for d in args.dates])                              # [T, N] metres, uncentred, noise-free
    print(f'  model {model}, dates {dates}, field {raw_m.shape}, removed means (mm) '
          f'{np.round(raw_m.mean(axis=1) * 1e3, 3).tolist()}')

    # --- One MCMC run directory per arm ---
    print('[2/3] Writing per-arm inputs ...')
    bounds_one = prior_bounds_si(model, PRIOR_FILES[model])
    for arm, (centred, fit_offset) in ARMS.items():
        run_dir = os.path.join(args.out, args.scenario, arm)
        if os.path.exists(os.path.join(run_dir, 'export.json')):
            raise FileExistsError(f'{run_dir} already exported')
        field_m = raw_m - raw_m.mean(axis=1, keepdims=True) if centred else raw_m
        files = write_perdate_mats(os.path.join(run_dir, 'inputs'), f'{args.scenario}_{arm}', dates,
                                   east_m.ravel(), north_m.ravel(), los_e, los_n, los_u, field_m, model, 1, bounds_one)
        with open(os.path.join(run_dir, 'export.json'), 'w') as handle:
            json.dump(dict(scenario_id=args.scenario, model=model, n_sources=1, fit_offset=fit_offset,
                           n_starts=args.n_starts, seeds=list(range(1, args.n_starts + 1)), n_bay=args.n_bay,
                           start_mode='random', noise_scale='data_std', prior_file=PRIOR_FILES[model],
                           level1_arm=arm, centred=centred, date_indices_1based=args.dates, dates=dates,
                           files=[os.path.relpath(f, run_dir) for f in files]), handle, indent=1)
        print(f'  {arm:8s} centred={centred!s:5s} offset={fit_offset!s:5s} -> {run_dir}')
    print('[3/3] Next: run_iclassic_perdate + rerun_with_chain on each arm directory.')
    print(f'Done. Output saved to {os.path.join(args.out, args.scenario)}')


if __name__ == '__main__':
    main()
