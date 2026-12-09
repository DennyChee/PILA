#!/usr/bin/env python
# Usage:       python synthetic/make_flux_scenario_specs.py [--overwrite]
#              python synthetic/make_flux_scenario_specs.py --noise-multipliers 0.5 2 4
#                (SNR sweep: noisy specs only, for the 4 scenarios AND the original
#                 'irregular' cube, noise scale = multiplier x 0.7238; suffix _n<m>x)
# Description: Write the spec JSONs for the four extra magma-flux scenarios (clean + noisy
#              each) used in the 3-way temporal-term comparison (original PILA / dV curvature
#              / dV flux band) plus classical MCMC. Every scenario reuses the original flux
#              cube's base scene, irregular 76-date calendar and the SAME Marapi noise
#              realisation at the SAME absolute scale, so scenarios differ only in signal.
# Date:        2026-12-09
#
# Scenarios (Mogi, chamber volume rates in m^3/yr; 1 yr = 365.25 d):
#   acceldecay : rate ramps 0 -> 9e7 over days 0-400 (accelerating), then decays
#                exponentially (tau = 200 d) to the end. No pause, no sharp edges.
#   pulse      : steady 3e7 background all period PLUS a 36-day pulse at +3e8 (total 3.3e8,
#                ~7x the original plausible Q_max 4.5e7) over days 300-336, placed inside
#                the 6-day-spacing block so ~6 intervals sample it. Tests a band that is
#                too tight for a real, brief event.
#   deflation  : inflate 4e7 (days 0-500), withdraw -6e7 (500-700), re-inflate 2e7
#                (700-1038). Needs q_min < 0 in the band.
#   moving     : SAME flux history as the original cube (3e7, pause 600-850) but the source
#                migrates linearly in real time: xcen 2.0 -> 4.5 km, d 3.5 -> 2.5 km
#                (ycen fixed 3 km). Tests band x geometry-curvature interaction.
#                CAVEAT: this is the PILA single-source parametrisation, not a physical
#                volume history: the WHOLE cumulative dV sits at the CURRENT location, so
#                LOS keeps changing in the zero-flux pause (Mogi ~ dV/d^2; ~2x amplitude gain
#                from shallowing alone). Do not read pause-window LOS change as flux error.

import argparse
import copy
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC_DIR = os.path.join(PROJECT_ROOT, 'synthetic', 'specs')
TEMPLATE_SPEC = os.path.join(SPEC_DIR, 'marapi_mogi_flux_irregular.json')

# Absolute noise scale realised by the ORIGINAL noisy flux cube (13.0 dB at its last epoch;
# from synthetic/cubes/marapi_mogi_flux_irregular/*_truth.json noise.scale). Fixing the
# scale (not the target SNR) keeps the noise field identical across scenarios.
ORIGINAL_NOISE_SCALE = 0.7238224054496892

STATIC_GEOMETRY_M = {'xcen': 3000.0, 'ycen': 3000.0, 'd': 3000.0}

SCENARIOS = {
    'acceldecay': {
        'geometry': STATIC_GEOMETRY_M,
        'flux_segments': [
            {'start_day': 0, 'end_day': 400, 'q_m3_per_yr': 0.0, 'q_end_m3_per_yr': 9.0e7},
            {'start_day': 400, 'end_day': 1038, 'q_m3_per_yr': 9.0e7, 'decay_tau_days': 200.0},
        ],
    },
    'pulse': {
        'geometry': STATIC_GEOMETRY_M,
        'flux_segments': [
            {'start_day': 0, 'end_day': 1038, 'q_m3_per_yr': 3.0e7},
            {'start_day': 300, 'end_day': 336, 'q_m3_per_yr': 3.0e8},   # added on top
        ],
    },
    'deflation': {
        'geometry': STATIC_GEOMETRY_M,
        'flux_segments': [
            {'start_day': 0, 'end_day': 500, 'q_m3_per_yr': 4.0e7},
            {'start_day': 500, 'end_day': 700, 'q_m3_per_yr': -6.0e7},
            {'start_day': 700, 'end_day': 1038, 'q_m3_per_yr': 2.0e7},
        ],
    },
    'moving': {
        'geometry': {'xcen': 2000.0, 'ycen': 3000.0, 'd': 3500.0},
        'geometry_end': {'xcen': 4500.0, 'd': 2500.0},
        'flux_segments': [
            {'start_day': 0, 'end_day': 600, 'q_m3_per_yr': 3.0e7},
            {'start_day': 850, 'end_day': 1038, 'q_m3_per_yr': 3.0e7},
        ],
    },
}


def multiplier_tag(noise_multiplier):
    """Filename tag for a noise multiplier: 0.5 -> 'n0p5x', 2 -> 'n2x'."""
    return 'n' + f"{noise_multiplier:g}".replace('.', 'p') + 'x'


def build_spec(template, scenario_key, scenario, noisy, noise_multiplier=1.0):
    """
    Build one spec dict from the original flux template.

    Inputs : template (dict, original noisy spec), scenario_key (str), scenario (dict with
             geometry [m], optional geometry_end [m], flux_segments [m^3/yr]), noisy (bool),
             noise_multiplier (float; x ORIGINAL_NOISE_SCALE; != 1 adds a _n<m>x name suffix).
    Output : spec dict ready to json.dump.
    """
    spec = copy.deepcopy(template)
    spec['name'] = f"marapi_mogi_flux_{scenario_key}" + ('' if noisy else '_clean')
    if noisy and noise_multiplier != 1.0:
        spec['name'] += '_' + multiplier_tag(noise_multiplier)
    trajectory = spec['trajectory']
    trajectory['geometry'] = dict(scenario['geometry'])
    trajectory['flux_segments'] = copy.deepcopy(scenario['flux_segments'])
    trajectory.pop('geometry_end', None)
    if 'geometry_end' in scenario:
        trajectory['geometry_end'] = dict(scenario['geometry_end'])
    if noisy:
        # Fixed absolute scale (no target_snr_db) -> same noise as the original cube.
        spec['noise'] = {'type': 'marapi', 'components': ['combined'],
                         'reference_epoch0': True,
                         'scale': ORIGINAL_NOISE_SCALE * float(noise_multiplier)}
    else:
        spec['noise'] = {'type': 'none'}
    return spec


def main():
    parser = argparse.ArgumentParser(description="Write extra flux-scenario spec JSONs.")
    parser.add_argument('--overwrite', action='store_true', help='Replace existing spec files.')
    parser.add_argument('--noise-multipliers', type=float, nargs='+', default=None,
                        help='SNR-sweep mode: write ONLY noisy specs at these multiples of the '
                             'original noise scale, for all scenarios incl. the original cube.')
    args = parser.parse_args()

    print(f"[1/2] Loading template {TEMPLATE_SPEC}")
    if not os.path.exists(TEMPLATE_SPEC):
        raise FileNotFoundError(TEMPLATE_SPEC)
    with open(TEMPLATE_SPEC, 'r') as template_handle:
        template = json.load(template_handle)

    print("[2/2] Writing specs")
    if args.noise_multipliers:
        # The original cube re-expressed as a scenario (static 3/3/3 km, pause 600-850).
        original_scenario = {'geometry': dict(template['trajectory']['geometry']),
                             'flux_segments': copy.deepcopy(template['trajectory']['flux_segments'])}
        sweep_scenarios = dict(SCENARIOS, irregular=original_scenario)
        jobs = [(key, scen, True, m) for key, scen in sweep_scenarios.items()
                for m in args.noise_multipliers if m != 1.0]
    else:
        jobs = [(key, scen, noisy, 1.0) for key, scen in SCENARIOS.items() for noisy in (False, True)]
    for scenario_key, scenario, noisy, noise_multiplier in jobs:
        if True:
            spec = build_spec(template, scenario_key, scenario, noisy, noise_multiplier)
            out_path = os.path.join(SPEC_DIR, spec['name'] + '.json')
            if os.path.exists(out_path) and not args.overwrite:
                raise FileExistsError(f"{out_path} exists (use --overwrite)")
            with open(out_path, 'w') as out_handle:
                json.dump(spec, out_handle, indent=2)
            print(f"  wrote {out_path}")
    print(f"Done. Specs saved to {SPEC_DIR}")


if __name__ == '__main__':
    main()
