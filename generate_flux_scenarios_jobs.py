#!/usr/bin/env python3
# Usage:       python generate_flux_scenarios_jobs.py [--dry-run]
# Description: PILA jobs for the flux-scenario x SNR-sweep comparison (2026-12-09). Five
#              scenarios (irregular = original, acceldecay, pulse, deflation, moving) x five
#              noise levels (clean, noise x0.5 / x1 / x2 / x4 of the original 0.7238 scale)
#              x three seeds, for three PILA arms that differ ONLY in their temporal terms:
#                orig : original PILA, NO temporal terms (geometry curvature 0, dV-L1 0, no band)
#                curv : standard recipe (curvature 15000 on x, y, d AND dV + dV-L1(u) 300)
#                flux : geometry curvature 15000 + dV-L1(u) 300 + dV flux band, w = 1.5e7,
#                       band = configs/magma_flux/synthetic_flux_<scenario>_plausible.json
#              plus, for the pulse scenario only, the band is run twice:
#                flux = 'realistic' band (1.5x background, broken by the pulse)
#                fluxgen = 'generous' band (1.5x pulse peak, contains the pulse)
#              The classical SA + MCMC benchmark is generated separately
#              (export_flux_points.py + generate_flux_classical_jobs.py).
# Date:        2026-12-09
#
# Outputs (refuses to overwrite):
#   configs/synth/flux_scenarios/<cube>_<arm>_s<seed>.json
#   jobs/flux_scenarios/submit_<tag>.pbs + submit_flux_scenarios.sh
#   runs write to saved/flux_scenarios/<cube>/<arm>/seed<seed>/
#
# Scientific notes:
#   * Same template, PBS body (train -> u-space dump -> recovered-vs-truth figure) and
#     150 epochs as the earlier flux-band campaigns, so results are comparable.
#   * Bands are envelopes of 1.5x the design's extreme rates (same rule as the original
#     plausible band), never fitted to inversion output. The KL prior stays N(0, I).
#   * 'orig' differs from 'curv'/'flux' in MORE than the dV term (it also drops geometry
#     curvature and dV-L1): it is the paper-style PILA reference, per user decision.

import argparse
import json
import os

from generate_dv_flux_jobs import PBS_TEMPLATE, REPO_ROOT, SEEDS, TEMPLATE_CONFIG, set_cube_paths

FLUX_WEIGHT = 1.5e7       # picked by the stage-1 weight sweep (bracketed by 5e7-5e8)
SCENARIOS = ['irregular', 'acceldecay', 'pulse', 'deflation', 'moving']
NOISE_SUFFIXES = {'clean': '_clean', 'n0p5x': '_n0p5x', 'n1x': '', 'n2x': '_n2x', 'n4x': '_n4x'}
BAND_FILES = {
    'irregular': 'configs/magma_flux/synthetic_flux_irregular_plausible.json',
    'acceldecay': 'configs/magma_flux/synthetic_flux_acceldecay_plausible.json',
    'pulse': 'configs/magma_flux/synthetic_flux_pulse_realistic.json',
    'deflation': 'configs/magma_flux/synthetic_flux_deflation_plausible.json',
    'moving': 'configs/magma_flux/synthetic_flux_moving_plausible.json',
}
PULSE_GENEROUS_BAND = 'configs/magma_flux/synthetic_flux_pulse_generous.json'

CONFIG_DIR_REL = 'configs/synth/flux_scenarios'
JOBS_DIR_REL = 'jobs/flux_scenarios'
SAVE_ROOT = 'saved/flux_scenarios'


def arms_for(scenario):
    """Arm name -> (temporal-term recipe, flux file or None) for one scenario."""
    arms = {'orig': ('none', None), 'curv': ('curv', None), 'flux': ('flux', BAND_FILES[scenario])}
    if scenario == 'pulse':
        arms['fluxgen'] = ('flux', PULSE_GENEROUS_BAND)
    return arms


def build_config(template, cube, arm, recipe, flux_file, seed):
    """
    Clone the standard template for one (cube, arm, seed) cell.

    Inputs : template (dict), cube (str, dir under synthetic/cubes), arm (str), recipe
             ('none' | 'curv' | 'flux'), flux_file (repo-relative JSON or None), seed (int).
    Output : (config dict, name, save_dir).
    """
    cfg = json.loads(json.dumps(template))  # deep copy
    name = f"{cube}_{arm}_s{seed}"
    save_dir = f"{SAVE_ROOT}/{cube}/{arm}/seed{seed}"
    cfg['name'] = name
    cfg['seed'] = int(seed)
    set_cube_paths(cfg, os.path.join(REPO_ROOT, 'synthetic/cubes', cube, f'{cube}.h5'))
    cfg['trainer']['save_dir'] = save_dir
    phys = cfg['trainer']['phys_vae']
    if recipe == 'none':
        # Original PILA: every temporal / sparsity term off (KL + reconstruction only).
        phys['temporal_smoothness_weight'] = 0.0
        phys['temporal_smoothness_include_dv'] = False
        phys['dv_l1_weight'] = 0.0
        phys['dv_l2_weight'] = 0.0
        phys['dv_flux_penalty'] = {'enabled': False}
    elif recipe == 'curv':
        # Standard recipe untouched: curvature 15000 on x, y, d and dV; dV-L1(u) 300.
        phys['dv_flux_penalty'] = {'enabled': False}
    elif recipe == 'flux':
        # Band replaces dV curvature (trainer refuses both); geometry curvature + dV-L1 stay.
        phys['temporal_smoothness_include_dv'] = False
        phys['dv_flux_penalty'] = {'enabled': True, 'weight': FLUX_WEIGHT,
                                   'flux_file': flux_file, 'latent': 'mean'}
    else:
        raise ValueError(f"unknown recipe {recipe!r}")
    return cfg, name, save_dir


def main():
    parser = argparse.ArgumentParser(description='Generate PILA flux-scenario x SNR jobs.')
    parser.add_argument('--dry-run', action='store_true', help='Print without writing.')
    args = parser.parse_args()

    # --- [1/3] Template + inputs ---
    print(f"[1/3] Loading template: {TEMPLATE_CONFIG}")
    if not os.path.exists(TEMPLATE_CONFIG):
        raise FileNotFoundError(TEMPLATE_CONFIG)
    with open(TEMPLATE_CONFIG) as template_file:
        template = json.load(template_file)
    phys = template['trainer']['phys_vae']
    assert phys['temporal_smoothness_mode'] == 'curvature' and phys['temporal_smoothness_weight'] == 15000.0
    assert phys['temporal_smoothness_include_dv'] is True and phys['dv_l1_weight'] == 300.0
    assert phys['dv_l2_weight'] == 0.0 and phys['dv_penalty_space'] == 'u'
    assert template['data_loader']['type'] == 'InSARSeqh5DataLoader' and template['trainer']['epochs'] == 150
    for band_file in list(BAND_FILES.values()) + [PULSE_GENEROUS_BAND]:
        if not os.path.exists(os.path.join(REPO_ROOT, band_file)):
            raise FileNotFoundError(band_file)
    cells = []
    for scenario in SCENARIOS:
        for noise_label, suffix in NOISE_SUFFIXES.items():
            cube = f"marapi_mogi_flux_{scenario}{suffix}"
            if not os.path.exists(os.path.join(REPO_ROOT, 'synthetic/cubes', cube, f'{cube}.h5')):
                raise FileNotFoundError(cube)
            for arm, (recipe, flux_file) in arms_for(scenario).items():
                for seed in SEEDS:
                    cells.append((scenario, noise_label, cube, arm, recipe, flux_file, seed))

    # --- [2/3] Configs + PBS ---
    print(f"[2/3] Emitting {len(cells)} jobs ...")
    if not args.dry_run:
        os.makedirs(os.path.join(REPO_ROOT, CONFIG_DIR_REL), exist_ok=True)
        os.makedirs(os.path.join(REPO_ROOT, JOBS_DIR_REL), exist_ok=True)
    pbs_paths = []
    for scenario, noise_label, cube, arm, recipe, flux_file, seed in cells:
        cfg, name, save_dir = build_config(template, cube, arm, recipe, flux_file, seed)
        job_tag = f"fsc_{scenario}_{noise_label}_{arm}_s{seed}"
        config_rel = f"{CONFIG_DIR_REL}/{name}.json"
        pbs_rel = f"{JOBS_DIR_REL}/submit_{job_tag}.pbs"
        pbs_text = PBS_TEMPLATE.format(pbs_rel=pbs_rel, job_tag=job_tag, cube=cube, arm=arm,
                                       seed=seed, config_rel=config_rel, save_dir=save_dir)
        # Campaign-specific edits to the shared PBS body (runs take minutes, not hours).
        pbs_text = pbs_text.replace('# Date:        2026-12-01', '# Date:        2026-12-09')
        pbs_text = pbs_text.replace('dV flux-band test,', 'flux scenarios x SNR sweep,')
        pbs_text = pbs_text.replace('#PBS -l walltime=12:00:00', '#PBS -l walltime=02:00:00')
        pbs_text = pbs_text.replace('--label "dV flux band:', '--label "flux scenarios:')
        assert 'walltime=02:00:00' in pbs_text and 'flux scenarios x SNR sweep' in pbs_text
        for path in (config_rel, pbs_rel, save_dir):
            if os.path.exists(os.path.join(REPO_ROOT, path)) and not args.dry_run:
                raise FileExistsError(f"Refusing to overwrite {path}")
        if args.dry_run:
            print(f"  [dry-run] {job_tag}")
        else:
            with open(os.path.join(REPO_ROOT, config_rel), 'w') as config_file:
                json.dump(cfg, config_file, indent=2)
            with open(os.path.join(REPO_ROOT, pbs_rel), 'w') as pbs_file:
                pbs_file.write(pbs_text)
        pbs_paths.append(pbs_rel)

    # --- [3/3] Submit helper (records job ids, refuses to double-submit) ---
    submit_rel = f"{JOBS_DIR_REL}/submit_flux_scenarios.sh"
    ids_rel = f"{JOBS_DIR_REL}/submitted_job_ids.txt"
    submit_text = ("#!/bin/bash\n# Usage: bash " + submit_rel + "  (run from the repo root)\n"
                   f"# Description: submit the {len(pbs_paths)} PILA flux-scenario x SNR jobs; ids -> {ids_rel}\n"
                   "# Date:        2026-12-09\nset -e\n"
                   f'IDS="{ids_rel}"\n'
                   'if [ -e "$IDS" ]; then echo "Already submitted ($IDS exists); refusing to double-submit." >&2; exit 1; fi\n'
                   + ''.join(f'JID=$(qsub "{path}") || {{ echo "qsub FAILED: {path}" >&2; exit 1; }}\n'
                             f'echo "$JID {path}" | tee -a "$IDS"\n' for path in pbs_paths))
    if not args.dry_run:
        if os.path.exists(os.path.join(REPO_ROOT, submit_rel)):
            raise FileExistsError(submit_rel)
        with open(os.path.join(REPO_ROOT, submit_rel), 'w') as submit_file:
            submit_file.write(submit_text)
    print(f"[3/3] Done. {len(pbs_paths)} jobs. Submit with: bash {submit_rel}")


if __name__ == '__main__':
    main()
