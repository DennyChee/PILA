#!/usr/bin/env python
# Usage:       python generate_flux_classical_jobs.py [--exported exported_flux]
#                  [--out-dir classic_out_flux] [--pbs-dir jobs/flux_classical] [--chunks 3]
# Description: One PBS job per (cube, chunk) for the classical SA + Bayesian MCMC Mogi
#              inversion of the per-date flux-scenario exports (export_flux_points.py), using
#              the SAME MATLAB runner and settings as the COMSOL benchmark
#              (classical_comsol/run_comsol_group.m: NBay 1e4, seed 1, SA from box centre).
#              25 cubes x --chunks jobs. Writes submit_flux_classical.sh (records job ids,
#              refuses to double-submit). GENERATES ONLY -- review, then run the helper.
# Date:        2026-12-09
#
# Resource notes: COMSOL pilot ~200 s per 40401-pt scene (4 threads) -> ~80 s per 16384-pt
# flux scene; 75 dates per cube / 3 chunks = 25 scenes ~35 min per job; 3 h walltime = >5x.
# Scientific notes: each date is fitted on its own (no temporal information). Likelihood
# sigma = std(LOS) inside iclassic_insar, so MCMC intervals are not noise-calibrated;
# compare point estimates (posterior medians) with PILA.

import argparse
import glob
import os

from generate_comsol_classical_jobs import PBS_TEMPLATE

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WALLTIME = '03:00:00'


def main():
    parser = argparse.ArgumentParser(description='Write PBS jobs for flux-scenario classical inversions')
    parser.add_argument('--exported', default='exported_flux')
    parser.add_argument('--out-dir', default='classic_out_flux')
    parser.add_argument('--pbs-dir', default='jobs/flux_classical')
    parser.add_argument('--log-dir', default='logs/flux_classical')
    parser.add_argument('--chunks', type=int, default=3, help='parallel jobs per cube')
    args = parser.parse_args()

    print(f"[1/2] Writing jobs to {args.pbs_dir} ({args.chunks} chunks per cube) ...")
    cube_dirs = sorted(path for path in glob.glob(os.path.join(CURRENT_DIR, args.exported, 'marapi_mogi_flux_*'))
                       if os.path.isdir(path))
    if len(cube_dirs) != 25:
        raise RuntimeError(f"expected 25 cube export dirs, found {len(cube_dirs)}; run export_flux_points.py")
    submit_rel = os.path.join(args.pbs_dir, 'submit_flux_classical.sh')
    if os.path.exists(submit_rel):
        raise FileExistsError(f"{submit_rel} exists; refusing to regenerate")
    os.makedirs(args.pbs_dir, exist_ok=True)
    os.makedirs(os.path.join(CURRENT_DIR, args.log_dir), exist_ok=True)
    job_paths = []
    for cube_dir in cube_dirs:
        cube = os.path.basename(cube_dir)
        group_glob = f'{cube}_e*'                       # this cube's dates only
        n_scenes = len(glob.glob(os.path.join(cube_dir, group_glob + '.mat')))
        if n_scenes != 75:
            raise RuntimeError(f"{cube}: expected 75 date exports, found {n_scenes}")
        glob_tag = group_glob.replace('*', '').replace('_', '')   # same rule as run_comsol_group.m
        short = cube.replace('marapi_mogi_flux_', '')
        for chunk in range(1, args.chunks + 1):
            job_name = f'clf_{short}_{chunk}'
            job_path = os.path.join(args.pbs_dir, f'{job_name}.pbs')
            if os.path.exists(job_path):
                raise FileExistsError(job_path)
            text = PBS_TEMPLATE.format(
                surface=short, track='desc', chunk=chunk, n_chunks=args.chunks,
                job_name=job_name, walltime=WALLTIME, repo=CURRENT_DIR,
                log_path=os.path.join(CURRENT_DIR, args.log_dir, f'{job_name}.log'),
                export_dir=cube_dir, out_dir=os.path.join(CURRENT_DIR, args.out_dir, cube),
                group_glob=group_glob, glob_tag=glob_tag)
            text = text.replace('COMSOL wk6', 'flux scenario').replace(
                'generate_comsol_classical_jobs.py', 'generate_flux_classical_jobs.py')
            with open(job_path, 'w') as job_handle:
                job_handle.write(text)
            job_paths.append(job_path)
    ids_rel = os.path.join(args.pbs_dir, 'submitted_job_ids.txt')
    with open(submit_rel, 'w') as submit_handle:
        submit_handle.write('#!/bin/bash\n# Usage: bash ' + submit_rel + '  (run from the repo root)\n'
                            f'# Description: submit {len(job_paths)} flux-scenario classical SA+MCMC jobs\n'
                            '# Date:        2026-12-09\nset -e\n'
                            f'IDS="{ids_rel}"\n'
                            'if [ -e "$IDS" ]; then echo "Already submitted ($IDS exists)" >&2; exit 1; fi\n'
                            + ''.join(f'JID=$(qsub "{path}") || {{ echo "qsub FAILED: {path}" >&2; exit 1; }}\n'
                                      f'echo "$JID {path}" | tee -a "$IDS"\n' for path in job_paths))
    print(f"  wrote {len(job_paths)} jobs ({len(cube_dirs)} cubes x {args.chunks})")
    print(f"[2/2] Not submitted. Submit with: bash {submit_rel}")
    print(f"Done. Jobs in {args.pbs_dir}/")


if __name__ == '__main__':
    main()
