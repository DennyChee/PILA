#!/usr/bin/env python
# Usage:       python tests/integration/run_vbica_offset_level2.py --scenario t2_mogi_k1_moving_noisy \
#                  [--arms fit none] [--dates 1 2 ... 12] [--n-starts 4] [--n-bay 2000]
# Description: Level-2 test of the vbICA offset question through the REAL adapter chain. Re-uses the IC fields of
#              an existing test-matrix vbICA decomposition (copied, never modified), then for each arm runs
#              perepoch export (--offset fit|none) -> run_iclassic_perdate (MATLAB, per group) -> perepoch import,
#              and scores the fitted source against the per-date truth. Only the offset rule differs between arms
#              (same ICs, same grouping rule, same MCMC seeds/budget).
# Date:        2026-11-26
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
from methods.contract import read_method_output  # noqa: E402
from pila.paths import resolve_tokens  # noqa: E402
from scenarios.manifest import load_manifest, resolve_row  # noqa: E402
from scenarios.schema import AMPLITUDE_PARAM, DEPTH_PARAM, PARAM_NAMES, read_truth  # noqa: E402

MATLAB = os.environ.get('MATLAB_BIN', '/usr/local/MATLAB/R2023b/bin/matlab')
ENV = dict(os.environ, MKL_THREADING_LAYER='GNU', OMP_NUM_THREADS='1')
SOURCE_RUNS = 'runs/_test_matrix/20261123_135820/runs/vbica'      # decompositions from the 2026-11-23 matrix
MANIFEST = 'runs/_test_scenarios/manifest.csv'


def sh(cmd, log_path):
    """Run a command, append output to log_path, raise with the log tail on failure."""
    with open(log_path, 'a') as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        code = subprocess.run(cmd, cwd=REPO_ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0:
        with open(log_path) as log:
            raise RuntimeError(f"exit {code}: {' | '.join(log.read().splitlines()[-8:])}")


def main():
    parser = argparse.ArgumentParser(description='vbICA offset fit vs none through the real adapter chain')
    parser.add_argument('--scenario', required=True)
    parser.add_argument('--source-run', default='test', help='run name under the matrix vbica/<scenario>/ dir')
    parser.add_argument('--arms', nargs='+', default=['fit', 'none'])
    parser.add_argument('--dates', type=int, nargs='+', default=list(range(1, 13)), help='1-based date indices (test scenarios have 12 dates)')
    parser.add_argument('--n-starts', type=int, default=4)
    parser.add_argument('--n-bay', type=int, default=2000)
    parser.add_argument('--out', default='runs/_tests/vbica_offset_level2')
    args = parser.parse_args()
    mcmc_repo = resolve_tokens('${MCMC_REPO}')
    row = next(r for r in load_manifest(MANIFEST) if r['scenario_id'] == args.scenario)
    truth = read_truth(resolve_row(row)['truth_path'])
    src_dir = os.path.join(REPO_ROOT, SOURCE_RUNS, args.scenario, args.source_run)
    ic_files = glob.glob(os.path.join(src_dir, 'ic_fields_N*.mat'))
    if len(ic_files) != 1:
        raise FileNotFoundError(f"{src_dir}: expected one ic_fields_N*.mat, found {ic_files}")
    n_comp = int(os.path.basename(ic_files[0])[len('ic_fields_N'):-4])
    results = []

    for arm in args.arms:
        t0 = time.time()
        run_dir = os.path.abspath(os.path.join(args.out, args.scenario, arm))
        if os.path.exists(run_dir):
            raise FileExistsError(f"{run_dir} exists; choose a new --out")
        os.makedirs(run_dir)
        log = os.path.join(run_dir, 'run.log')
        print(f"[{arm}] 1/4 copying decomposition inputs (N={n_comp}) from {src_dir}")
        for name in ('export.json', os.path.basename(ic_files[0]), f'vbica_N{n_comp:02d}.log'):
            if os.path.exists(os.path.join(src_dir, name)):
                shutil.copy2(os.path.join(src_dir, name), run_dir)   # copies: the matrix run is never touched
        print(f"[{arm}] 2/4 perepoch export --offset {arm}")
        sh([sys.executable, '-m', 'methods.vbica.perepoch', 'export', '--run', run_dir, '--manifest', MANIFEST,
            '--n-comp', str(n_comp), '--rule', 'overlap_cluster', '--offset', arm,
            '--n-starts', str(args.n_starts), '--n-bay', str(args.n_bay)], log)
        idx = '[' + ' '.join(str(i) for i in args.dates) + ']'
        for group_dir in sorted(glob.glob(os.path.join(run_dir, 'group_*'))):
            print(f"[{arm}] 3/4 MCMC per date {args.dates} in {os.path.basename(group_dir)}")
            sh([MATLAB, '-batch', f"addpath('methods/mcmc'); run_iclassic_perdate('{group_dir}', '{mcmc_repo}', {idx})"], log)
        print(f"[{arm}] 4/4 import + score")
        sh([sys.executable, '-m', 'methods.vbica.perepoch', 'import', '--run', run_dir, '--manifest', MANIFEST], log)

        # --- Score: K=1 truth vs the group slot closest in location (oracle K=1 -> normally one group) ---
        output = read_method_output(run_dir)
        fit = np.asarray(output['params']['params'], float)           # [T, K, P] SI
        offsets_m = np.asarray(output['params'].get('offset_m', np.zeros(fit.shape[0])), float).reshape(fit.shape[0], -1)
        source = truth['sources'][0]
        model = source['model']
        names = PARAM_NAMES[model]
        amp_i, depth_i = names.index(AMPLITUDE_PARAM[model]), names.index(DEPTH_PARAM[model])
        for date_1 in args.dates:
            t = date_1 - 1
            true_p = np.array(source['params'][t], float)
            slots = [k for k in range(fit.shape[1]) if np.all(np.isfinite(fit[t, k, :len(names)]))]
            if not slots:
                results.append(dict(arm=arm, date=date_1, status='no fit'))
                continue
            k = min(slots, key=lambda s: np.hypot(*(fit[t, s, :2] - true_p[:2])))
            p = fit[t, k, :len(names)]
            results.append(dict(arm=arm, date=date_1, model=model, slot=int(k), n_groups=int(fit.shape[1]),
                                amp_err_pct=float(100 * (p[amp_i] / true_p[amp_i] - 1)),
                                depth_err_m=float(p[depth_i] - true_p[depth_i]),
                                loc_err_m=float(np.hypot(*(p[:2] - true_p[:2]))),
                                offset_mm=float(np.nansum(offsets_m[t]) * 1e3),
                                peak_true_mm=float(max(np.abs(source['peak_los_mm'][t]), 0))))
        print(f"[{arm}] done in {time.time() - t0:.0f}s")

    # one arm per PBS job (e.g. the 16-start Okada rerun) must not overwrite the other arm's results file
    results_name = 'level2_results.json' if len(args.arms) > 1 else f'level2_results_{args.arms[0]}.json'
    out_json = os.path.join(args.out, args.scenario, results_name)
    with open(out_json, 'w') as handle:
        json.dump(results, handle, indent=1)
    print(f"\n{args.scenario}")
    for r in results:
        if 'amp_err_pct' in r:
            print(f"  {r['arm']:5s} date {r['date']:2d}: amp {r['amp_err_pct']:+7.1f} %  depth {r['depth_err_m']:+7.0f} m  "
                  f"loc {r['loc_err_m']:6.0f} m  offset {r['offset_mm']:+6.2f} mm  (true peak {r['peak_true_mm']:.1f} mm)")
        else:
            print(f"  {r['arm']:5s} date {r['date']:2d}: {r['status']}")
    print(f"Done. Output saved to {out_json}")


if __name__ == '__main__':
    main()
