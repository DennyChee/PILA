#!/usr/bin/env python3
# Usage:       python generate_dv_flux_sweep_jobs.py [--dry-run]
#                  [--weights 5e4 1.5e5 5e5 1.5e6 5e6 1.5e7] [--band plausible] [--no-nodv]
#                  [--submit-tag stage1]   (e.g. --weights 5e7 1.5e8 5e8 --no-nodv --submit-tag stage1ext)
# Description: Stage-1 weight sweep of the dV flux-band penalty on the irregular-date
#              Mogi cubes (clean + noisy 13 dB), 3 seeds. Arms:
#                nodv        : no dV temporal-coupling term (band off, dV curvature off);
#                              dV-L1(u) 300 sparsity is retained, as in every arm
#                <band>_w<W> : flux band from configs/magma_flux/... at weight W
#              The existing weight-15000 runs in saved/dv_flux_band/ are the 15000 point
#              and are NOT regenerated. Configs are clones of the same standard template
#              as generate_dv_flux_jobs.py (geometry curvature 15000, dV-L1(u) 300 kept).
# Date:        2026-12-07
#
# Outputs (refuses to overwrite):
#   configs/synth/dv_flux_band_sweep/<cube>_<arm>_s<seed>.json
#   jobs/dv_flux_band_sweep/submit_<tag>.pbs  + submit_sweep_stage1.sh
#   runs write to saved/dv_flux_band_sweep/<cube>/<arm>/seed<seed>/

import argparse
import json
import os

# Reuse the original generator's template, helpers and PBS body so the sweep runs are
# byte-for-byte the same recipe as the 15000 runs apart from the swept field.
from generate_dv_flux_jobs import (CUBES, PBS_TEMPLATE, REPO_ROOT, SEEDS, TEMPLATE_CONFIG,
                                   set_cube_paths)

BAND_FILES = {"plausible": "configs/magma_flux/synthetic_flux_irregular_plausible.json",
              "loose": "configs/magma_flux/synthetic_flux_irregular_loose.json",
              "tight": "configs/magma_flux/synthetic_flux_irregular_tight.json"}
DEFAULT_WEIGHTS = [5e4, 1.5e5, 5e5, 1.5e6, 5e6, 1.5e7]  # half-decade steps, x3.3 .. x1000 of 15000
EXISTING_WEIGHT = 15000.0  # already run in saved/dv_flux_band/ -> never duplicated here

CONFIG_DIR_REL = "configs/synth/dv_flux_band_sweep"
JOBS_DIR_REL = "jobs/dv_flux_band_sweep"
SAVE_ROOT = "saved/dv_flux_band_sweep"


def weight_label(weight):
    """Compact, filename-safe weight tag: 50000 -> '5e4', 150000 -> '1.5e5'."""
    mantissa, exponent = f"{weight:.6e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def build_sweep_config(template, cube, arm, seed, flux_file, flux_weight):
    """Clone the standard template for one sweep cell.

    Inputs: template dict; cube name; arm name; seed int; flux_file (repo-relative JSON
            or None); flux_weight (float, ignored when flux_file is None).
    Output: (config dict, save_dir). dV curvature is OFF in every sweep arm (the trainer
            forbids it together with the band, and 'nodv' is the no-dV-term reference).
    """
    cfg = json.loads(json.dumps(template))  # deep copy
    name = f"{cube}_{arm}_s{seed}"
    save_dir = f"{SAVE_ROOT}/{cube}/{arm}/seed{seed}"
    cfg["name"] = name
    cfg["seed"] = int(seed)
    set_cube_paths(cfg, os.path.join(REPO_ROOT, "synthetic/cubes", cube, f"{cube}.h5"))
    cfg["trainer"]["save_dir"] = save_dir
    phys = cfg["trainer"]["phys_vae"]
    phys["temporal_smoothness_include_dv"] = False  # geometry curvature 15000 stays on
    if flux_file is None:
        phys["dv_flux_penalty"] = {"enabled": False}
    else:
        phys["dv_flux_penalty"] = {"enabled": True, "weight": float(flux_weight),
                                   "flux_file": flux_file, "latent": "mean"}
    return cfg, name, save_dir


def main():
    parser = argparse.ArgumentParser(description="Generate dV flux-band weight-sweep jobs.")
    parser.add_argument("--dry-run", action="store_true", help="Print without writing.")
    parser.add_argument("--weights", type=float, nargs="+", default=DEFAULT_WEIGHTS)
    parser.add_argument("--band", choices=sorted(BAND_FILES), default="plausible")
    parser.add_argument("--no-nodv", action="store_true", help="Skip the no-dV-term reference arm.")
    parser.add_argument("--submit-tag", default="stage1",
                        help="Names the submit helper + job-id file so extension batches do not collide "
                             "(stage1 keeps the original names).")
    args = parser.parse_args()

    # --- [1/3] Load + check template (same asserts as the original generator) ---
    print(f"[1/3] Loading template: {TEMPLATE_CONFIG}")
    if not os.path.exists(TEMPLATE_CONFIG):
        raise FileNotFoundError(TEMPLATE_CONFIG)
    with open(TEMPLATE_CONFIG) as template_file:
        template = json.load(template_file)
    phys = template["trainer"]["phys_vae"]
    assert phys["temporal_smoothness_mode"] == "curvature" and phys["temporal_smoothness_weight"] == 15000.0
    assert phys["temporal_smoothness_include_dv"] is True and phys["dv_l1_weight"] == 300.0
    assert phys["dv_penalty_space"] == "u"
    assert template["data_loader"]["type"] == "InSARSeqh5DataLoader"
    if any(weight <= 0 for weight in args.weights):
        raise ValueError("weights must be > 0 (use the nodv arm for weight 0)")
    if EXISTING_WEIGHT in args.weights and args.band in ("plausible", "loose", "tight"):
        raise ValueError("weight 15000 already exists in saved/dv_flux_band/; drop it from --weights")
    flux_file = BAND_FILES[args.band]
    if not os.path.exists(os.path.join(REPO_ROOT, flux_file)):
        raise FileNotFoundError(flux_file)
    for cube in CUBES:
        cube_h5 = os.path.join(REPO_ROOT, "synthetic/cubes", cube, f"{cube}.h5")
        if not os.path.exists(cube_h5):
            raise FileNotFoundError(cube_h5)

    # Arms: name -> (flux_file, weight)
    arms = {} if args.no_nodv else {"nodv": (None, 0.0)}
    for weight in args.weights:
        arms[f"{args.band}_w{weight_label(weight)}"] = (flux_file, weight)

    # --- [2/3] Emit configs + PBS ---
    n_jobs = len(CUBES) * len(arms) * len(SEEDS)
    print(f"[2/3] Emitting {n_jobs} jobs ({len(CUBES)} cubes x {len(arms)} arms x {len(SEEDS)} seeds)...")
    if not args.dry_run:
        os.makedirs(os.path.join(REPO_ROOT, CONFIG_DIR_REL), exist_ok=True)
        os.makedirs(os.path.join(REPO_ROOT, JOBS_DIR_REL), exist_ok=True)
    qsub_lines = []
    for cube, cube_label in CUBES.items():
        for arm, (arm_flux_file, arm_weight) in arms.items():
            for seed in SEEDS:
                cfg, name, save_dir = build_sweep_config(template, cube, arm, seed, arm_flux_file, arm_weight)
                job_tag = f"dvfsw_{cube_label}_{arm}_s{seed}"
                config_rel = f"{CONFIG_DIR_REL}/{name}.json"
                pbs_rel = f"{JOBS_DIR_REL}/submit_{job_tag}.pbs"
                pbs_text = PBS_TEMPLATE.format(pbs_rel=pbs_rel, job_tag=job_tag, cube=cube, arm=arm,
                                               seed=seed, config_rel=config_rel, save_dir=save_dir)
                # Sweep-specific edits to the shared PBS body: date, description, and a
                # shorter walltime (runs take ~3 min; 12 h requests delay scheduling).
                pbs_text = pbs_text.replace("# Date:        2026-12-01", "# Date:        2026-12-07")
                pbs_text = pbs_text.replace("dV flux-band test,", "dV flux-band WEIGHT SWEEP,")
                pbs_text = pbs_text.replace("#PBS -l walltime=12:00:00", "#PBS -l walltime=02:00:00")
                assert "walltime=02:00:00" in pbs_text and "WEIGHT SWEEP" in pbs_text
                for path in (os.path.join(REPO_ROOT, config_rel), os.path.join(REPO_ROOT, pbs_rel),
                             os.path.join(REPO_ROOT, save_dir)):
                    if os.path.exists(path) and not args.dry_run:
                        raise FileExistsError(f"Refusing to overwrite {path}")
                if args.dry_run:
                    print(f"  [dry-run] {arm:22s} {config_rel}")
                else:
                    with open(os.path.join(REPO_ROOT, config_rel), "w") as config_file:
                        json.dump(cfg, config_file, indent=2)
                    with open(os.path.join(REPO_ROOT, pbs_rel), "w") as pbs_file:
                        pbs_file.write(pbs_text)
                qsub_lines.append(f"qsub {pbs_rel}")

    # --- [3/3] Submit helper (records job ids) ---
    submit_rel = f"{JOBS_DIR_REL}/submit_sweep_{args.submit_tag}.sh"
    ids_name = ("submitted_job_ids.txt" if args.submit_tag == "stage1"
                else f"submitted_job_ids_{args.submit_tag}.txt")
    # Capture each qsub's id first so a failed qsub aborts the script (an id inside
    # echo "$(qsub ...)" | tee would hide the failure); refuse to run twice.
    submit_text = ("#!/bin/bash\n# Usage: bash " + submit_rel + "  (run from the repo root)\n"
                   "# Description: submit the flux-band weight-sweep stage-1 jobs; ids -> submitted_job_ids.txt\n"
                   "# Date:        2026-12-07\nset -e\n"
                   f'IDS="{JOBS_DIR_REL}/{ids_name}"\n'
                   'if [ -e "$IDS" ]; then echo "Already submitted ($IDS exists); refusing to double-submit." >&2; exit 1; fi\n'
                   + "".join(f'JID=$(qsub "{line.split()[1]}") || {{ echo "qsub FAILED: {line.split()[1]}" >&2; exit 1; }}\n'
                             f'echo "$JID {line.split()[1]}" | tee -a "$IDS"\n' for line in qsub_lines))
    if not args.dry_run:
        if os.path.exists(os.path.join(REPO_ROOT, submit_rel)):  # NOTE: checked after configs are written
            raise FileExistsError(submit_rel)
        with open(os.path.join(REPO_ROOT, submit_rel), "w") as submit_file:
            submit_file.write(submit_text)
    print(f"[3/3] Done. {n_jobs} jobs. Submit with: bash {submit_rel}")


if __name__ == "__main__":
    main()
