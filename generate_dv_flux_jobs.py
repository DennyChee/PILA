#!/usr/bin/env python3
# Usage:       python generate_dv_flux_jobs.py [--dry-run]
# Description: Generate configs + PBS scripts for the dV flux-band test on the
#              irregular-sampling Mogi cubes (clean + noisy 13 dB). Four arms x
#              two cubes x three seeds = 24 jobs:
#                baseline  : standard config (dV curvature 15000 + dV-L1(u) 300)
#                plausible : flux band [0, 4.5e7] m3/yr replaces dV curvature
#                loose     : flux band [0, 2.25e8] m3/yr (5x plausible)
#                tight     : flux band [0, 9.0e6]  m3/yr (0.2x plausible, wrong)
#              Every config is a clone of the standard *_pathfix template; only
#              the cube paths, save_dir, seed and (band arms) include_dv=false +
#              the dv_flux_penalty block change. Location/depth curvature stays
#              on in all arms; dV-L1(u) 300 stays on in all arms.
# Date:        2026-12-01

import argparse
import json
import os

# --- Repo-root-relative paths (this script lives at the repo root) ---
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Standard PILA config (curv15000 + dvl1u300, Seq train loader / per-epoch test
# loader, mogi_paras_symdV). Cloned exactly; only cube-specific fields change.
TEMPLATE_CONFIG = os.path.join(
    REPO_ROOT, "configs/synth/marapi_mogi_staticloc_lineardV_curv15000_dvl1u300_pathfix.json")

# Cubes under test (name -> label). Both share the same calendar and truth.
CUBES = {
    "marapi_mogi_flux_irregular_clean": "clean",
    "marapi_mogi_flux_irregular": "noisy13dB",
}

# Flux-band weight. Same NOMINAL value as the dV curvature weight it replaces
# (both are squared z-unit quantities), but the terms are not equivalent:
# curvature is a 2nd difference on every interval, the band a 1st-difference
# excess that is zero inside the band. Strength is only approximately matched.
FLUX_WEIGHT = 15000.0

# Arms: name -> flux file (None = baseline standard config, no band).
ARMS = {
    "baseline": None,
    "plausible": "configs/magma_flux/synthetic_flux_irregular_plausible.json",
    "loose": "configs/magma_flux/synthetic_flux_irregular_loose.json",
    "tight": "configs/magma_flux/synthetic_flux_irregular_tight.json",
}

SEEDS = [1, 2, 3]

CONFIG_DIR_REL = "configs/synth/dv_flux_band"
JOBS_DIR_REL = "jobs/dv_flux_band"
SAVE_ROOT = "saved/dv_flux_band"

PBS_TEMPLATE = """\
#!/bin/bash
# Usage:       qsub {pbs_rel}
# Description: dV flux-band test, cube={cube}, arm={arm}, seed={seed}.
#              train -> dump per-epoch u-space series -> recovered-vs-truth figure.
# Date:        2026-12-01
#PBS -N {job_tag}
#PBS -P eos_btaisne
#PBS -q qintel_wfly
#PBS -l nodes=1:ppn=8
#PBS -l walltime=12:00:00
#PBS -l mem=16gb
#PBS -j oe
#PBS -o logs/{job_tag}_pbs.log

set -e
cd "$PBS_O_WORKDIR"

# --- Environment (project env is 'pila', NOT base) ---
source /eos-rs/miniconda3/etc/profile.d/conda.sh
conda activate pila
export PYTHONPATH="${{PYTHONPATH}}:$PBS_O_WORKDIR"

# --- Named paths ---
CONFIG="{config_rel}"
SAVE_DIR="{save_dir}"
TRUTH_JSON="synthetic/cubes/{cube}/{cube}_truth.json"
SERIES_CSV="$SAVE_DIR/uspace_series.csv"
OUT_STEM="$SAVE_DIR/param_recovery_{job_tag}"
# Job id in the log name so reruns never clobber an earlier run's log.
RUN_LOG="logs/{job_tag}_${{PBS_JOBID%%.*}}.log"

mkdir -p logs "$SAVE_DIR"
exec > >(tee "$RUN_LOG") 2>&1

echo "[{job_tag}] Host: $(hostname)  Env: $CONDA_DEFAULT_ENV  Job: $PBS_JOBID"
echo "[{job_tag}] Start: $(date)  cube={cube}  arm={arm}  seed={seed}"

# --- Step 1/3: training ---
echo "[{job_tag}] Step 1/3: training..."
T0=$(date +%s)
python train_pila.py --config "$CONFIG"
echo "[{job_tag}] Training wall time: $(( $(date +%s) - T0 )) s"

# --- Step 2/3: newest checkpoint -> per-epoch u-space series ---
CKPT="$(find "$SAVE_DIR" -name model_best.pth -printf '%T@ %p\\n' | sort -nr | head -1 | cut -d' ' -f2-)"
if [ -z "$CKPT" ]; then
  echo "[{job_tag}] ERROR: no model_best.pth under $SAVE_DIR" >&2
  exit 1
fi
echo "[{job_tag}] Checkpoint: $CKPT"
echo "[{job_tag}] Step 2/3: dumping per-epoch u-space series..."
T0=$(date +%s)
python dump_uspace_series.py --config "$CONFIG" --resume "$CKPT" --out "$SERIES_CSV"
echo "[{job_tag}] Inference wall time: $(( $(date +%s) - T0 )) s"

# --- Step 3/3: recovered vs truth ---
echo "[{job_tag}] Step 3/3: plotting recovered vs truth..."
python plot_recovered_vs_truth.py \\
  --series "$SERIES_CSV" \\
  --truth "$TRUTH_JSON" \\
  --out "$OUT_STEM" \\
  --label "dV flux band: {arm}, {cube}, seed {seed}"

echo "[{job_tag}] Series: $PBS_O_WORKDIR/$SERIES_CSV"
echo "[{job_tag}] Figure: $PBS_O_WORKDIR/${{OUT_STEM}}.png"
echo "[{job_tag}] Finished: $(date)"
"""


def set_cube_paths(cfg, cube_h5):
    """Point every timeseries entry of a cloned config at `cube_h5` (abs path).

    Inputs:  cfg (dict, modified in place), cube_h5 (str, absolute .h5 path)
    Output:  None
    """
    cfg["arch"]["args"]["insar"]["timeseries"] = cube_h5
    cfg["data_loader"]["args"]["insar"]["timeseries"] = cube_h5
    cfg["data_loader"]["data_dir_valid"]["timeseries"] = cube_h5
    cfg["data_loader"]["data_dir_test"]["timeseries"] = cube_h5


def build_config(template, cube, arm, flux_file, seed, name, save_dir):
    """Clone the standard template for one (cube, arm, seed) cell.

    Inputs:
      template : dict, standard *_pathfix config
      cube     : str, cube directory name under synthetic/cubes/
      arm      : str, arm name (baseline / plausible / loose / tight)
      flux_file: str or None, repo-relative flux JSON (None for baseline)
      seed     : int, RNG seed (top-level 'seed' key read by train_pila.py)
      name     : str, config name
      save_dir : str, trainer.save_dir
    Output: dict ready for json.dump.
    """
    cfg = json.loads(json.dumps(template))  # deep copy
    cfg["name"] = name
    cfg["seed"] = int(seed)
    cube_h5 = os.path.join(REPO_ROOT, "synthetic/cubes", cube, f"{cube}.h5")
    set_cube_paths(cfg, cube_h5)
    cfg["trainer"]["save_dir"] = save_dir

    phys = cfg["trainer"]["phys_vae"]
    if flux_file is None:
        # Baseline: standard recipe untouched (dV inside the curvature term).
        phys["dv_flux_penalty"] = {"enabled": False}
    else:
        # Band replaces dV curvature; xcen/ycen/d curvature stays at 15000.
        phys["temporal_smoothness_include_dv"] = False
        phys["dv_flux_penalty"] = {
            "enabled": True,
            "weight": FLUX_WEIGHT,
            "flux_file": flux_file,
            "latent": "mean",
        }
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Generate dV flux-band test configs + PBS scripts.")
    parser.add_argument("--dry-run", action="store_true", help="Print without writing.")
    args = parser.parse_args()

    # --- Load and sanity-check the template ---
    print(f"[1/3] Loading template: {TEMPLATE_CONFIG}")
    if not os.path.exists(TEMPLATE_CONFIG):
        raise FileNotFoundError(TEMPLATE_CONFIG)
    with open(TEMPLATE_CONFIG) as f:
        template = json.load(f)
    phys = template["trainer"]["phys_vae"]
    assert phys["temporal_smoothness_mode"] == "curvature" and phys["temporal_smoothness_weight"] == 15000.0
    assert phys["temporal_smoothness_include_dv"] is True and phys["dv_l1_weight"] == 300.0
    assert phys["dv_penalty_space"] == "u"
    assert template["data_loader"]["type"] == "InSARSeqh5DataLoader"
    print("  Template is the standard curv15000 + dvl1u300 recipe (checked).")

    # --- Check inputs exist ---
    for cube in CUBES:
        cube_h5 = os.path.join(REPO_ROOT, "synthetic/cubes", cube, f"{cube}.h5")
        if not os.path.exists(cube_h5):
            raise FileNotFoundError(cube_h5)
    for flux_file in ARMS.values():
        if flux_file and not os.path.exists(os.path.join(REPO_ROOT, flux_file)):
            raise FileNotFoundError(flux_file)

    if not args.dry_run:
        os.makedirs(os.path.join(REPO_ROOT, CONFIG_DIR_REL), exist_ok=True)
        os.makedirs(os.path.join(REPO_ROOT, JOBS_DIR_REL), exist_ok=True)

    # --- Emit one config + PBS per (cube, arm, seed) ---
    n_jobs = len(CUBES) * len(ARMS) * len(SEEDS)
    print(f"[2/3] Emitting {n_jobs} jobs ({len(CUBES)} cubes x {len(ARMS)} arms x {len(SEEDS)} seeds)...")
    qsub_lines = []
    for cube, cube_label in CUBES.items():
        for arm, flux_file in ARMS.items():
            for seed in SEEDS:
                job_tag = f"dvflux_{cube_label}_{arm}_s{seed}"
                name = f"{cube}_{arm}_s{seed}"
                config_rel = f"{CONFIG_DIR_REL}/{name}.json"
                pbs_rel = f"{JOBS_DIR_REL}/submit_{job_tag}.pbs"
                save_dir = f"{SAVE_ROOT}/{cube}/{arm}/seed{seed}"
                config_abs = os.path.join(REPO_ROOT, config_rel)
                pbs_abs = os.path.join(REPO_ROOT, pbs_rel)
                for path in (config_abs, pbs_abs):
                    if os.path.exists(path) and not args.dry_run:
                        raise FileExistsError(f"Refusing to overwrite {path}")
                cfg = build_config(template, cube, arm, flux_file, seed, name, save_dir)
                pbs_text = PBS_TEMPLATE.format(pbs_rel=pbs_rel, job_tag=job_tag, cube=cube,
                                               arm=arm, seed=seed, config_rel=config_rel,
                                               save_dir=save_dir)
                if args.dry_run:
                    print(f"  [dry-run] {config_rel}  |  {pbs_rel}")
                else:
                    with open(config_abs, "w") as f:
                        json.dump(cfg, f, indent=2)
                    with open(pbs_abs, "w") as f:
                        f.write(pbs_text)
                    print(f"  Wrote {config_rel}  and  {pbs_rel}")
                qsub_lines.append(f"qsub {pbs_rel}")

    print(f"[3/3] Done. {n_jobs} jobs. Submit with:")
    for line in qsub_lines:
        print(f"  {line}")


if __name__ == "__main__":
    main()
