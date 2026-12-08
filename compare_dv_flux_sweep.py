#!/usr/bin/env python3
# Usage:       PYTHONPATH=$PWD conda run -n pila python -u compare_dv_flux_sweep.py \
#                  [--saved-root saved/dv_flux_band_sweep] [--old-root saved/dv_flux_band] \
#                  [--out-dir figures/dv_flux_band/sweep_stage1]
# Description: Stage-1 weight sweep of the dV flux-band penalty (generate_dv_flux_sweep_jobs.py:
#              nodv + plausible band at w = 5e4 ... 1.5e7, plus the earlier w = 1.5e4 runs)
#              on the clean + noisy (13 dB) irregular-date Mogi cubes, 3 seeds each. Scores the
#              amortised encoder output (uspace_series.csv, no refinement) and applies the
#              PRE-REGISTERED pick rule (see PICK RULE below). Writes runs.csv, summary.csv,
#              pick_rule.csv and figures S1-S5.
# Date:        2026-12-08
#
# PICK RULE (pre-registered 2026-12-07; operational choices made here are marked *):
#   1. Primary: minimise, on the NOISY cube, score = dVerr/dVerr_nodv + fluxRMS/fluxRMS_nodv
#      (* both normalised by the nodv control so they can be added; median over 3 seeds;
#       dVerr = median_t |dV_est - dV_true| / final true dV).
#   2. Clean guard: clean dVerr <= nodv clean dVerr + 2 percentage points (* reference = nodv),
#      AND both pause edges (true: day 600 and 850) recovered within 1 interval by a
#      truth-free 3-segment piecewise-linear fit of dV(t) (* all 3 seeds must pass).
#   3. Noisy guard (truth-free): physics misfit rise over nodv <= noise RMS (33.3 mm)
#      (* misfit = median over dates of the per-date RMS of noisy data minus the Mogi LOS
#       forward of the encoder params; physics only, low-rank residual excluded).
#   NOTE: 'nodv' = no flux band and no dV curvature; dV-L1(u) 300 is still ON in every arm.
#   4. Ties (* = score within 5 % of the best eligible): lowest weight wins.
#   Also reported: penalty share of rec_loss (weights do not transfer across data sets) and
#   whether model_best is the LAST epoch (still improving -> rerun at 300 epochs).
#
# Conventions: Mogi params in metres / m^3; LOS positive = toward satellite (MintPy enu2los:
#   e = [-sin(inc) sin(az), sin(inc) cos(az), cos(inc)]); cube in metres -> mm here.
#   Local ENU about (lat0, lon0) by WGS84 M/N radii (same closed form as qa_flux_irregular.py);
#   the render is validated below against the clean cube with the TRUE params.

import argparse
import json
import os
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import glob

import pandas as pd

from compare_dv_flux_band import (CUBES, DAYS_PER_YEAR, PARAMS, load_flux_band, load_truth,
                                  parse_best_epoch_losses, run_metrics, shade_pause)
from synthetic.forward_numpy import mogi

SEEDS = [1, 2, 3]
SWEEP_WEIGHTS = [5e4, 1.5e5, 5e5, 1.5e6, 5e6, 1.5e7, 5e7, 1.5e8, 5e8]   # 5e7-5e8 = stage-1 extension (2026-12-08)
OLD_WEIGHT = 1.5e4                      # earlier campaign saved/dv_flux_band/<cube>/plausible
PLAUSIBLE_FLUX_FILE = "configs/magma_flux/synthetic_flux_irregular_plausible.json"
TRUE_PAUSE_DAYS = (600.0, 850.0)        # true inflow stop / restart (days since first date)
CLEAN_GUARD_POINTS = 2.0                # pick rule 2: allowed clean dV-error rise (percentage points)
TIE_TOLERANCE = 0.05                    # pick rule 4: scores within 5 % of the best are ties


def weight_label(weight):
    """'nodv' for 0, else compact label like '1.5e5'."""
    if weight == 0:
        return "nodv"
    mantissa, exponent = f"{weight:.1e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def arm_dir(saved_root, old_root, cube, weight, seed):
    """Directory of one run's seed folder for a weight (0 = nodv)."""
    if weight == 0:
        return os.path.join(saved_root, cube, "nodv", f"seed{seed}")
    if weight == OLD_WEIGHT:
        return os.path.join(old_root, cube, "plausible", f"seed{seed}")
    return os.path.join(saved_root, cube, f"plausible_w{weight_label(weight)}", f"seed{seed}")


def load_sweep_run(seed_dir, weight, truth, expected_flux_file=PLAUSIBLE_FLUX_FILE):
    """Load one run: encoder params [T,4] (m, m^3), model_best-epoch losses, weights, train time.

    expected_flux_file: band JSON the run must have used (stage 2 passes loose/tight files).

    Sanity checks: dates match truth, finite values, exactly one run per seed dir, dump not
    older than model_best.pth, config flux weight/file match the arm.
    """
    series_path = os.path.join(seed_dir, "uspace_series.csv")
    if not os.path.exists(series_path):
        raise FileNotFoundError(series_path)
    series = pd.read_csv(series_path)
    if list(series["date"]) != truth["date_strings"]:
        raise ValueError(f"{series_path}: dates do not match truth")
    params = series[PARAMS].to_numpy(dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(f"{series_path}: non-finite parameters")
    info_logs = glob.glob(os.path.join(seed_dir, "*", "*", "log", "info.log"))
    usage_files = glob.glob(os.path.join(seed_dir, "*", "*", "models", "compute_usage.json"))
    configs = glob.glob(os.path.join(seed_dir, "*", "*", "models", "config.json"))
    best_ckpts = glob.glob(os.path.join(seed_dir, "*", "*", "models", "model_best.pth"))
    if not (len(info_logs) == len(usage_files) == len(configs) == len(best_ckpts) == 1):
        raise ValueError(f"{seed_dir}: expected exactly one run")
    if os.path.getmtime(series_path) < os.path.getmtime(best_ckpts[0]):
        raise ValueError(f"{seed_dir}: uspace_series.csv older than model_best.pth (stale dump?)")
    losses = parse_best_epoch_losses(info_logs[0])
    with open(usage_files[0]) as usage_file:
        train_sec = float(json.load(usage_file)["train_sec"])
    with open(configs[0]) as config_file:
        config = json.load(config_file)
    phys_cfg = config["trainer"]["phys_vae"]
    flux_cfg = phys_cfg.get("dv_flux_penalty", {}) or {}
    if weight == 0:
        # nodv: no dV temporal-coupling term at all (band off, dV curvature off).
        if flux_cfg.get("enabled", False) or phys_cfg.get("temporal_smoothness_include_dv", False):
            raise ValueError(f"{seed_dir}: nodv arm has a dV temporal term")
    elif (not flux_cfg.get("enabled", False) or flux_cfg.get("flux_file") != expected_flux_file
          or not np.isclose(float(flux_cfg.get("weight", -1)), weight)):
        raise ValueError(f"{seed_dir}: flux config {flux_cfg} does not match weight {weight}")
    return {"params": params, "losses": losses, "train_sec": train_sec,
            "n_epochs_config": int(config["trainer"]["epochs"]),
            "w_curv": float(phys_cfg.get("temporal_smoothness_weight", 0.0)),
            "w_dvl1": float(phys_cfg.get("dv_l1_weight", 0.0)),
            "w_flux": weight}


def build_los_operator(base_scene):
    """Return (east_m, north_m, los_e, los_n, los_u, mask) on the full-res scene grid.

    Inputs: truth['base_scene'] dict (geometry/mask h5 paths, lat0/lon0 in degrees).
    All arrays are [L, W]; mask is bool (valid pixels used by the loader).
    """
    for key in ("geometry", "mask"):
        if not os.path.exists(base_scene[key]):
            raise FileNotFoundError(base_scene[key])
    with h5py.File(base_scene["geometry"], "r") as geometry_file:
        incidence_rad = np.deg2rad(np.array(geometry_file["incidenceAngle"], dtype=np.float64))
        azimuth_rad = np.deg2rad(np.array(geometry_file["azimuthAngle"], dtype=np.float64))
        attrs = dict(geometry_file.attrs)
    with h5py.File(base_scene["mask"], "r") as mask_file:
        mask = np.array(mask_file[list(mask_file.keys())[0]]).astype(bool)
    n_rows, n_cols = incidence_rad.shape
    lon_deg = float(attrs["X_FIRST"]) + float(attrs["X_STEP"]) * np.arange(n_cols)
    lat_deg = float(attrs["Y_FIRST"]) + float(attrs["Y_STEP"]) * np.arange(n_rows)
    lon_grid, lat_grid = np.meshgrid(lon_deg, lat_deg)
    lat0, lon0 = float(base_scene["lat0"]), float(base_scene["lon0"])
    # WGS84 meridional / prime-vertical radii at lat0 (a sphere is ~0.6 % off in north).
    wgs84_a_m, wgs84_e2 = 6378137.0, 6.69437999014e-3
    sin_lat0 = np.sin(np.deg2rad(lat0))
    meridional_radius_m = wgs84_a_m * (1 - wgs84_e2) / (1 - wgs84_e2 * sin_lat0 ** 2) ** 1.5
    prime_vertical_radius_m = wgs84_a_m / np.sqrt(1 - wgs84_e2 * sin_lat0 ** 2)
    east_m = prime_vertical_radius_m * np.cos(np.deg2rad(lat0)) * np.deg2rad(lon_grid - lon0)
    north_m = meridional_radius_m * np.deg2rad(lat_grid - lat0)
    # MintPy enu2los unit vector, positive = motion toward the satellite.
    los_e = -np.sin(incidence_rad) * np.sin(azimuth_rad)
    los_n = np.sin(incidence_rad) * np.cos(azimuth_rad)
    los_u = np.cos(incidence_rad)
    return east_m[mask], north_m[mask], los_e[mask], los_n[mask], los_u[mask], mask


def physics_misfit_mm(params, data_mm, operator):
    """Per-date RMS (mm) of data minus Mogi LOS forward of params.

    Inputs: params [T,4] (xcen m, ycen m, depth m, dV m^3); data_mm [T, Npx] masked LOS in mm;
    operator from build_los_operator. Output: [T] RMS misfit in mm.
    """
    east_m, north_m, los_e, los_n, los_u, _ = operator
    rms_mm = np.empty(params.shape[0])
    for epoch_index, (xcen_m, ycen_m, depth_m, dv_m3) in enumerate(params):
        u_east_mm, u_north_mm, u_up_mm = mogi(east_m, north_m, xcen_m, ycen_m, depth_m, dv_m3)
        model_los_mm = u_east_mm * los_e + u_north_mm * los_n + u_up_mm * los_u
        rms_mm[epoch_index] = np.sqrt(np.mean((data_mm[epoch_index] - model_los_mm) ** 2))
    return rms_mm


def fit_pause_edges(t_days, dv_m3):
    """Truth-free 3-segment continuous piecewise-linear fit of dV(t); breakpoints on epochs.

    Searches all epoch pairs k1 < k2 (interior) and returns (k1, k2, slopes [3] m^3/day)
    minimising the squared error. No sign/zero-slope constraint on the middle segment.
    """
    t_days = np.asarray(t_days, dtype=float)
    n_epochs = t_days.size
    best = (np.inf, None, None, None)
    for k1 in range(1, n_epochs - 2):
        for k2 in range(k1 + 1, n_epochs - 1):
            t1, t2 = t_days[k1], t_days[k2]
            design = np.column_stack([np.ones(n_epochs), np.minimum(t_days, t1),
                                      np.clip(t_days - t1, 0.0, t2 - t1), np.maximum(t_days - t2, 0.0)])
            coeffs, *_ = np.linalg.lstsq(design, dv_m3, rcond=None)
            sse = float(np.sum((design @ coeffs - dv_m3) ** 2))
            if sse < best[0]:
                best = (sse, k1, k2, coeffs[1:])
    return best[1], best[2], best[3]


def edge_error_intervals(t_days, k_estimated, true_day):
    """Epoch-index distance from an estimated breakpoint to the interval holding the true edge.

    0 if the breakpoint is one of the two epochs bracketing true_day; otherwise the number of
    intervals to the nearer bracketing epoch. Pass rule: <= 1.
    """
    i_low = int(np.searchsorted(t_days, true_day, side="right") - 1)
    i_high = i_low + 1 if t_days[i_low] != true_day else i_low
    if i_low <= k_estimated <= i_high:
        return 0
    return int(min(abs(k_estimated - i_low), abs(k_estimated - i_high)))


def main():
    parser = argparse.ArgumentParser(description="dV flux-band weight sweep stage-1 compare + pick rule")
    parser.add_argument("--saved-root", default="saved/dv_flux_band_sweep")
    parser.add_argument("--old-root", default="saved/dv_flux_band",
                        help="earlier campaign holding the w = 1.5e4 plausible runs")
    parser.add_argument("--out-dir", default="figures/dv_flux_band/sweep_stage1")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    weights = sorted([0.0, OLD_WEIGHT] + SWEEP_WEIGHTS)
    plausible_band = load_flux_band("plausible")

    # --- [1/7] Truth, data, LOS operator, render validation ---
    print("[1/7] Loading truth, noisy data and LOS operator...")
    truths = {cube: load_truth(cube) for cube in CUBES}
    cube_names = list(CUBES)
    if not np.array_equal(truths[cube_names[0]]["params"], truths[cube_names[1]]["params"]):
        raise ValueError("clean and noisy truth parameters differ")
    t_days = truths[cube_names[0]]["t_days"]
    data_mm = {}
    operator = None
    for cube in CUBES:
        truth_path = f"synthetic/cubes/{cube}/{cube}_truth.json"
        with open(truth_path) as truth_file:
            truth_meta = json.load(truth_file)
        h5_path = truth_meta["timeseries_h5"]
        if not os.path.exists(h5_path):
            raise FileNotFoundError(h5_path)
        if operator is None:
            operator = build_los_operator(truth_meta["base_scene"])
        with h5py.File(h5_path, "r") as h5_file:
            cube_m = np.array(h5_file["timeseries"], dtype=np.float64)
        print(f"  Loaded {h5_path}: shape={cube_m.shape}, dtype={cube_m.dtype}")
        data_mm[cube] = cube_m[:, operator[5]] * 1000.0          # masked pixels, m -> mm
    noisy_cube = [cube for cube in CUBES if "clean" not in cube][0]
    clean_cube = [cube for cube in CUBES if "clean" in cube][0]
    with open(f"synthetic/cubes/{noisy_cube}/{noisy_cube}_truth.json") as noisy_truth_file:
        # Realised noise RMS (mm) at the SNR epoch (75) of the noisy cube; pick-rule guard 3.
        noise_rms_mm = float(json.load(noisy_truth_file)["noise"]["noise_rms_mm"])
    # Sanity: the masked pixel count must equal the trained input dimension (16384 px).
    if int(operator[5].sum()) != 16384:
        raise ValueError(f"mask has {int(operator[5].sum())} px, expected 16384 (trained input_dim)")
    true_params = truths[clean_cube]["params"]
    truth_clean_misfit_mm = physics_misfit_mm(true_params, data_mm[clean_cube], operator)
    truth_noisy_misfit_mm = physics_misfit_mm(true_params, data_mm[noisy_cube], operator)
    peak_clean_mm = np.max(np.abs(data_mm[clean_cube]))
    print(f"  TRUE-param physics misfit (noisy), mean square over dates: {np.mean(truth_noisy_misfit_mm ** 2):.0f} mm^2")
    print(f"  Render check (TRUE params): clean misfit max {truth_clean_misfit_mm.max():.3f} mm "
          f"({100 * truth_clean_misfit_mm.max() / peak_clean_mm:.3f} % of peak {peak_clean_mm:.0f} mm); "
          f"noisy misfit median {np.median(truth_noisy_misfit_mm):.1f} mm vs noise RMS {noise_rms_mm:.1f} mm")
    if truth_clean_misfit_mm.max() > 0.05:                       # mm; achieved ~0.001 mm
        raise ValueError("own Mogi render does not reproduce the clean cube with true params")
    true_k1, true_k2, _ = fit_pause_edges(t_days, true_params[:, 3])
    print(f"  Pause-edge fit on TRUE dV: epochs {true_k1} (day {t_days[true_k1]:.0f}), "
          f"{true_k2} (day {t_days[true_k2]:.0f}); errors "
          f"{edge_error_intervals(t_days, true_k1, TRUE_PAUSE_DAYS[0])}, "
          f"{edge_error_intervals(t_days, true_k2, TRUE_PAUSE_DAYS[1])} intervals")

    # --- [2/7] Load runs + metrics ---
    print(f"[2/7] Loading {len(weights) * len(CUBES) * len(SEEDS)} runs and scoring...")
    runs, rows = {}, []
    for cube in CUBES:
        for weight in weights:
            for seed in SEEDS:
                seed_dir = arm_dir(args.saved_root, args.old_root, cube, weight, seed)
                run = load_sweep_run(seed_dir, weight, truths[cube])
                runs[(cube, weight, seed)] = run
                losses, rec = run["losses"], run["losses"]["rec_loss"]
                misfit_mm = physics_misfit_mm(run["params"], data_mm[cube], operator)
                k1, k2, slopes = fit_pause_edges(t_days, run["params"][:, 3])
                row = {"cube": cube, "noise": CUBES[cube], "weight": weight, "weight_label": weight_label(weight),
                       "seed": seed, "source": "old_campaign" if weight == OLD_WEIGHT else "sweep",
                       "scored_epoch_model_best": losses["epoch"], "last_epoch": losses["last_epoch"],
                       "best_is_last_epoch": losses["epoch"] == losses["last_epoch"],
                       "train_sec": run["train_sec"], "rec_loss": rec,
                       "share_flux_pct": 100 * run["w_flux"] * losses.get("dv_flux_penalty", 0.0) / rec,
                       "share_curv_pct": 100 * run["w_curv"] * losses.get("temporal_smoothness", 0.0) / rec,
                       "share_dvl1_pct": 100 * run["w_dvl1"] * losses.get("dv_l1_penalty", 0.0) / rec,
                       "phys_misfit_median_mm": float(np.median(misfit_mm)),
                       # Mean square over ALL dates (what rec_loss sums); the median hides the
                       # few high-APS dates where a free dV absorbs noise. Truth-param value ~1550 mm^2.
                       "phys_misfit_ms_mm2": float(np.mean(misfit_mm ** 2)),
                       "pause_k1": k1, "pause_k2": k2,
                       "pause_mid_slope_frac": float(slopes[1] / max(abs(slopes[0]), 1e-12)),
                       "edge1_err_intervals": edge_error_intervals(t_days, k1, TRUE_PAUSE_DAYS[0]),
                       "edge2_err_intervals": edge_error_intervals(t_days, k2, TRUE_PAUSE_DAYS[1])}
                row.update(run_metrics(run, truths[cube], plausible_band if weight else None, plausible_band))
                row["dv_err_pct"] = 100 * row["dv_abserr_over_final_median"]
                # Edges pass only if both breakpoints are within 1 interval AND the middle segment is a
                # real pause (|slope| < 30 % of the first inflow slope), not just any kink.
                row["edges_pass"] = (row["edge1_err_intervals"] <= 1 and row["edge2_err_intervals"] <= 1
                                     and abs(row["pause_mid_slope_frac"]) < 0.3)
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out_dir, "runs.csv"), index=False, float_format="%.6g")
    print(f"  Loaded {len(runs)} runs; wrote runs.csv")
    n_best_last = int(table["best_is_last_epoch"].sum())
    print(f"  model_best at LAST epoch in {n_best_last}/{len(table)} runs "
          f"(if many -> training still improving -> consider 300 epochs)")

    # --- [3/7] Summary per (noise, weight) and pick rule ---
    print("[3/7] Applying the pre-registered pick rule...")
    summary = (table.groupby(["noise", "weight"])
               .agg(dv_err_pct=("dv_err_pct", "median"),
                    dv_err_pct_min=("dv_err_pct", "min"),
                    dv_err_pct_max=("dv_err_pct", "max"),
                    flux_rms=("flux_err_rms_m3_per_yr", "median"),
                    flux_rms_min=("flux_err_rms_m3_per_yr", "min"),
                    flux_rms_max=("flux_err_rms_m3_per_yr", "max"),
                    rec_loss=("rec_loss", "median"),
                    misfit_mm=("phys_misfit_median_mm", "median"),
                    misfit_ms_mm2=("phys_misfit_ms_mm2", "median"),
                    frac_in_band=("frac_in_plausible_band", "median"),
                    n_negative_steps=("n_negative_steps", "median"),
                    loc_err_m=("loc_err_median_m", "median"),
                    share_flux_pct=("share_flux_pct", "median"),
                    share_dvl1_pct=("share_dvl1_pct", "median"),
                    edges_pass_all=("edges_pass", "all"),
                    n_edges_pass=("edges_pass", "sum"),
                    n_best_last=("best_is_last_epoch", "sum"),
                    train_sec=("train_sec", "median"))
               .reset_index())
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False, float_format="%.6g")
    clean_label, noisy_label = CUBES[clean_cube], CUBES[noisy_cube]
    noisy = summary[summary.noise == noisy_label].set_index("weight")
    clean = summary[summary.noise == clean_label].set_index("weight")
    pick_rows = []
    for weight in weights:
        score = (noisy.loc[weight, "dv_err_pct"] / noisy.loc[0.0, "dv_err_pct"]
                 + noisy.loc[weight, "flux_rms"] / noisy.loc[0.0, "flux_rms"])
        clean_ok = clean.loc[weight, "dv_err_pct"] <= clean.loc[0.0, "dv_err_pct"] + CLEAN_GUARD_POINTS
        edges_ok = bool(clean.loc[weight, "edges_pass_all"])
        misfit_rise_mm = noisy.loc[weight, "misfit_mm"] - noisy.loc[0.0, "misfit_mm"]
        misfit_ok = misfit_rise_mm <= noise_rms_mm
        pick_rows.append({"weight": weight, "weight_label": weight_label(weight), "score_noisy": score,
                          "noisy_dv_err_pct": noisy.loc[weight, "dv_err_pct"],
                          "noisy_flux_rms_1e6_m3_per_yr": noisy.loc[weight, "flux_rms"] / 1e6,
                          "clean_dv_err_pct": clean.loc[weight, "dv_err_pct"], "clean_guard_ok": clean_ok,
                          "clean_edges_n_pass": int(clean.loc[weight, "n_edges_pass"]), "clean_edges_ok": edges_ok,
                          "noisy_misfit_rise_mm": misfit_rise_mm, "misfit_guard_ok": misfit_ok,
                          # Not in the pre-registered rule: total rec_loss (physics + low-rank) vs nodv.
                          "noisy_rec_loss_ratio_vs_nodv": noisy.loc[weight, "rec_loss"] / noisy.loc[0.0, "rec_loss"],
                          "noisy_edges_n_pass": int(noisy.loc[weight, "n_edges_pass"]),
                          "eligible": weight > 0 and clean_ok and edges_ok and misfit_ok,
                          "noisy_share_flux_pct": noisy.loc[weight, "share_flux_pct"],
                          "clean_share_flux_pct": clean.loc[weight, "share_flux_pct"]})
    pick = pd.DataFrame(pick_rows)
    eligible = pick[pick.eligible]
    if eligible.empty:
        chosen = None
        print("  NO weight passes all guards.")
    else:
        best_score = eligible["score_noisy"].min()
        ties = eligible[eligible["score_noisy"] <= best_score * (1 + TIE_TOLERANCE)]
        chosen = float(ties["weight"].min())
        nodv_score = float(pick.loc[pick.weight == 0, "score_noisy"].iloc[0])
        print(f"  Best eligible score {best_score:.3f} (nodv = {nodv_score:.3f}); ties within "
              f"{100 * TIE_TOLERANCE:.0f} %: {list(ties['weight_label'])} -> PICK w = {weight_label(chosen)}")
    pick["picked"] = pick["weight"] == chosen
    pick.to_csv(os.path.join(args.out_dir, "pick_rule.csv"), index=False, float_format="%.6g")
    print(pick.drop(columns=["weight"]).round(3).to_string(index=False))

    # --- Plot helpers ---
    x_positions = np.arange(len(weights))
    x_labels = [weight_label(weight) for weight in weights]
    weight_colours = {weight: ("0.35" if weight == 0 else plt.cm.viridis(index / (len(weights) - 1)))
                      for index, weight in enumerate(weights)}

    def tidy_weight_axis(axis):
        axis.set_xticks(x_positions)
        axis.set_xticklabels(x_labels, rotation=30)
        axis.set_xlabel("Flux-band weight (nodv = no dV temporal term)")
        axis.grid(alpha=0.3)
        if chosen is not None:
            axis.axvline(weights.index(chosen), color="tab:red", ls="--", lw=1, label="picked")

    # --- [4/7] S1 metrics vs weight ---
    print("[4/7] S1 metrics vs weight...")
    metric_specs = [("dv_err_pct", "median |dV err| / final true dV (%)"),
                    ("flux_err_rms_m3_per_yr", "RMS interval-flux error (m$^3$/yr)"),
                    ("phys_misfit_median_mm", "physics misfit, median per-date RMS (mm)"),
                    ("frac_in_plausible_band", "fraction of intervals in plausible band"),
                    ("n_negative_steps", "negative dV steps (truth: 0)"),
                    ("share_flux_pct", "flux penalty share of rec_loss (%)")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for axis, (metric, label) in zip(axes.ravel(), metric_specs):
        for cube, marker, colour in ((clean_cube, "o", "tab:blue"), (noisy_cube, "s", "tab:orange")):
            subset = table[table.cube == cube]
            medians = [subset[subset.weight == weight][metric].median() for weight in weights]
            axis.plot(x_positions, medians, marker + "-", color=colour, label=CUBES[cube] + " (median)")
            for index, weight in enumerate(weights):
                values = subset[subset.weight == weight][metric].to_numpy()
                axis.plot([index] * len(values), values, ".", color=colour, alpha=0.5, ms=5)
        if metric == "phys_misfit_median_mm":
            axis.axhline(noise_rms_mm, color="k", ls=":", lw=1, label=f"noise RMS (epoch 75) {noise_rms_mm:.1f} mm")
            axis.axhline(np.median(truth_noisy_misfit_mm), color="tab:red", ls=":", lw=1,
                         label=f"TRUE-param misfit (noisy) {np.median(truth_noisy_misfit_mm):.1f} mm")
        if metric == "flux_err_rms_m3_per_yr":
            axis.set_yscale("log")
        axis.set_ylabel(label)
        tidy_weight_axis(axis)
    axes[0, 0].legend(fontsize=8)
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("dV flux-band weight sweep (stage 1, plausible band): line = median of 3 seeds, dots = seeds; "
                 "w=1.5e4 from the earlier campaign", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "S1_metrics_vs_weight.png"), dpi=150)
    plt.close(fig)

    # --- [5/7] S2 dV(t) per weight ---
    print("[5/7] S2 dV(t) per weight...")
    fig, axes = plt.subplots(2, len(weights), figsize=(3.2 * len(weights), 7.5), sharex=True, sharey="row")
    for row_index, cube in enumerate((clean_cube, noisy_cube)):
        truth = truths[cube]
        for col_index, weight in enumerate(weights):
            axis = axes[row_index, col_index]
            shade_pause(axis, truth)
            axis.plot(truth["dates"], truth["params"][:, 3] / 1e6, "k-", lw=2, label="truth", zorder=5)
            for seed in SEEDS:
                axis.plot(truth["dates"], runs[(cube, weight, seed)]["params"][:, 3] / 1e6,
                          color=weight_colours[weight], lw=1, alpha=0.85, label=f"seed {seed}")
            axis.set_title(f"{CUBES[cube]} / w={weight_label(weight)}"
                           + ("  [PICK]" if weight == chosen else ""), fontsize=9)
            axis.grid(alpha=0.3)
            axis.xaxis.set_major_locator(mdates.YearLocator())
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            if col_index == 0:
                axis.set_ylabel("Cumulative dV (10$^6$ m$^3$)")
            if row_index == 1:
                axis.set_xlabel("Date")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "S2_dV_timeseries_per_weight.png"), dpi=150)
    plt.close(fig)

    # --- [6/7] S3 interval flux per weight (noisy + clean) ---
    print("[6/7] S3 interval flux per weight...")
    dt_years = np.diff(t_days) / DAYS_PER_YEAR
    fig, axes = plt.subplots(2, len(weights), figsize=(3.2 * len(weights), 7.5), sharex=True)
    for row_index, cube in enumerate((clean_cube, noisy_cube)):
        truth = truths[cube]
        mid_dates = [truth["dates"][i] + (truth["dates"][i + 1] - truth["dates"][i]) / 2 for i in range(len(dt_years))]
        true_flux = np.diff(truth["params"][:, 3]) / dt_years / 1e6
        for col_index, weight in enumerate(weights):
            axis = axes[row_index, col_index]
            shade_pause(axis, truth)
            axis.axhspan(plausible_band[0] / 1e6, plausible_band[1] / 1e6, color="tab:blue", alpha=0.15,
                         label="plausible band")
            for seed in SEEDS:
                est_flux = np.diff(runs[(cube, weight, seed)]["params"][:, 3]) / dt_years / 1e6
                axis.plot(mid_dates, est_flux, ".-", color=weight_colours[weight], lw=0.6, ms=3, alpha=0.85)
            axis.step(mid_dates, true_flux, "k-", where="mid", lw=1.5, label="truth")
            axis.axhline(0, color="k", lw=0.5)
            axis.set_ylim((-30, 250) if row_index == 0 else (-500, 500))
            axis.set_title(f"{CUBES[cube]} / w={weight_label(weight)}", fontsize=9)
            axis.grid(alpha=0.3)
            axis.xaxis.set_major_locator(mdates.YearLocator())
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            if col_index == 0:
                axis.set_ylabel("Interval flux dV/dt (10$^6$ m$^3$/yr)")
            if row_index == 1:
                axis.set_xlabel("Date (interval midpoint)")
    axes[0, 0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "S3_interval_flux_per_weight.png"), dpi=150)
    plt.close(fig)

    # --- [7/7] S4/S5 param recovery per cube (all weights) ---
    print("[7/7] S4/S5 param recovery per cube...")
    param_labels = {"xcen": "x (km)", "ycen": "y (km)", "d": "Depth (km)", "dV": "dV (10$^6$ m$^3$)"}
    param_scales = {"xcen": 1e3, "ycen": 1e3, "d": 1e3, "dV": 1e6}
    for figure_tag, cube in (("S4", clean_cube), ("S5", noisy_cube)):
        truth = truths[cube]
        fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
        for param_index, (axis, param) in enumerate(zip(axes, PARAMS)):
            shade_pause(axis, truth)
            for weight in weights:
                for seed in SEEDS:
                    axis.plot(truth["dates"], runs[(cube, weight, seed)]["params"][:, param_index]
                              / param_scales[param], color=weight_colours[weight], lw=0.8, alpha=0.75,
                              label=f"w={weight_label(weight)}" if seed == 1 else None)
            axis.plot(truth["dates"], truth["params"][:, param_index] / param_scales[param],
                      "k-", lw=2, label="truth", zorder=5)
            axis.set_ylabel(param_labels[param])
            axis.grid(alpha=0.3)
        axes[0].legend(fontsize=7, ncol=5, loc="upper right")
        axes[0].set_title(f"{CUBES[cube]}: encoder output (no refinement), 3 seeds per weight")
        axes[-1].set_xlabel("Date")
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{figure_tag}_param_recovery_{CUBES[cube].split()[0]}.png"), dpi=150)
        plt.close(fig)

    print(f"Done in {time.time() - t_start:.1f}s. Output saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
