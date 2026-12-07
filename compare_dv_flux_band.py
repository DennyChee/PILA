#!/usr/bin/env python3
# Usage:       PYTHONPATH=$PWD conda run -n pila python -u compare_dv_flux_band.py \
#                  [--saved-root saved/dv_flux_band] [--out-dir figures/dv_flux_band/compare]
# Description: Compare the dV flux-band test runs (generate_dv_flux_jobs.py: 4 arms
#              baseline / plausible / loose / tight x clean + noisy 13 dB irregular-date
#              Mogi cubes x 3 seeds). Reads each run's per-epoch encoder output
#              (uspace_series.csv, amortised, no refinement) and training log, and makes:
#                F1 dV(t) vs truth            F2 interval flux dV/dt vs each arm's band
#                F3 summary metrics           F4 penalty share of rec_loss (from logs)
#                F5 param recovery x/y/d/dV per cube (all arms, all seeds, date axis)
#              plus runs.csv (one row per run) and timing in the same CSV.
# Date:        2026-12-07
#
# Scientific conventions / assumptions (stated explicitly):
#   - Mogi params: xcen, ycen, depth d in METRES (uspace_series.csv and truth JSON),
#     dV in m^3 (chamber volume; chamber_ratio = 1 for synthetics).
#   - Truth dV(t) is cumulative volume from 0 on day 0: inflow Q = 3e7 m^3/yr on days
#     0-600 and 850-1038, zero in between (pause). Geometry is static (3, 3, 3 km).
#   - Interval flux = (dV[i+1] - dV[i]) / dt_i in m^3/yr with dt from the acquisition
#     dates (irregular: 6, 12, 24 and one 90-day gap).
#   - Every arm is scored against the PLAUSIBLE band (contains truth); the arm's own
#     band is also stored (frac_in_own_band) with truth's own-band fraction alongside
#     (tight band EXCLUDES the true inflow 3e7 m^3/yr by design).
#   - Penalty shares are taken at the model_best epoch (min val_rec_loss), the
#     checkpoint the series was dumped from. Baseline also differs from band arms by
#     curvature on dV (include_dv); band arms have that off (trainer forbids both).
#   - dV relative error excludes epoch 0 (true dV = 0 -> undefined).
#   - No seed pick from truth: all 3 seeds are shown; summary = median over seeds.

import argparse
import glob
import json
import os
import re
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Test design (mirrors generate_dv_flux_jobs.py) ---
CUBES = {"marapi_mogi_flux_irregular_clean": "clean",
         "marapi_mogi_flux_irregular": "noisy 13 dB"}
ARMS = ["baseline", "plausible", "loose", "tight"]
ARM_COLOURS = {"baseline": "0.35", "plausible": "tab:blue", "loose": "tab:green", "tight": "tab:red"}
FLUX_FILES = {"plausible": "configs/magma_flux/synthetic_flux_irregular_plausible.json",
              "loose": "configs/magma_flux/synthetic_flux_irregular_loose.json",
              "tight": "configs/magma_flux/synthetic_flux_irregular_tight.json"}
SEEDS = [1, 2, 3]
DAYS_PER_YEAR = 365.25
PARAMS = ["xcen", "ycen", "d", "dV"]


def load_flux_band(arm):
    """Return (q_min, q_max) chamber flux band in m^3/yr for an arm; None for baseline.

    Inputs: arm name. Reads the per-arm magma_flux JSON and divides by chamber_ratio,
    exactly as the trainer does (_init_dv_flux_band).
    """
    if arm not in FLUX_FILES:
        return None
    flux_path = FLUX_FILES[arm]
    if not os.path.exists(flux_path):
        raise FileNotFoundError(flux_path)
    with open(flux_path) as flux_file:
        flux_cfg = json.load(flux_file)
    if flux_cfg.get("volume_floor_m3", 0.0) != 0.0:
        raise ValueError(f"{flux_path}: non-zero floor not handled by this compare script")
    ratio = float(flux_cfg["chamber_ratio"])
    return (float(flux_cfg["q_min_magma_m3_per_yr"]) / ratio,
            float(flux_cfg["q_max_magma_m3_per_yr"]) / ratio)


def load_truth(cube):
    """Load truth JSON for a cube -> dict with dates (datetime), t_days, params [T,4] (m, m^3)."""
    truth_path = f"synthetic/cubes/{cube}/{cube}_truth.json"
    if not os.path.exists(truth_path):
        raise FileNotFoundError(truth_path)
    with open(truth_path) as truth_file:
        truth = json.load(truth_file)
    if truth["param_names"] != PARAMS:
        raise ValueError(f"{truth_path}: unexpected param_names {truth['param_names']}")
    return {"dates": [datetime.strptime(date_str, "%Y-%m-%d") for date_str in truth["epochs"]],
            "date_strings": truth["epochs"],
            "t_days": np.asarray(truth["t_days"], dtype=float),
            "params": np.asarray(truth["params_per_epoch"], dtype=float)}


def parse_best_epoch_losses(info_log_path):
    """Parse every epoch block of info.log and return the one model_best.pth came from.

    model_best.pth = epoch with the lowest val_rec_loss (trainer monitor 'min
    val_rec_loss', project default). uspace_series.csv is dumped from that checkpoint,
    so penalty shares must come from the SAME epoch, not the last one.
    Returns dict of floats (train metrics + 'epoch', 'last_epoch'); nan/inf parsed.
    """
    with open(info_log_path) as log_file:
        log_lines = log_file.readlines()
    blocks, current = [], None
    number_pattern = r"([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))"
    for line in log_lines:
        match = re.search(r"INFO -\s+(\w+)\s*:\s*" + number_pattern + r"\s*$", line)
        if not match:
            continue
        key, value = match.group(1), float(match.group(2))
        if key == "epoch":
            current = {"epoch": int(value)}
            blocks.append(current)
        elif current is not None:
            current[key] = value
    if not blocks:
        raise ValueError(f"no epoch block in {info_log_path}")
    with_val = [block for block in blocks if np.isfinite(block.get("val_rec_loss", np.nan))]
    if not with_val:
        raise ValueError(f"{info_log_path}: no finite val_rec_loss -> cannot identify model_best epoch")
    best = dict(min(with_val, key=lambda block: block["val_rec_loss"]))
    best["last_epoch"] = blocks[-1]["epoch"]
    for required in ("rec_loss", "dv_l1_penalty", "temporal_smoothness"):
        if not np.isfinite(best.get(required, np.nan)):
            raise ValueError(f"{info_log_path}: epoch {best['epoch']} has missing/non-finite {required}")
    return best


def load_run(saved_root, cube, arm, seed, truth):
    """Load one run's encoder series + log metrics + timing, with sanity checks.

    Returns dict: params [T,4] (m, m^3), losses dict, config weights, train_sec.
    """
    seed_dir = os.path.join(saved_root, cube, arm, f"seed{seed}")
    series_path = os.path.join(seed_dir, "uspace_series.csv")
    if not os.path.exists(series_path):
        raise FileNotFoundError(series_path)
    series = pd.read_csv(series_path)
    # Sanity: same dates, same order, finite values.
    if list(series["date"]) != truth["date_strings"]:
        raise ValueError(f"{series_path}: dates do not match truth")
    params = series[PARAMS].to_numpy(dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(f"{series_path}: non-finite parameters")

    info_logs = glob.glob(os.path.join(seed_dir, "*", "*", "log", "info.log"))
    usage_files = glob.glob(os.path.join(seed_dir, "*", "*", "models", "compute_usage.json"))
    configs = glob.glob(os.path.join(seed_dir, "*", "*", "models", "config.json"))
    if len(info_logs) != 1 or len(usage_files) != 1 or len(configs) != 1:
        raise ValueError(f"{seed_dir}: expected exactly one run (logs={len(info_logs)}, "
                         f"usage={len(usage_files)}, config={len(configs)})")
    losses = parse_best_epoch_losses(info_logs[0])
    best_ckpts = glob.glob(os.path.join(seed_dir, "*", "*", "models", "model_best.pth"))
    if len(best_ckpts) != 1 or os.path.getmtime(series_path) < os.path.getmtime(best_ckpts[0]):
        raise ValueError(f"{seed_dir}: uspace_series.csv missing model_best.pth or older than it (stale dump?)")
    with open(usage_files[0]) as usage_file:
        train_sec = float(json.load(usage_file)["train_sec"])
    with open(configs[0]) as config_file:
        phys_cfg = json.load(config_file)["trainer"]["phys_vae"]
    flux_cfg = phys_cfg.get("dv_flux_penalty", {}) or {}
    # Sanity: arm <-> config consistency (band on only in band arms, right file).
    if arm == "baseline":
        if flux_cfg.get("enabled", False):
            raise ValueError(f"{seed_dir}: baseline has flux band enabled")
    else:
        if not flux_cfg.get("enabled", False) or flux_cfg.get("flux_file") != FLUX_FILES[arm]:
            raise ValueError(f"{seed_dir}: flux config mismatch {flux_cfg}")
    return {"params": params, "losses": losses, "train_sec": train_sec,
            "w_curv": float(phys_cfg.get("temporal_smoothness_weight", 0.0)),
            "w_dvl1": float(phys_cfg.get("dv_l1_weight", 0.0)),
            "w_flux": float(flux_cfg.get("weight", 0.0)) if flux_cfg.get("enabled", False) else 0.0,
            "curv_include_dv": bool(phys_cfg.get("temporal_smoothness_include_dv", False))}


def fraction_in_band(steps_m3, dt_years, band, tolerance_m3):
    """Fraction of intervals whose dV step lies in [Q_min*dt, Q_max*dt] +/- tolerance (m^3)."""
    return float(np.mean((steps_m3 >= band[0] * dt_years - tolerance_m3)
                         & (steps_m3 <= band[1] * dt_years + tolerance_m3)))


def run_metrics(run, truth, own_band, plausible_band):
    """Scalar metrics for one run vs truth.

    Inputs: run dict, truth dict, own_band = the arm's (q_min, q_max) in m^3/yr (None for
    baseline), plausible_band = the reference band (contains truth) for every arm.
    In-band tests allow a tolerance of 1e-4 x final true dV (~6e3 m^3) so float32 /
    CSV round-off on band-edge steps is not counted as a violation.
    Output dict (see keys). Relative dV error excludes epoch 0 (truth 0) and is noisy at
    early dates where true dV is small, so dv_abserr_over_final is also given.
    """
    est, tru = run["params"], truth["params"]
    dt_years = np.diff(truth["t_days"]) / DAYS_PER_YEAR
    step_est_m3, step_true_m3 = np.diff(est[:, 3]), np.diff(tru[:, 3])
    final_true_dv_m3 = tru[-1, 3]
    tolerance_m3 = 1e-4 * final_true_dv_m3
    rel_dv = np.abs(est[1:, 3] - tru[1:, 3]) / tru[1:, 3]
    loc_err_m = np.hypot(est[:, 0] - tru[:, 0], est[:, 1] - tru[:, 1])
    return {"dv_relerr_median": float(np.median(rel_dv)),
            "dv_signed_relerr_last": float((est[-1, 3] - final_true_dv_m3) / final_true_dv_m3),
            "dv_abserr_over_final_median": float(np.median(np.abs(est[:, 3] - tru[:, 3])) / final_true_dv_m3),
            "dv_pass50_frac": float(np.mean(rel_dv < 0.5)),
            "loc_err_median_m": float(np.median(loc_err_m)),
            "depth_abserr_median_m": float(np.median(np.abs(est[:, 2] - tru[:, 2]))),
            "depth_signed_err_median_m": float(np.median(est[:, 2] - tru[:, 2])),
            "n_negative_steps": int(np.sum(step_est_m3 < -tolerance_m3)),
            "n_steps": int(step_est_m3.size),
            "frac_in_plausible_band": fraction_in_band(step_est_m3, dt_years, plausible_band, tolerance_m3),
            "frac_in_own_band": (fraction_in_band(step_est_m3, dt_years, own_band, tolerance_m3)
                                 if own_band is not None else np.nan),
            "truth_frac_in_own_band": (fraction_in_band(step_true_m3, dt_years, own_band, tolerance_m3)
                                       if own_band is not None else np.nan),
            "flux_err_rms_m3_per_yr": float(np.sqrt(np.mean(((step_est_m3 - step_true_m3) / dt_years) ** 2)))}


def shade_pause(axis, truth):
    """Grey-shade the true no-inflow pause (days 600-850) on a date axis."""
    day0 = truth["dates"][0]
    axis.axvspan(day0 + pd.Timedelta(days=600), day0 + pd.Timedelta(days=850),
                 color="0.9", zorder=0, label="true pause (Q = 0)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-root", default="saved/dv_flux_band")
    parser.add_argument("--out-dir", default="figures/dv_flux_band/compare")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # --- [1/6] Load truth, bands, runs ---
    print(f"[1/6] Loading truth, flux bands and {len(CUBES) * len(ARMS) * len(SEEDS)} runs...")
    bands = {arm: load_flux_band(arm) for arm in ARMS}
    truths = {cube: load_truth(cube) for cube in CUBES}
    # Both cubes share calendar + truth parameters (clean/noisy twins).
    if not np.array_equal(truths[list(CUBES)[0]]["params"], truths[list(CUBES)[1]]["params"]):
        raise ValueError("clean and noisy truth parameters differ")
    runs, rows = {}, []
    for cube in CUBES:
        for arm in ARMS:
            for seed in SEEDS:
                run = load_run(args.saved_root, cube, arm, seed, truths[cube])
                runs[(cube, arm, seed)] = run
                losses = run["losses"]
                rec = losses["rec_loss"]
                row = {"cube": cube, "noise": CUBES[cube], "arm": arm, "seed": seed,
                       "scored_epoch_model_best": losses["epoch"], "last_epoch": losses["last_epoch"], "train_sec": run["train_sec"],
                       "rec_loss": rec,
                       # Weighted penalty share of rec_loss (%) at the model_best epoch
                       # (the checkpoint uspace_series.csv was dumped from).
                       "share_flux_pct": 100 * run["w_flux"] * losses.get("dv_flux_penalty", 0.0) / rec,
                       "share_curv_pct": 100 * run["w_curv"] * losses.get("temporal_smoothness", 0.0) / rec,
                       "share_dvl1_pct": 100 * run["w_dvl1"] * losses.get("dv_l1_penalty", 0.0) / rec,
                       "flux_frac_outside_train_best_epoch": losses.get("dv_flux_frac_outside", np.nan),
                       "curv_include_dv": run["curv_include_dv"]}
                row.update(run_metrics(run, truths[cube], bands[arm], bands["plausible"]))
                rows.append(row)
    table = pd.DataFrame(rows)
    print(f"  Loaded: {len(runs)} runs, {truths[list(CUBES)[0]]['params'].shape[0]} epochs each")
    csv_path = os.path.join(args.out_dir, "runs.csv")
    table.to_csv(csv_path, index=False, float_format="%.6g")
    print(f"  Wrote {csv_path}")

    # --- [2/6] F1 dV(t) vs truth ---
    print("[2/6] F1 dV time series...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for axis, cube in zip(axes, CUBES):
        truth = truths[cube]
        shade_pause(axis, truth)
        axis.plot(truth["dates"], truth["params"][:, 3] / 1e6, "k-", lw=2.5, label="truth", zorder=5)
        for arm in ARMS:
            for seed in SEEDS:
                axis.plot(truth["dates"], runs[(cube, arm, seed)]["params"][:, 3] / 1e6,
                          color=ARM_COLOURS[arm], lw=1, alpha=0.8,
                          label=arm if seed == 1 else None)
        axis.set_title(f"{CUBES[cube]}: encoder dV (3 seeds per arm)")
        axis.set_xlabel("Date")
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Cumulative dV (10$^6$ m$^3$)")
    axes[0].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "F1_dV_timeseries.png"), dpi=150)
    plt.close(fig)

    # --- [3/6] F2 interval flux vs band ---
    print("[3/6] F2 interval flux vs bands...")
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    for row_index, cube in enumerate(CUBES):
        truth = truths[cube]
        dt_years = np.diff(truth["t_days"]) / DAYS_PER_YEAR
        interval_mid_dates = [truth["dates"][i] + (truth["dates"][i + 1] - truth["dates"][i]) / 2
                              for i in range(len(dt_years))]
        true_flux = np.diff(truth["params"][:, 3]) / dt_years / 1e6
        for col_index, arm in enumerate(ARMS):
            axis = axes[row_index, col_index]
            shade_pause(axis, truth)
            if bands[arm] is not None:
                axis.axhspan(bands[arm][0] / 1e6, bands[arm][1] / 1e6, color=ARM_COLOURS[arm],
                             alpha=0.15, label=f"band [0, {bands[arm][1]/1e6:.0f}]")
            for seed in SEEDS:
                est_flux = np.diff(runs[(cube, arm, seed)]["params"][:, 3]) / dt_years / 1e6
                axis.plot(interval_mid_dates, est_flux, ".-", color=ARM_COLOURS[arm], lw=0.6, ms=3,
                          alpha=0.8, label=f"seed {seed}" if seed == 1 else None)
            axis.step(interval_mid_dates, true_flux, "k-", where="mid", lw=1.8, label="truth")
            axis.axhline(0, color="k", lw=0.5)
            y_limits = (-30, 250) if row_index == 0 else (-1500, 1500)
            all_flux = np.concatenate([np.diff(runs[(cube, arm, seed)]["params"][:, 3]) / dt_years / 1e6
                                       for seed in SEEDS])
            clipped_pct = 100 * np.mean((all_flux < y_limits[0]) | (all_flux > y_limits[1]))
            axis.set_title(f"{CUBES[cube]} / {arm}" + (f"  ({clipped_pct:.0f} % of points off-axis)"
                                                       if clipped_pct > 0 else ""), fontsize=9)
            axis.grid(alpha=0.3)
            # Yearly ticks only: monthly labels overlap in these narrow panels.
            axis.xaxis.set_major_locator(mdates.YearLocator())
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            if row_index == 0:
                axis.set_ylim(-30, 250)  # clean: band edges + truth visible
            else:
                axis.set_ylim(-1500, 1500)  # noisy: steps are ~10x larger than the band
            if col_index == 0:
                axis.set_ylabel("Interval flux dV/dt (10$^6$ m$^3$/yr)")
            if row_index == 1:
                axis.set_xlabel("Date (interval midpoint)")
            axis.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "F2_interval_flux_vs_band.png"), dpi=150)
    plt.close(fig)

    # --- [4/6] F3 summary metrics ---
    print("[4/6] F3 summary metrics...")
    n_intervals = len(truths[list(CUBES)[0]]["t_days"]) - 1
    metric_specs = [("dv_abserr_over_final_median", "median |dV err| / final true dV"),
                    ("dv_pass50_frac", "fraction of dates |dV err| < 50 %"),
                    ("frac_in_plausible_band", "fraction of intervals in PLAUSIBLE band\n(contains truth; same for all arms)"),
                    ("n_negative_steps", f"negative dV steps (truth: 0 of {n_intervals})"),
                    ("flux_err_rms_m3_per_yr", "RMS interval-flux error (m$^3$/yr)"),
                    ("loc_err_median_m", "median location error (m)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    bar_width = 0.38
    for axis, (metric, label) in zip(axes.ravel(), metric_specs):
        for cube_index, cube in enumerate(CUBES):
            for arm_index, arm in enumerate(ARMS):
                values = table[(table.cube == cube) & (table.arm == arm)][metric].to_numpy()
                x_pos = arm_index + (cube_index - 0.5) * bar_width
                axis.bar(x_pos, np.median(values), bar_width, color=ARM_COLOURS[arm],
                         alpha=1.0 if cube_index else 0.45, edgecolor="k", lw=0.5)
                axis.plot([x_pos] * len(values), values, "k.", ms=4)
        axis.set_xticks(range(len(ARMS)))
        axis.set_xticklabels(ARMS)
        axis.set_ylabel(label)
        axis.grid(alpha=0.3, axis="y")
    axes[0, 0].set_title("bar = median of n=3 seeds; light = clean, dark = noisy 13 dB; dots = seeds", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "F3_summary_metrics.png"), dpi=150)
    plt.close(fig)

    # --- [5/6] F4 penalty shares ---
    print("[5/6] F4 penalty share of rec_loss (last training epoch)...")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    share_specs = [("share_flux_pct", "flux band"), ("share_curv_pct", "curvature"),
                   ("share_dvl1_pct", "dV-L1(u)")]
    for axis, cube in zip(axes, CUBES):
        for arm_index, arm in enumerate(ARMS):
            subset = table[(table.cube == cube) & (table.arm == arm)]
            for term_index, (column, term_label) in enumerate(share_specs):
                x_pos = arm_index + (term_index - 1) * 0.27
                axis.bar(x_pos, subset[column].median(), 0.27, color=f"C{term_index}",
                         edgecolor="k", lw=0.5, label=term_label if arm_index == 0 else None)
                axis.plot([x_pos] * len(subset), subset[column], "k.", ms=4)
        axis.set_xticks(range(len(ARMS)))
        axis.set_xticklabels(ARMS)
        axis.set_title(f"{CUBES[cube]}: weighted penalty / rec_loss (model_best epoch)")
        axis.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Share of rec_loss at model_best epoch (%)")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "F4_penalty_share.png"), dpi=150)
    plt.close(fig)

    # --- [6/6] F5 param recovery per cube ---
    print("[6/6] F5 param recovery per cube...")
    param_labels = {"xcen": "x (km)", "ycen": "y (km)", "d": "Depth (km)", "dV": "dV (10$^6$ m$^3$)"}
    param_scales = {"xcen": 1e3, "ycen": 1e3, "d": 1e3, "dV": 1e6}
    for cube in CUBES:
        truth = truths[cube]
        fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
        for param_index, (axis, param) in enumerate(zip(axes, PARAMS)):
            shade_pause(axis, truth)
            for arm in ARMS:
                for seed in SEEDS:
                    axis.plot(truth["dates"], runs[(cube, arm, seed)]["params"][:, param_index]
                              / param_scales[param], color=ARM_COLOURS[arm], lw=0.9, alpha=0.8,
                              label=arm if seed == 1 else None)
            axis.plot(truth["dates"], truth["params"][:, param_index] / param_scales[param],
                      "k-", lw=2, label="truth", zorder=5)
            axis.set_ylabel(param_labels[param])
            axis.grid(alpha=0.3)
        axes[0].legend(fontsize=8, ncol=6, loc="upper right")
        axes[0].set_title(f"{cube}: encoder output (no refinement), 3 seeds per arm")
        axes[-1].set_xlabel("Date")
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"F5_param_recovery_{CUBES[cube].split()[0]}.png"), dpi=150)
        plt.close(fig)

    # --- Console summary ---
    summary = table.groupby(["noise", "arm"])[["dv_abserr_over_final_median", "dv_pass50_frac", "frac_in_plausible_band",
                                               "n_negative_steps", "share_flux_pct", "share_dvl1_pct",
                                               "train_sec"]].median()
    print(summary.round(3).to_string())
    print(f"Done in {time.time() - t_start:.1f}s. Output saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
