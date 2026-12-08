#!/usr/bin/env python3
# Usage:       PYTHONPATH=$PWD conda run -n pila python -u compare_dv_flux_before_after.py \
#                  [--out-dir figures/dv_flux_band/before_after] [--map-seed 1]
# Description: BEFORE vs AFTER the dV flux-band change on the irregular-date Mogi cubes
#              (clean + noisy 13 dB), laid out like the multisource per-album figures:
#                <cube>_data_qa.png         truth series + noise-free / input maps at 4 dates
#                <cube>_param_recovery.png  truth vs BEFORE vs AFTER per parameter (3 seeds each)
#                <cube>_recon_maps.png      input / model / residual at 6 dates for both methods
#              plus before_after_summary.csv/.png (median-of-3-seeds metrics, both cubes).
#              BEFORE = old standard recipe: dV curvature 15000 (include_dv) + dV-L1(u) 300
#                       (saved/dv_flux_band/<cube>/baseline, 2026-12-01).
#              AFTER  = flux band, plausible (Q_max 4.5e7 m^3/yr), w = 1.5e7, dV curvature off,
#                       dV-L1(u) 300 (saved/dv_flux_band_sweep/<cube>/plausible_w1.5e7).
#              Geometry curvature 15000 is on in both. Encoder output, no refinement.
# Date:        2026-12-08
#
# Recon maps: model = Mogi LOS forward of the encoder params (PHYSICS ONLY; the low-rank residual
#   is not saved in uspace_series.csv), residual = input - physics. One seed (--map-seed) per method.
# Conventions: params in m / m^3; LOS positive = toward satellite (MintPy enu2los); cube m -> mm.
# Run from the repo root.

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
import pandas as pd

from matplotlib.colors import SymLogNorm

from compare_dv_flux_band import (CUBES, DAYS_PER_YEAR, PARAMS, load_flux_band, load_truth, run_metrics,
                                  shade_pause)
from compare_dv_flux_sweep import SEEDS, build_los_operator, load_sweep_run, physics_misfit_mm
from synthetic.forward_numpy import mogi

METHODS = {
    "before": {"label": "BEFORE: dV curvature 15000", "colour": "tab:orange",
               "root": "saved/dv_flux_band/{cube}/baseline/seed{seed}"},
    "after": {"label": "AFTER: flux band w=1.5e7 (plausible)", "colour": "tab:blue",
              "root": "saved/dv_flux_band_sweep/{cube}/plausible_w1.5e7/seed{seed}"},
}
AFTER_WEIGHT = 1.5e7


def load_before_run(seed_dir, truth):
    """Load a BEFORE (baseline) run: encoder params [T,4] + config check (dV curvature on, band off)."""
    series_path = os.path.join(seed_dir, "uspace_series.csv")
    if not os.path.exists(series_path):
        raise FileNotFoundError(series_path)
    series = pd.read_csv(series_path)
    if list(series["date"]) != truth["date_strings"]:
        raise ValueError(f"{series_path}: dates do not match truth")
    configs = [os.path.join(root, name) for root, _, names in os.walk(seed_dir) for name in names
               if name == "config.json" and root.endswith("models")]
    best_ckpts = [os.path.join(os.path.dirname(path), "model_best.pth") for path in configs]
    if len(configs) != 1 or not os.path.exists(best_ckpts[0]):
        raise ValueError(f"{seed_dir}: expected exactly one run with model_best.pth")
    if os.path.getmtime(series_path) < os.path.getmtime(best_ckpts[0]):
        raise ValueError(f"{seed_dir}: uspace_series.csv older than model_best.pth (stale dump?)")
    with open(configs[0]) as config_file:
        phys = json.load(config_file)["trainer"]["phys_vae"]
    if not phys.get("temporal_smoothness_include_dv") or (phys.get("dv_flux_penalty") or {}).get("enabled"):
        raise ValueError(f"{seed_dir}: not the BEFORE recipe (needs dV curvature on, band off)")
    if phys["temporal_smoothness_weight"] != 15000.0 or phys["dv_l1_weight"] != 300.0:
        raise ValueError(f"{seed_dir}: unexpected regulariser weights")
    params = series[PARAMS].to_numpy(dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(f"{series_path}: non-finite parameters")
    return {"params": params}


def date_axis(axis):
    """Readable date ticks (auto locator + concise labels) instead of repeated year labels."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def mogi_los_map_mm(params_row, operator, grid_shape):
    """Mogi LOS (mm, + toward satellite) for one date's params on the full 2-D grid (NaN off-mask)."""
    east_m, north_m, los_e, los_n, los_u, mask = operator
    xcen_m, ycen_m, depth_m, dv_m3 = params_row
    u_east_mm, u_north_mm, u_up_mm = mogi(east_m, north_m, xcen_m, ycen_m, depth_m, dv_m3)
    los_map_mm = np.full(grid_shape, np.nan)
    los_map_mm[mask] = u_east_mm * los_e + u_north_mm * los_n + u_up_mm * los_u
    return los_map_mm


def main():
    parser = argparse.ArgumentParser(description="dV flux band: before vs after figures")
    parser.add_argument("--out-dir", default="figures/dv_flux_band/before_after")
    parser.add_argument("--map-seed", type=int, default=1, help="seed shown in the recon maps")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # --- [1/5] Truth, data cubes, LOS operator, grid coordinates ---
    print("[1/5] Loading truth, cubes and LOS operator...")
    truths = {cube: load_truth(cube) for cube in CUBES}
    clean_cube = [cube for cube in CUBES if "clean" in cube][0]
    noisy_cube = [cube for cube in CUBES if "clean" not in cube][0]
    # The two cubes are twins (same truth + calendar); everything below relies on it.
    for key in ("params", "t_days"):
        if not np.array_equal(truths[clean_cube][key], truths[noisy_cube][key]):
            raise ValueError(f"clean and noisy truth '{key}' differ")
    if truths[clean_cube]["date_strings"] != truths[noisy_cube]["date_strings"]:
        raise ValueError("clean and noisy dates differ")
    plausible_band = load_flux_band("plausible")          # (q_min, q_max) m^3/yr
    true_params = truths[clean_cube]["params"]
    t_days = truths[clean_cube]["t_days"]
    dates = truths[clean_cube]["dates"]
    truth_meta, maps_mm, data_mm, operator = {}, {}, {}, None
    for cube in CUBES:
        with open(f"synthetic/cubes/{cube}/{cube}_truth.json") as truth_file:
            truth_meta[cube] = json.load(truth_file)
        h5_path = truth_meta[cube]["timeseries_h5"]
        if not os.path.exists(h5_path):
            raise FileNotFoundError(h5_path)
        if operator is None:
            operator = build_los_operator(truth_meta[cube]["base_scene"])
        with h5py.File(h5_path, "r") as h5_file:
            cube_m = np.array(h5_file["timeseries"], dtype=np.float64)   # 76 x 128 x 128: small, fine in RAM
        print(f"  Loaded {h5_path}: shape={cube_m.shape}, dtype={cube_m.dtype}")
        maps_mm[cube] = np.where(operator[5][None], cube_m * 1000.0, np.nan)   # m -> mm, NaN off-mask
        data_mm[cube] = cube_m[:, operator[5]] * 1000.0
    noise_rms_mm = float(truth_meta[noisy_cube]["noise"]["noise_rms_mm"])
    grid_shape = operator[5].shape
    # Full 2-D east/north (km) for map axes: rebuild from the masked vectors (mask is all-True here).
    east_km = np.full(grid_shape, np.nan)
    north_km = np.full(grid_shape, np.nan)
    east_km[operator[5]] = operator[0] / 1e3
    north_km[operator[5]] = operator[1] / 1e3
    extent_km = [np.nanmin(east_km), np.nanmax(east_km), np.nanmin(north_km), np.nanmax(north_km)]
    # Row order of the grid: north decreases with row index if Y_STEP < 0 -> origin 'upper' is correct.
    origin = "upper" if north_km[0, 0] > north_km[-1, 0] else "lower"
    # Sanity: own Mogi render reproduces the clean cube with the TRUE params.
    render_err_mm = np.nanmax(np.abs(mogi_los_map_mm(true_params[-1], operator, grid_shape) - maps_mm[clean_cube][-1]))
    print(f"  Render check, last date: max |own Mogi - clean cube| = {render_err_mm:.4f} mm")
    if render_err_mm > 0.05:
        raise ValueError("own Mogi render does not reproduce the clean cube")

    # --- [2/5] Load BEFORE / AFTER runs + metrics ---
    print(f"[2/5] Loading {len(CUBES) * len(METHODS) * len(SEEDS)} runs...")
    runs, rows = {}, []
    for cube in CUBES:
        for method, spec in METHODS.items():
            for seed in SEEDS:
                seed_dir = spec["root"].format(cube=cube, seed=seed)
                if method == "before":
                    run = load_before_run(seed_dir, truths[cube])
                else:
                    run = load_sweep_run(seed_dir, AFTER_WEIGHT, truths[cube])
                    config_path = [os.path.join(root, "config.json") for root, _, names in os.walk(seed_dir)
                                   if "config.json" in names and root.endswith("models")][0]
                    with open(config_path) as config_file:
                        phys = json.load(config_file)["trainer"]["phys_vae"]
                    if (phys["temporal_smoothness_include_dv"] or phys["dv_l1_weight"] != 300.0
                            or phys["temporal_smoothness_weight"] != 15000.0):
                        raise ValueError(f"{seed_dir}: not the AFTER recipe (dV curvature off, dV-L1 300, curv 15000)")
                runs[(cube, method, seed)] = run
                metrics = run_metrics(run, truths[cube], None, plausible_band)
                misfit_mm = physics_misfit_mm(run["params"], data_mm[cube], operator)
                loc_err_m = np.hypot(run["params"][:, 0] - true_params[:, 0], run["params"][:, 1] - true_params[:, 1])
                rows.append({"cube": cube, "noise": CUBES[cube], "method": method, "seed": seed,
                             "dv_err_pct": 100 * metrics["dv_abserr_over_final_median"],
                             "end_dv_err_pct": 100 * metrics["dv_signed_relerr_last"],
                             "flux_err_rms_1e6_m3_per_yr": metrics["flux_err_rms_m3_per_yr"] / 1e6,
                             "n_negative_steps": metrics["n_negative_steps"],
                             "loc_err_median_m": float(np.median(loc_err_m)),
                             "depth_abserr_median_m": metrics["depth_abserr_median_m"],
                             "phys_misfit_rms_mm": float(np.sqrt(np.mean(misfit_mm ** 2)))})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out_dir, "before_after_runs.csv"), index=False, float_format="%.6g")
    summary = table.groupby(["noise", "method"]).median(numeric_only=True).drop(columns="seed")
    summary.to_csv(os.path.join(args.out_dir, "before_after_summary.csv"), float_format="%.6g")
    print(summary.round(2).to_string())

    # --- [3/5] Summary bar chart ---
    print("[3/5] Summary figure...")
    metric_specs = [("dv_err_pct", "median |dV err| (% of final)"),
                    ("end_dv_err_pct", "end-of-series dV err (%)"),
                    ("flux_err_rms_1e6_m3_per_yr", "RMS flux err (10$^6$ m$^3$/yr)"),
                    ("n_negative_steps", "negative dV steps (truth 0, of 75)"),
                    ("loc_err_median_m", "median location err (m)"),
                    ("depth_abserr_median_m", "median |depth err| (m)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, (metric, label) in zip(axes.ravel(), metric_specs):
        for cube_index, cube in enumerate((clean_cube, noisy_cube)):
            for method_index, (method, spec) in enumerate(METHODS.items()):
                values = table[(table.cube == cube) & (table.method == method)][metric].to_numpy()
                x_position = cube_index + (method_index - 0.5) * 0.35
                axis.bar(x_position, np.median(values), width=0.33, color=spec["colour"], alpha=0.8,
                         label=spec["label"] if cube_index == 0 else None)
                axis.annotate(f"{np.median(values):.3g}", (x_position, np.median(values)), ha="center",
                              va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
                axis.plot([x_position] * len(values), values, "k.", ms=4)
        axis.set_xticks([0, 1])
        axis.set_xticklabels([CUBES[clean_cube], CUBES[noisy_cube]])
        axis.set_ylabel(label)
        axis.axhline(0, color="k", lw=0.5)
        axis.grid(alpha=0.3, axis="y")
        if metric == "flux_err_rms_1e6_m3_per_yr":
            axis.set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("dV flux band: BEFORE vs AFTER (bars = median of 3 seeds, dots = seeds; encoder output)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(args.out_dir, "before_after_summary.png"), dpi=150)
    plt.close(fig)

    # Dates for the maps: 4 (QA) and 6 (recon) spread across the record, incl. the pause.
    qa_indices = [0, int(np.argmin(np.abs(t_days - 590))), int(np.argmin(np.abs(t_days - 840))), len(t_days) - 1]
    recon_indices = sorted(set([1, int(np.argmin(np.abs(t_days - 300))), int(np.argmin(np.abs(t_days - 600))),
                                int(np.argmin(np.abs(t_days - 725))), int(np.argmin(np.abs(t_days - 860))),
                                len(t_days) - 1]))

    def map_axis(axis, image_mm, vmax_mm, title, symlog=False):
        """Draw one LOS map (mm) with a diverging colour scale (linear, or symlog with 10 mm linear core)."""
        if symlog:
            image = axis.imshow(image_mm, cmap="RdBu_r", extent=extent_km, origin=origin,
                                norm=SymLogNorm(linthresh=10.0, vmin=-vmax_mm, vmax=vmax_mm, base=10))
        else:
            image = axis.imshow(image_mm, cmap="RdBu_r", vmin=-vmax_mm, vmax=vmax_mm, extent=extent_km, origin=origin)
        axis.set_title(title, fontsize=8)
        axis.set_xlabel("East (km)", fontsize=8)
        axis.set_ylabel("North (km)", fontsize=8)
        axis.tick_params(labelsize=7)
        return image

    for cube in (clean_cube, noisy_cube):
        cube_tag = CUBES[cube].split()[0]
        truth = truths[cube]

        # --- [4/5] data QA ---
        print(f"[4/5] {cube_tag}: data QA, param recovery...")
        own_peak_mm = np.nanmax(np.abs(maps_mm[clean_cube]), axis=(1, 2))
        fig = plt.figure(figsize=(20, 16))
        series_specs = [(true_params[:, 0] / 1e3, "East (km)"), (true_params[:, 1] / 1e3, "North (km)"),
                        (true_params[:, 2] / 1e3, "Depth (km)"), (true_params[:, 3] / 1e6, "dV (10$^6$ m$^3$)"),
                        (own_peak_mm, "Noise-free peak |LOS| (mm)")]
        for panel_index, (values, label) in enumerate(series_specs):
            axis = fig.add_subplot(4, 5, panel_index + 1)
            shade_pause(axis, truth)
            axis.plot(dates, values, ".-", color="tab:red", ms=4)
            if panel_index == 4 and cube == noisy_cube:
                axis.axhline(noise_rms_mm, color="k", ls=":", label=f"noise RMS (mean over dates) {noise_rms_mm:.1f} mm")
                axis.legend(fontsize=7)
            axis.set_ylabel(label)
            axis.set_xlabel("Date")
            date_axis(axis)
            axis.grid(alpha=0.3)
        signal_vmax_mm = float(np.nanmax(np.abs(maps_mm[clean_cube])))
        noise_vmax_mm = 3 * noise_rms_mm               # same noise scale for both cubes (clean row ~0)
        noise_maps_mm = maps_mm[cube] - maps_mm[clean_cube]
        if cube == clean_cube and np.nanmax(np.abs(noise_maps_mm)) != 0:
            raise ValueError("clean-cube noise row is not exactly zero")
        # truth JSON noise_rms_mm = MEAN over dates of the per-date noise RMS (as in qa_flux_irregular.py).
        per_date_noise_rms_mm = np.sqrt(np.nanmean(noise_maps_mm ** 2, axis=(1, 2)))
        print(f"  noise row: mean per-date RMS {per_date_noise_rms_mm.mean():.1f} mm (truth JSON {noise_rms_mm:.1f} mm; "
              f"0 for clean), range {per_date_noise_rms_mm.min():.1f}-{per_date_noise_rms_mm.max():.1f} mm")
        if cube == noisy_cube and abs(per_date_noise_rms_mm.mean() / noise_rms_mm - 1) > 0.02:
            raise ValueError("noise row does not match the truth JSON noise RMS (mean over dates)")
        map_rows = [(maps_mm[clean_cube], "noise-free", signal_vmax_mm, "LOS (mm, + toward satellite)"),
                    (maps_mm[cube], "input (what PILA sees)", signal_vmax_mm, "LOS (mm, + toward satellite)"),
                    (noise_maps_mm, "noise = input - noise-free", noise_vmax_mm, "noise LOS (mm), +-3 x noise RMS")]
        for row_index, (row_maps, row_label, row_vmax_mm, colour_label) in enumerate(map_rows):
            for col_index, epoch_index in enumerate(qa_indices):
                axis = fig.add_subplot(4, 5, 5 * (row_index + 1) + col_index + 1)
                row_map = row_maps[epoch_index]
                image = map_axis(axis, row_map, row_vmax_mm,
                                 f"{row_label}\n{truth['date_strings'][epoch_index]} (day {t_days[epoch_index]:.0f}), "
                                 f"RMS {np.sqrt(np.nanmean(row_map ** 2)):.1f} mm")
                axis.plot(true_params[epoch_index, 0] / 1e3, true_params[epoch_index, 1] / 1e3, "kx", ms=8, mew=2)
            colour_axis = fig.add_subplot(4, 5, 5 * (row_index + 1) + 5)
            colour_axis.axis("off")
            fig.colorbar(image, ax=colour_axis, fraction=0.6, label=colour_label)
        fig.suptitle(f"{cube}: static Mogi (3, 3, 3 km), Q = 3e7 m$^3$/yr, pause days 600-850 (grey), "
                     f"76 irregular dates (6-90 d gaps); x = true source", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(args.out_dir, f"{cube_tag}_data_qa.png"), dpi=150)
        plt.close(fig)

        # --- param recovery: truth vs BEFORE vs AFTER ---
        dt_years = np.diff(t_days) / DAYS_PER_YEAR
        mid_dates = [dates[i] + (dates[i + 1] - dates[i]) / 2 for i in range(len(dt_years))]
        fig, axes = plt.subplots(2, 3, figsize=(19, 9), sharex=True)
        panel_specs = [("xcen", 0, 1e3, "xcen (km)"), ("ycen", 1, 1e3, "ycen (km)"), ("d", 2, 1e3, "depth (km)"),
                       ("dV", 3, 1e6, "dV (10$^6$ m$^3$)"), ("flux", None, 1e6, "interval flux (10$^6$ m$^3$/yr)"),
                       ("loc", None, 1e3, "location error (km)")]
        for axis, (name, param_index, scale, label) in zip(axes.ravel(), panel_specs):
            shade_pause(axis, truth)
            for method, spec in METHODS.items():
                for seed in SEEDS:
                    params = runs[(cube, method, seed)]["params"]
                    seed_label = spec["label"] if seed == SEEDS[0] else None
                    if name == "flux":
                        axis.plot(mid_dates, np.diff(params[:, 3]) / dt_years / scale, ".-", color=spec["colour"],
                                  lw=0.7, ms=2, alpha=0.8, label=seed_label)
                    elif name == "loc":
                        loc_err = np.hypot(params[:, 0] - true_params[:, 0], params[:, 1] - true_params[:, 1])
                        axis.plot(dates, loc_err / scale, color=spec["colour"], lw=0.8, alpha=0.8, label=seed_label)
                    else:
                        axis.plot(dates, params[:, param_index] / scale, color=spec["colour"], lw=0.8, alpha=0.8,
                                  label=seed_label)
            if name == "flux":
                axis.axhspan(plausible_band[0] / scale, plausible_band[1] / scale, color="tab:blue", alpha=0.1,
                             label="plausible band (AFTER)")
                axis.step(mid_dates, np.diff(true_params[:, 3]) / dt_years / scale, "k--", where="mid", lw=1.5,
                          label="truth")
                flux_limit = (-30, 250) if cube == clean_cube else (-600, 600)
                axis.set_ylim(flux_limit)
                axis.text(0.01, 0.02, f"y clipped to {flux_limit} (BEFORE spikes run off-scale)",
                          transform=axis.transAxes, fontsize=7)
            elif name == "loc":
                axis.set_yscale("log")
            else:
                axis.plot(dates, true_params[:, param_index] / scale, "k--", lw=2, label="truth")
            if name == "flux":
                # Flux is NOT an inverted parameter: it is the dV estimates differenced between dates.
                axis.set_title("interval flux = $\\Delta$dV / $\\Delta$t between consecutive dates\n"
                               "(derived from the dV panel, not inverted; this is what the AFTER band penalises)",
                               fontsize=9)
            else:
                axis.set_title(label, fontsize=10)
            axis.set_ylabel(label)
            axis.grid(alpha=0.3)
            date_axis(axis)
        for axis in axes[1]:
            axis.set_xlabel("Date")
        axes[0, 0].legend(fontsize=8)
        axes[1, 1].legend(fontsize=8, loc="upper right")
        cube_summary = summary.loc[CUBES[cube]]
        footer = "   |   ".join(
            f"{METHODS[method]['label']}: |dV err| {cube_summary.loc[method, 'dv_err_pct']:.1f} %, "
            f"end dV {cube_summary.loc[method, 'end_dv_err_pct']:+.1f} %, flux RMS "
            f"{cube_summary.loc[method, 'flux_err_rms_1e6_m3_per_yr']:.0f}e6 m$^3$/yr, neg steps "
            f"{cube_summary.loc[method, 'n_negative_steps']:.0f}, loc {cube_summary.loc[method, 'loc_err_median_m']:.0f} m, "
            f"|depth| {cube_summary.loc[method, 'depth_abserr_median_m']:.0f} m" for method in METHODS)
        fig.text(0.5, 0.01, footer + "   (medians of 3 seeds)", ha="center", fontsize=8)
        fig.suptitle(f"{cube}: truth vs BEFORE (dV curvature) vs AFTER (flux band), encoder output, "
                     f"3 seeds per method (thin lines); grey = true pause", fontsize=11)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(args.out_dir, f"{cube_tag}_param_recovery.png"), dpi=150)
        plt.close(fig)

        # --- [5/5] recon maps: input / model / residual for BEFORE and AFTER ---
        print(f"[5/5] {cube_tag}: recon maps (seed {args.map_seed})...")
        n_cols = len(recon_indices)
        fig, axes = plt.subplots(5, n_cols, figsize=(3.2 * n_cols + 1.5, 17))
        fig.subplots_adjust(left=0.07, right=0.86, top=0.91, bottom=0.04, hspace=0.42, wspace=0.25)
        signal_vmax_mm = float(np.nanmax(np.abs(maps_mm[cube][recon_indices])))
        residual_vmax_mm = max(3 * noise_rms_mm, 10.0) if cube == noisy_cube else 10.0
        row_labels = ["input", "BEFORE model", "AFTER model", "BEFORE residual", "AFTER residual"]
        for col_index, epoch_index in enumerate(recon_indices):
            input_map = maps_mm[cube][epoch_index]
            date_tag = f"{truth['date_strings'][epoch_index]} (day {t_days[epoch_index]:.0f})"
            image_signal = map_axis(axes[0, col_index], input_map, signal_vmax_mm,
                                    f"{date_tag}\ninput RMS {np.nanstd(input_map):.1f} mm", symlog=True)
            for method_index, (method, spec) in enumerate(METHODS.items()):
                params_row = runs[(cube, method, args.map_seed)]["params"][epoch_index]
                model_map = mogi_los_map_mm(params_row, operator, grid_shape)
                residual_map = input_map - model_map
                rms_mm = float(np.sqrt(np.nanmean(residual_map ** 2)))
                model_axis = axes[1 + method_index, col_index]       # rows 1-2: models
                residual_axis = axes[3 + method_index, col_index]    # rows 3-4: residuals
                map_axis(model_axis, model_map, signal_vmax_mm,
                         f"model: dV {params_row[3] / 1e6:.1f}e6 m$^3$, d {params_row[2] / 1e3:.2f} km", symlog=True)
                image_residual = map_axis(residual_axis, residual_map, residual_vmax_mm,
                                          f"residual RMS {rms_mm:.1f} mm")
                for axis in (model_axis, residual_axis):
                    axis.plot(params_row[0] / 1e3, params_row[1] / 1e3, "o", mfc="none", mec=spec["colour"], ms=9, mew=2)
            for axis in axes[:, col_index]:
                axis.plot(true_params[epoch_index, 0] / 1e3, true_params[epoch_index, 1] / 1e3, "k+", ms=10, mew=2)
        for row_index, row_label in enumerate(row_labels):
            for col_index in range(n_cols):
                axes[row_index, col_index].set_ylabel("")
                if row_index < len(row_labels) - 1:
                    axes[row_index, col_index].set_xlabel("")
            axes[row_index, 0].set_ylabel(f"{row_label}\nNorth (km)", fontsize=9)
        # Colourbars span their row groups exactly (signal rows 0-2, residual rows 3-4).
        top_signal, bottom_signal = axes[0, -1].get_position().y1, axes[2, -1].get_position().y0
        top_residual, bottom_residual = axes[3, -1].get_position().y1, axes[4, -1].get_position().y0
        fig.colorbar(image_signal, cax=fig.add_axes([0.88, bottom_signal, 0.012, top_signal - bottom_signal]),
                     label="LOS (mm, + toward satellite), symlog: linear within +-10 mm")
        fig.colorbar(image_residual, cax=fig.add_axes([0.88, bottom_residual, 0.012, top_residual - bottom_residual]),
                     label="residual LOS (mm), tighter scale")
        fig.suptitle(f"{cube}: input / model / residual per date, seed {args.map_seed}. Model = Mogi forward of "
                     f"encoder params (PHYSICS ONLY, low-rank not included); residual = input - physics.\n"
                     f"+ = true source, circle = estimated centre (orange BEFORE, blue AFTER). "
                     f"Signal rows: one symlog scale (+-{signal_vmax_mm:.0f} mm); residual rows linear +-{residual_vmax_mm:.0f} mm.\n"
                     f"NOTE: a lower physics-only residual RMS is NOT a better inversion - a source that wanders "
                     f"(wrong x/y/depth/dV) can soak up atmospheric noise. Seed {args.map_seed} shown; all 3 seeds "
                     f"are in the param-recovery figure.", fontsize=10)
        plt.savefig(os.path.join(args.out_dir, f"{cube_tag}_recon_maps.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Done in {time.time() - t_start:.1f}s. Output saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
