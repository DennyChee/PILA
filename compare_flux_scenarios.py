#!/usr/bin/env python3
# Usage:       PYTHONPATH=$PWD conda run -n pila python -u compare_flux_scenarios.py \
#                  [--out-dir figures/flux_scenarios/compare] [--map-seed 1] [--skip-maps]
# Description: Flux-scenario x noise-sweep comparison (campaign 2026-12-09). Four methods on
#              5 scenarios (irregular, acceldecay, pulse, deflation, moving) x 5 noise levels
#              (clean, noise x0.5 / x1 / x2 / x4 of the 0.7238 Marapi-field scale):
#                orig    PILA, NO temporal terms (paper-style; geometry curv 0, dV-L1 0, no band)
#                curv    PILA standard recipe (curvature 15000 on x, y, d, dV + dV-L1(u) 300)
#                flux    PILA geometry curv 15000 + dV-L1(u) 300 + flux band w = 1.5e7
#                fluxgen pulse only: same as flux but with the GENEROUS band (contains the pulse)
#                MCMC    classical SA + Bayesian MCMC, per-date, posterior median
#              Outputs (in --out-dir):
#                runs.csv / summary.csv                   one row per run / median over seeds
#                summary_vs_noise.png                     metric vs noise RMS, per scenario
#                detectability.png                        per-epoch peak |LOS| vs noise RMS
#                <scenario>/<cube>_param_recovery.png     truth vs every method, date axis
#                <scenario>/<cube>_recon_maps.png         input / model / residual per method
#                <scenario>/<cube>_data_qa.png            copy of the QA sheet of that cube
# Date:        2026-12-09
#
# Scientific conventions / assumptions (stated explicitly):
#   * Params: xcen, ycen, depth in METRES, dV in m^3 (chamber volume, chamber_ratio = 1).
#     PILA and the classical export share the same local E/N frame (checked: MCMC on a
#     clean date reproduces truth to < 100 m).
#   * Epoch 0 (reference date, map identically 0) is NOT scored: the classical inversion
#     did not invert it, and PILA's ep-0 estimate is meaningless. All metrics use epochs
#     1-75 and the 74 intervals between them, for every method.
#   * PILA = amortised encoder output (uspace_series.csv, model_best = min val_rec_loss),
#     no per-date refinement. 3 seeds shown; summary = median over seeds (no truth pick).
#   * MCMC = posterior median; 2.5-97.5 % bounds use sigma = std(LOS) in the likelihood,
#     so they are NOT noise-calibrated uncertainties (shown as a light band only).
#   * Flux bands are ORACLE-INFORMED (1.5x the design's extreme rates); only
#     pulse_realistic ('flux' arm on pulse) is a genuinely unknown event. Part of any
#     flux-vs-MCMC gain is therefore prior knowledge, not method. w = 1.5e7 was tuned on
#     the irregular scenario only.
#   * orig differs from curv/flux in MORE than the dV term (it also has no geometry
#     curvature and no dV-L1), per user decision 2026-12-09.
#   * Interval flux (m^3/yr) = difference of dV estimates between consecutive dates / dt.
#     It is DERIVED from dV, not inverted, and it is what the band penalises.
#   * dV error is normalised by max |true dV| of the series (robust for the deflation case
#     where true dV crosses small values). recon_r2 = R^2 of the PHYSICS-ONLY LOS of the
#     estimate vs the noise-free truth field (POOLED over epochs 1-75 and all pixels, so
#     between-date signal growth inflates SS_tot: not comparable with a per-epoch R^2).
#   * frac_pinned: PILA = sigmoid(u) within 1 % of the DECODER box edge; MCMC = posterior
#     median within 1 % of the MCMC PRIOR box. Different boxes, not directly comparable.
#   * Detectability: an epoch is 'recovered' if |dV err| <= 25 % of |true dV| AND location
#     error <= 1 km; epochs with |true dV| < 5 % of the series max are excluded. Thresholds
#     are a choice, not physics. Clean cubes (noise 0) are excluded from that plot.
#   * LOS positive = toward satellite. Figures PNG only.
# Run from the repo root.

import argparse
import glob
import json
import os
import re
import shutil
import time
from datetime import datetime

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm

from compare_dv_flux_sweep import build_los_operator
from synthetic.forward_numpy import mogi

# --- Campaign design (mirrors generate_flux_scenarios_jobs.py / generate_flux_classical_jobs.py) ---
SCENARIOS = ["irregular", "acceldecay", "pulse", "deflation", "moving"]
NOISE_LEVELS = {"clean": "_clean", "n0p5x": "_n0p5x", "n1x": "", "n2x": "_n2x", "n4x": "_n4x"}
SEEDS = [1, 2, 3]
PARAMS = ["xcen", "ycen", "d", "dV"]
DAYS_PER_YEAR = 365.25
FLUX_WEIGHT = 1.5e7
BAND_FILES = {
    "irregular": "configs/magma_flux/synthetic_flux_irregular_plausible.json",
    "acceldecay": "configs/magma_flux/synthetic_flux_acceldecay_plausible.json",
    "pulse": "configs/magma_flux/synthetic_flux_pulse_realistic.json",
    "deflation": "configs/magma_flux/synthetic_flux_deflation_plausible.json",
    "moving": "configs/magma_flux/synthetic_flux_moving_plausible.json",
}
PULSE_GENEROUS_BAND = "configs/magma_flux/synthetic_flux_pulse_generous.json"
METHOD_STYLE = {
    "orig": {"label": "PILA orig (no temporal terms)", "colour": "0.45"},
    "curv": {"label": "PILA curv (dV curvature 15000)", "colour": "tab:orange"},
    "flux": {"label": "PILA flux band w=1.5e7 (oracle-informed)", "colour": "tab:blue"},
    "fluxgen": {"label": "PILA flux, GENEROUS band (pulse only)", "colour": "tab:purple"},
    "MCMC": {"label": "classical MCMC (posterior median)", "colour": "tab:green"},
}
# Event windows in days from the first date, for grey shading (from the trajectory specs).
EVENT_WINDOWS = {"irregular": [(600, 850, "pause (Q = 0)")], "moving": [(600, 850, "pause (Q = 0)")],
                 "pulse": [(300, 336, "pulse 3e8 m$^3$/yr")], "deflation": [(500, 700, "deflation -6e7 m$^3$/yr")],
                 "acceldecay": [(395, 405, "peak Q (ramp -> decay)")]}
RECOVERY_DV_FRACTION = 0.25      # per-epoch |dV err| / |true dV| threshold (detectability)
RECOVERY_LOC_M = 1000.0          # per-epoch location-error threshold (m)
MIN_DV_FRACTION = 0.05           # skip epochs with |true dV| below this fraction of the max
PIN_Z = 0.01                     # PILA: sigmoid(u) within 1 % of a box edge -> pinned
RAIL_FRACTION = 0.01             # MCMC: within 1 % of the box width of a bound -> railed
MCMC_DIR_PATTERN = re.compile(r"(?P<cube>.+)_e(?P<epoch>\d{2})_(?P<date>\d{4}-\d{2}-\d{2})$")


def cube_name(scenario, noise):
    """Cube directory name under synthetic/cubes for one (scenario, noise level)."""
    return f"marapi_mogi_flux_{scenario}{NOISE_LEVELS[noise]}"


def methods_for(scenario):
    """PILA arms + MCMC for a scenario (fluxgen exists only for the pulse)."""
    pila_arms = ["orig", "curv", "flux"] + (["fluxgen"] if scenario == "pulse" else [])
    return pila_arms + ["MCMC"]


def load_band(flux_path):
    """(q_min, q_max) chamber flux band in m^3/yr from a magma_flux JSON (divided by chamber_ratio)."""
    if not os.path.exists(flux_path):
        raise FileNotFoundError(flux_path)
    with open(flux_path) as flux_file:
        flux_cfg = json.load(flux_file)
    if flux_cfg.get("volume_floor_m3", 0.0) != 0.0:
        raise ValueError(f"{flux_path}: non-zero floor not handled here")
    ratio = float(flux_cfg["chamber_ratio"])
    return (float(flux_cfg["q_min_magma_m3_per_yr"]) / ratio, float(flux_cfg["q_max_magma_m3_per_yr"]) / ratio)


def load_truth(cube):
    """Truth JSON -> dict: dates, date_strings, t_days [T], params [T,4] (m, m^3), meta (raw JSON)."""
    truth_path = f"synthetic/cubes/{cube}/{cube}_truth.json"
    if not os.path.exists(truth_path):
        raise FileNotFoundError(truth_path)
    with open(truth_path) as truth_file:
        meta = json.load(truth_file)
    if meta["param_names"] != PARAMS:
        raise ValueError(f"{truth_path}: unexpected param_names {meta['param_names']}")
    return {"dates": [datetime.strptime(date_str, "%Y-%m-%d") for date_str in meta["epochs"]],
            "date_strings": meta["epochs"], "t_days": np.asarray(meta["t_days"], dtype=float),
            "params": np.asarray(meta["params_per_epoch"], dtype=float), "meta": meta}


def check_pila_recipe(phys, arm, scenario, config_path):
    """Raise if a run's phys_vae config does not match the arm's temporal-term recipe."""
    flux_cfg = phys.get("dv_flux_penalty") or {}
    if arm == "orig":
        ok = (phys["temporal_smoothness_weight"] == 0.0 and phys["dv_l1_weight"] == 0.0
              and not flux_cfg.get("enabled"))
    elif arm == "curv":
        ok = (phys["temporal_smoothness_weight"] == 15000.0 and phys["temporal_smoothness_include_dv"]
              and phys["dv_l1_weight"] == 300.0 and not flux_cfg.get("enabled"))
    else:
        expected_file = PULSE_GENEROUS_BAND if arm == "fluxgen" else BAND_FILES[scenario]
        ok = (phys["temporal_smoothness_weight"] == 15000.0 and not phys["temporal_smoothness_include_dv"]
              and phys["dv_l1_weight"] == 300.0 and flux_cfg.get("enabled")
              and float(flux_cfg.get("weight")) == FLUX_WEIGHT
              and str(flux_cfg.get("flux_file", "")).endswith(expected_file))
    if not ok:
        raise ValueError(f"{config_path}: config does not match the '{arm}' recipe")


def load_pila_run(cube, scenario, arm, seed, truth):
    """One PILA run -> dict(params [T,4], pinned [T] bool, train_sec). T = all 76 dates (ep0 kept here)."""
    seed_dir = f"saved/flux_scenarios/{cube}/{arm}/seed{seed}"
    series_path = os.path.join(seed_dir, "uspace_series.csv")
    if not os.path.exists(series_path):
        raise FileNotFoundError(series_path)
    series = pd.read_csv(series_path)
    if list(series["date"]) != truth["date_strings"]:
        raise ValueError(f"{series_path}: dates do not match truth")
    configs = glob.glob(os.path.join(seed_dir, "*", "*", "models", "config.json"))
    if len(configs) != 1:
        raise ValueError(f"{seed_dir}: expected exactly one run, found {len(configs)}")
    models_dir = os.path.dirname(configs[0])
    best_path = os.path.join(models_dir, "model_best.pth")
    if not os.path.exists(best_path):
        raise FileNotFoundError(best_path)
    if os.path.getmtime(series_path) < os.path.getmtime(best_path):
        raise ValueError(f"{seed_dir}: uspace_series.csv older than model_best.pth (stale dump?)")
    with open(configs[0]) as config_file:
        check_pila_recipe(json.load(config_file)["trainer"]["phys_vae"], arm, scenario, configs[0])
    params = series[PARAMS].to_numpy(dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(f"{series_path}: non-finite parameters")
    # z = sigmoid(u_mean) in [0, 1]; near 0 or 1 means the decoder is pinned on its box edge.
    z_values = 1.0 / (1.0 + np.exp(-series[[f"u_{name}" for name in PARAMS]].to_numpy(dtype=float)))
    pinned = np.any((z_values < PIN_Z) | (z_values > 1 - PIN_Z), axis=1)
    usage_path = os.path.join(models_dir, "compute_usage.json")
    train_sec = np.nan
    if os.path.exists(usage_path):
        with open(usage_path) as usage_file:
            train_sec = float(json.load(usage_file).get("train_sec", np.nan))
    return {"params": params, "pinned": pinned, "train_sec": train_sec}


def load_mcmc_run(cube, truth):
    """Classical per-date results -> dict(params [T,4], lo/hi [T,4], pinned [T], runtime_sec).

    Row 0 (reference date, not inverted) is NaN; rows 1-75 are aligned by acquisition date.
    One result per date dir (newest by mtime if a rerun left two).
    """
    n_epochs = len(truth["date_strings"])
    params, lower, upper = (np.full((n_epochs, 4), np.nan) for _ in range(3))
    pinned = np.zeros(n_epochs, dtype=bool)
    runtime_sec = 0.0
    date_dirs = sorted(glob.glob(f"classic_out_flux/{cube}/{cube}_e[0-9][0-9]_*"))
    for date_dir in date_dirs:
        match = MCMC_DIR_PATTERN.match(os.path.basename(date_dir))
        if match is None or match["cube"] != cube:
            continue
        epoch_index = int(match["epoch"])
        if truth["date_strings"][epoch_index] != match["date"]:
            raise ValueError(f"{date_dir}: epoch {epoch_index} date != truth {truth['date_strings'][epoch_index]}")
        results = glob.glob(os.path.join(date_dir, "mogi_*_result.mat"))
        if not results:
            raise FileNotFoundError(f"no result .mat in {date_dir}")
        result_path = max(results, key=os.path.getmtime)
        with h5py.File(result_path, "r") as result:            # -v7.3 = HDF5
            params[epoch_index] = np.array(result["post_med"]).reshape(-1)
            lower[epoch_index] = np.array(result["post_lo"]).reshape(-1)
            upper[epoch_index] = np.array(result["post_hi"]).reshape(-1)
            bounds = np.array(result["bounds"]).T               # [2, 4]: row 0 lower, row 1 upper
            if bounds.shape != (2, 4) or not np.all(bounds[0] < bounds[1]):
                raise ValueError(f"{result_path}: unexpected bounds layout {bounds}")
            runtime_sec += float(np.array(result["runtime_total_sec"]).squeeze())
        box_width = bounds[1] - bounds[0]
        pinned[epoch_index] = bool(np.any((params[epoch_index] - bounds[0] < RAIL_FRACTION * box_width)
                                          | (bounds[1] - params[epoch_index] < RAIL_FRACTION * box_width)))
    missing = [index for index in range(1, n_epochs) if not np.all(np.isfinite(params[index]))]
    if missing:
        raise ValueError(f"{cube}: classical results missing for epochs {missing}")
    return {"params": params, "lower": lower, "upper": upper, "pinned": pinned, "train_sec": runtime_sec}


def mogi_los_mm(params_row, operator):
    """Mogi LOS (mm, + toward satellite) on the masked pixels for one date's params."""
    east_m, north_m, los_e, los_n, los_u, _ = operator
    u_east_mm, u_north_mm, u_up_mm = mogi(east_m, north_m, *params_row)
    return u_east_mm * los_e + u_north_mm * los_n + u_up_mm * los_u


def run_metrics(run, truth, band, truth_los_mm, data_los_mm, operator):
    """Scalar metrics for one run on epochs 1..T-1 (see header for definitions).

    Inputs: run dict (params [T,4]), truth dict, band (q_min, q_max) m^3/yr = the scenario's
    band used as the truth-free diagnostic, truth_los_mm / data_los_mm [T, Npx] (mm).
    """
    est, tru = run["params"][1:], truth["params"][1:]
    dt_years = np.diff(truth["t_days"][1:]) / DAYS_PER_YEAR
    dv_scale_m3 = np.max(np.abs(tru[:, 3]))
    step_est_m3, step_true_m3 = np.diff(est[:, 3]), np.diff(tru[:, 3])
    tolerance_m3 = 1e-4 * dv_scale_m3
    flux_est = step_est_m3 / dt_years
    outside_band = (step_est_m3 < band[0] * dt_years - tolerance_m3) | (step_est_m3 > band[1] * dt_years + tolerance_m3)
    # Wrong-sign steps only where truth has a clear sign (pause steps are skipped).
    clear_sign = np.abs(step_true_m3) > 0.1 * np.abs(step_true_m3).max()
    wrong_sign = np.sign(step_est_m3[clear_sign]) != np.sign(step_true_m3[clear_sign])
    model_los_mm = np.stack([mogi_los_mm(row, operator) for row in est])
    truth_field_mm, data_field_mm = truth_los_mm[1:], data_los_mm[1:]
    recon_r2 = 1 - np.sum((model_los_mm - truth_field_mm) ** 2) / np.sum((truth_field_mm - truth_field_mm.mean()) ** 2)
    loc_err_m = np.hypot(est[:, 0] - tru[:, 0], est[:, 1] - tru[:, 1])
    return {"dv_err_pct": 100 * float(np.median(np.abs(est[:, 3] - tru[:, 3]))) / dv_scale_m3,
            "end_dv_err_pct": 100 * float(est[-1, 3] - tru[-1, 3]) / dv_scale_m3,
            "flux_err_rms_1e6": float(np.sqrt(np.mean((flux_est - step_true_m3 / dt_years) ** 2))) / 1e6,
            "frac_wrong_sign_steps": float(np.mean(wrong_sign)),
            "frac_outside_band": float(np.mean(outside_band)),
            "loc_err_median_m": float(np.median(loc_err_m)),
            "depth_abserr_median_m": float(np.median(np.abs(est[:, 2] - tru[:, 2]))),
            "recon_r2": float(recon_r2),
            "phys_misfit_rms_mm": float(np.sqrt(np.mean((data_field_mm - model_los_mm) ** 2))),
            "frac_pinned": float(np.mean(run["pinned"][1:])),
            "train_sec": run["train_sec"]}


def epoch_recovered(run, truth):
    """Per-epoch recovered flag (bool, NaN-excluded via mask) for epochs 1..T-1.

    Returns (recovered [T-1] bool, valid [T-1] bool) with the header thresholds.
    """
    est, tru = run["params"][1:], truth["params"][1:]
    true_abs = np.abs(tru[:, 3])
    valid = true_abs >= MIN_DV_FRACTION * true_abs.max()
    with np.errstate(divide="ignore", invalid="ignore"):
        dv_rel = np.abs(est[:, 3] - tru[:, 3]) / true_abs
    loc_err_m = np.hypot(est[:, 0] - tru[:, 0], est[:, 1] - tru[:, 1])
    return (dv_rel <= RECOVERY_DV_FRACTION) & (loc_err_m <= RECOVERY_LOC_M), valid


def date_axis(axis):
    """Concise auto date ticks."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def shade_events(axis, scenario, truth):
    """Grey-shade the scenario's event windows (true flux change) on a date axis."""
    day0 = truth["dates"][0]
    for start_day, end_day, label in EVENT_WINDOWS[scenario]:
        axis.axvspan(day0 + pd.Timedelta(days=start_day), day0 + pd.Timedelta(days=end_day),
                     color="0.88", zorder=0, label=label)


def plot_param_recovery(cube, scenario, noise, truth, runs, band, summary_rows, out_path):
    """Truth vs every method: xcen, ycen, depth, dV, interval flux, location error (dates 1..T-1)."""
    dates = truth["dates"][1:]
    true_params = truth["params"][1:]
    dt_years = np.diff(truth["t_days"][1:]) / DAYS_PER_YEAR
    mid_dates = [dates[i] + (dates[i + 1] - dates[i]) / 2 for i in range(len(dt_years))]
    true_flux = np.diff(true_params[:, 3]) / dt_years
    fig, axes = plt.subplots(2, 3, figsize=(20, 9.5), sharex=True)
    panels = [("xcen", 0, 1e3, "xcen (km)"), ("ycen", 1, 1e3, "ycen (km)"), ("d", 2, 1e3, "depth (km)"),
              ("dV", 3, 1e6, "dV (10$^6$ m$^3$)"), ("flux", None, 1e6, "interval flux (10$^6$ m$^3$/yr)"),
              ("loc", None, 1e3, "location error (km)")]
    for axis, (name, param_index, scale, label) in zip(axes.ravel(), panels):
        shade_events(axis, scenario, truth)
        for method in methods_for(scenario):
            style = METHOD_STYLE[method]
            seed_keys = [None] if method == "MCMC" else SEEDS
            for seed_index, seed in enumerate(seed_keys):
                run = runs[(cube, method, seed)]
                est = run["params"][1:]
                pinned = run["pinned"][1:]
                kwargs = dict(color=style["colour"], lw=1.1 if method == "MCMC" else 0.8, alpha=0.85,
                              label=style["label"] if seed_index == 0 else None)
                if name == "flux":
                    axis.plot(mid_dates, np.diff(est[:, 3]) / dt_years / scale, ".-", ms=2, **kwargs)
                    continue
                if name == "loc":
                    values = np.hypot(est[:, 0] - true_params[:, 0], est[:, 1] - true_params[:, 1]) / scale
                else:
                    values = est[:, param_index] / scale
                axis.plot(dates, values, **kwargs)
                if np.any(pinned):
                    axis.plot(np.array(dates)[pinned], values[pinned], "x", color=style["colour"], ms=5, mew=1.2)
                if method == "MCMC" and param_index is not None:
                    axis.fill_between(dates, run["lower"][1:, param_index] / scale, run["upper"][1:, param_index] / scale,
                                      color=style["colour"], alpha=0.15, lw=0)
        # Truth LAST, on top, black dashed.
        if name == "flux":
            axis.axhspan(band[0] / scale, band[1] / scale, color="tab:blue", alpha=0.08, label="flux arm band")
            # Interval i spans dates[i]..dates[i+1]: draw as a post-step from dates[i] (last value repeated to the end).
            axis.step(list(dates), np.append(true_flux, true_flux[-1]) / scale, "k--", where="post", lw=1.6, label="truth")
            span = max(true_flux.max() - true_flux.min(), 3e7)
            flux_limits = ((true_flux.min() - 1.5 * span) / scale, (true_flux.max() + 1.5 * span) / scale)
            axis.set_ylim(flux_limits)
            axis.text(0.01, 0.02, f"y clipped to truth range +-1.5x span", transform=axis.transAxes, fontsize=7)
            axis.set_title("interval flux = $\\Delta$dV/$\\Delta$t (DERIVED from dV, not inverted;\n"
                           "this is what the flux band penalises)", fontsize=9)
        elif name == "loc":
            axis.axhline(RECOVERY_LOC_M / scale, color="k", ls=":", lw=0.8)
            axis.set_yscale("log")
            axis.set_title("location error (km, log); dotted = 1 km", fontsize=10)
        else:
            axis.plot(dates, true_params[:, param_index] / scale, "k--", lw=2, label="truth")
            axis.set_title(label, fontsize=10)
        # Scripted check: truth must be visible inside the FINAL limits; for the clipped flux panel,
        # also require that some estimates fall inside the window (otherwise the clip hides everything).
        if name == "flux":
            visible = 0
            for line in axis.get_lines():
                ydata = np.asarray(line.get_ydata(), dtype=float)
                if line.get_label() != "truth" and ydata.size > 2:
                    visible += np.sum((ydata >= flux_limits[0]) & (ydata <= flux_limits[1]))
            if visible == 0:
                raise ValueError(f"{cube}: no estimate visible in the clipped flux panel")
        if name not in ("loc",):
            truth_values = (true_flux if name == "flux" else true_params[:, param_index]) / scale
            low, high = axis.get_ylim()
            if truth_values.min() < low or truth_values.max() > high:
                raise ValueError(f"{cube}: truth outside panel '{name}'")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        date_axis(axis)
    for axis in axes[1]:
        axis.set_xlabel("Date")
    handles, labels = [], []
    for axis in axes.ravel():
        for handle, text in zip(*axis.get_legend_handles_labels()):
            if text not in labels:
                handles.append(handle)
                labels.append(text)
    fig.legend(handles, labels, loc="center right", fontsize=8, frameon=False)
    footer = []
    for method in methods_for(scenario):
        row = summary_rows[method]
        footer.append(f"{method}: |dV| {row['dv_err_pct']:.1f} %, flux RMS {row['flux_err_rms_1e6']:.0f}e6, "
                      f"loc {row['loc_err_median_m']:.0f} m, |d| {row['depth_abserr_median_m']:.0f} m, "
                      f"R$^2$ {row['recon_r2']:.3f}")
    fig.text(0.42, 0.01, "   |   ".join(footer[:3]) + "\n" + "   |   ".join(footer[3:])
             + "   (PILA = median of 3 seeds; dV err normalised by max |true dV|; epochs 1-75)",
             ha="center", fontsize=7.5)
    fig.suptitle(f"{cube} ({scenario}, noise {noise}): truth (black dashed) vs PILA arms (3 seeds, thin) vs MCMC "
                 f"(green, light band = 2.5-97.5 %, sigma = std(LOS), not noise-calibrated); x = pinned/railed on box",
                 fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 0.84, 0.95])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_recon_maps(cube, scenario, truth, runs, data_maps_mm, operator, noise_rms_mm, map_seed, out_path):
    """Input / physics model / residual LOS maps at 5 dates, one row pair per method (one seed)."""
    t_days = truth["t_days"]
    n_epochs = len(t_days)
    picks = [1, n_epochs // 4, n_epochs // 2, 3 * n_epochs // 4, n_epochs - 1]
    methods = methods_for(scenario)
    mask = operator[5]
    east_km = np.full(mask.shape, np.nan)
    north_km = np.full(mask.shape, np.nan)
    east_km[mask], north_km[mask] = operator[0] / 1e3, operator[1] / 1e3
    extent_km = [np.nanmin(east_km), np.nanmax(east_km), np.nanmin(north_km), np.nanmax(north_km)]
    origin = "upper" if np.nanmean(north_km[0]) > np.nanmean(north_km[-1]) else "lower"   # NaN-safe
    signal_vmax_mm = float(np.nanmax(np.abs(data_maps_mm[picks])))
    residual_vmax_mm = max(3 * noise_rms_mm, 10.0)
    n_rows = 1 + 2 * len(methods)
    fig, axes = plt.subplots(n_rows, len(picks), figsize=(3.1 * len(picks) + 1.8, 2.9 * n_rows))
    fig.subplots_adjust(left=0.08, right=0.85, top=0.95, bottom=0.03, hspace=0.45, wspace=0.25)

    def show(axis, image_mm, vmax_mm, title, symlog):
        norm = (SymLogNorm(linthresh=10.0, vmin=-vmax_mm, vmax=vmax_mm, base=10) if symlog else None)
        image = axis.imshow(image_mm, cmap="RdBu_r", extent=extent_km, origin=origin, norm=norm,
                            vmin=None if symlog else -vmax_mm, vmax=None if symlog else vmax_mm)
        axis.set_title(title, fontsize=7)
        axis.tick_params(labelsize=6)
        return image

    for col_index, epoch_index in enumerate(picks):
        input_map = data_maps_mm[epoch_index]
        image_signal = show(axes[0, col_index], input_map, signal_vmax_mm,
                            f"{truth['date_strings'][epoch_index]} (day {t_days[epoch_index]:.0f})\ninput", True)
        for method_index, method in enumerate(methods):
            run = runs[(cube, method, None if method == "MCMC" else map_seed)]
            params_row = run["params"][epoch_index]
            model_map = np.full(mask.shape, np.nan)
            model_map[mask] = mogi_los_mm(params_row, operator)
            residual_map = input_map - model_map
            model_axis = axes[1 + 2 * method_index, col_index]
            residual_axis = axes[2 + 2 * method_index, col_index]
            show(model_axis, model_map, signal_vmax_mm,
                 f"{method} model: dV {params_row[3] / 1e6:.1f}e6, d {params_row[2] / 1e3:.2f} km", True)
            image_residual = show(residual_axis, residual_map, residual_vmax_mm,
                                  f"{method} residual RMS {np.sqrt(np.nanmean(residual_map ** 2)):.1f} mm", False)
            for axis in (model_axis, residual_axis):
                axis.plot(params_row[0] / 1e3, params_row[1] / 1e3, "o", mfc="none",
                          mec=METHOD_STYLE[method]["colour"], ms=8, mew=1.8)
        for axis in axes[:, col_index]:
            axis.plot(truth["params"][epoch_index, 0] / 1e3, truth["params"][epoch_index, 1] / 1e3, "k+", ms=9, mew=1.8)
    axes[0, 0].set_ylabel("input\nNorth (km)", fontsize=8)
    for method_index, method in enumerate(methods):
        axes[1 + 2 * method_index, 0].set_ylabel(f"{method} model\nNorth (km)", fontsize=8)
        axes[2 + 2 * method_index, 0].set_ylabel(f"{method} residual\nNorth (km)", fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("East (km)", fontsize=8)
    fig.colorbar(image_signal, cax=fig.add_axes([0.87, 0.55, 0.012, 0.38]),
                 label="LOS (mm, + toward satellite), symlog: linear within +-10 mm")
    fig.colorbar(image_residual, cax=fig.add_axes([0.87, 0.08, 0.012, 0.38]),
                 label=f"residual LOS (mm), linear +-{residual_vmax_mm:.0f}")
    fig.suptitle(f"{cube}: input / model / residual. Model = Mogi forward of the estimate (PHYSICS ONLY; PILA low-rank "
                 f"residual not included). PILA seed {map_seed}; + = truth, circle = estimate.\n"
                 f"A lower physics residual is NOT a better inversion: a wandering source can absorb atmospheric noise.",
                 fontsize=9)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Flux scenarios x noise: PILA arms vs classical MCMC")
    parser.add_argument("--out-dir", default="figures/flux_scenarios/compare")
    parser.add_argument("--map-seed", type=int, default=1, help="PILA seed shown in the recon maps")
    parser.add_argument("--skip-maps", action="store_true", help="skip the (slow) recon-map figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # --- [1/5] Truth, data, LOS operator ---
    print("[1/5] Loading truth, data cubes and the LOS operator...")
    truths, data_los_mm, data_maps_mm, noise_rms_epoch_mm = {}, {}, {}, {}
    operator = None
    for scenario in SCENARIOS:
        for noise in NOISE_LEVELS:
            cube = cube_name(scenario, noise)
            truths[cube] = load_truth(cube)
            if operator is None:
                operator = build_los_operator(truths[cube]["meta"]["base_scene"])
            h5_path = truths[cube]["meta"]["timeseries_h5"]
            if not os.path.exists(h5_path):
                raise FileNotFoundError(h5_path)
            with h5py.File(h5_path, "r") as h5_file:
                cube_m = np.array(h5_file["timeseries"], dtype=np.float64)   # 76 x 128 x 128, small
            data_los_mm[cube] = cube_m[:, operator[5]] * 1000.0                # m -> mm
            data_maps_mm[cube] = np.where(operator[5][None], cube_m * 1000.0, np.nan)
        clean = cube_name(scenario, "clean")
        for noise in NOISE_LEVELS:
            cube = cube_name(scenario, noise)
            if not np.array_equal(truths[cube]["params"], truths[clean]["params"]):
                raise ValueError(f"{cube}: truth differs from its clean twin")
            noise_rms_epoch_mm[cube] = np.sqrt(np.mean((data_los_mm[cube] - data_los_mm[clean]) ** 2, axis=1))
        # Own Mogi render must reproduce the clean cube (frame/units/LOS sign check).
        render_err_mm = np.max(np.abs(mogi_los_mm(truths[clean]["params"][-1], operator) - data_los_mm[clean][-1]))
        print(f"  {scenario}: render check max |own Mogi - clean cube| = {render_err_mm:.4f} mm")
        if render_err_mm > 0.05:
            raise ValueError(f"{scenario}: own Mogi render does not reproduce the clean cube")
    print(f"  Loaded {len(truths)} cubes, {data_los_mm[clean].shape[1]} px each")

    # --- [2/5] Load runs + metrics ---
    print("[2/5] Loading PILA runs and classical results, computing metrics...")
    runs, rows = {}, []
    for scenario in SCENARIOS:
        band = load_band(BAND_FILES[scenario])
        clean = cube_name(scenario, "clean")
        for noise in NOISE_LEVELS:
            cube = cube_name(scenario, noise)
            truth = truths[cube]
            for method in methods_for(scenario):
                seed_keys = [None] if method == "MCMC" else SEEDS
                for seed in seed_keys:
                    run = (load_mcmc_run(cube, truth) if method == "MCMC"
                           else load_pila_run(cube, scenario, method, seed, truth))
                    runs[(cube, method, seed)] = run
                    own_band = load_band(PULSE_GENEROUS_BAND) if method == "fluxgen" else band
                    metrics = run_metrics(run, truth, own_band, data_los_mm[clean], data_los_mm[cube], operator)
                    rows.append({"scenario": scenario, "noise": noise, "cube": cube, "method": method,
                                 "seed": seed if seed is not None else 0,
                                 "noise_rms_mm": float(np.mean(noise_rms_epoch_mm[cube][1:])), **metrics})
        print(f"  {scenario}: done ({time.time() - t_start:.0f}s)")
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out_dir, "runs.csv"), index=False, float_format="%.6g")
    summary = table.groupby(["scenario", "noise", "method"]).median(numeric_only=True).drop(columns="seed")
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), float_format="%.6g")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary[["dv_err_pct", "flux_err_rms_1e6", "loc_err_median_m", "depth_abserr_median_m",
                       "recon_r2", "frac_outside_band"]].round(3).to_string())

    # --- [3/5] Summary vs noise ---
    print("[3/5] Summary vs noise figure...")
    metric_specs = [("dv_err_pct", "median |dV err| (% of max |true dV|)", True),
                    ("flux_err_rms_1e6", "RMS interval-flux err (10$^6$ m$^3$/yr)", True),
                    ("loc_err_median_m", "median location err (m)", True),
                    ("depth_abserr_median_m", "median |depth err| (m)", True),
                    ("recon_r2", "recon R$^2$ (physics LOS vs noise-free truth)", False)]
    noise_order = list(NOISE_LEVELS)
    fig, axes = plt.subplots(len(metric_specs), len(SCENARIOS), figsize=(22, 17), sharex=True)
    for col_index, scenario in enumerate(SCENARIOS):
        for row_index, (metric, label, log_scale) in enumerate(metric_specs):
            axis = axes[row_index, col_index]
            for method in methods_for(scenario):
                subset = table[(table.scenario == scenario) & (table.method == method)]
                medians = [subset[subset.noise == noise][metric].median() for noise in noise_order]
                axis.plot(range(len(noise_order)), medians, "o-", color=METHOD_STYLE[method]["colour"],
                          label=METHOD_STYLE[method]["label"], lw=1.6, ms=5)
                for noise_index, noise in enumerate(noise_order):
                    seed_values = subset[subset.noise == noise][metric].to_numpy()
                    axis.plot([noise_index] * len(seed_values), seed_values, ".", color=METHOD_STYLE[method]["colour"],
                              ms=3, alpha=0.6)
            if log_scale:
                axis.set_yscale("log")
            else:
                axis.set_ylim(-1.0, 1.02)
                axis.axhline(0, color="k", lw=0.6)
            axis.grid(alpha=0.3, which="both")
            if col_index == 0:
                axis.set_ylabel(label, fontsize=9)
            if row_index == 0:
                axis.set_title(scenario, fontsize=12)
        noise_mm = [table[(table.scenario == scenario) & (table.noise == noise)]["noise_rms_mm"].iloc[0]
                    for noise in noise_order]
        axes[-1, col_index].set_xticks(range(len(noise_order)))
        axes[-1, col_index].set_xticklabels([f"{noise}\n{value:.0f} mm" for noise, value in zip(noise_order, noise_mm)],
                                            fontsize=8)
        axes[-1, col_index].set_xlabel("noise level (mean per-date RMS, mm)")
    handles, labels = [], []
    for axis in axes[0]:
        for handle, text in zip(*axis.get_legend_handles_labels()):
            if text not in labels:
                handles.append(handle)
                labels.append(text)
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Flux scenarios: error vs noise (lines = median of 3 PILA seeds, dots = seeds; MCMC one run). "
                 "Epochs 1-75. Flux bands are oracle-informed except pulse 'flux' (realistic band, broken by the pulse).",
                 fontsize=11, y=0.965)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(args.out_dir, "summary_vs_noise.png"), dpi=150)
    plt.close(fig)

    # --- [4/5] Detectability: per-epoch peak |LOS| vs noise RMS ---
    print("[4/5] Detectability figure...")
    all_methods = ["orig", "curv", "flux", "MCMC"]
    fig, axes = plt.subplots(1, len(all_methods), figsize=(22, 6), sharex=True, sharey=True)
    detect_rows = []
    for axis, method in zip(axes, all_methods):
        noise_values, peak_values, recovered_values = [], [], []
        for scenario in SCENARIOS:
            for noise in NOISE_LEVELS:
                if noise == "clean":
                    continue
                cube = cube_name(scenario, noise)
                peak_mm = np.asarray(truths[cube]["meta"]["signal_peak_mm_per_epoch"], dtype=float)[1:]
                seed_keys = [None] if method == "MCMC" else SEEDS
                flags = []
                for seed in seed_keys:
                    recovered, valid = epoch_recovered(runs[(cube, method, seed)], truths[cube])
                    flags.append(recovered)
                fraction = np.mean(flags, axis=0)
                noise_values.append(noise_rms_epoch_mm[cube][1:][valid])
                peak_values.append(peak_mm[valid])
                recovered_values.append(fraction[valid])
        noise_values = np.concatenate(noise_values)
        peak_values = np.concatenate(peak_values)
        recovered_values = np.concatenate(recovered_values)
        scatter = axis.scatter(noise_values, peak_values, c=recovered_values, cmap="RdYlGn", vmin=0, vmax=1,
                               s=10, alpha=0.75, edgecolor="none")
        # k50: peak/noise ratio at which the binned recovery fraction first reaches 0.5.
        ratio = peak_values / noise_values
        bin_edges = np.logspace(np.log10(ratio.min()), np.log10(ratio.max()), 16)
        bin_index = np.clip(np.digitize(ratio, bin_edges) - 1, 0, len(bin_edges) - 2)   # keep ratio.max()
        bin_fraction = np.array([recovered_values[bin_index == index].mean() if np.any(bin_index == index) else np.nan
                                 for index in range(len(bin_edges) - 1)])
        bin_centres = np.sqrt(bin_edges[:-1] * bin_edges[1:])
        bin_count = np.bincount(bin_index, minlength=len(bin_edges) - 1)
        bin_fraction[bin_count < 20] = np.nan                    # too few epochs -> ignore the bin
        # k50 = lowest ratio above which EVERY populated bin recovers >= 50 % (robust to one lucky bin).
        populated = np.where(np.isfinite(bin_fraction))[0]
        k50 = np.nan
        for start in populated:
            later = populated[populated >= start]
            if np.all(bin_fraction[later] >= 0.5):
                k50 = float(bin_centres[start])
                break
        detect_rows.append({"method": method, "k50_peak_over_noise": k50,
                            "overall_recovered_frac": float(recovered_values.mean())})
        if np.isfinite(k50):
            x_line = np.array([noise_values.min(), noise_values.max()])
            axis.plot(x_line, k50 * x_line, "k--", lw=1.2, label=f"50 % line: peak = {k50:.1f} x noise")
            axis.legend(fontsize=8, loc="lower right")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"{METHOD_STYLE[method]['label']}\nrecovered {100 * recovered_values.mean():.0f} % of epochs",
                       fontsize=10)
        axis.set_xlabel("per-date noise RMS (mm)")
        axis.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("noise-free peak |LOS| at that date (mm)")
    fig.colorbar(scatter, ax=axes, fraction=0.02, label="recovered fraction (over seeds)")
    fig.suptitle(f"Detectability, all 5 scenarios x 4 noise levels, epochs 1-75. Recovered = |dV err| <= "
                 f"{100 * RECOVERY_DV_FRACTION:.0f} % of |true dV| and location err <= {RECOVERY_LOC_M / 1e3:.0f} km "
                 f"(epochs with |true dV| < {100 * MIN_DV_FRACTION:.0f} % of max excluded). Thresholds are a choice.",
                 fontsize=10)
    plt.savefig(os.path.join(args.out_dir, "detectability.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(detect_rows).to_csv(os.path.join(args.out_dir, "detectability.csv"), index=False, float_format="%.4g")
    print(pd.DataFrame(detect_rows).round(3).to_string(index=False))

    # --- [5/5] Per-album figures ---
    print("[5/5] Per-album figures (param recovery, recon maps, data QA copy)...")
    for scenario in SCENARIOS:
        scenario_dir = os.path.join(args.out_dir, scenario)
        os.makedirs(scenario_dir, exist_ok=True)
        band = load_band(BAND_FILES[scenario])
        for noise in NOISE_LEVELS:
            cube = cube_name(scenario, noise)
            summary_rows = {method: summary.loc[(scenario, noise, method)] for method in methods_for(scenario)}
            plot_param_recovery(cube, scenario, noise, truths[cube], runs, band, summary_rows,
                                os.path.join(scenario_dir, f"{cube}_param_recovery.png"))
            if not args.skip_maps:
                plot_recon_maps(cube, scenario, truths[cube], runs, data_maps_mm[cube], operator,
                                float(np.mean(noise_rms_epoch_mm[cube][1:])), args.map_seed,
                                os.path.join(scenario_dir, f"{cube}_recon_maps.png"))
            # QA sheet: noisy cubes have their own; clean shares the x1 sheet (it shows the noise-free row).
            qa_suffix = "" if noise in ("clean", "n1x") else f"_{noise}"
            qa_path = f"figures/flux_scenarios_qa/sanity_{scenario}{qa_suffix}.png"
            if os.path.exists(qa_path):
                shutil.copyfile(qa_path, os.path.join(scenario_dir, f"{cube}_data_qa.png"))
            else:
                print(f"  WARNING: QA sheet missing: {qa_path}")
        print(f"  {scenario}: done ({time.time() - t_start:.0f}s)")

    print(f"Done in {time.time() - t_start:.1f}s. Output saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
