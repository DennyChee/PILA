#!/usr/bin/env python3
# Usage:       PYTHONPATH=$PWD conda run -n pila python -u compare_dv_flux_stage2.py \
#                  [--saved-root saved/dv_flux_band_sweep] [--out-dir figures/dv_flux_band/sweep_stage2]
# Description: Stage 2 of the dV flux-band study: how robust is the band to a WRONG flux prior?
#              Compares the plausible (Q_max 4.5e7 m^3/yr), loose (2.25e8, weak) and tight
#              (9e6, below the true 3e7 -> deliberately wrong) bands at w = 5e6, 1.5e7, 5e7, on the
#              clean + noisy (13 dB) irregular-date Mogi cubes, 3 seeds each, plus the nodv reference
#              (no dV temporal term). Plausible + nodv runs come from stage 1 / its extension.
#              Scores the amortised encoder output (uspace_series.csv, no refinement).
# Date:        2026-12-08
#
# Questions answered (outputs: runs.csv, summary.csv, questions.csv, figures T1-T6):
#   Q1 loose band: fraction of the plausible band's gain kept, gain = 2 - score where
#      score = dVerr/dVerr_nodv + fluxRMS/fluxRMS_nodv (the stage-1 score; noisy cube; medians).
#   Q2 tight band: bias. Signed dV error (median over dates / final true dV) and the recovered
#      inflation rate (least-squares slope of dV(t) inside each TRUE inflow phase; truth 3e7 m^3/yr).
#      Truth is used for EVALUATION only (never in the inversion).
#   Q3 truth-free warning: can a user who does not know Q spot a wrong band? Indicators computed
#      from the encoder output + the user's own band only:
#        (a) fraction of intervals outside the user's own band
#        (b) physics misfit mean square rise over the nodv run (mm^2)
#      "Separable" = every tight seed lies beyond every plausible/loose seed (per noise, per weight),
#      tested in BOTH directions; the margin (gap between the groups) is reported, not just a bool.
#      Caveats: (a) is weight-dependent and partly circular (the penalty pushes steps INTO the own
#      band, so a strongly-weighted wrong band can look compliant); it is 'essentially' truth-free
#      (in-band tolerance = 1e-4 x final true dV, ~6e3 m^3). (b) needs a paired nodv run per seed.
#      With 3 vs 6 seeds, separability is descriptive, not a significance test.
#   Q2 also reports depth bias: Mogi LOS ~ dV/depth^2, so a capped dV can be absorbed by a
#      shallower source, hiding the bias from the misfit.
# Run from the repo root (relative paths to synthetic/cubes and configs/magma_flux).
#
# Conventions: Mogi params in m / m^3; LOS positive = toward satellite; data m -> mm.

import argparse
import os
import time

import h5py
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_dv_flux_band import (CUBES, DAYS_PER_YEAR, FLUX_FILES, PARAMS, load_flux_band, load_truth,
                                  run_metrics, shade_pause)
from compare_dv_flux_sweep import (SEEDS, TRUE_PAUSE_DAYS, build_los_operator, edge_error_intervals,
                                   fit_pause_edges, load_sweep_run, physics_misfit_mm, weight_label)

BANDS = ["plausible", "loose", "tight"]
STAGE2_WEIGHTS = [5e6, 1.5e7, 5e7]
TRUE_INFLOW_RATE_M3_PER_YR = 3e7          # synthetic truth (marapi_mogi_flux_irregular*), checked below
BAND_COLOURS = {"plausible": "tab:blue", "loose": "tab:green", "tight": "tab:red", "nodv": "0.4"}


def run_dir(saved_root, cube, band, weight, seed):
    """Seed folder for one (band, weight) arm; band 'nodv' ignores weight."""
    arm = "nodv" if band == "nodv" else f"{band}_w{weight_label(weight)}"
    return os.path.join(saved_root, cube, arm, f"seed{seed}")


def inflow_rate_m3_per_yr(t_days, dv_m3):
    """Mean least-squares slope (m^3/yr) of dV(t) over the two TRUE inflow phases.

    Inputs: t_days [T] (days since first date), dv_m3 [T]. Phases = t < pause start and
    t > pause end (TRUE_PAUSE_DAYS). Output: epoch-count-weighted mean slope in m^3/yr.
    """
    slopes, counts = [], []
    for phase_mask in (t_days <= TRUE_PAUSE_DAYS[0], t_days >= TRUE_PAUSE_DAYS[1]):
        if phase_mask.sum() < 3:
            continue
        slope_m3_per_day = np.polyfit(t_days[phase_mask], dv_m3[phase_mask], 1)[0]
        slopes.append(slope_m3_per_day * DAYS_PER_YEAR)
        counts.append(phase_mask.sum())
    return float(np.average(slopes, weights=counts))


def separation_margin(tight_values, other_values):
    """Signed gap between the tight group and the other group (same units as the values).

    > 0: every tight value is ABOVE every other value (margin = min(tight) - max(other));
    < 0 and flagged 'below': every tight value is BELOW every other value;
    returns (margin, direction) with direction in {'above', 'below', 'overlap'}.
    """
    tight_values, other_values = np.asarray(tight_values, float), np.asarray(other_values, float)
    if not (np.all(np.isfinite(tight_values)) and np.all(np.isfinite(other_values))):
        raise ValueError("non-finite indicator value in separability test")
    gap_above = tight_values.min() - other_values.max()
    gap_below = other_values.min() - tight_values.max()
    if gap_above > 0:
        return float(gap_above), "above"
    if gap_below > 0:
        return float(gap_below), "below"
    return float(max(gap_above, gap_below)), "overlap"


def main():
    parser = argparse.ArgumentParser(description="dV flux-band stage 2: wrong-prior robustness")
    parser.add_argument("--saved-root", default="saved/dv_flux_band_sweep")
    parser.add_argument("--out-dir", default="figures/dv_flux_band/sweep_stage2")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # --- [1/7] Truth, bands, data, LOS operator ---
    print("[1/7] Loading truth, bands, data and LOS operator...")
    bands = {band: load_flux_band(band) for band in BANDS}
    for band in BANDS:
        print(f"  band {band:9s}: Q in [{bands[band][0]:.3g}, {bands[band][1]:.3g}] m^3/yr")
    truths = {cube: load_truth(cube) for cube in CUBES}
    clean_cube = [cube for cube in CUBES if "clean" in cube][0]
    noisy_cube = [cube for cube in CUBES if "clean" not in cube][0]
    t_days = truths[clean_cube]["t_days"]
    true_params = truths[clean_cube]["params"]
    true_rate = inflow_rate_m3_per_yr(t_days, true_params[:, 3])
    print(f"  TRUE inflow rate from truth dV: {true_rate:.4g} m^3/yr (design {TRUE_INFLOW_RATE_M3_PER_YR:.3g})")
    if abs(true_rate / TRUE_INFLOW_RATE_M3_PER_YR - 1) > 0.02:
        raise ValueError("truth inflow rate does not match the design 3e7 m^3/yr")
    if not (bands["tight"][1] < true_rate < bands["plausible"][1] < bands["loose"][1]):
        raise ValueError("band ordering vs truth is not tight < truth < plausible < loose")
    data_mm, operator = {}, None
    for cube in CUBES:
        with open(f"synthetic/cubes/{cube}/{cube}_truth.json") as truth_file:
            truth_meta = json.load(truth_file)
        if not os.path.exists(truth_meta["timeseries_h5"]):
            raise FileNotFoundError(truth_meta["timeseries_h5"])
        if operator is None:
            operator = build_los_operator(truth_meta["base_scene"])
        with h5py.File(truth_meta["timeseries_h5"], "r") as h5_file:
            cube_m = np.array(h5_file["timeseries"], dtype=np.float64)
        print(f"  Loaded {truth_meta['timeseries_h5']}: shape={cube_m.shape}, dtype={cube_m.dtype}")
        data_mm[cube] = cube_m[:, operator[5]] * 1000.0          # masked pixels, m -> mm
    with open(f"synthetic/cubes/{noisy_cube}/{noisy_cube}_truth.json") as noisy_truth_file:
        noise_rms_mm = float(json.load(noisy_truth_file)["noise"]["noise_rms_mm"])
    truth_ms_mm2 = {cube: float(np.mean(physics_misfit_mm(true_params, data_mm[cube], operator) ** 2))
                    for cube in CUBES}
    print(f"  TRUE-param misfit mean square: clean {truth_ms_mm2[clean_cube]:.3g}, "
          f"noisy {truth_ms_mm2[noisy_cube]:.0f} mm^2 (noise RMS {noise_rms_mm:.1f} mm)")
    if truth_ms_mm2[clean_cube] > 0.01:
        raise ValueError("own Mogi render does not reproduce the clean cube with true params")

    # --- [2/7] Load runs + per-run metrics ---
    arms = [("nodv", 0.0)] + [(band, weight) for band in BANDS for weight in STAGE2_WEIGHTS]
    print(f"[2/7] Loading {len(arms) * len(CUBES) * len(SEEDS)} runs and scoring...")
    runs, rows = {}, []
    for cube in CUBES:
        for band, weight in arms:
            for seed in SEEDS:
                seed_dir = run_dir(args.saved_root, cube, band, weight, seed)
                run = load_sweep_run(seed_dir, weight, truths[cube],
                                     expected_flux_file=FLUX_FILES.get(band, FLUX_FILES["plausible"]))
                runs[(cube, band, weight, seed)] = run
                losses, rec = run["losses"], run["losses"]["rec_loss"]
                misfit_mm = physics_misfit_mm(run["params"], data_mm[cube], operator)
                k1, k2, slopes = fit_pause_edges(t_days, run["params"][:, 3])
                # Own band = what the user specified; nodv is scored against plausible for (a).
                own_band = bands.get(band, bands["plausible"])
                row = {"cube": cube, "noise": CUBES[cube], "band": band, "weight": weight,
                       "weight_label": "nodv" if band == "nodv" else weight_label(weight), "seed": seed,
                       "scored_epoch_model_best": losses["epoch"], "last_epoch": losses["last_epoch"],
                       "best_is_last_epoch": losses["epoch"] == losses["last_epoch"],
                       "rec_loss": rec,
                       "share_flux_pct": 100 * run["w_flux"] * losses.get("dv_flux_penalty", 0.0) / rec,
                       "phys_misfit_median_mm": float(np.median(misfit_mm)),
                       "phys_misfit_ms_mm2": float(np.mean(misfit_mm ** 2)),
                       "inflow_rate_m3_per_yr": inflow_rate_m3_per_yr(t_days, run["params"][:, 3]),
                       "dv_signed_err_pct": 100 * float(np.median(run["params"][:, 3] - true_params[:, 3]))
                                            / true_params[-1, 3],
                       "edges_pass": (edge_error_intervals(t_days, k1, TRUE_PAUSE_DAYS[0]) <= 1
                                      and edge_error_intervals(t_days, k2, TRUE_PAUSE_DAYS[1]) <= 1
                                      and abs(slopes[1] / max(abs(slopes[0]), 1e-12)) < 0.3)}
                row.update(run_metrics(run, truths[cube], own_band, bands["plausible"]))
                row["dv_err_pct"] = 100 * row["dv_abserr_over_final_median"]
                row["frac_outside_own_band"] = 1.0 - row["frac_in_own_band"]   # truth-free indicator (a)
                rows.append(row)
    table = pd.DataFrame(rows)
    # Every arm must share the other regularisers, otherwise the comparison is confounded.
    for key in ("w_curv", "w_dvl1"):
        values = {run[key] for run in runs.values()}
        if len(values) != 1:
            raise ValueError(f"{key} differs across arms: {values}")
    print(f"  Regularisers identical across arms: w_curv={runs[next(iter(runs))]['w_curv']:g}, "
          f"w_dvl1={runs[next(iter(runs))]['w_dvl1']:g}")
    # Truth-free indicator (b): misfit mean-square rise over the SAME seed's nodv run.
    nodv_ms = table[table.band == "nodv"].set_index(["cube", "seed"])["phys_misfit_ms_mm2"]
    table["misfit_ms_rise_vs_nodv_mm2"] = [row.phys_misfit_ms_mm2 - nodv_ms[(row.cube, row.seed)]
                                           for row in table.itertuples()]
    table.to_csv(os.path.join(args.out_dir, "runs.csv"), index=False, float_format="%.6g")
    print(f"  Loaded {len(runs)} runs; model_best at LAST epoch in {int(table.best_is_last_epoch.sum())}/{len(table)}")

    # --- [3/7] Summary + questions ---
    print("[3/7] Summary and Q1-Q3...")
    summary = (table.groupby(["noise", "band", "weight"])
               .agg(dv_err_pct=("dv_err_pct", "median"), dv_signed_err_pct=("dv_signed_err_pct", "median"),
                    flux_rms=("flux_err_rms_m3_per_yr", "median"),
                    dv_signed_err_last_pct=("dv_signed_relerr_last", lambda v: 100 * v.median()),
                    depth_signed_err_m=("depth_signed_err_median_m", "median"),
                    inflow_rate=("inflow_rate_m3_per_yr", "median"),
                    misfit_ms_mm2=("phys_misfit_ms_mm2", "median"),
                    misfit_rise_mm2=("misfit_ms_rise_vs_nodv_mm2", "median"),
                    frac_outside_own=("frac_outside_own_band", "median"),
                    n_negative_steps=("n_negative_steps", "median"),
                    share_flux_pct=("share_flux_pct", "median"),
                    n_edges_pass=("edges_pass", "sum"))
               .reset_index())
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False, float_format="%.6g")
    question_rows = []
    for noise in (CUBES[clean_cube], CUBES[noisy_cube]):
        sub = summary[summary.noise == noise].set_index(["band", "weight"])
        nodv = sub.loc[("nodv", 0.0)]

        def score(band, weight):
            return (sub.loc[(band, weight), "dv_err_pct"] / nodv["dv_err_pct"]
                    + sub.loc[(band, weight), "flux_rms"] / nodv["flux_rms"])

        for weight in STAGE2_WEIGHTS:
            plausible_gain = 2 - score("plausible", weight)
            # Gain-kept % is meaningless when plausible barely beats nodv (clean cube): report NaN.
            gain_ok = plausible_gain >= 0.1
            seeds_here = table[(table.noise == noise) & (table.weight == weight)]
            tight_seeds = seeds_here[seeds_here.band == "tight"]
            other_seeds = seeds_here[seeds_here.band.isin(["plausible", "loose"])]
            question_rows.append({
                "noise": noise, "weight_label": weight_label(weight),
                "score_plausible": score("plausible", weight), "score_loose": score("loose", weight),
                "score_tight": score("tight", weight),
                "gain_plausible": plausible_gain, "gain_loose": 2 - score("loose", weight),
                "gain_tight": 2 - score("tight", weight),
                "Q1_loose_gain_kept_pct": 100 * (2 - score("loose", weight)) / plausible_gain if gain_ok else np.nan,
                "Q1_tight_gain_kept_pct": 100 * (2 - score("tight", weight)) / plausible_gain if gain_ok else np.nan,
                "Q2_tight_dv_signed_err_pct": sub.loc[("tight", weight), "dv_signed_err_pct"],
                "Q2_plausible_dv_signed_err_pct": sub.loc[("plausible", weight), "dv_signed_err_pct"],
                "Q2_tight_dv_err_last_pct": sub.loc[("tight", weight), "dv_signed_err_last_pct"],
                "Q2_plausible_dv_err_last_pct": sub.loc[("plausible", weight), "dv_signed_err_last_pct"],
                "Q2_tight_depth_err_m": sub.loc[("tight", weight), "depth_signed_err_m"],
                "Q2_plausible_depth_err_m": sub.loc[("plausible", weight), "depth_signed_err_m"],
                "Q2_tight_rate_1e6": sub.loc[("tight", weight), "inflow_rate"] / 1e6,
                "Q2_plausible_rate_1e6": sub.loc[("plausible", weight), "inflow_rate"] / 1e6,
                "Q2_loose_rate_1e6": sub.loc[("loose", weight), "inflow_rate"] / 1e6,
                "Q3a_tight_frac_outside": sub.loc[("tight", weight), "frac_outside_own"],
                "Q3a_others_frac_outside_max": other_seeds["frac_outside_own_band"].max(),
                "Q3a_margin": separation_margin(tight_seeds["frac_outside_own_band"],
                                                other_seeds["frac_outside_own_band"])[0],
                "Q3a_separation": separation_margin(tight_seeds["frac_outside_own_band"],
                                                    other_seeds["frac_outside_own_band"])[1],
                "Q3b_tight_misfit_rise_mm2": sub.loc[("tight", weight), "misfit_rise_mm2"],
                "Q3b_others_misfit_rise_max_mm2": other_seeds["misfit_ms_rise_vs_nodv_mm2"].max(),
                "Q3b_margin_mm2": separation_margin(tight_seeds["misfit_ms_rise_vs_nodv_mm2"],
                                                    other_seeds["misfit_ms_rise_vs_nodv_mm2"])[0],
                "Q3b_separation": separation_margin(tight_seeds["misfit_ms_rise_vs_nodv_mm2"],
                                                    other_seeds["misfit_ms_rise_vs_nodv_mm2"])[1],
                "edges_pass_plausible_loose_tight": "/".join(str(int(sub.loc[(band, weight), "n_edges_pass"]))
                                                            for band in BANDS)})
    questions = pd.DataFrame(question_rows)
    questions.to_csv(os.path.join(args.out_dir, "questions.csv"), index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(questions.round(3).to_string(index=False))

    # --- [4/7] T1 metrics vs weight, one figure per noise level ---
    print("[4/7] T1 metrics vs weight...")
    metric_specs = [("dv_err_pct", "median |dV err| / final true dV (%)"),
                    ("dv_signed_err_pct", "median signed dV err / final true dV (%)"),
                    ("flux_err_rms_m3_per_yr", "RMS interval-flux error (m$^3$/yr)"),
                    ("inflow_rate_m3_per_yr", "recovered inflow rate (m$^3$/yr)"),
                    ("frac_outside_own_band", "fraction of intervals outside OWN band\n(truth-free)"),
                    ("misfit_ms_rise_vs_nodv_mm2", "physics misfit mean-square rise\nover nodv (mm$^2$, truth-free)")]
    x_positions = np.arange(len(STAGE2_WEIGHTS))
    for cube in (clean_cube, noisy_cube):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        sub = table[table.cube == cube]
        for axis, (metric, label) in zip(axes.ravel(), metric_specs):
            for band_index, band in enumerate(BANDS):
                offset = (band_index - 1) * 0.08          # small x-offset so seed dots do not overlap
                medians = [sub[(sub.band == band) & (sub.weight == weight)][metric].median()
                           for weight in STAGE2_WEIGHTS]
                axis.plot(x_positions + offset, medians, "o-", color=BAND_COLOURS[band], label=band)
                for index, weight in enumerate(STAGE2_WEIGHTS):
                    values = sub[(sub.band == band) & (sub.weight == weight)][metric].to_numpy()
                    axis.plot([index + offset] * len(values), values, ".", color=BAND_COLOURS[band], alpha=0.5)
            nodv_value = sub[sub.band == "nodv"][metric].median()
            if metric not in ("misfit_ms_rise_vs_nodv_mm2", "frac_outside_own_band"):  # nodv has no own band
                axis.axhline(nodv_value, color=BAND_COLOURS["nodv"], ls="--", lw=1, label="nodv (median)")
            if metric == "inflow_rate_m3_per_yr":
                axis.axhline(true_rate, color="k", lw=1.5, label="truth 3e7")
                for band in ("tight", "plausible"):            # loose cap (2.25e8) is off-scale
                    axis.axhline(bands[band][1], color=BAND_COLOURS[band], ls=":", lw=1)
                axis.set_ylim(0, 1e8)
            if metric == "flux_err_rms_m3_per_yr":
                axis.set_yscale("log")
            if metric == "misfit_ms_rise_vs_nodv_mm2" and cube == noisy_cube:
                axis.axhline(noise_rms_mm ** 2, color="k", ls=":", lw=1, label=f"scale bar: noise variance {noise_rms_mm ** 2:.0f} mm$^2$")
            axis.set_xticks(x_positions)
            axis.set_xticklabels([weight_label(weight) for weight in STAGE2_WEIGHTS])
            axis.set_xlabel("Flux-band weight")
            axis.set_ylabel(label)
            axis.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=8)
        axes[1, 0].legend(fontsize=8)
        fig.suptitle(f"Stage 2 ({CUBES[cube]}): band robustness. Line = median of 3 seeds, dots = seeds. "
                     "Dotted lines (rate panel) = band upper limits", fontsize=10)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(args.out_dir, f"T1_metrics_{CUBES[cube].split()[0]}.png"), dpi=150)
        plt.close(fig)

    # --- [5/7] T2 dV(t) and T3 interval flux: rows = band, cols = weight, per noise ---
    print("[5/7] T2 dV(t) and T3 interval flux grids...")
    dt_years = np.diff(t_days) / DAYS_PER_YEAR
    for cube in (clean_cube, noisy_cube):
        truth = truths[cube]
        mid_dates = [truth["dates"][i] + (truth["dates"][i + 1] - truth["dates"][i]) / 2 for i in range(len(dt_years))]
        true_flux_1e6 = np.diff(truth["params"][:, 3]) / dt_years / 1e6
        for figure_tag in ("T2", "T3"):
            fig, axes = plt.subplots(len(BANDS), len(STAGE2_WEIGHTS), figsize=(14, 10), sharex=True, sharey=True)
            for row_index, band in enumerate(BANDS):
                for col_index, weight in enumerate(STAGE2_WEIGHTS):
                    axis = axes[row_index, col_index]
                    shade_pause(axis, truth)
                    for seed in SEEDS:
                        nodv_dv = runs[(cube, "nodv", 0.0, seed)]["params"][:, 3]
                        est_dv = runs[(cube, band, weight, seed)]["params"][:, 3]
                        if figure_tag == "T2":
                            axis.plot(truth["dates"], nodv_dv / 1e6, color=BAND_COLOURS["nodv"], lw=0.6,
                                      alpha=0.5, label="nodv" if seed == SEEDS[0] else None)
                            axis.plot(truth["dates"], est_dv / 1e6, color=BAND_COLOURS[band], lw=1,
                                      label=f"{band} seeds" if seed == SEEDS[0] else None)
                        else:
                            axis.plot(mid_dates, np.diff(est_dv) / dt_years / 1e6, ".-", color=BAND_COLOURS[band],
                                      lw=0.6, ms=3, alpha=0.85, label=f"{band} seeds" if seed == SEEDS[0] else None)
                    if figure_tag == "T2":
                        axis.plot(truth["dates"], truth["params"][:, 3] / 1e6, "k-", lw=2, label="truth", zorder=5)
                        if col_index == 0:
                            axis.set_ylabel(f"{band}\nCumulative dV (10$^6$ m$^3$)")
                    else:
                        axis.axhspan(bands[band][0] / 1e6, bands[band][1] / 1e6, color=BAND_COLOURS[band],
                                     alpha=0.15, label=f"{band} band")
                        axis.step(mid_dates, true_flux_1e6, "k-", where="mid", lw=1.5, label="truth")
                        axis.axhline(0, color="k", lw=0.5)
                        axis.set_ylim((-30, 250) if cube == clean_cube else (-500, 500))
                        if col_index == 0:
                            axis.set_ylabel(f"{band}\nInterval flux (10$^6$ m$^3$/yr)")
                    axis.set_title(f"{band} / w={weight_label(weight)}", fontsize=9)
                    axis.grid(alpha=0.3)
                    axis.xaxis.set_major_locator(mdates.YearLocator())
                    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                    if row_index == len(BANDS) - 1:
                        axis.set_xlabel("Date" if figure_tag == "T2" else "Date (interval midpoint)")
                    if col_index == 0:
                        axis.legend(fontsize=7, loc="upper left")
            what = "dV_timeseries" if figure_tag == "T2" else "interval_flux"
            fig.suptitle(f"{figure_tag} ({CUBES[cube]}): {what.replace('_', ' ')}, 3 seeds per panel", fontsize=10)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(os.path.join(args.out_dir, f"{figure_tag}_{what}_{CUBES[cube].split()[0]}.png"), dpi=150)
            plt.close(fig)

    # --- [6/7] T4 truth-free indicator scatter ---
    print("[6/7] T4 truth-free indicators...")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, cube in zip(axes, (clean_cube, noisy_cube)):
        sub = table[(table.cube == cube) & (table.band != "nodv")]
        for band in BANDS:
            for marker, weight in zip(("o", "s", "^"), STAGE2_WEIGHTS):
                points = sub[(sub.band == band) & (sub.weight == weight)]
                axis.plot(points["misfit_ms_rise_vs_nodv_mm2"], points["frac_outside_own_band"], marker,
                          color=BAND_COLOURS[band], alpha=0.8, label=f"{band} w={weight_label(weight)}")
        axis.set_xlabel("Physics misfit mean-square rise over nodv (mm$^2$)")
        axis.set_ylabel("Fraction of intervals outside own band")
        axis.set_title(f"{CUBES[cube]}: can a wrong (tight) band be spotted without truth?", fontsize=10)
        axis.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "T4_truthfree_indicators.png"), dpi=150)
    plt.close(fig)

    # --- [7/7] T5/T6 param recovery per cube: rows = params, cols = band, colour = weight ---
    print("[7/7] T5/T6 param recovery per cube...")
    param_labels = {"xcen": "x (km)", "ycen": "y (km)", "d": "Depth (km)", "dV": "dV (10$^6$ m$^3$)"}
    param_scales = {"xcen": 1e3, "ycen": 1e3, "d": 1e3, "dV": 1e6}
    weight_colours = {weight: plt.cm.viridis(index / (len(STAGE2_WEIGHTS) - 1))
                      for index, weight in enumerate(STAGE2_WEIGHTS)}
    for figure_tag, cube in (("T5", clean_cube), ("T6", noisy_cube)):
        truth = truths[cube]
        fig, axes = plt.subplots(len(PARAMS), len(BANDS), figsize=(16, 12), sharex=True, sharey="row")
        for col_index, band in enumerate(BANDS):
            for param_index, param in enumerate(PARAMS):
                axis = axes[param_index, col_index]
                shade_pause(axis, truth)
                for weight in STAGE2_WEIGHTS:
                    for seed in SEEDS:
                        axis.plot(truth["dates"], runs[(cube, band, weight, seed)]["params"][:, param_index]
                                  / param_scales[param], color=weight_colours[weight], lw=0.8, alpha=0.75,
                                  label=f"w={weight_label(weight)}" if seed == SEEDS[0] else None)
                axis.plot(truth["dates"], truth["params"][:, param_index] / param_scales[param],
                          "k-", lw=2, label="truth", zorder=5)
                axis.grid(alpha=0.3)
                if col_index == 0:
                    axis.set_ylabel(param_labels[param])
            axes[0, col_index].set_title(f"{band} band", fontsize=10)
            axes[-1, col_index].set_xlabel("Date")
            axes[-1, col_index].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[0, 0].legend(fontsize=7, loc="upper right")
        fig.suptitle(f"{figure_tag} ({CUBES[cube]}): encoder output (no refinement), 3 seeds per weight", fontsize=10)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(args.out_dir, f"{figure_tag}_param_recovery_{CUBES[cube].split()[0]}.png"), dpi=150)
        plt.close(fig)

    print(f"Done in {time.time() - t_start:.1f}s. Output saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
