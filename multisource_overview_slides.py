#!/usr/bin/env python
# Usage:       PYTHONPATH=$PWD /eos-rs/miniconda3/envs/pila/bin/python multisource_overview_slides.py
#                  [--out-dir figures/multisource_k2_wide/deck_overview] [--only 19,20]
# Description: Newcomer deck for multi-source (K=2) PILA: set-up, glossary, what was tried and failed
#              (Oct-Nov 2026), the wide-layout + per-date refinement campaign vs classical (Dec 2026),
#              time cost, and next steps. One claim per slide; numbers read from campaign CSVs / npz.
# Date:        2026-12-04
#
# Colour roles (fixed for the whole deck):
#   black  = truth                         green = classical per-date inversion
#   red    = PILA (dashed = before refinement, solid = refined)
#   blue   = PILA trained with temporal-smoothness penalties (curv + dV-L1)
#   grey   = context / "didn't work"
#   backup B3/B4 only: sand shading = allowed dV-flux band, orange = step outside the band (penalised)
# Units: LOS displacement in mm (+ toward satellite), positions/depth in km, dV in m^3, time in s.

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from slide_style import COLOURS, apply_style, footnote, map_axes, new_slide, save_slide, signed, value_box

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SWEEP_DIR = os.path.join(PROJECT_ROOT, "figures/multisource_k2_wide/sweep_compare")
ALBUMS_DIR = os.path.join(PROJECT_ROOT, "synthetic/multisource/pila_stacks_v2/albums_wide_k2")
CLASSICAL_ROOT = os.path.join(PROJECT_ROOT, "runs/multisource_k2_wide_classical")
PILA_ROOT = os.path.join(PROJECT_ROOT, "runs/multisource_k2_wide")
NONSTATIC_DIR = os.path.join(PROJECT_ROOT, "figures/multisource_k2_nonstatic")
BASINHOP_CSV = os.path.join(PROJECT_ROOT, "figures/multisource_k2_basinhop/basinhop_summary.csv")
K2_STUDY_INDEX = os.path.join(PROJECT_ROOT, "figures/k2_study_figures_20261009/SUCCESS_INDEX.txt")
SEQ_STEP3_DIR = os.path.join(PROJECT_ROOT, "figures/multisource_seq/step3_std")
REFINE_COMPARE_DIR = os.path.join(PROJECT_ROOT, "figures/multisource_k2_wide/refine_compare")
RESIDUAL_CHECK_CSV = os.path.join(PROJECT_ROOT, "figures/multisource_k2_wide/residual_check/residual_share_summary.csv")
FLUX_SPEC_DIR = os.path.join(PROJECT_ROOT, "synthetic/specs")                  # flux scenario spec JSONs
FLUX_BAND_PLAUSIBLE_JSON = os.path.join(PROJECT_ROOT, "configs/magma_flux/synthetic_flux_irregular_plausible.json")
FLUX_SCENARIOS = ["acceldecay", "pulse", "deflation", "moving"]
FLUX_WEIGHT_PICK = 1.5e7               # dV flux-band weight picked by the stage-1 weight sweep
DV_SPAN_SYMDV_M3 = 4.0e8               # width of the dV prior box in configs/mogi_paras_symdV.json (-2e8..+2e8)
DAYS_PER_YEAR = 365.25

# --- Colour roles ---
C_TRUTH = COLOURS["ink"]
C_CLASSICAL = "#1b9e5a"
C_PILA = "#c0392b"
C_PENALTY = "#2a78d6"
C_GREY = COLOURS["context"]
C_LIGHT = COLOURS["light"]
C_BAND_FILL = "#efe6cf"                # allowed flux band (backup B3/B4)
C_BAND_OUT = COLOURS["horizontal"]     # step outside the band = penalised (backup B3/B4)

ARM_ORIGINAL = "slot_resid"
ARM_PENALTY = "slot_resid_curv15000_dvl1u300"
SCENARIOS = ["S3_static", "N1_staggered", "N2_opposite", "N3_pulse", "N4_moving"]
SCENARIO_LABEL = {"S3_static": "static", "N1_staggered": "staggered", "N2_opposite": "opposite",
                  "N3_pulse": "pulse", "N4_moving": "moving"}
NOISE_SCALES = [0.0, 0.06, 0.125, 0.18, 0.25, 0.3, 0.35, 0.42, 0.5]
TERM_STYLE = dict(boxstyle="round,pad=0.45", facecolor="#f6f5f0", edgecolor=C_LIGHT)


# =====================================================================================================
# Helpers
# =====================================================================================================
def terms(fig, text, y=0.012):
    """Plain-language definitions of the jargon used on this slide, in a light box at the bottom-left."""
    fig.text(0.01, y, text, ha="left", va="bottom", fontsize=11.5, color="#333333", bbox=TERM_STYLE, wrap=True)
    engine = fig.get_layout_engine()
    if engine is not None:                                    # keep axes (and their tick labels) above the box
        engine.set(rect=(0, 0.11, 1, 0.89))


def box(axis, x, y, width, height, text, colour="#ffffff", edge=C_GREY, fontsize=14, weight="normal",
        text_colour=C_TRUTH):
    """A rounded box with centred text, in axis-fraction coordinates (for diagrams)."""
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.012,rounding_size=0.02",
                                  facecolor=colour, edgecolor=edge, linewidth=1.8, transform=axis.transAxes))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize,
              weight=weight, color=text_colour, transform=axis.transAxes, wrap=True)


def arrow(axis, start, end, colour=C_GREY, text=None, text_offset=(0, 0.03), fontsize=12):
    """Arrow between two points in axis-fraction coordinates, with an optional label at its middle."""
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=22, linewidth=2,
                                   color=colour, transform=axis.transAxes))
    if text:
        mid_x = (start[0] + end[0]) / 2 + text_offset[0]
        mid_y = (start[1] + end[1]) / 2 + text_offset[1]
        axis.text(mid_x, mid_y, text, ha="center", va="bottom", fontsize=fontsize, color="#444444",
                  transform=axis.transAxes)


def blank_axis(axis):
    """Turn an axis into an empty drawing canvas (0..1 in both directions)."""
    axis.set_axis_off()
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)


def noise_axis(axis, snr_by_noise, show_snr=True):
    """x axis = noise scale; tick labels also give the album SNR (peak / noise RMS) underneath."""
    axis.set_xlim(-0.03, 0.53)
    labelled = [0.0, 0.125, 0.25, 0.35, 0.5]                  # label 5 of the 9 levels; the rest get minor ticks
    axis.set_xticks(labelled)
    axis.set_xticks([n for n in NOISE_SCALES if n not in labelled], minor=True)
    if show_snr:
        labels = []
        for noise in labelled:
            snr = snr_by_noise.get(noise, np.nan)
            labels.append(f"{noise:g}\n{'∞' if noise == 0 else f'{snr:.0f}'}")
        axis.set_xticklabels(labels, fontsize=11)
    else:
        axis.set_xticklabels([f"{noise:g}" for noise in labelled], fontsize=11)


def album_name(scenario, noise):
    """W1 album name for a scenario and noise scale (e.g. W1_N2_opposite_n0250)."""
    return f"W1_{scenario}_n{int(round(noise * 1000)):04d}"


def load_album_mm(name):
    """LOS cube of one album (mm, + toward satellite), axes in km, and dates."""
    path = os.path.join(ALBUMS_DIR, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with np.load(path) as album:
        los_mm = album["los_asc_m"].astype(np.float64) * 1e3          # npz is metres -> mm once, here
        x_km, y_km = album["x_m"] / 1e3, album["y_m"] / 1e3
        dates = [str(d) for d in album["dates"]]
    return los_mm, x_km, y_km, dates


def load_truth(name):
    """Truth JSON of one album."""
    with open(os.path.join(ALBUMS_DIR, f"{name}_truth.json")) as handle:
        return json.load(handle)


def to_datetimes(date_strings):
    """'YYYYMMDD' strings -> numpy datetime64 array (real acquisition dates for x axes)."""
    return np.array([np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in date_strings])


def show_los_map(axis, field_mm, x_km, y_km, limit_mm, title):
    """One LOS map (RdBu_r, symmetric limits)."""
    image = axis.imshow(field_mm, origin="lower", cmap="RdBu_r", vmin=-limit_mm, vmax=limit_mm,
                        extent=[x_km.min(), x_km.max(), y_km.min(), y_km.max()])
    map_axes(axis)
    axis.set_title(title, fontsize=14)
    return image


def mogi_field_mm(geometry, x_km, y_km, depth_km, dv_m3):
    """LOS field (mm, 128x128) of one Mogi source, from the campaign's own forward model."""
    from synthetic.multisource.make_nonstatic_albums import unit_fields_mm
    unit = unit_fields_mm(geometry, [x_km], [y_km], [depth_km])[0]   # mm per m^3, flattened
    return (unit * dv_m3).reshape(geometry["grid"]["shape"])


def parse_success_index(path):
    """{folder name: (n_success, n_runs)} from the Oct 2026 K=2 study SUCCESS_INDEX.txt."""
    counts = {}
    with open(path) as handle:
        for line in handle:
            match = re.match(r"^(\d\d_\S+)\s+(\d+)/(\d+)", line)
            if match:
                counts[match.group(1)] = (int(match.group(2)), int(match.group(3)))
    return counts


# =====================================================================================================
# Data loading (once)
# =====================================================================================================
def load_inputs():
    """Load every table the slides use; returns a dict."""
    t0 = time.time()
    print("[1/3] Loading campaign tables...")
    inputs = {}
    best = pd.read_csv(os.path.join(SWEEP_DIR, "bestof8.csv"))
    classical = pd.read_csv(os.path.join(SWEEP_DIR, "classical.csv"))
    inputs["best"], inputs["classical"] = best, classical
    print(f"  bestof8: {best.shape}, classical: {classical.shape}")
    # album SNR per scenario / noise (truth JSON value)
    snr = {}
    for scenario in SCENARIOS:
        snr[scenario] = {}
        for noise in NOISE_SCALES:
            truth = load_truth(album_name(scenario, noise))
            snr[scenario][noise] = truth["snr_peak_over_rms"] if truth["snr_peak_over_rms"] else np.inf
    inputs["snr"] = snr
    inputs["snr_pooled"] = {noise: np.median([snr[s][noise] for s in SCENARIOS]) for noise in NOISE_SCALES}
    inputs["nonstatic_best"] = pd.read_csv(os.path.join(NONSTATIC_DIR, "bestofN.csv"))
    inputs["nonstatic_classical"] = pd.read_csv(os.path.join(NONSTATIC_DIR, "classical.csv"))
    inputs["autopsy"] = pd.read_csv(os.path.join(NONSTATIC_DIR, "autopsy/bestofN_pila_vs_classical_rms_failed_dates.csv"))
    inputs["basinhop"] = pd.read_csv(BASINHOP_CSV)
    inputs["k2_index"] = parse_success_index(K2_STUDY_INDEX)
    with open(os.path.join(SEQ_STEP3_DIR, "summary.json")) as handle:
        inputs["seq_summary"] = json.load(handle)
    inputs["seq_stats"] = pd.read_csv(os.path.join(SEQ_STEP3_DIR, "stats.csv"))
    inputs["timing"] = load_timing()
    inputs["speed_text"] = speed_range_text(inputs["timing"])
    print(f"  Done in {time.time() - t0:.1f}s")
    return inputs


def load_timing():
    """Per-run wall times (s): classical per album, PILA training + refinement per seed, PILA inference."""
    rows = []
    for directory in sorted(glob.glob(os.path.join(CLASSICAL_ROOT, "W1_*"))):
        with open(os.path.join(directory, "timing.json")) as handle:
            rows.append(dict(kind="classical", seconds=json.load(handle)["fit_seconds"]))
    for sequence in sorted(glob.glob(os.path.join(PILA_ROOT, "k2ns_W1_*", "W1_*", "sequence.json"))):
        arm = "penalty" if "curv" in sequence else "original"
        album = os.path.basename(os.path.dirname(sequence))
        with open(sequence) as handle:
            rows.append(dict(kind=f"train_{arm}", album=album, seconds=json.load(handle)["wall_sec"]))
        basin = glob.glob(os.path.join(os.path.dirname(sequence), "K2", "*", "*", "models", "basin_best"))
        if len(basin) != 1:
            raise RuntimeError(f"expected one basin_best dir for {sequence}")
        with np.load(os.path.join(basin[0], "refine_offsetfree.npz")) as refine:
            rows.append(dict(kind=f"refine_{arm}", album=album, seconds=float(refine["timing_s"])))
        with open(os.path.join(basin[0], "infer_usage_K2.json")) as handle:
            rows.append(dict(kind="inference", seconds=json.load(handle)["infer_sec"]))
    timing = pd.DataFrame(rows)
    print(f"  timing rows: {timing.groupby('kind').size().to_dict()}")
    return timing


def speed_range_text(timing):
    """'a–b×': PILA (1 seed train+refine … best-of-8 train+refine) / classical, medians per album."""
    median = timing.groupby("kind")["seconds"].median()
    original = timing[timing["kind"].isin(["train_original", "refine_original"])]
    one_seed = median["train_original"] + median["refine_original"]
    best_of_8 = original.groupby("album")["seconds"].sum().median()
    return f"{one_seed / median['classical']:.0f}–{best_of_8 / median['classical']:.0f}×"


def pct_table(best, arm, stage):
    """% correct [scenario x noise] for one PILA arm + stage (best-of-8)."""
    part = best[(best["arm"] == arm) & (best["stage"] == stage)]
    return part.pivot_table(index="scenario", columns="noise_scale", values="pct_correct")


def classical_table(classical, column="pct_correct"):
    """Classical [scenario x noise] table of one column."""
    return classical.pivot_table(index="scenario", columns="noise_scale", values=column)


# =====================================================================================================
# Part A: the problem and the tools
# =====================================================================================================
def slide_question(inputs, out_dir):
    """Slide 1: goal + map of the two sources."""
    los_mm, x_km, y_km, dates = load_album_mm(album_name("S3_static", 0.0))
    field_mm = los_mm[-1]
    fig, axes = new_slide("Goal: find two volcanic sources on every date, as reliably as a classical inversion",
                          ncols=2, gridspec_kw={"width_ratios": [1.25, 1]})
    limit = np.abs(field_mm).max()
    image = show_los_map(axes[0], field_mm, x_km, y_km, limit, "Synthetic InSAR map: two inflating sources")
    fig.colorbar(image, ax=axes[0], shrink=0.8, label="LOS displacement (mm, + toward satellite)")
    for x_src, depth, name in [(-10, 4, "source 0"), (10, 5, "source 1")]:
        axes[0].plot(x_src, 0, "+", color=C_TRUTH, ms=16, mew=2.5)
        axes[0].annotate(f"{name}\n{depth} km deep", (x_src, 0), xytext=(0, -46), textcoords="offset points",
                         ha="center", fontsize=12, bbox=dict(boxstyle="round", fc="white", alpha=0.8, ec="none"))
    axes[0].annotate("", xy=(10, 9), xytext=(-10, 9), arrowprops=dict(arrowstyle="<->", color=C_TRUTH, lw=1.8))
    axes[0].text(0, 10, "20 km", ha="center", va="bottom", fontsize=12)
    blank_axis(axes[1])
    text = ("The question\n\n"
            "• A volcano can have more than one magma body.\n"
            "  Each one bulges the ground (InSAR sees it).\n\n"
            "• For every satellite date we want both bodies:\n"
            "  where (x, y), how deep, how much volume change.\n\n"
            "• Classical method: a full search on every date.\n"
            "  Accurate, but slow for large archives.\n\n"
            "• PILA: a neural network trained with the physics.\n"
            "  Can it be as reliable, and faster?")
    axes[1].text(0.0, 0.95, text, va="top", ha="left", fontsize=15, linespacing=1.35)
    terms(fig, "Terms:  InSAR = satellite radar that measures ground motion (mm).   LOS = line of sight, the "
               "direction the satellite looks; we see motion along it.   Mogi source = a small pressurised sphere "
               "of magma, the simplest volcano model.")
    footnote(fig, "Marapi (Sumatra) TA69 ascending grid, 128 × 128 pixels; last of 30 dates, noise-free version.")
    save_slide(fig, out_dir, "slide01_question")


def slide_pila_how(inputs, out_dir):
    """Slide 2: PILA diagram."""
    fig, axis = new_slide("PILA learns to turn each displacement map directly into source parameters")
    blank_axis(axis)
    box(axis, 0.01, 0.55, 0.15, 0.22, "InSAR map\n(one date)", colour="#eef3fb")
    box(axis, 0.22, 0.55, 0.15, 0.22, "Encoder\n(neural network)", colour="#fbeeee", weight="bold")
    box(axis, 0.43, 0.62, 0.17, 0.25, "2 source 'slots'\nx, y, depth, dV\n(each)", colour="#fbeeee")
    box(axis, 0.43, 0.38, 0.17, 0.17, "small 'low-rank'\nleftover term", colour="#f3f3f0")
    box(axis, 0.66, 0.62, 0.15, 0.25, "Mogi physics\n(forward model)", colour="#eef7f1")
    box(axis, 0.86, 0.50, 0.13, 0.25, "predicted\nmap", colour="#eef3fb")
    arrow(axis, (0.16, 0.66), (0.22, 0.66))
    arrow(axis, (0.37, 0.70), (0.43, 0.74))
    arrow(axis, (0.37, 0.60), (0.43, 0.47))
    arrow(axis, (0.60, 0.745), (0.66, 0.745))
    arrow(axis, (0.81, 0.72), (0.86, 0.66))
    arrow(axis, (0.60, 0.46), (0.86, 0.56))
    axis.annotate("", xy=(0.295, 0.55), xytext=(0.925, 0.50), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color=C_PILA, lw=2, connectionstyle="arc3,rad=-0.35"))
    axis.text(0.60, 0.20, "misfit (predicted − observed) trains the encoder", ha="center", fontsize=14,
              color=C_PILA, transform=axis.transAxes)
    axis.text(0.01, 1.0,
              "• One network per album (30 dates), trained for 400 passes; 8 independent copies (seeds) per album.\n"
              "• After training, a new map → parameters takes ~0.003 s: that is the 'amortised' speed-up.",
              fontsize=14, va="top", transform=axis.transAxes)
    terms(fig, "Terms:  slot = one place in the network's output reserved for one source.   dV = volume change of the "
               "magma body (m³).   low-rank leftover = a small extra term that soaks up signal the Mogi model can't "
               "explain.   seed = random starting point of training.   amortised = pay once to train, then every "
               "map is almost free.", y=0.0)
    save_slide(fig, out_dir, "slide02_pila_how")


def slide_classical_how(inputs, out_dir):
    """Slide 3: classical diagram."""
    fig, axis = new_slide("The classical method fits every date from scratch")
    blank_axis(axis)
    box(axis, 0.02, 0.55, 0.16, 0.22, "InSAR map\n(one date)", colour="#eef3fb")
    box(axis, 0.24, 0.55, 0.20, 0.22, "12 random\nstarting guesses", colour="#eef7f1")
    box(axis, 0.50, 0.55, 0.22, 0.22, "Least-squares search\non x, y, depth\n(6 numbers)", colour="#eef7f1",
        weight="bold")
    box(axis, 0.78, 0.55, 0.20, 0.22, "keep the guess with\nthe lowest misfit", colour="#eef7f1")
    arrow(axis, (0.18, 0.66), (0.24, 0.66))
    arrow(axis, (0.44, 0.66), (0.50, 0.66))
    arrow(axis, (0.72, 0.66), (0.78, 0.66))
    axis.text(0.61, 0.47, "dV and a constant offset are solved exactly\nat every step (they enter the model linearly)",
              ha="center", va="top", fontsize=13, color="#444444", transform=axis.transAxes)
    axis.text(0.02, 0.27,
              "• Repeated independently for each of the 30 dates; nothing learned is reused.\n"
              "• Same Mogi model and parameter limits as PILA, so the comparison is like-for-like.\n"
              "• It is our benchmark: if PILA can't match it, PILA isn't ready.",
              fontsize=15, va="top", transform=axis.transAxes)
    terms(fig, "Terms:  least squares = adjust parameters until the sum of squared differences between model and data "
               "is smallest.   misfit = that sum.   offset = one constant added to the whole map (InSAR maps have an "
               "arbitrary zero).")
    save_slide(fig, out_dir, "slide03_classical_how")


def slide_synthetic_data(inputs, out_dir):
    """Slide 4: truth + noise = album."""
    name = album_name("S3_static", 0.25)
    noisy_mm, x_km, y_km, dates = load_album_mm(name)
    clean_mm, _, _, _ = load_album_mm(album_name("S3_static", 0.0))
    date_index = len(dates) - 1
    noise_mm = noisy_mm[date_index] - clean_mm[date_index]
    limit = np.abs(clean_mm[date_index]).max()
    fig, axes = new_slide("Every test uses synthetic data, so the true answer is known", ncols=3)
    show_los_map(axes[0], clean_mm[date_index], x_km, y_km, limit, "1. true signal (forward model)")
    show_los_map(axes[1], noise_mm, x_km, y_km, limit, f"2. + real-style noise (RMS {noise_mm.std():.1f} mm)")
    image = show_los_map(axes[2], noisy_mm[date_index], x_km, y_km, limit, "3. = what the methods see")
    fig.colorbar(image, ax=axes, shrink=0.6, label="LOS (mm)")
    for axis in axes[1:]:
        axis.set_ylabel("")
    terms(fig, "Terms:  APS = atmospheric phase screen: water vapour delays the radar and makes blotchy, km-scale "
               "fake signal; it is the main InSAR noise.  Noise here = Marapi-like APS + white noise, scaled up or "
               "down.   album = one stack of 30 dates.   QA gate = every album is checked independently before "
               "any inversion is run.")
    footnote(fig, f"{name}, date {dates[date_index]}. Noise pattern built from Marapi (E1) statistics.")
    save_slide(fig, out_dir, "slide04_synthetic_data")


def slide_scenarios(inputs, out_dir):
    """Slide 5: dV(t) of both sources per scenario."""
    fig, axes = new_slide("Five ways the two sources can change over time", ncols=5, sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        truth = load_truth(album_name(scenario, 0.0))
        dates = to_datetimes(truth["dates"])
        for index, (source, style) in enumerate(zip(truth["sources_per_date"], ["-", "--"])):
            axis.plot(dates, np.array(source["dV_m3"]) / 1e6, style, color=C_TRUTH, lw=2.4,
                      label=f"source {index}")
        axis.axhline(0, color=C_GREY, lw=1)
        axis.set_title(SCENARIO_LABEL[scenario])
        axis.xaxis.set_major_locator(mdates.YearLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if scenario == "N4_moving":
            move = truth["sources_per_date"][0]
            axis.text(0.03, 0.97, f"source 0 also moves\nx {move['xcen_km'][0]:.0f} → {move['xcen_km'][-1]:.0f} km\n"
                                  f"depth {move['depth_km'][0]:.0f} → {move['depth_km'][-1]:.0f} km",
                      transform=axis.transAxes, va="top", fontsize=11)
    axes[0].set_ylabel("volume change dV (10⁶ m³)")
    axes[0].legend(loc="lower left", fontsize=11)
    terms(fig, "solid = source 0 (west, 4 km deep), dashed = source 1 (east, 5 km deep).   Static = both constant; "
               "staggered = source 1 switches on late; opposite = one inflates while the other deflates; pulse = "
               "source 1 rises then falls; moving = source 0 rises AND shallows.")
    footnote(fig, "30 irregular acquisition dates (12–60 days apart), as in a real Sentinel-1 archive.")
    save_slide(fig, out_dir, "slide05_scenarios")


def slide_noise_levels(inputs, out_dir):
    """Slide 6: same date at 3 noise levels."""
    noise_levels = [0.0, 0.25, 0.5]
    fig, axes = new_slide("Noise is scaled from none up to SNR ≈ 5–6, where a growing source's early dates are buried", ncols=3)
    limit = None
    for axis, noise in zip(axes, noise_levels):
        los_mm, x_km, y_km, dates = load_album_mm(album_name("S3_static", noise))
        limit = limit or np.abs(los_mm[-1]).max()
        snr = inputs["snr"]["S3_static"][noise]
        image = show_los_map(axis, los_mm[-1], x_km, y_km, limit,
                             f"noise ×{noise:g}   (SNR {'∞' if noise == 0 else f'{snr:.0f}'})")
    fig.colorbar(image, ax=axes, shrink=0.6, label="LOS (mm)")
    for axis in axes[1:]:
        axis.set_ylabel("")
    terms(fig, "Terms:  SNR = signal-to-noise ratio = largest signal on the map ÷ noise RMS.  SNR 6 means the peak is "
               "only 6× the typical noise; weaker dates of a slowly growing source sit inside the noise.   Nine "
               "noise levels were tested: ×0, 0.06, 0.125, 0.18, 0.25, 0.3, 0.35, 0.42, 0.5.")
    save_slide(fig, out_dir, "slide06_noise_levels")


def slide_success_rule(inputs, out_dir):
    """Slide 7: success definition + best-of-8 pick."""
    fig, axes = new_slide("A source counts as found if it is within 1.5 km, with depth and dV within 50 %",
                          ncols=2, gridspec_kw={"width_ratios": [1, 1.1]})
    axis = axes[0]
    axis.set_aspect("equal")
    axis.add_patch(plt.Circle((0, 0), 1.5, facecolor="#e8f5ec", edgecolor=C_CLASSICAL, lw=2))
    axis.plot(0, 0, "+", color=C_TRUTH, ms=20, mew=3)
    axis.plot(0.8, 0.6, "o", color=C_PILA, ms=12)
    axis.plot(2.3, -1.4, "o", mfc="none", mec=C_GREY, ms=12, mew=2)
    axis.text(0, -0.35, "truth", ha="center", va="top", fontsize=13)
    axis.text(0.95, 0.75, "found ✓", fontsize=13, color=C_PILA)
    axis.text(2.45, -1.25, "missed ✗", fontsize=13, color=C_GREY)
    axis.text(-1.45, 1.75, "1.5 km", color=C_CLASSICAL, fontsize=13)
    axis.set_xlim(-2.2, 3.5)
    axis.set_ylim(-2.2, 2.2)
    axis.set_xlabel("East (km)")
    axis.set_ylabel("North (km)")
    axis.set_title("plus |depth error| < 50 % and |dV error| < 50 %", fontsize=13)
    blank_axis(axes[1])
    axes[1].text(0.0, 0.95,
                 "Scored per source, per date ('source-date').\n"
                 "Only dates where the source is above the noise\n"
                 "count ('active': peak ≥ 2 × noise RMS).\n\n"
                 "Score = % of active source-dates found.\n\n"
                 "8 seeds per album → which one do we report?\n"
                 "The one with the lowest misfit to the data\n"
                 "(best-of-8). No truth is used to choose,\n"
                 "so this is what you could do on real data.",
                 va="top", fontsize=15, linespacing=1.35, transform=axes[1].transAxes)
    terms(fig, "Terms:  best-of-N = run N seeds, keep the one that fits the data best.   truth-free = the choice uses "
               "only the data, never the known answer.")
    save_slide(fig, out_dir, "slide07_success_rule")


def glossary_slide(out_dir, name, title, entries):
    """Two-column table of term → plain-language meaning."""
    fig, axis = new_slide(title)
    blank_axis(axis)
    y_position = 0.97
    step = 0.94 / len(entries)
    for term, meaning in entries:
        axis.text(0.0, y_position, term, fontsize=15, weight="bold", va="top", transform=axis.transAxes)
        axis.text(0.19, y_position, meaning, fontsize=14, va="top", transform=axis.transAxes, wrap=True)
        y_position -= step
    save_slide(fig, out_dir, name)


def slide_glossary_training(inputs, out_dir):
    """Slide 8: glossary of training words."""
    glossary_slide(out_dir, "slide08_glossary_training", "Words used for training a network, in plain language", [
        ("epoch", "One pass of the network over all 30 dates. Training here = 400 epochs."),
        ("learning rate", "How big a step the network takes each update. Too big: it jumps around; too small: it creeps."),
        ("warm restarts", "Every 100 epochs the learning rate is reset to high, then slowly lowered again.\n"
                          "The jolt can shake the network out of a bad answer (or out of a good one)."),
        ("loss / misfit", "The number training tries to make small: how badly the predicted maps match the data."),
        ("keep-best", "Save the epoch with the lowest misfit, not just the last epoch."),
        ("smoothness\npenalties", "Extra terms that punish answers which jump from date to date:\n"
                                  "'curvature' punishes zig-zags in position/depth/dV; 'dV-L1' pushes dV toward zero "
                                  "unless the data need it."),
        ("flux band", "A newer penalty that keeps the rate of volume change within a plausible range."),
    ])


def slide_glossary_failures(inputs, out_dir):
    """Slide 9: glossary of failure and fix words."""
    glossary_slide(out_dir, "slide09_glossary_failures", "Words used for how fits fail and how we fixed them", [
        ("trap", "A wrong answer the optimiser can't climb out of, because every small change makes the fit worse."),
        ("slot collapse", "Both slots sit on the same source; the other source is left unexplained."),
        ("dipole", "Two slots of opposite sign (one inflating, one deflating) close together, cancelling each other."),
        ("railed", "A parameter stuck at its allowed limit (e.g. depth = 12 km, the deepest allowed)."),
        ("dead slot", "A slot with dV ≈ 0: it contributes nothing."),
        ("basin hop /\nslot move", "When training stalls, move the least useful slot to a new place and continue;\n"
                                   "go back to the best state if it gets worse. 'Residual-guided' = move it to where "
                                   "the biggest unexplained signal is."),
        ("refinement", "After training: start from PILA's answer and polish each date separately with a few hundred\n"
                       "optimisation steps (like the classical search, but starting from a good guess)."),
        ("guard restart", "During refinement, also try starting a slot at the biggest leftover signal; keep whichever fits best."),
    ])


# =====================================================================================================
# Part B: what we tried first
# =====================================================================================================
def slide_timeline(inputs, out_dir):
    """Slide 10: timeline of attempts."""
    fig, axis = new_slide("Six attempts in three months, each fixing part of the problem")
    blank_axis(axis)
    steps = [
        ("6 Oct", "Add sources\none at a time", "didn't work", C_GREY),
        ("8–19 Oct", "Fit both at once;\ntune training\n(warm restarts,\npenalties, delays)", "only without\nnoise", C_GREY),
        ("22–26 Oct", "Keep-best +\nmove a spare slot\nto the biggest\nleftover", "worked\n(static, SNR 12)", C_CLASSICAL),
        ("26 Oct – 2 Nov", "Sources changing\nin time,\n12 km apart", "PILA far behind\nclassical", C_GREY),
        ("1–3 Dec", "Sources 20 km\napart + per-date\nrefinement", "matches\nclassical", C_CLASSICAL),
        ("3–4 Dec", "Nine noise levels\n+ smoothness-\npenalty variant", "parity holds;\npenalties no gain", C_CLASSICAL),
    ]
    centres = np.linspace(0.08, 0.92, len(steps))
    axis.plot([0.03, 0.97], [0.66, 0.66], color=C_GREY, lw=3, transform=axis.transAxes)
    for centre, (when, what, outcome, colour) in zip(centres, steps):
        axis.plot(centre, 0.66, "o", ms=20, color=colour, transform=axis.transAxes)
        axis.text(centre, 0.74, when, ha="center", fontsize=14, weight="bold", transform=axis.transAxes)
        axis.text(centre, 0.59, what, ha="center", va="top", fontsize=13, linespacing=1.3, transform=axis.transAxes)
        axis.text(centre, 0.27, outcome, ha="center", va="top", fontsize=13, color=colour, weight="bold",
                  linespacing=1.3, transform=axis.transAxes)
    axis.text(0.5, 0.05, "green = worked, grey = didn't (or only partly).  The next six slides show the evidence.",
              ha="center", fontsize=13, color="#444444", transform=axis.transAxes)
    save_slide(fig, out_dir, "slide10_timeline")


def slide_sequential(inputs, out_dir):
    """Slide 11: sequential add-one-source found almost nothing."""
    confusion = inputs["seq_summary"]["confusion"]
    stats = inputs["seq_stats"]
    n_with_sources = sum(v for k, v in confusion.items() if not k.startswith("0->"))
    n_zero = sum(v for k, v in confusion.items() if not k.startswith("0->") and k.endswith("->0"))
    fig, axes = new_slide(f"Adding sources one at a time found none in {n_zero} of {n_with_sources} albums that had sources",
                          ncols=2)
    axis = axes[0]
    true_k = [1, 2]
    for offset, (found, colour) in enumerate([(0, C_GREY), (1, C_PILA), (2, C_CLASSICAL)]):
        counts = [confusion.get(f"{k}->{found}", 0) for k in true_k]
        axis.bar(np.array(true_k) + (offset - 1) * 0.25, counts, width=0.25, color=colour, label=f"found {found}")
        for k, count in zip(true_k, counts):
            axis.text(k + (offset - 1) * 0.25, count + 0.15, str(count), ha="center", fontsize=13)
    axis.set_xticks(true_k)
    axis.set_xticklabels(["albums with\n1 true source", "albums with\n2 true sources"])
    axis.set_ylabel("number of albums")
    axis.legend(loc="upper left")
    axis.set_title("sources found by the add-one-at-a-time test")
    test_albums = stats[stats["album"].str.match(r"E\d_S[1-5]_")]          # the 15 test albums that had sources
    depth_km = test_albums["src1_depth_km"].dropna()
    axes[1].hist(depth_km, bins=np.arange(0, 12.6, 0.5), color=C_GREY)
    axes[1].axvline(12, color=C_PILA, lw=2, ls="--")
    axes[1].text(11.9, axes[1].get_ylim()[1] * 0.9, "deepest\nallowed\n(12 km)", ha="right", color=C_PILA, fontsize=12)
    axes[1].set_title(f"first source's depth: {(depth_km >= 11.5).sum()} of {len(depth_km)} within 0.5 km of the limit")
    axes[1].set_xlabel("fitted depth of first source (km)")
    axes[1].set_ylabel("number of albums")
    terms(fig, "Why: the first slot settled very deep (railed at 12 km), making a broad, gentle bulge that soaks up the "
               "atmospheric noise instead of the volcano; the gain from adding a source then never passed the "
               "detection bar.   True sources were 4–5 km deep.")
    footnote(fig, "Sequential test, 6 Oct 2026: 15 test albums with 1–2 sources (3 noise sets × 5 source set-ups); "
                  "standard PILA recipe.")
    save_slide(fig, out_dir, "slide11_sequential")


def slide_trap(inputs, out_dir):
    """Slide 12: what a trap looks like + clean-data success counts."""
    from synthetic.multisource.make_pila_stack import load_ta69_geometry
    geometry = load_ta69_geometry()
    x_km, y_km = geometry["x_m"] / 1e3, geometry["y_m"] / 1e3
    truth_field = (mogi_field_mm(geometry, -6, 0, 4, 4.3e6) + mogi_field_mm(geometry, 6, 0, 5, 6.7e6))
    # trap 1: both slots on the east source (one correct, one deep and broad), west source left unexplained
    collapse_field = (mogi_field_mm(geometry, 6, 0, 5, 6.7e6) + mogi_field_mm(geometry, 7, 1, 12, 1.2e7))
    # trap 2: east correct; at the west source an inflating deep slot and a deflating shallow slot cancel
    dipole_field = (mogi_field_mm(geometry, 6, 0, 5, 6.7e6) + mogi_field_mm(geometry, -6, 0, 9, 2.2e7)
                    + mogi_field_mm(geometry, -6, 0, 4, -6.5e6))
    counts = inputs["k2_index"]
    fig, axes = new_slide("Fitting both sources at once works without noise, but many runs fall into a 'trap'",
                          mosaic=[["truth", "collapse", "dipole", "bars"]],
                          gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    limit = np.abs(truth_field).max()
    for key, field, title in [("truth", truth_field, "truth: two sources"),
                              ("collapse", collapse_field, "trap 1: slot collapse"),
                              ("dipole", dipole_field, "trap 2: dipole")]:
        image = show_los_map(axes[key], field, x_km, y_km, limit, title)
    for key in ["collapse", "dipole"]:
        axes[key].set_ylabel("")
    axes["collapse"].text(0.5, -0.42, "both slots on the east source;\nwest source not explained",
                          transform=axes["collapse"].transAxes, ha="center", va="top", fontsize=12)
    axes["dipole"].text(0.5, -0.42, "west: a + slot and a − slot\ncancel into a ring",
                        transform=axes["dipole"].transAxes, ha="center", va="top", fontsize=12)
    fig.colorbar(image, ax=[axes["truth"], axes["collapse"], axes["dipole"]], shrink=0.45, location="top",
                 label="LOS (mm)")
    rows = [("02_k2only_cos150_baseline", "baseline (150 epochs)"),
            ("04_k2only_cos300", "longer (300 epochs)"),
            ("08_tune_WR100_warmrestart_T0-100", "warm restarts"),
            ("12_tune_random_init", "random start"),
            ("11_tune_physics_only_no_residual", "no low-rank term")]
    labels = [label for _, label in rows]
    values = [100 * counts[key][0] / counts[key][1] for key, _ in rows]
    colours = [C_CLASSICAL if value > 40 else C_GREY for value in values]
    axes["bars"].barh(labels[::-1], values[::-1], color=colours[::-1])
    for index, (key, _) in enumerate(rows[::-1]):
        success, total = counts[key]
        axes["bars"].text(values[::-1][index] + 1.5, index, f"{success}/{total}", va="center", fontsize=12)
    axes["bars"].set_xlim(0, 75)
    axes["bars"].set_xlabel("runs that found both sources (%)")
    axes["bars"].set_title("real runs, noise-free static album")
    axes["bars"].grid(axis="y", visible=False)
    terms(fig, "Maps are sketches drawn with the Mogi model to show the two kinds of trap seen in failed runs "
               "(parameters typical of those runs, not one specific run).  Bars: real runs, Oct 2026, sources 12 km "
               "apart, no noise.  Warm restarts helped most: the learning-rate jolts shook some runs out of the trap.")
    save_slide(fig, out_dir, "slide12_trap")


def slide_noisy_fail(inputs, out_dir):
    """Slide 13: with noise every setting failed."""
    counts = inputs["k2_index"]
    # Rows not in SUCCESS_INDEX.txt come from the Oct 2026 run summaries recorded in the project log
    # (k2-tuning-study notes: clean+penalties, delayed penalties); marked with * on the slide.
    rows = [
        ("no noise, no penalties", "baseline", counts["07_tune_base_cos300_es300"], False),
        ("no noise, no penalties", "warm restarts", counts["08_tune_WR100_warmrestart_T0-100"], False),
        ("no noise, + penalties", "baseline", (0, 16), True),
        ("no noise, + penalties", "warm restarts", (1, 16), True),
        ("SNR 12, + penalties", "baseline", counts["20_snrE1n025_SNR12_base_cos300_STDpenalties"], False),
        ("SNR 12, + penalties", "warm restarts", counts["21_snrE1n025_SNR12_wr100_STDpenalties"], False),
        ("SNR 12, delayed penalties", "warm restarts", (1, 16), True),
        ("SNR 6, + penalties", "baseline", counts["18_snrE1n050_SNR6_base_cos300_STDpenalties"], False),
        ("SNR 6, + penalties", "warm restarts", counts["19_snrE1n050_SNR6_wr100_STDpenalties"], False),
        ("SNR 6, delayed penalties", "warm restarts", (0, 16), True),
    ]
    noisy_success = sum(c[0] for (cond, _, c, _) in rows if cond.startswith("SNR") and "delayed" not in cond)
    noisy_total = sum(c[1] for (cond, _, c, _) in rows if cond.startswith("SNR") and "delayed" not in cond)
    delayed_success = sum(c[0] for (cond, _, c, _) in rows if "delayed" in cond)
    delayed_total = sum(c[1] for (cond, _, c, _) in rows if "delayed" in cond)
    fig, axis = new_slide(f"With noise (standard penalties on), training tweaks failed: {noisy_success}/{noisy_total} "
                          f"runs; delayed penalties {delayed_success}/{delayed_total}")
    labels = [f"{cond}  ·  {variant}{' *' if from_log else ''}" for cond, variant, _, from_log in rows]
    values = [100 * c[0] / c[1] for _, _, c, _ in rows]
    colours = [C_CLASSICAL if value > 40 else (C_PENALTY if "+ penalties" in cond and "no noise" in cond else C_GREY)
               for value, (cond, _, _, _) in zip(values, rows)]
    positions = np.arange(len(rows))[::-1]
    axis.barh(positions, values, color=colours)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=13)
    for position, value, (_, _, count, _) in zip(positions, values, rows):
        axis.text(value + 1, position, f"{count[0]}/{count[1]}", va="center", fontsize=12)
    axis.set_xlim(0, 75)
    axis.set_xlabel("runs that found both sources (%)")
    axis.grid(axis="y", visible=False)
    value_box(axis, 0.55, 0.62, "Penalties made the trap stickier even\nwithout noise: 8/16 → 1/16\n"
                                "(seeds 1–16, warm restarts).\n\nDelaying them didn't help: runs did\n"
                                "separate mid-training, but the next\nwarm-restart jolt knocked them back.",
              fontsize=13)
    terms(fig, "Static album, sources 12 km apart, 16 seeds per bar (32 for the noise-free warm-restart bar).   "
               "* = count from the Oct 2026 run summaries in the project log (no saved table).   SNR 6/12 = noise "
               "×0.5/×0.25.")
    save_slide(fig, out_dir, "slide13_noisy_fail")


def slide_basinhop(inputs, out_dir):
    """Slide 14: keep-best + residual-guided slot move."""
    table = inputs["basinhop"]
    rows = [("observe_std (warm restarts, rerun)", "basin_best", "warm restarts + keep-best"),
            ("bh_none", "basin_best", "gentle restarts, no move"),
            ("bh_wnoise", "basin_best", "shake the weights"),
            ("bh_slot", "basin_best", "move a slot to a random place"),
            ("bh_slot_resid", "basin_best", "move a slot to the biggest leftover"),
            ("bh_slot_resid_curv5000", "basin_best", "  … + mild smoothing"),
            ("bh_slot_resid_curv15000", "basin_best", "  … + strong smoothing")]
    values, labels, totals, successes = [], [], [], []
    for arm, checkpoint, label in rows:
        row = table[(table["arm"] == arm) & (table["checkpoint"] == checkpoint)].iloc[0]
        successes.append(int(row["success"]))
        totals.append(int(row["n_runs"]))
        values.append(100 * row["success"] / row["n_runs"])
        labels.append(label)
    best_index = labels.index("move a slot to the biggest leftover")
    fig, axis = new_slide(f"Moving a spare slot to the biggest leftover signal fixed static K=2 at SNR 12: "
                          f"{successes[best_index]}/{totals[best_index]} runs")
    positions = np.arange(len(rows))[::-1]
    colours = [C_CLASSICAL if i == best_index else (C_PENALTY if "smoothing" in labels[i] else C_GREY)
               for i in range(len(rows))]
    axis.barh(positions, values, color=colours)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=14)
    for position, value, success, total in zip(positions, values, successes, totals):
        axis.text(value + 1, position, f"{success}/{total}", va="center", fontsize=13)
    axis.set_xlim(0, 100)
    axis.set_xlabel("runs (seeds) that found both sources (%)")
    axis.grid(axis="y", visible=False)
    value_box(axis, 0.58, 0.95, "• best-of-16 pick (lowest misfit) was a\n  success in every variant\n"
                                "• at SNR 6 still 0/16: the wrong answer\n  fits the noisy data better than the truth\n"
                                "  → a detection limit, not a training bug", fontsize=13)
    terms(fig, "Static album, sources 12 km apart, SNR 12, 16 seeds each, 400 epochs, keep-best checkpoint.  "
               "Biggest-leftover move vs no move: p = 0.002 (Fisher test).\n"
               "leftover (residual) = data minus what the model already explains.")
    save_slide(fig, out_dir, "slide14_basinhop")


def slide_nonstatic(inputs, out_dir):
    """Slide 15: non-static campaign, PILA alone vs classical."""
    best = inputs["nonstatic_best"]
    classical = inputs["nonstatic_classical"]
    best = best[best["layout_set"] == "G1"]
    classical = classical[classical["layout_set"] == "G1"]
    fig, axes = new_slide("When the sources change over time, PILA alone fell well behind classical",
                          ncols=5, sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        part_cl = classical[classical["scenario"] == scenario].sort_values("noise_scale")
        axis.plot(part_cl["noise_scale"], 100 * part_cl["success_frac"], ":D", color=C_CLASSICAL, ms=6, lw=2.5,
                  label="classical")
        for arm, colour, label in [("slot_resid", C_PILA, "PILA (no refinement)"),
                                   ("slot_resid_curv15000_dvl1u300", C_PENALTY, "PILA + penalties")]:
            part = best[(best["scenario"] == scenario) & (best["arm"] == arm)].sort_values("noise_scale")
            axis.plot(part["noise_scale"], 100 * part["success_frac"], "--o", color=colour, ms=5, lw=2, label=label)
        axis.set_title(SCENARIO_LABEL[scenario])
        axis.set_xlabel("noise scale")
        axis.set_ylim(-3, 103)
    axes[0].set_ylabel("active source-dates found (%, best-of-8)")
    axes[0].legend(loc="lower left", fontsize=11)
    terms(fig, "Oct–Nov 2026 campaign: sources 12 km apart (layout G1), 8 noise levels, 8 seeds, keep-best + "
               "residual-guided slot move during training, NO per-date refinement.  The penalties helped a little on "
               "'pulse' but did not close the gap.")
    save_slide(fig, out_dir, "slide15_nonstatic")


def slide_autopsy(inputs, out_dir):
    """Slide 16: failures were an optimisation gap (conservative: PILA keeps its low-rank term)."""
    autopsy = inputs["autopsy"]
    part = autopsy[(autopsy["arm"] == "slot_resid") & autopsy["cl_ok"]]
    ratio = part["rms_total"] / part["rms_classical"]
    worse_pct = 100 * (ratio > 1).mean()
    physics_only_pct = 100 * (part["rms_phys"] > part["rms_classical"]).mean()
    fig, axis = new_slide(f"PILA's misses were reachable: on {worse_pct:.0f} % of them classical's answer fitted the data better")
    axis.hist(ratio.clip(upper=2.5), bins=np.linspace(0.6, 2.5, 50), color=C_PILA, alpha=0.85)
    axis.axvline(1, color=C_TRUTH, lw=2, ls="--")
    top = axis.get_ylim()[1]
    axis.text(0.98, top * 0.95, "PILA fits\nbetter ←", ha="right", va="top", fontsize=13)
    axis.text(1.02, top * 0.95, "→ classical fits better", ha="left", va="top", fontsize=13)
    axis.set_xlabel("misfit RMS ratio  PILA (Mogi + its low-rank term) / classical (Mogi + offset)")
    axis.set_ylabel("number of source-dates")
    value_box(axis, 0.55, 0.65, f"{len(part)} dates where PILA missed a source\nbut classical found it\n\n"
                                f"median ratio {np.median(ratio):.2f}\n\n"
                                "→ classical's (correct) answer fitted\n   better, so it was findable; PILA's\n"
                                "   one-shot guess just didn't reach it.\n   Fix: polish each date after training.",
              fontsize=13)
    terms(fig, f"Conservative comparison: PILA keeps its extra low-rank term (Mogi only: classical better on "
               f"{physics_only_pct:.1f} %).  Optimisation gap = the method stops at a worse answer than one that exists; "
               f"detection limit = noise hides the source.\nAutopsy of the Oct–Nov campaign (12 km and random layouts), "
               f"2 Nov 2026; ratios above 2.5 drawn at 2.5.")
    save_slide(fig, out_dir, "slide16_autopsy")


# =====================================================================================================
# Part C: current campaign
# =====================================================================================================
def slide_wide_design(inputs, out_dir):
    """Slide 17: new layout + design grid."""
    from synthetic.multisource.make_pila_stack import load_ta69_geometry
    geometry = load_ta69_geometry()
    x_km, y_km = geometry["x_m"] / 1e3, geometry["y_m"] / 1e3
    fig, axes = new_slide("New test: sources 20 km apart, nine noise levels, 8 seeds, two PILA variants",
                          ncols=2, gridspec_kw={"width_ratios": [1, 1.2]})
    old_field = mogi_field_mm(geometry, -6, 0, 4, 4.3e6) + mogi_field_mm(geometry, 6, 0, 5, 6.7e6)
    new_field = mogi_field_mm(geometry, -10, 0, 4, 4.3e6) + mogi_field_mm(geometry, 10, 0, 5, 6.7e6)
    axes[0].plot(x_km, old_field[len(y_km) // 2], color=C_GREY, lw=2.5, label="old: 12 km apart")
    axes[0].plot(x_km, new_field[len(y_km) // 2], color=C_TRUTH, lw=2.5, label="new: 20 km apart")
    axes[0].set_xlabel("East (km), profile through both sources")
    axes[0].set_ylabel("LOS displacement (mm)")
    axes[0].legend(loc="upper left")
    axes[0].set_title("bulges overlap less → easier to separate")
    blank_axis(axes[1])
    axes[1].text(0.0, 0.97,
                 "Design (fixed before any inversion)\n\n"
                 "5 scenarios × 9 noise levels = 45 albums\n"
                 "× 8 seeds × 2 PILA variants = 720 PILA runs\n"
                 "+ 45 classical runs\n\n"
                 "PILA variants:\n"
                 "  red  = original (penalties off)\n"
                 "  blue = + smoothness penalties\n"
                 "           (curvature + dV-L1)\n\n"
                 "Each PILA run scored at 3 stages:\n"
                 "  before refinement / refined + free offset /\n"
                 "  refined + no offset",
                 va="top", fontsize=15, linespacing=1.3, transform=axes[1].transAxes)
    footnote(fig, "Same Mogi strengths and noise model as the 12 km campaign; only the positions changed.")
    save_slide(fig, out_dir, "slide17_wide_design")


def slide_refinement_how(inputs, out_dir):
    """Slide 18: refinement diagram."""
    fig, axis = new_slide("Refinement: start from PILA's guess, polish each date, and retry at the biggest leftover")
    blank_axis(axis)
    box(axis, 0.01, 0.58, 0.16, 0.22, "trained PILA\nanswer for\none date", colour="#fbeeee")
    box(axis, 0.23, 0.58, 0.20, 0.22, "polish: 600 small\noptimisation steps\n(Adam) on 8 numbers", colour="#fbeeee",
        weight="bold")
    box(axis, 0.23, 0.22, 0.20, 0.24, "guard restarts:\nput a slot at the biggest\nleftover signal\n"
                                      "(depth 2, 5, 9 km),\npolish again", colour="#f3f3f0")
    box(axis, 0.50, 0.40, 0.18, 0.22, "keep the version\nwith the lowest\nmisfit", colour="#fbeeee")
    box(axis, 0.76, 0.58, 0.22, 0.22, "free offset:\none constant per date\nsolved exactly", colour="#eef3fb")
    box(axis, 0.76, 0.22, 0.22, 0.22, "no offset:\nmap zero fixed", colour="#f3f3f0")
    arrow(axis, (0.17, 0.69), (0.23, 0.69))
    arrow(axis, (0.33, 0.58), (0.33, 0.46))
    arrow(axis, (0.43, 0.66), (0.50, 0.56))
    arrow(axis, (0.43, 0.34), (0.50, 0.46))
    arrow(axis, (0.68, 0.54), (0.76, 0.66))
    arrow(axis, (0.68, 0.48), (0.76, 0.34))
    axis.text(0.87, 0.50, "two versions tested", ha="center", fontsize=12, color="#444444", transform=axis.transAxes)
    axis.text(0.01, 1.0, "• The frozen low-rank term from training is subtracted first; it holds only ~5 % of a "
                          "true source (median, backup B2).\n• No truth used anywhere; each date polished independently.",
              fontsize=14, va="top", transform=axis.transAxes)
    terms(fig, "Terms:  Adam = a standard gradient-based optimiser (the same one used to train networks).   "
               "free offset = InSAR maps have an arbitrary zero and atmospheric noise shifts each date's mean, so "
               "we let each date have its own constant.", y=0.0)
    save_slide(fig, out_dir, "slide18_refinement_how")


def slide_headline(inputs, out_dir):
    """Slide 19: refined PILA ≈ classical at every noise level."""
    refined = pct_table(inputs["best"], ARM_ORIGINAL, "refine_guard_free")
    classical = classical_table(inputs["classical"])
    gap = (refined - classical).loc[:, [n for n in NOISE_SCALES if n > 0]]
    fig, axes = new_slide("Refined PILA finds sources as often as classical at every noise level",
                          ncols=5, sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        axis.plot(NOISE_SCALES, classical.loc[scenario, NOISE_SCALES], ":D", color=C_CLASSICAL, ms=7, lw=2.8,
                  label="classical")
        axis.plot(NOISE_SCALES, refined.loc[scenario, NOISE_SCALES], "-s", color=C_PILA, ms=6, lw=2.4,
                  label="PILA refined")
        delta = refined.loc[scenario, 0.5] - classical.loc[scenario, 0.5]
        axis.set_title(f"{SCENARIO_LABEL[scenario]}   Δ = {signed(delta, 0)}", fontsize=15)
        noise_axis(axis, inputs["snr"][scenario])
        axis.set_ylim(-3, 105)
    axes[0].set_ylabel("active source-dates found (%, best-of-8)")
    axes[2].set_xlabel("noise scale  /  album SNR")
    axes[0].legend(loc="lower left", fontsize=12)
    footnote(fig, f"Δ = PILA − classical at noise ×0.5 (points).  PILA original variant, refined with free offset, "
                  f"best-of-8 by own misfit (truth-free).  "
                  f"Difference PILA − classical over all noisy albums: median {np.median(gap.values):+.0f} points, "
                  f"range {gap.values.min():+.0f} to {gap.values.max():+.0f}.")
    save_slide(fig, out_dir, "slide19_headline")


def slide_refinement_key(inputs, out_dir):
    """Slide 20: before vs after refinement."""
    before = pct_table(inputs["best"], ARM_ORIGINAL, "before")
    refined = pct_table(inputs["best"], ARM_ORIGINAL, "refine_guard_free")
    classical = classical_table(inputs["classical"])
    fig, axes = new_slide("Refinement is the step that makes it work: without it PILA collapses at higher noise",
                          ncols=5, sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        axis.plot(NOISE_SCALES, classical.loc[scenario, NOISE_SCALES], ":", color=C_CLASSICAL, lw=2, alpha=0.6)
        axis.plot(NOISE_SCALES, before.loc[scenario, NOISE_SCALES], "--o", color=C_PILA, mfc="white", ms=6, lw=2,
                  label="PILA before refinement")
        axis.plot(NOISE_SCALES, refined.loc[scenario, NOISE_SCALES], "-s", color=C_PILA, ms=6, lw=2.4,
                  label="PILA refined")
        axis.set_title(SCENARIO_LABEL[scenario])
        noise_axis(axis, inputs["snr"][scenario])
        axis.set_ylim(-3, 105)
    scenario, noise = "N2_opposite", 0.35
    axis = axes[SCENARIOS.index(scenario)]
    axis.annotate("", xy=(noise, refined.loc[scenario, noise]), xytext=(noise, before.loc[scenario, noise]),
                  arrowprops=dict(arrowstyle="-|>", color=C_TRUTH, lw=2))
    axis.text(noise + 0.015, (refined.loc[scenario, noise] + before.loc[scenario, noise]) / 2,
              f"{before.loc[scenario, noise]:.0f} → {refined.loc[scenario, noise]:.0f} %", fontsize=12, va="center")
    axes[0].set_ylabel("active source-dates found (%, best-of-8)")
    axes[2].set_xlabel("noise scale  /  album SNR")
    axes[0].legend(loc="lower left", fontsize=11)
    footnote(fig, "Green dotted = classical, for reference.  'Before' = PILA's direct (amortised) output; "
                  "'refined' = after per-date polish + guard restarts, free offset.")
    save_slide(fig, out_dir, "slide20_refinement_key")


def slide_offset(inputs, out_dir):
    """Slide 21: free offset vs no offset."""
    free = pct_table(inputs["best"], ARM_ORIGINAL, "refine_guard_free")
    none = pct_table(inputs["best"], ARM_ORIGINAL, "refine_guard_none")
    classical = classical_table(inputs["classical"])
    noisy = [n for n in NOISE_SCALES if n >= 0.18]
    gap = (free - none).loc[:, noisy]
    fig, axes = new_slide(f"The per-date offset matters: without it refined PILA loses "
                          f"{np.median(gap.values):.0f} points (median) at noise ≥ 0.18",
                          ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
    axis = axes[0]
    axis.plot(NOISE_SCALES, classical.mean().loc[NOISE_SCALES], ":D", color=C_CLASSICAL, lw=2.5, ms=6,
              label="classical")
    axis.plot(NOISE_SCALES, free.mean().loc[NOISE_SCALES], "-s", color=C_PILA, lw=2.4, label="refined, free offset")
    axis.plot(NOISE_SCALES, none.mean().loc[NOISE_SCALES], "-.^", color=C_PILA, lw=2, alpha=0.6,
              label="refined, no offset")
    noise_axis(axis, inputs["snr_pooled"])
    axis.set_xlabel("noise scale  /  album SNR (median)")
    axis.set_ylabel("found (%, mean of 5 scenarios)")
    axis.set_ylim(0, 105)
    axis.legend(loc="lower left")
    positions = np.arange(len(SCENARIOS))
    axes[1].bar(positions, gap.median(axis=1).loc[SCENARIOS], color=C_PILA, alpha=0.8)
    for position, scenario in zip(positions, SCENARIOS):
        axes[1].text(position, gap.median(axis=1).loc[scenario] + 0.5, f"{gap.median(axis=1).loc[scenario]:.0f}",
                     ha="center", fontsize=13)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([SCENARIO_LABEL[s] for s in SCENARIOS], rotation=20)
    axes[1].set_ylabel("points lost without offset\n(median, noise ≥ 0.18)")
    axes[1].grid(axis="x", visible=False)
    terms(fig, "Why: atmospheric noise shifts each date's average level.  Without an offset, the Mogi slots try to "
               "absorb that shift (e.g. a deep, broad source), which pulls them off the real sources.  The classical "
               "method always solves an offset.")
    save_slide(fig, out_dir, "slide21_offset")


def slide_misfit(inputs, out_dir):
    """Slide 22: misfit ratio PILA/classical."""
    best = inputs["best"]
    noisy = [n for n in NOISE_SCALES if n > 0]
    fig, axes = new_slide("After refinement PILA fits the data as well as classical, but not better",
                          ncols=5, sharey=True)
    refined_values = []
    before_values = []
    for axis, scenario in zip(axes, SCENARIOS):
        for stage, style, label, store in [("before", dict(ls="--", marker="o", mfc="white", lw=2), "before refinement",
                                            before_values),
                                           ("refine_guard_free", dict(ls="-", marker="s", lw=2.4), "refined",
                                            refined_values)]:
            part = best[(best["arm"] == ARM_ORIGINAL) & (best["stage"] == stage) & (best["scenario"] == scenario)
                        & (best["noise_scale"] > 0)].sort_values("noise_scale")
            axis.plot(part["noise_scale"], part["ratio_vs_classical_median"], color=C_PILA, label=label, ms=6, **style)
            store.extend(part["ratio_vs_classical_median"].tolist())
        axis.axhline(1, color=C_CLASSICAL, lw=2, ls=":")
        axis.set_title(SCENARIO_LABEL[scenario])
        noise_axis(axis, inputs["snr"][scenario])
        axis.set_ylim(0.95, 1.45)
    axes[0].set_ylabel("misfit ratio PILA / classical\n(median over dates; 1 = equal)")
    axes[2].set_xlabel("noise scale  /  album SNR")
    axes[0].legend(loc="upper right", fontsize=11)
    footnote(fig, f"Same model for both (2 Mogi + per-date offset; PILA's low-rank term not used).  Refined: "
                  f"{min(refined_values):.2f}–{max(refined_values):.2f}; before: {min(before_values):.2f}–"
                  f"{max(before_values):.2f}.  Noise 0 left out (classical misfit ≈ 0 there).")
    save_slide(fig, out_dir, "slide22_misfit")


def slide_penalties(inputs, out_dir):
    """Slide 23: penalties add nothing after refinement."""
    best = inputs["best"]
    fig, axes = new_slide("Smoothness penalties during training add almost nothing once refinement is applied",
                          ncols=2, sharey=True)
    differences = {}
    for axis, stage, title in [(axes[0], "before", "before refinement"),
                               (axes[1], "refine_guard_free", "after refinement (free offset)")]:
        original = pct_table(best, ARM_ORIGINAL, stage).mean()
        penalty = pct_table(best, ARM_PENALTY, stage).mean()
        differences[stage] = (pct_table(best, ARM_PENALTY, stage) - pct_table(best, ARM_ORIGINAL, stage))
        axis.plot(NOISE_SCALES, original.loc[NOISE_SCALES], "-s" if stage != "before" else "--o", color=C_PILA, lw=2.4,
                  label="original")
        axis.plot(NOISE_SCALES, penalty.loc[NOISE_SCALES], "-s" if stage != "before" else "--o", color=C_PENALTY,
                  lw=2.4, label="+ penalties")
        noise_axis(axis, inputs["snr_pooled"])
        axis.set_title(title)
        axis.set_xlabel("noise scale  /  album SNR (median)")
        axis.set_ylim(0, 105)
    axes[0].set_ylabel("found (%, mean of 5 scenarios)")
    axes[0].legend(loc="lower left")
    after = differences["refine_guard_free"].values
    before = differences["before"].values
    footnote(fig, f"Per album (penalties − original): after refinement median {np.median(after):+.1f} points, "
                  f"range {after.min():+.0f} to {after.max():+.0f}; before refinement range {before.min():+.0f} to "
                  f"{before.max():+.0f}.  Penalties: curvature 15000 + dV-L1 300 (the standard PILA recipe).")
    save_slide(fig, out_dir, "slide23_penalties")


def slide_jitter(inputs, out_dir):
    """Slide 24: date-to-date jitter."""
    best = inputs["best"]
    classical = inputs["classical"]
    fig, axes = new_slide("Both methods jump from date to date by the same amount, because both fit each date alone",
                          ncols=2)
    for axis, column, ylabel in [(axes[0], "jitter_loc_km", "date-to-date change of location error (km)"),
                                 (axes[1], "jitter_dv_pct", "date-to-date change of dV error (% of max dV)")]:
        cl = classical.groupby("noise_scale")[column].median()
        refined = best[(best["arm"] == ARM_ORIGINAL) & (best["stage"] == "refine_guard_free")].groupby("noise_scale")[column].median()
        before = best[(best["arm"] == ARM_ORIGINAL) & (best["stage"] == "before")].groupby("noise_scale")[column].median()
        axis.plot(cl.index, cl.values, ":D", color=C_CLASSICAL, lw=2.5, ms=6, label="classical")
        axis.plot(refined.index, refined.values, "-s", color=C_PILA, lw=2.4, label="PILA refined")
        axis.plot(before.index, before.values, "--o", color=C_PILA, mfc="white", lw=2, alpha=0.7,
                  label="PILA before refinement")
        noise_axis(axis, inputs["snr_pooled"])
        axis.set_xlabel("noise scale  /  album SNR (median)")
        axis.set_ylabel(ylabel)
        axis.text(0.5, refined.loc[0.5], f" {refined.loc[0.5]:.1f}", color=C_PILA, va="bottom", fontsize=12)
        axis.text(0.5, cl.loc[0.5], f" {cl.loc[0.5]:.1f}", color=C_CLASSICAL, va="top", fontsize=12)
    axes[0].legend(loc="upper left")
    terms(fig, "jitter = how much the error changes between consecutive dates (median over albums); 0 = smooth.  Real "
               "magma bodies move slowly, so large jumps are noise.  This is where using time (joint refinement "
               "across dates) could beat classical: next steps.")
    save_slide(fig, out_dir, "slide24_jitter")


def slide_example_album(inputs, out_dir):
    """Slide 25: parameter time series for one album."""
    from compare_k2_nonstatic import matched_fit
    from synthetic.multisource.nonstatic_scoring import active_threshold_mm, truth_arrays
    name = album_name("N2_opposite", 0.25)
    truth = load_truth(name)
    truth_params, peaks_mm = truth_arrays(truth)
    active = peaks_mm >= active_threshold_mm(truth)
    best = inputs["best"]
    row = best[(best["album"] == name) & (best["arm"] == ARM_ORIGINAL) & (best["stage"] == "refine_guard_free")].iloc[0]
    seed = int(row["best_seed"])
    basin = glob.glob(os.path.join(PILA_ROOT, f"k2ns_{name}_{ARM_ORIGINAL}_seed{seed}", name, "K2", "*", "*", "models",
                                   "basin_best"))[0]
    with np.load(os.path.join(basin, "refine_offsetfree.npz")) as refine:
        pila = matched_fit(refine["params_phys_best"], truth)
    classical = matched_fit(np.load(os.path.join(CLASSICAL_ROOT, name, "per_date_params.npy")), truth)
    dates = to_datetimes(truth["dates"])
    cl_row = inputs["classical"][inputs["classical"]["album"] == name].iloc[0]
    fig, axes = new_slide(f"Example (opposite, SNR {truth['snr_peak_over_rms']:.0f}): refined PILA and classical "
                          f"track the truth equally well", nrows=2, ncols=3, sharex=True)
    for source in range(2):
        for column, (index, ylabel, scale) in enumerate([(0, "x (km)", 1), (2, "depth (km)", 1),
                                                         (3, "dV (10⁶ m³)", 1e-6)]):
            axis = axes[source, column]
            for start, stop in contiguous_runs(active[:, source]):
                axis.axvspan(dates[start], dates[stop], color=C_LIGHT, zorder=0)
            axis.plot(dates, truth_params[:, source, index] * scale, "--", color=C_TRUTH, lw=2.4, label="truth")
            axis.plot(dates, classical[:, source, index] * scale, ":", color=C_CLASSICAL, lw=2.6, label="classical")
            axis.plot(dates, pila[:, source, index] * scale, "-", color=C_PILA, lw=2, label="PILA refined")
            truth_values = truth_params[:, source, index] * scale
            if index < 3:                                          # x / depth: truth ± 4 km
                axis.set_ylim(truth_values.min() - 4, truth_values.max() + 4)
            else:                                                  # dV: truth range ± 1.2 × its span
                span = truth_values.max() - truth_values.min()
                axis.set_ylim(truth_values.min() - 1.2 * span, truth_values.max() + 1.2 * span)
            axis.set_ylabel(ylabel)
            axis.set_title(f"source {source}: {ylabel.split(' ')[0]}", fontsize=14)
            axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0, 0].legend(loc="lower right", fontsize=11)
    footnote(fig, f"{name}; PILA original variant, seed {seed} (best-of-8 by misfit).  Found: PILA {row['pct_correct']:.0f} %, "
                  f"classical {cl_row['pct_correct']:.0f} % of active source-dates.  Grey band = source above the noise "
                  f"(peak ≥ 2 × noise RMS); before that, neither method can see it and both wander (off-scale values clipped).")
    save_slide(fig, out_dir, "slide25_example_album")


def contiguous_runs(mask):
    """(start, stop) index pairs of consecutive True values in a boolean array."""
    runs, start = [], None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        if not value and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


# =====================================================================================================
# Part D: cost, summary, next steps
# =====================================================================================================
def slide_timing(inputs, out_dir):
    """Slide 26: time cost."""
    timing = inputs["timing"]
    median = timing.groupby("kind")["seconds"].median()
    classical_s = median["classical"]
    train_s = median["train_original"]
    refine_s = median["refine_original"]
    original = timing[timing["kind"].isin(["train_original", "refine_original"])]
    pipeline_s = original.groupby("album")["seconds"].sum().median()     # 8 seeds × (train + refine), per album
    rows = [("classical (12 starts × 30 dates)", classical_s, C_CLASSICAL),
            ("PILA: trained network on 30 maps", median["inference"], C_PILA),
            ("PILA: train 1 seed", train_s, C_PILA),
            ("PILA: refine 1 seed", refine_s, C_PILA),
            ("PILA: train + refine, 1 seed", train_s + refine_s, C_PILA),
            ("PILA: best-of-8 (as scored)", pipeline_s, C_PILA)]
    fig, axis = new_slide(f"Refined PILA is {inputs['speed_text']} slower than classical in this set-up")
    positions = np.arange(len(rows))[::-1]
    axis.barh(positions, [r[1] for r in rows], color=[r[2] for r in rows])
    axis.set_xscale("log")
    axis.set_yticks(positions)
    axis.set_yticklabels([r[0] for r in rows], fontsize=14)
    for position, (_, seconds, _) in zip(positions, rows):
        text = f"{seconds:.2f} s" if seconds < 1 else f"{seconds:,.0f} s"
        if seconds >= 1:
            text += f"  ({seconds / classical_s:.1f}× classical)"
        axis.text(seconds * 1.15, position, text, va="center", fontsize=13)
    axis.set_xlim(0.03, 1e6)
    axis.set_xlabel("wall time per album (s, log scale; median over runs)")
    axis.grid(axis="y", visible=False)
    terms(fig, "Why classical is fast here: it solves dV + offset exactly and searches only 6 numbers with least squares "
               "(a few dozen steps); refinement runs 4 × 600 Adam steps on all 8 numbers.\nPILA's speed (0.09 s) only "
               "pays off when one trained network is reused on many albums instead of being retrained for each one.")
    penalty_pct = 100 * (median["train_penalty"] / train_s - 1)
    footnote(fig, f"Same HPC queue for all jobs (CPU, 2 cores), 30 dates per album; 45 classical runs, 360 PILA runs "
                  f"(original variant).  Best-of-8 = total compute (seeds ran as separate jobs).  "
                  f"Penalty variant trains {penalty_pct:.0f} % slower.")
    save_slide(fig, out_dir, "slide26_timing")


def slide_worked_table(inputs, out_dir):
    """Slide 27: what worked / what didn't."""
    fig, axes = new_slide("What worked and what didn't", ncols=2)
    worked = ["Per-date refinement after training\n(→ classical-level accuracy, all noise levels)",
              "Free per-date offset in refinement",
              "Guard restarts at the biggest leftover signal",
              "Residual-guided slot move during training\n(static K=2: 3/16 → 12/16 runs)",
              "Best-of-N seeds, chosen by misfit (no truth)",
              "Independent data QA before every campaign"]
    failed = ["Adding sources one at a time (depth railed at 12 km)",
              "Training tweaks on noisy data, penalties on\n(warm restarts etc.: 0/64; delayed penalties: 1/32)",
              "Random perturbations (random slot move, weight noise)",
              "PILA alone (no refinement) on time-varying sources",
              "Smoothness penalties in training (no gain after refinement;\nstickier traps before)",
              "Refinement with only 100 steps; refinement without offset",
              f"Speed: refined PILA is {inputs['speed_text']} slower than classical here",
              "SNR ≈ 6 for close sources: wrong answer fits better than truth"]
    for axis, title, items, colour, mark in [(axes[0], "worked", worked, C_CLASSICAL, "✓"),
                                             (axes[1], "didn't work (or not yet)", failed, C_GREY, "✗")]:
        blank_axis(axis)
        axis.text(0, 0.98, title, fontsize=18, weight="bold", color=colour, va="top", transform=axis.transAxes)
        y_position = 0.88
        for item in items:
            axis.text(0, y_position, f"{mark}  {item}", fontsize=14, va="top", transform=axis.transAxes)
            y_position -= 0.108 if "\n" in item else 0.075
    save_slide(fig, out_dir, "slide27_worked_table")


def slide_next_cost(inputs, out_dir):
    """Slide 28: next steps to cut cost."""
    fig, axis = new_slide("Next: make refinement as cheap as the classical search, without losing accuracy")
    blank_axis(axis)
    items = [
        ("1. Refine the way classical searches  (recommended first)",
         "Solve dV and the offset exactly, search only x, y, depth with least squares, starting from PILA's answer.\n"
         "Expected: refinement at or below classical cost, because PILA gives a good start instead of 12 random ones."),
        ("2. Pick one seed before refining",
         "Choose the seed by its training misfit, then refine only that one: 8× less refinement.\n"
         "Needs a check that the pre-refinement choice is as good as the current post-refinement choice."),
        ("3. Fewer steps / fewer guard restarts",
         "100 steps lost accuracy (backup B1); 200–400 untested.  Which of the 3 guard depths actually win?"),
        ("4. Train once, use many times",
         "One network trained across many albums, then applied to new ones: the 0.09 s inference becomes the real cost.\n"
         "This is the setting where PILA's speed claim can hold."),
    ]
    y_position = 0.95
    for heading, body in items:
        axis.text(0, y_position, heading, fontsize=16, weight="bold", va="top", transform=axis.transAxes)
        axis.text(0.02, y_position - 0.07, body, fontsize=13.5, va="top", color="#333333", transform=axis.transAxes)
        y_position -= 0.24
    save_slide(fig, out_dir, "slide28_next_cost")


def slide_next_science(inputs, out_dir):
    """Slide 29: next steps for accuracy and harder cases."""
    fig, axis = new_slide("Next: use time to beat classical, then test harder and real cases")
    blank_axis(axis)
    items = [
        ("5. Joint refinement across dates",
         "Refine all 30 dates together with smooth position/depth and the flux band on dV.  Both methods now jump\n"
         "date-to-date (slide 24); using time is the only route to beating classical at high noise.  Check it doesn't\n"
         "over-smooth real changes (staggered, pulse, moving)."),
        ("6. Back to the harder cases",
         "Rerun refinement on the 12 km layout and the random layouts where PILA alone failed."),
        ("7. Unknown number of sources",
         "Decide K from the data (0, 1, 2, 3) with a calibrated detection bar; test K = 3."),
        ("8. Real data",
         "Marapi TA69 must be reprocessed first (its interferogram network collapsed to a spanning tree), then apply\n"
         "the full pipeline and compare with classical on real dates."),
        ("9. Uncertainty",
         "Report a spread, not just a best fit: seed ensembles or per-date posterior sampling after refinement."),
    ]
    y_position = 0.96
    for heading, body in items:
        axis.text(0, y_position, heading, fontsize=16, weight="bold", va="top", transform=axis.transAxes)
        axis.text(0.02, y_position - 0.06, body, fontsize=13.5, va="top", color="#333333", transform=axis.transAxes)
        y_position -= 0.20 if body.count("\n") < 2 else 0.25
    save_slide(fig, out_dir, "slide29_next_science")


def slide_takehome(inputs, out_dir):
    """Slide 30: take-home."""
    refined = pct_table(inputs["best"], ARM_ORIGINAL, "refine_guard_free").mean()
    before = pct_table(inputs["best"], ARM_ORIGINAL, "before").mean()
    classical = classical_table(inputs["classical"]).mean()
    fig, axes = new_slide("Take-home: PILA + refinement matches classical accuracy; speed and use of time are next",
                          ncols=2, gridspec_kw={"width_ratios": [1, 1.1]})
    axis = axes[0]
    axis.plot(NOISE_SCALES, classical.loc[NOISE_SCALES], ":D", color=C_CLASSICAL, lw=2.6, label="classical")
    axis.plot(NOISE_SCALES, refined.loc[NOISE_SCALES], "-s", color=C_PILA, lw=2.4, label="PILA refined")
    axis.plot(NOISE_SCALES, before.loc[NOISE_SCALES], "--o", color=C_PILA, mfc="white", lw=2, alpha=0.7,
              label="PILA alone")
    noise_axis(axis, inputs["snr_pooled"])
    axis.set_xlabel("noise scale  /  album SNR (median)")
    axis.set_ylabel("found (%, mean of 5 scenarios)")
    axis.set_ylim(0, 105)
    axis.legend(loc="lower left")
    blank_axis(axes[1])
    axes[1].text(0, 0.95,
                 "Answer\n"
                 "Two sources 20 km apart, five time behaviours, SNR down\n"
                 "to ~5–6: PILA + per-date refinement finds them as often as\n"
                 "a 12-start classical search, with the same misfit.\n\n"
                 "Why it took this long\n"
                 "PILA's direct output gets stuck in traps; polishing each\n"
                 "date (with a free offset and guard restarts) closes the gap.\n\n"
                 "Open\n"
                 f"• {inputs['speed_text']} slower than classical in this set-up\n"
                 "• no use of time yet (date-to-date jitter = classical)\n"
                 "• harder layouts, unknown K, real data still to do",
                 va="top", fontsize=15, linespacing=1.3, transform=axes[1].transAxes)
    save_slide(fig, out_dir, "slide30_takehome")


# =====================================================================================================
# Backup
# =====================================================================================================
def slide_backup_steps(inputs, out_dir):
    """Backup B1: 100 vs 600 refinement steps (10 original albums)."""
    runs_100 = pd.read_csv(os.path.join(REFINE_COMPARE_DIR, "runs_100steps.csv"))
    runs_600 = pd.read_csv(os.path.join(REFINE_COMPARE_DIR, "runs.csv"))
    stage = "refine_guard_free"
    rows = []
    for label, runs in [("100 steps", runs_100), ("600 steps", runs_600)]:
        part = runs[runs["stage"] == stage]
        pick = part.loc[part.groupby("album")["misfit_sum"].idxmin()]
        for _, row in pick.iterrows():
            rows.append(dict(steps=label, album=row["album"], pct=100 * row["n_success"] / row["n_active"]))
    table = pd.DataFrame(rows).pivot_table(index="album", columns="steps", values="pct")
    loss = table["600 steps"] - table["100 steps"]
    fig, axis = new_slide(f"Backup B1: 100 refinement steps are not enough: up to {loss.max():.0f} points lost "
                          f"at high noise vs 600")
    positions = np.arange(len(table))
    axis.bar(positions - 0.2, table["100 steps"], width=0.4, color=C_GREY, label="100 steps")
    axis.bar(positions + 0.2, table["600 steps"], width=0.4, color=C_PILA, label="600 steps")
    axis.set_xticks(positions)
    axis.set_xticklabels([a.replace("W1_", "").replace("_n0", "\nnoise 0.") for a in table.index], fontsize=11)
    axis.set_ylabel("active source-dates found (%, best-of-8)")
    axis.legend(loc="upper right")
    axis.grid(axis="x", visible=False)
    footnote(fig, "Original 10 albums (noise ×0.25 and ×0.5), refined + guard, free offset, best-of-8 by misfit.")
    save_slide(fig, out_dir, "slideB1_steps")


def slide_backup_residual(inputs, out_dir):
    """Backup B2: the low-rank term holds little of the true sources."""
    table = pd.read_csv(RESIDUAL_CHECK_CSV)
    parse = lambda text: [float(v) for v in re.findall(r"[+-]?\d+\.\d+", text)]
    values = np.array([parse(text) for text in table["residual_share"]])
    fig, axis = new_slide(f"Backup B2: the low-rank term holds only {100 * np.median(values[:, 0]):.0f} % of a true "
                          f"source (median), so subtracting it is safe")
    positions = np.arange(len(table))
    axis.errorbar(positions, 100 * values[:, 0], yerr=[100 * (values[:, 0] - values[:, 1]),
                                                       100 * (values[:, 2] - values[:, 0])],
                  fmt="o", color=C_PILA, ms=8, capsize=5, lw=2)
    axis.axhline(50, color=C_GREY, ls="--")
    axis.text(len(table) - 0.5, 51, "50 % (would mean the term swallowed a source)", ha="right", fontsize=12,
              color=C_GREY)
    axis.set_xticks(positions)
    axis.set_xticklabels([a.replace("W1_", "").replace("_n0", "\nnoise 0.") for a in table["album"]], fontsize=11)
    axis.set_ylabel("share of a true source held by\nthe low-rank term (%, median + range)")
    axis.set_ylim(-5, 60)
    axis.grid(axis="x", visible=False)
    footnote(fig, "Joint least-squares fit of the frozen low-rank term onto the two true source fields, per date; "
                  "original 10 albums, 8 seeds.")
    save_slide(fig, out_dir, "slideB2_residual")


def load_flux_spec(scenario):
    """Read a Mogi flux scenario spec JSON (synthetic/specs/marapi_mogi_flux_<scenario>.json); returns a dict."""
    spec_path = os.path.join(FLUX_SPEC_DIR, f"marapi_mogi_flux_{scenario}.json")
    if not os.path.exists(spec_path):
        raise FileNotFoundError(spec_path)
    with open(spec_path) as handle:
        return json.load(handle)


def acquisition_days(spec):
    """Elapsed days of every acquisition from the spec's dates_override ([[count, gap_days], ...])."""
    gaps_days = []
    for count, gap_days in spec["dates_override"]["segments"]:
        gaps_days += [gap_days] * count
    return np.concatenate([[0.0], np.cumsum(gaps_days)]).astype(float)


def load_plausible_band():
    """(q_min, q_max) chamber rates in m^3/yr from the 'plausible' synthetic flux JSON (chamber_ratio applied)."""
    with open(FLUX_BAND_PLAUSIBLE_JSON) as handle:
        entry = json.load(handle)
    ratio = float(entry.get("chamber_ratio", 1.0))       # magma -> chamber volume rate, as in the trainer
    return entry["q_min_magma_m3_per_yr"] / ratio, entry["q_max_magma_m3_per_yr"] / ratio


def slide_backup_flux_how(inputs, out_dir):
    """Backup B3: how the dV flux band works (cone sketch + the rule), numbers from the synthetic test design."""
    q_min_m3_per_yr, q_max_m3_per_yr = load_plausible_band()
    irregular_spec = load_flux_spec("irregular")
    q_true_m3_per_yr = irregular_spec["trajectory"]["flux_segments"][0]["q_m3_per_yr"]   # 3e7 inflation rate
    short_gap_days, long_gap_days = 12.0, 90.0                                           # gaps in the test cube
    to_mm3 = lambda volume_m3: volume_m3 / 1e6                                           # m^3 -> 10^6 m^3

    fig, axes = new_slide("Backup B3: magma supply enters PILA as a band on each volume step, scaled by real time",
                          mosaic=[["cone", "text"]], gridspec_kw=dict(width_ratios=[1.25, 1]))
    axis = axes["cone"]
    # --- three acquisitions: day 0, day 12 (12-day gap), day 102 (90-day gap) ---
    day_0, day_1, day_2 = 0.0, short_gap_days, short_gap_days + long_gap_days
    dv_0 = 0.0
    dv_1 = to_mm3(q_true_m3_per_yr * short_gap_days / DAYS_PER_YEAR)                     # true step over 12 d
    short_upper = to_mm3(q_max_m3_per_yr * short_gap_days / DAYS_PER_YEAR)
    long_lower = to_mm3(q_min_m3_per_yr * long_gap_days / DAYS_PER_YEAR)
    long_upper = to_mm3(q_max_m3_per_yr * long_gap_days / DAYS_PER_YEAR)
    true_long_step = to_mm3(q_true_m3_per_yr * long_gap_days / DAYS_PER_YEAR)
    # allowed cones [Q_min*dt, Q_max*dt] starting at the previous date's dV
    for (start_day, start_dv, end_day, lower, upper) in [(day_0, dv_0, day_1, 0.0, short_upper),
                                                         (day_1, dv_1, day_2, long_lower, long_upper)]:
        axis.fill([start_day, end_day, end_day], [start_dv, start_dv + lower, start_dv + upper],
                  color=C_BAND_FILL, edgecolor=C_GREY, lw=1.2, zorder=1)
    # allowed steps (truth rate, inside the band) in black
    axis.plot([day_0, day_1, day_2], [dv_0, dv_1, dv_1 + true_long_step], "-o", color=C_TRUTH, ms=9, zorder=3)
    # an example step that is too big (illustration, not a run): excess above the upper edge
    too_big_dv = dv_1 + long_upper + 3.0
    axis.plot([day_1, day_2], [dv_1, too_big_dv], "--", color=C_BAND_OUT, zorder=2)
    axis.plot([day_2], [too_big_dv], "o", color=C_BAND_OUT, ms=9, zorder=3)
    axis.annotate("", xy=(day_2 + 3, dv_1 + long_upper), xytext=(day_2 + 3, too_big_dv),
                  arrowprops=dict(arrowstyle="<->", color=C_BAND_OUT, lw=2))
    axis.text(day_2 + 6, (dv_1 + long_upper + too_big_dv) / 2 + 0.3,
              "too big: excess\npenalty ∝ (excess / 400×10⁶ m³)²", ha="left", va="center", fontsize=12.5,
              color=C_BAND_OUT)
    axis.text(day_2 + 6, dv_1 + long_upper - 0.4, f"upper edge Q_max·90 d = {long_upper:.1f}", ha="left",
              va="top", fontsize=12, color="#555555")
    axis.text(day_2 + 6, dv_1 + true_long_step, "inside the band:\npenalty = 0", ha="left", va="center",
              fontsize=13, color=C_TRUTH)
    axis.text(day_2 + 6, dv_1 + long_lower, "lower edge Q_min·90 d = 0\n(any drop is penalised)", ha="left",
              va="center", fontsize=12, color="#555555")
    # label the two gap widths
    axis.annotate(f"12-day gap: step up to {short_upper:.1f}", xy=(9, 0.8), xytext=(18, -1.6), fontsize=12.5,
                  color="#444444", va="center", arrowprops=dict(arrowstyle="-", color=C_GREY, lw=1))
    axis.text(day_1 + 54, dv_1 + 0.25,
              f"90-day gap: step up to {long_upper:.1f}\n({long_gap_days / short_gap_days:.1f}× the 12-day step)",
              ha="center", va="bottom", fontsize=12.5, color="#444444")
    axis.set_xlim(-4, day_2 + 62)
    axis.set_ylim(-2.5, too_big_dv + 2.5)
    axis.set_xlabel("time since first acquisition (days)")
    axis.set_ylabel("cumulative chamber dV (10⁶ m³)")
    axis.set_title(f"true rate {q_true_m3_per_yr / 1e6:.0f}, band {q_min_m3_per_yr / 1e6:.0f}–"
                   f"{q_max_m3_per_yr / 1e6:.0f} ×10⁶ m³/yr", fontsize=14)
    axis.grid(axis="x", visible=False)

    text_axis = axes["text"]
    blank_axis(text_axis)
    text_axis.text(0.0, 1.0,
                   "The rule, for every pair of consecutive dates\n"
                   "(real gap Δt in years):\n"
                   "   allowed step  =  [ Q_min·Δt ,  Q_max·Δt ]\n\n"
                   "• Inside the band the penalty is exactly 0:\n   dV is free to move.\n"
                   "• Outside, it pushes back with the squared\n   excess, averaged over the intervals.\n"
                   "• Q_min, Q_max: one JSON file per volcano\n"
                   f"   (test: {q_min_m3_per_yr / 1e6:.0f} and {q_max_m3_per_yr / 1e6:.0f}×10⁶ m³/yr = "
                   f"{q_max_m3_per_yr / q_true_m3_per_yr:.1f}× true rate).\n"
                   "• Acts on the network's mean dV, inside each\n   7-date training window; off in pre-training;\n"
                   "   source position (x, y, depth) not touched.\n"
                   "• Replaces the old dV curvature, which\n   counted dates, not days.\n\n"
                   "Training loss = misfit + KL\n"
                   "   + 15000 · curvature(x, y, depth) + 300 · dV-L1\n"
                   f"   + {FLUX_WEIGHT_PICK:.1e} · band   (band ≈ 0.5 % of the loss)".replace("e+07", "×10⁷"),
                   fontsize=13.5, va="top", linespacing=1.3, transform=text_axis.transAxes)
    terms(fig, "Terms:  band penalty = a soft extra cost in training, not a hard limit and not a Bayesian prior "
               "(the network's prior stays N(0, I)).\nQ = supply rate as chamber volume per year (magma rate ÷ "
               "chamber_ratio; ratio = 1 in synthetics).   400×10⁶ m³ = width of the dV prior box (−200 to +200).\n"
               "Sketch: black = true steps, orange = an illustrative too-big step.", y=0.0)
    save_slide(fig, out_dir, "slideB3_flux_band_how")


def slide_backup_flux_unsteady(inputs, out_dir):
    """Backup B4: one constant envelope vs the four unsteady-supply test scenarios (truth rate histories)."""
    from synthetic.trajectories import cumulative_volume_from_flux    # project helper (exact integration)
    q_min_m3_per_yr, q_max_m3_per_yr = load_plausible_band()
    panel_titles = {"acceldecay": "speed up, then decay", "pulse": "36-day pulse on a steady rate",
                    "deflation": "inflate, withdraw, inflate", "moving": "steady with a pause; source moves"}
    panel_notes = {"acceldecay": "envelope must reach {peak:.0f}",
                   "pulse": "brief violation:\ndoes the band clip\na real fast event?",
                   "deflation": "needs Q_min < 0",
                   "moving": "inside the band; movement\nis invisible to it (dV only)"}
    fig, axes = new_slide("Backup B4: unsteady supply is handled by one constant envelope, not a time-varying rate",
                          mosaic=[["acceldecay", "pulse", "text"], ["deflation", "moving", "text"]],
                          gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for scenario in FLUX_SCENARIOS:
        axis = axes[scenario]
        spec = load_flux_spec(scenario)
        segments = spec["trajectory"]["flux_segments"]
        dates_days = acquisition_days(spec)
        # daily rate (exact interval means from the cumulative volume) for drawing the truth history
        daily_days = np.arange(0.0, dates_days[-1] + 1.0)
        daily_rate = np.diff(cumulative_volume_from_flux(daily_days, segments)) / (1.0 / DAYS_PER_YEAR) / 1e6
        # what the band actually sees: mean rate over each interval between acquisitions
        interval_rate = np.diff(cumulative_volume_from_flux(dates_days, segments)) / (np.diff(dates_days) /
                                                                                       DAYS_PER_YEAR)
        frac_outside = np.mean((interval_rate > q_max_m3_per_yr) | (interval_rate < q_min_m3_per_yr))
        axis.axhspan(q_min_m3_per_yr / 1e6, q_max_m3_per_yr / 1e6, color=C_BAND_FILL, zorder=0)
        axis.stairs(daily_rate, daily_days, color=C_TRUTH, lw=2.2, baseline=None, zorder=2)
        outside = np.clip(daily_rate, q_min_m3_per_yr / 1e6, q_max_m3_per_yr / 1e6)
        axis.fill_between(daily_days[:-1], outside, daily_rate, step="post", color=C_BAND_OUT, alpha=0.55,
                          lw=0, zorder=1)
        axis.axhline(0, color=C_GREY, lw=1)
        axis.set_xlim(0, dates_days[-1])
        top = 360 if scenario == "pulse" else 110
        axis.set_ylim(-80 if scenario != "pulse" else -30, top)
        axis.set_title(panel_titles[scenario], fontsize=14)
        note_y, note_va = {"acceldecay": (0.04, "bottom"), "pulse": (0.62, "top")}.get(scenario, (0.96, "top"))
        axis.text(0.98, note_y, panel_notes[scenario].format(peak=daily_rate.max()) +
                  (f"\n{100 * frac_outside:.0f} % of intervals\noutside 0–{q_max_m3_per_yr / 1e6:.0f}" if scenario == "pulse"
                   else f"\n{100 * frac_outside:.0f} % of intervals outside 0–{q_max_m3_per_yr / 1e6:.0f}"),
                  ha="right", va=note_va, fontsize=11.5, transform=axis.transAxes,
                  bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.8))
        axis.grid(axis="x", visible=False)
    for scenario in ["deflation", "moving"]:
        axes[scenario].set_xlabel("day")
    for scenario in ["acceldecay", "deflation"]:
        axes[scenario].set_ylabel("true rate (10⁶ m³/yr)")
    axes["deflation"].text(30, 15, "band used so far", va="center", fontsize=11.5,
                            color="#7a6a3a")

    text_axis = axes["text"]
    blank_axis(text_axis)
    text_axis.text(0.0, 1.0,
                   "• The code takes ONE Q_min and ONE Q_max for\n   the whole series. Unsteady supply is given\n"
                   "   as an envelope: Q_min ≤ every expected rate\n   ≤ Q_max.\n\n"
                   "• The band does not force a steady rate: any\n   history inside costs 0. Speed-ups, slow-downs\n"
                   "   and pauses are free; only too-fast steps (and,\n   with Q_min = 0, withdrawals) are pushed back.\n\n"
                   "• Wider = safer but constrains less (lets more\n   atmospheric noise into dV). Earlier test: too\n"
                   "   tight (0.3× truth) biased dV low by 11–17 %\n   on noisy data; 5× too loose lost nothing.\n\n"
                   "• A time-varying band needs the timing of supply\n   changes in advance: unknown on real data, and\n"
                   "   on synthetics it would mean using the truth.\n\n"
                   "→ The 4 tests ask: does one generic envelope\n   still help when supply is unsteady?\n"
                   "   Bands for pulse and deflation: to be decided.",
                   fontsize=13, va="top", linespacing=1.25, transform=text_axis.transAxes)
    terms(fig, "Terms:  envelope = one constant range [Q_min, Q_max] wide enough for every rate you expect.   "
               "Rate = chamber volume change per year (Mogi source).   All 4 cubes: 76 irregular dates over 1038 days "
               "(gaps 6–90 d).   Sand = the band used in the earlier tests (0–45); orange = true rate outside it.   "
               "'% of intervals' uses the mean rate between acquisitions, which is what the band sees.", y=0.0)
    save_slide(fig, out_dir, "slideB4_flux_unsteady")


SLIDES = [slide_question, slide_pila_how, slide_classical_how, slide_synthetic_data, slide_scenarios,
          slide_noise_levels, slide_success_rule, slide_glossary_training, slide_glossary_failures, slide_timeline,
          slide_sequential, slide_trap, slide_noisy_fail, slide_basinhop, slide_nonstatic, slide_autopsy,
          slide_wide_design, slide_refinement_how, slide_headline, slide_refinement_key, slide_offset, slide_misfit,
          slide_penalties, slide_jitter, slide_example_album, slide_timing, slide_worked_table, slide_next_cost,
          slide_next_science, slide_takehome, slide_backup_steps, slide_backup_residual,
          slide_backup_flux_how, slide_backup_flux_unsteady]
SLIDES_WITHOUT_INPUTS = {slide_backup_flux_how, slide_backup_flux_unsteady}


def main():
    parser = argparse.ArgumentParser(description="Multi-source PILA overview deck")
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "figures/multisource_k2_wide/deck_overview"))
    parser.add_argument("--only", default="", help="comma-separated slide numbers (1-based in SLIDES order)")
    args = parser.parse_args()
    t_total = time.time()
    apply_style()
    chosen = [int(v) for v in args.only.split(",") if v.strip()] or list(range(1, len(SLIDES) + 1))
    # The flux-band backups read only their own spec/config JSONs, so skip the campaign tables for them
    if all(SLIDES[number - 1] in SLIDES_WITHOUT_INPUTS for number in chosen):
        print("[1/3] Selected slides need no campaign tables; skipping load_inputs().")
        inputs = {}
    else:
        inputs = load_inputs()
    print(f"[2/3] Drawing {len(chosen)} slides...")
    for number in chosen:
        SLIDES[number - 1](inputs, args.out_dir)
    print(f"[3/3] Done in {time.time() - t_total:.1f}s. Output saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
