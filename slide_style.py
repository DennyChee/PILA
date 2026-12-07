#!/usr/bin/env python3
# Usage:       from slide_style import apply_style, new_slide, save_slide, footnote, COLOURS
# Description: Shared style for 16:9 presentation figures (one claim per slide). Copy this file
#              next to the deck script so the project stays self-contained.
# Date:        2026-10-07 (PILA copy 2026-12-04: PNG only, per user preference)
#
# Colour roles (keep fixed within a deck):
#   COLOURS["vertical"]   blue    - vertical component (w, uplift), vertical push
#   COLOURS["horizontal"] orange  - horizontal component (u, v, radial), sideways push
#   COLOURS["accent"]     green   - the one thing a slide is about, if not a component
#   COLOURS["ink"]        black   - result / truth (COMSOL, data)
#   COLOURS["context"]    grey    - reference, background, flat-ground baseline
#   COLOURS["warn"]       red     - not resolved / caution

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLIDE_SIZE_IN = (13.33, 7.5)            # 16:9 at PowerPoint/Keynote widescreen size
COLOURS = {"vertical": "#2a78d6", "horizontal": "#eb6834", "accent": "#1baf7a",
           "ink": "#1a1a1a", "context": "#9a9a96", "light": "#e6e6e3", "warn": "#c0392b",
           "land": "#f1efe8"}


def apply_style():
    """Set matplotlib defaults for slides: large fonts, light grid, no top/right spines."""
    plt.rcParams.update({
        "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": COLOURS["light"], "grid.linewidth": 0.8,
        "lines.linewidth": 2.5, "figure.titlesize": 20, "figure.titleweight": "medium",
        "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def new_slide(title, ncols=1, nrows=1, mosaic=None, **subplot_kwargs):
    """Create a 16:9 figure whose title is the slide's claim (a full sentence).

    Inputs:  title (str); either a grid shape (nrows, ncols) or a `mosaic` layout for
             mixed panel sizes, e.g. [["profile", "check"], ["residual", "check"]];
             extra kwargs go to plt.subplots / subplot_mosaic (gridspec_kw, sharex, ...)
    Output:  (fig, axes): axes array for a grid, or a dict of named axes for a mosaic
    """
    if mosaic is not None:
        fig = plt.figure(figsize=SLIDE_SIZE_IN, constrained_layout=True)
        axes = fig.subplot_mosaic(mosaic, **subplot_kwargs)
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=SLIDE_SIZE_IN, constrained_layout=True, **subplot_kwargs)
    fig.suptitle(title)
    return fig, axes


def hillshade(elevation_m, spacing_m, azimuth_deg=315.0, altitude_deg=45.0):
    """Shaded relief (0..1) from a regular elevation grid (rows = y increasing), for map backdrops."""
    import numpy as np
    dz_dy, dz_dx = np.gradient(elevation_m, spacing_m)
    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect = np.arctan2(-dz_dx, dz_dy)
    zenith, azimuth = np.radians(90.0 - altitude_deg), np.radians(azimuth_deg)
    shade = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(azimuth - aspect)
    return np.clip(shade, 0, 1)


def footnote(fig, text):
    """Small grey context line at the bottom of the slide (set-up, parameters, caveats)."""
    fig.text(0.5, -0.01, text, ha="center", va="top", fontsize=11, color=COLOURS["context"], wrap=True)


def label_line(axis, x, y, text, colour, dx=6, dy=0, **kwargs):
    """Write a label at the end of a line instead of using a legend."""
    axis.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=colour,
                  va="center", fontsize=13, **kwargs)


def value_box(axis, x, y, text, colour=None, **kwargs):
    """A boxed number in axis-fraction coordinates (x, y in 0..1), for the key value of a panel."""
    axis.text(x, y, text, transform=axis.transAxes, fontsize=kwargs.pop("fontsize", 14), color=colour or COLOURS["ink"],
              ha=kwargs.pop("ha", "left"), va=kwargs.pop("va", "top"),
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=COLOURS["light"]), **kwargs)


def map_axes(axis, xlabel="East (km)", ylabel="North (km)"):
    """Map conventions: equal aspect, no grid, labelled axes."""
    axis.set_aspect("equal")
    axis.grid(False)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)


def save_slide(fig, out_dir, name):
    """Save a slide as PNG (dpi 200) in out_dir (PNG only: user preference); close the figure. Returns the PNG path."""
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{name}.png")
    for extension in ("png",):
        fig.savefig(os.path.join(out_dir, f"{name}.{extension}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png")
    return png_path


def signed(value, digits=1):
    """Format with an explicit sign and no '-0.0' (e.g. +4.6, -2.0, 0.0)."""
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "−")
