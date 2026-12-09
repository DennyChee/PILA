#!/usr/bin/env python
# Usage:       conda activate pila
#              python export_flux_points.py [--configs configs/synth/flux_scenarios]
#                  [--out exported_flux] [--only pulse] [--overwrite]
# Description: Export the EXACT LOS points PILA trains on, one .mat PER DATE, for every
#              flux-scenario cube (25 cubes = 5 scenarios x clean + 4 noise levels), so the
#              classical SA + MCMC Mogi inversion (iclassic_insar.m 'exported' mode, run by
#              classical_comsol/run_comsol_group.m) fits identical data, date by date.
# Date:        2026-12-09
#
# Scientific conventions (READ):
#   * Points come from PILA's own loader (load_insar_mintpy) with the SAME insar args as the
#     PILA configs (multilook 1, Marapi mask) -> byte-identical to PILA's input (N = 16384).
#   * Coordinates: local ENU (azimuthal equidistant about lat0/lon0), METRES. LOS: METRES,
#     + = motion TOWARD the satellite (MintPy convention), per-point LOS unit vectors.
#   * Epoch 0 (the reference date) is NOT exported: its map is identically zero (cumulative
#     series referenced to the first date), so dV(epoch 0) = 0 by definition; the MCMC
#     likelihood sigma = std(LOS) would also be 0 there.
#   * Each date is inverted ON ITS OWN (no temporal information, as in PILA-vs-classical
#     comparisons so far). Real acquisition date kept in 'acq_date'; 'epoch_yyyymmdd' is the
#     placeholder 20000101 because run_comsol_group.m keys its resume check on it.
#   * Search box from the config's paras JSON via export_pila_points.build_classical_bounds
#     -> classical box == PILA decoder box (x, y +-15 km, depth 0.5-12 km, dV +-2e8 m^3).

import argparse
import glob
import json
import os
import time

import numpy as np
from scipy.io import savemat

from datasets.preprocessing.insar_mintpy import load_insar_mintpy
from export_pila_points import PHYSICS_TO_MODEL, PARAS_KEY, build_classical_bounds

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PLACEHOLDER_EPOCH = '20000101'


def load_cube_points(config_path):
    """
    Load the points of one cube via the PILA loader, using one of its PILA configs.

    Input : config_path (str) any configs/synth/flux_scenarios/<cube>_orig_s1.json.
    Output: dict with cube, model, bounds [2 x n_par] (SI), param_names, dates (list str),
            x_east_m, y_north_m, losE, losN, losU [N] (float64) and los_m [T, N] (metres).
    """
    with open(config_path) as config_handle:
        config = json.load(config_handle)
    arch_args = config['arch']['args']
    model = PHYSICS_TO_MODEL[arch_args['physics']]
    if model != 'mogi':
        raise ValueError(f"{config_path}: flux scenarios are Mogi only, got {model}")
    paras_path = arch_args[PARAS_KEY[model]]
    if not os.path.isabs(paras_path):
        paras_path = os.path.join(CURRENT_DIR, paras_path)
    with open(paras_path) as paras_handle:
        bounds, param_names = build_classical_bounds(model, json.load(paras_handle))
    insar = arch_args['insar']
    # Only these loader options are forwarded; anything else would make the points differ.
    unsupported = set(insar) - {'timeseries', 'geometry', 'mask', 'lat0', 'lon0', 'multilook',
                                'coh_valid_frac', 'verbose'}
    if unsupported:
        raise ValueError(f"{config_path}: insar keys {sorted(unsupported)} not forwarded")
    if not os.path.exists(insar['timeseries']):
        raise FileNotFoundError(insar['timeseries'])
    scene = load_insar_mintpy(insar['timeseries'], insar['geometry'], insar.get('mask'),
                              insar['lat0'], insar['lon0'], multilook=insar.get('multilook', 1),
                              coh_valid_frac=insar.get('coh_valid_frac', 0.5), verbose=False)
    los_mm = np.asarray(scene.los_points_mm, dtype=np.float64)          # [T, N] mm
    if not np.all(np.isfinite(los_mm)):
        raise ValueError(f"{config_path}: non-finite LOS points")
    cube = os.path.basename(os.path.dirname(insar['timeseries']))
    return dict(cube=cube, model=model, bounds=bounds, param_names=param_names,
                dates=[str(date) for date in scene.dates],
                x_east_m=np.asarray(scene.xE_pts, np.float64) * 1000.0,  # km -> m
                y_north_m=np.asarray(scene.yN_pts, np.float64) * 1000.0,
                losE=np.asarray(scene.losE_pts, np.float64),
                losN=np.asarray(scene.losN_pts, np.float64),
                losU=np.asarray(scene.losU_pts, np.float64),
                los_m=los_mm / 1000.0, lat0=float(insar['lat0']), lon0=float(insar['lon0']))


def write_scene(out_path, points, epoch_index, scene_name):
    """Write one date as the .mat iclassic_insar 'exported' mode reads."""
    column = lambda values: np.asarray(values, dtype=np.float64).reshape(-1, 1)
    savemat(out_path, {
        'x_east_m': column(points['x_east_m']), 'y_north_m': column(points['y_north_m']),
        # Local km in place of lon/lat (plotting-only in iclassic, never in the fit).
        'lon': column(points['x_east_m'] / 1000.0), 'lat': column(points['y_north_m'] / 1000.0),
        'los_obs_m': column(points['los_m'][epoch_index]),
        'losE': column(points['losE']), 'losN': column(points['losN']), 'losU': column(points['losU']),
        'lat0': points['lat0'], 'lon0': points['lon0'], 'multilook': 1,
        'epoch_yyyymmdd': PLACEHOLDER_EPOCH, 'epoch_iso': '2000-01-01',
        'acq_date': points['dates'][epoch_index], 'epoch_index': int(epoch_index),
        'model': points['model'], 'volcano': 'synthetic_flux', 'track': 'desc',
        'config_name': scene_name, 'cube': points['cube'],
        'n_points': int(points['x_east_m'].size), 'bounds': points['bounds'],
        'param_names': np.array(points['param_names'], dtype=object).reshape(1, -1),
    }, do_compression=True)


def main():
    parser = argparse.ArgumentParser(description='Export per-date flux-scenario points for iclassic_insar')
    parser.add_argument('--configs', default='configs/synth/flux_scenarios')
    parser.add_argument('--out', default='exported_flux')
    parser.add_argument('--only', default=None, help='substring filter on cube names')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    t0 = time.time()

    # One config per cube is enough (all arms/seeds share the insar args); use orig_s1.
    config_paths = sorted(glob.glob(os.path.join(args.configs, '*_orig_s1.json')))
    if args.only:
        config_paths = [path for path in config_paths if args.only in os.path.basename(path)]
    if not config_paths:
        raise RuntimeError(f"no *_orig_s1.json configs in {args.configs}")
    print(f"[1/2] {len(config_paths)} cubes")

    print(f"[2/2] Writing per-date exports under {args.out}/<cube>/ ...")
    n_written, n_skipped = 0, 0
    for index, config_path in enumerate(config_paths, start=1):
        points = load_cube_points(config_path)
        cube_dir = os.path.join(args.out, points['cube'])
        os.makedirs(cube_dir, exist_ok=True)
        # Reference epoch must be exactly zero; otherwise skipping it would drop signal.
        if np.max(np.abs(points['los_m'][0])) != 0.0:
            raise ValueError(f"{points['cube']}: epoch 0 is not all-zero")
        for epoch_index in range(1, len(points['dates'])):
            scene_name = f"{points['cube']}_e{epoch_index:02d}_{points['dates'][epoch_index]}"
            out_path = os.path.join(cube_dir, f"{scene_name}.mat")
            if os.path.exists(out_path) and not args.overwrite:
                n_skipped += 1
                continue
            write_scene(out_path, points, epoch_index, scene_name)
            n_written += 1
        print(f"  [{index}/{len(config_paths)}] {points['cube']}: {len(points['dates']) - 1} dates, "
              f"N={points['x_east_m'].size}, peak |LOS| {1000 * np.abs(points['los_m']).max():.0f} mm")
    print(f"  wrote {n_written}, skipped {n_skipped} existing")
    print(f"Done in {time.time() - t0:.1f}s. Output saved to {args.out}/")


if __name__ == '__main__':
    main()
