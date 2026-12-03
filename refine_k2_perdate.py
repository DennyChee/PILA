#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python refine_k2_perdate.py --run-root runs/multisource_k2_wide/<tag>
#                  [--offset none|free|both] [--steps 600] [--lr 0.05] [--guard-depths-km 2,5,9] [--out-name refine]
# Description: Offline semi-amortised per-date refinement of a trained K=2 PILA run (plan agreed 2026-12-01).
#              Start = PILA's own encoder posterior means (basin_best fit dump, u-space); never the truth.
#              Each date is refined ON ITS OWN by Adam on its 8 u-space Mogi parameters, through PILA's own decoder
#              (Physics_MultiMogi_LOS.per_source_los_mm: same sigmoid box, same forward model), minimising
#                  sum_px (data - frozen PILA low-rank residual - physics - offset)^2        [mm^2]
#              The frozen residual = PILA's full reconstruction minus its physics on that date (user choice).
#              Offset arms: none (PILA's model) and free (one constant per date, solved in closed form = the
#              per-date classical benchmark's model).
#              Trap guard (truth-free): after refining from PILA's start (start A), the weaker slot (smaller own peak
#              |LOS|) is re-seeded at the largest |residual| of that date at each guard depth, with its dV solved by
#              linear least squares; each guard start is refined the same way and the lowest-misfit result per date
#              is kept. Start A alone is stored too, so the guard's effect can be measured.
# Output:      <models>/basin_best/<out-name>_offset<arm>.npz:
#                params_phys_start [T,2,4], params_phys_A [T,2,4], params_phys_best [T,2,4] (x km, y km, depth km, dV m^3)
#                misfit_start/_A/_best [T] (mm^2, this objective), rms_phys_best [T] (mm, data - physics - offset,
#                residual NOT removed, comparable to classical RMS), offset_best_mm [T], chosen_start [T] (0 = A,
#                1.. = guard depth index + 1), timing_s
# Notes:       Units: LOS mm (+ toward satellite), km and m^3 for parameters. Inputs are read only; the output file
#              is never overwritten (raises if it exists).
# Date:        2026-12-01

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from plot_insar_results import build_model


def find_models_dir(run_root):
    """The single models/ dir of a run_k2_tune-layout run (<tag>/<album>/K2/<album>_K2/<stamp>/models)."""
    models = glob.glob(os.path.join(run_root, '*', 'K2', '*', '*', 'models'))
    if len(models) != 1:
        raise FileNotFoundError(f'expected one models/ dir under {run_root}, found {len(models)}')
    return models[0]


def to_params_km(physics, z_phy, n_sources):
    """z in (0,1) [T, 4K] -> params [T, K, 4] (x km, y km, depth km, dV m^3) via PILA's own rescale."""
    n_dates = z_phy.shape[0]
    rescaled = physics.rescale(z_phy.reshape(n_dates * n_sources, 4))
    return torch.stack([rescaled['xcen'] / 1e3, rescaled['ycen'] / 1e3, rescaled['d'] / 1e3, rescaled['dV']],
                       dim=-1).reshape(n_dates, n_sources, 4)


def affine_rescale(physics):
    """Per-parameter (value at z=0, value at z=1) of PILA's rescale, in m / m^3. Used to invert phys -> u."""
    lo = physics.rescale(torch.zeros(1, 4, dtype=torch.float64))
    hi = physics.rescale(torch.ones(1, 4, dtype=torch.float64))
    return {name: (float(lo[name][0]), float(hi[name][0])) for name in ('xcen', 'ycen', 'd', 'dV')}


CLIP_COUNT = {'n': 0}                                     # guard seeds moved onto the prior box edge (reported)


def to_u(value, lo_hi, eps=1e-4):
    """Physical value -> pre-sigmoid u for an affine rescale (z clipped away from 0/1 so u stays finite)."""
    z = (value - lo_hi[0]) / (lo_hi[1] - lo_hi[0])
    if not eps <= z <= 1 - eps:
        CLIP_COUNT['n'] += 1
    z = float(np.clip(z, eps, 1 - eps))
    return float(np.log(z / (1 - z)))


def objective(physics, u, target_mm, n_sources, free_offset):
    """Per-date misfit [T] (mm^2), physics [T, N] (mm), per-source [T, K, N], offset [T] for u [T, 4K]."""
    per_source = physics.per_source_los_mm(torch.sigmoid(u))            # [T, K, N] mm
    physics_mm = per_source.sum(dim=1)
    residual = target_mm - physics_mm
    offset = residual.mean(dim=1) if free_offset else torch.zeros(u.shape[0], dtype=u.dtype)   # closed form
    misfit = ((residual - offset[:, None]) ** 2).sum(dim=1)
    return misfit, physics_mm, per_source, offset


def refine(physics, u_start, target_mm, n_sources, free_offset, steps, lr):
    """Independent per-date Adam on u (summing per-date misfits gives each date its own gradient). Returns u, misfit."""
    u = u_start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([u], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.02)
    best_u = u.detach().clone()
    best_misfit = objective(physics, best_u, target_mm, n_sources, free_offset)[0].detach()
    for _ in range(steps):
        optimizer.zero_grad()
        misfit = objective(physics, u, target_mm, n_sources, free_offset)[0]
        misfit.sum().backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():                                           # keep the best iterate per date
            current = objective(physics, u, target_mm, n_sources, free_offset)[0]
            better = current < best_misfit
            best_u[better] = u.detach()[better]
            best_misfit = torch.where(better, current, best_misfit)
    return best_u, best_misfit


def guard_start(physics, u_refined, data_mm, n_sources, free_offset, depth_km, ranges, grid_x_m, grid_y_m):
    """
    Truth-free re-seed: weaker slot -> largest |residual| (x, y), given depth, dV by linear least squares.
    The seed looks at the RAW data (frozen PILA residual NOT removed), so a source the low-rank residual absorbed
    can still be found; the refinement afterwards uses the agreed objective (data - frozen residual).
    """
    unit_dv_m3 = 1e6                                           # +-1e6 m^3 difference -> unit field (well inside box)
    if not (ranges['dV'][0] < -unit_dv_m3 and unit_dv_m3 < ranges['dV'][1]):
        raise ValueError(f"dV box {ranges['dV']} does not contain +-{unit_dv_m3:g} m^3")
    with torch.no_grad():
        per_source = physics.per_source_los_mm(torch.sigmoid(u_refined))         # [T, K, N] mm
        physics_mm = per_source.sum(dim=1)
        weaker = per_source.abs().amax(dim=2).argmin(dim=1)                       # [T] slot with smaller own peak
        u_new = u_refined.clone()
        for date in range(u_refined.shape[0]):
            slot = int(weaker[date])
            # raw-data residual with the weaker slot REMOVED: where the data are least explained by the kept slot
            keep_mm = physics_mm[date] - per_source[date, slot]
            residual = data_mm[date] - keep_mm
            if free_offset:
                residual = residual - residual.mean()
            peak = int(residual.abs().argmax())
            x_m, y_m = float(grid_x_m[peak]), float(grid_y_m[peak])
            base = slice(4 * slot, 4 * slot + 4)
            u_new[date, base.start + 0] = to_u(x_m, ranges['xcen'])
            u_new[date, base.start + 1] = to_u(y_m, ranges['ycen'])
            u_new[date, base.start + 2] = to_u(depth_km * 1e3, ranges['d'])
            # unit-dV field of the new slot at that position: (field(+1e6) - field(-1e6)) / 2e6, LOS mm per m^3
            u_plus = u_new[date:date + 1].clone()
            u_plus[0, base.start + 3] = to_u(unit_dv_m3, ranges['dV'])
            u_minus = u_plus.clone()
            u_minus[0, base.start + 3] = to_u(-unit_dv_m3, ranges['dV'])
            field_plus = physics.per_source_los_mm(torch.sigmoid(u_plus))[0, slot]
            field_minus = physics.per_source_los_mm(torch.sigmoid(u_minus))[0, slot]
            unit_field = (field_plus - field_minus) / (2 * unit_dv_m3)
            unit_c = unit_field - unit_field.mean() if free_offset else unit_field   # residual already centred
            dv_m3 = float((residual * unit_c).sum() / (unit_c * unit_c).sum())
            u_new[date, base.start + 3] = to_u(dv_m3, ranges['dV'])
    return u_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, help='run dir <save-root>/<tag> of a basin-hop K=2 run')
    parser.add_argument('--offset', default='both', choices=['none', 'free', 'both'])
    parser.add_argument('--steps', type=int, default=600, help='Adam steps per start')
    parser.add_argument('--lr', type=float, default=0.05, help='Adam learning rate in u-space')
    parser.add_argument('--guard-depths-km', default='2,5,9', help='re-seed depths of the trap guard ("" = no guard)')
    parser.add_argument('--out-name', default='refine')
    args = parser.parse_args()
    t_total = time.time()
    torch.set_default_dtype(torch.float64)                 # refinement in double precision (decoder casts as needed)

    # --- Load the run: checkpoint, PILA decoder, fit dump ---
    models = find_models_dir(args.run_root)
    ckpt = os.path.join(models, 'basin_best', 'model_basin_best.pth')
    dump = os.path.join(models, 'basin_best', 'fit_K2.npz')
    for path in (ckpt, dump):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    arms = ['none', 'free'] if args.offset == 'both' else [args.offset]
    out_paths = {arm: os.path.join(models, 'basin_best', f'{args.out_name}_offset{arm}.npz') for arm in arms}
    for path in out_paths.values():
        if os.path.exists(path):
            raise FileExistsError(f'{path} exists; not overwriting')
    print(f"[1/4] Loading {ckpt} and its fit dump...")
    config = torch.load(ckpt, map_location='cpu', weights_only=False)['config']
    config = config.config if hasattr(config, 'config') else config
    model = build_model(config, ckpt, 'cpu')
    physics = model.physics_model.double()
    n_sources = int(physics.n_sources)
    with np.load(dump) as fit:
        mask = fit['mask']
        rows, cols = np.nonzero(mask)                                       # loader point order (row-major)
        data_mm = torch.tensor(fit['data_mm'][:, rows, cols], dtype=torch.float64)          # [T, N]
        recon_mm = torch.tensor(fit['xPB_mm'][:, rows, cols], dtype=torch.float64)          # physics + residual
        src_mm = torch.tensor(fit['xP_src_mm'][:, :, rows, cols], dtype=torch.float64)       # [T, K, N]
        u_start = torch.tensor(fit['u_mean'], dtype=torch.float64)
        params_dump = fit['params_phys']
        grid_x_m = torch.tensor(fit['xE_km'][rows, cols] * 1e3)
        grid_y_m = torch.tensor(fit['yN_km'][rows, cols] * 1e3)
        dates = fit['dates']
    # PILA's low-rank residual per date. The decoder is x_PB = x_P + r * delta(z_aux) (model_phys_smpl.decode), so in mm
    # this is r * delta * x_scale: it does not depend on the Mogi parameters, and freezing it is exact.
    frozen_residual_mm = recon_mm - src_mm.sum(dim=1)
    target_mm = data_mm - frozen_residual_mm
    print(f"  Loaded: data shape={tuple(data_mm.shape)}, dtype={data_mm.dtype}, K={n_sources}; "
          f"frozen residual RMS {float(frozen_residual_mm.pow(2).mean().sqrt()):.2f} mm")

    # --- Round-trip check: PILA's decoder at the dumped u reproduces the dump ---
    print("[2/4] Round-trip check of the decoder against the dump...")
    with torch.no_grad():
        rerender = physics.per_source_los_mm(torch.sigmoid(u_start))
        params_start = to_params_km(physics, torch.sigmoid(u_start), n_sources).numpy()
    err_mm = float((rerender - src_mm).abs().max())
    ranges = affine_rescale(physics)
    # absolute (1e-6 of the box width: float32 u in the dump) + relative tolerance, per parameter
    box_km = np.array([(ranges[k][1] - ranges[k][0]) / 1e3 for k in ('xcen', 'ycen', 'd')] + [ranges['dV'][1] - ranges['dV'][0]])
    tol = 1e-6 * np.abs(box_km) + 1e-4 * np.abs(params_dump)
    err_par = float(np.max(np.abs(params_start - params_dump) / tol))
    print(f"  max |re-render - dump| {err_mm:.2e} mm, max param diff / tolerance {err_par:.2e}")
    if err_mm > 1e-2 or err_par > 1.0:
        raise RuntimeError('decoder does not reproduce the fit dump; refusing to refine')
    guard_depths = [float(v) for v in args.guard_depths_km.split(',') if v.strip()]

    # --- Refine per offset arm ---
    for step, arm in enumerate(arms, start=1):
        free = arm == 'free'
        CLIP_COUNT['n'] = 0                                   # count guard seeds clipped to the box, per arm
        print(f"[3/4] ({step}/{len(arms)}) offset={arm}: start A = PILA's encoder output, {args.steps} Adam steps...")
        t0 = time.time()
        misfit_start = objective(physics, u_start, target_mm, n_sources, free)[0].detach()
        u_a, misfit_a = refine(physics, u_start, target_mm, n_sources, free, args.steps, args.lr)
        print(f"  start A: median misfit {float(misfit_start.median()):.0f} -> {float(misfit_a.median()):.0f} mm^2 "
              f"({time.time() - t0:.1f}s)")
        u_best, misfit_best = u_a.clone(), misfit_a.clone()
        chosen = torch.zeros(u_a.shape[0], dtype=torch.int64)
        for g_index, depth_km in enumerate(guard_depths, start=1):
            u_g0 = guard_start(physics, u_a, data_mm, n_sources, free, depth_km, ranges, grid_x_m, grid_y_m)
            u_g, misfit_g = refine(physics, u_g0, target_mm, n_sources, free, args.steps, args.lr)
            better = misfit_g < misfit_best
            u_best[better], misfit_best[better], chosen[better] = u_g[better], misfit_g[better], g_index
            print(f"  guard depth {depth_km:.0f} km: lower misfit on {int(better.sum())}/{len(better)} dates "
                  f"({time.time() - t0:.1f}s)")
        seconds = time.time() - t0

        # --- Physics-only RMS (residual NOT removed) for the classical comparison ---
        with torch.no_grad():
            _, phys_best_mm, _, offset_best = objective(physics, u_best, target_mm, n_sources, free)
            # Physics-only RMS for the classical comparison: its OWN offset = mean(data - physics) in the free arm
            # (not the objective's offset, which includes the frozen residual's mean). Parameters were still fitted
            # to data - frozen residual, so this RMS is a diagnostic, not a parity claim.
            raw_resid = data_mm - phys_best_mm
            raw_offset = raw_resid.mean(dim=1) if free else torch.zeros_like(offset_best)
            rms_phys = (raw_resid - raw_offset[:, None]).pow(2).mean(dim=1).sqrt()
            params_a = to_params_km(physics, torch.sigmoid(u_a), n_sources).numpy()
            params_best = to_params_km(physics, torch.sigmoid(u_best), n_sources).numpy()
        # Sanity: refinement never makes a date worse than its start
        if bool((misfit_best > misfit_start * (1 + 1e-9)).any()):
            raise RuntimeError('refined misfit above start misfit on some date (best-iterate bookkeeping bug)')
        np.savez_compressed(out_paths[arm], params_phys_start=params_start, params_phys_A=params_a,
                            params_phys_best=params_best, misfit_start=misfit_start.numpy(),
                            misfit_A=misfit_a.numpy(), misfit_best=misfit_best.numpy(),
                            rms_phys_best=rms_phys.numpy(), offset_best_mm=offset_best.numpy(),
                            chosen_start=chosen.numpy(), dates=dates, timing_s=seconds,
                            guard_seeds_clipped_to_box=CLIP_COUNT['n'],
                            settings=json.dumps(dict(offset=arm, steps=args.steps, lr=args.lr,
                                                     guard_depths_km=guard_depths, objective='data - frozen residual')))
        print(f"  saved {out_paths[arm]} (median misfit start {float(misfit_start.median()):.0f} / A "
              f"{float(misfit_a.median()):.0f} / best {float(misfit_best.median()):.0f} mm^2; {seconds:.1f}s)")

    print(f"[4/4] Done in {time.time() - t_total:.1f}s")
    print(f"Done. Output saved to {os.path.join(models, 'basin_best')}/")


if __name__ == '__main__':
    main()
