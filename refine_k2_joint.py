#!/usr/bin/env python
# Usage:       /eos-rs/miniconda3/envs/pila/bin/python refine_k2_joint.py --run-root runs/multisource_k2_wide/<tag>
#                  [--start-name refine] [--offset free|none] [--curvature-weight 75000] [--dv-l1-weight 2400]
#                  [--curvature-time time|index] [--steps 600] [--lr 0.02] [--out-name joint] [--out-dir DIR]
# Description: Joint TEMPORAL refinement of a trained K=2 PILA run (Arm B, plan agreed 2026-12-07). Starts from the
#              per-date refinement result (refine_k2_perdate.py, <start-name>_offset<arm>.npz: encoder start + residual-
#              peak guard, never the truth) and refines ALL dates together by Adam on the [T, 8] u-space Mogi
#              parameters, through PILA's own decoder, minimising the training-equivalent objective
#                  J = mean_t misfit_t / sigma^2  +  w_curv * C(z)  +  w_dV * D(u)
#                misfit_t = sum_px (data - frozen PILA low-rank residual - physics - offset)^2     [mm^2]
#                           (exactly the refine_k2_perdate.py objective; offset = closed-form per-date mean if free)
#                sigma    = the album's global standardisation scale x_scale_global (mm). Training's rec_loss is
#                           sum_px over STANDARDISED values, mean over samples = mean_t misfit_t / sigma^2, so the
#                           penalty weights here mean the same as trainer.phys_vae weights (same scale, same balance).
#                C(z)     = curvature: mean over interior dates and over the 8 dims (x, y, depth, dV of both sources;
#                           as training with include_dv) of the squared second difference of z = sigmoid(u) in (0,1).
#                           --curvature-time time (default): second DIVIDED difference using the real acquisition
#                           times, multiplied by mean(dt)^2 so it equals the index form on a uniform grid. W1 dates are
#                           irregular (12-60 d) and the truth is linear in TIME, so the index form (training's) would
#                           penalise the true signal; --curvature-time index reproduces training's form exactly.
#                D(u)     = dV-L1: mean_t sum_k |u_dV,k - u0|, u0 = logit(z at dV = 0) (training's dv_penalty_space='u').
#              Differences from training (stated, not hidden): training applies curvature inside 7-date windows (triplets
#              across window edges unpenalised) -> the whole-series penalty here is slightly stronger at equal weight; the
#              free offset is a per-date nuisance training does not have; the low-rank residual stays frozen.
#              Before the joint stage the two slots are put in a consistent order over time (truth-free, Viterbi over
#              keep/swap per date, distance in box-normalised x, y, depth, dV; see align_slots).
#              A swap never changes the misfit (the sum of the two sources is symmetric) but the curvature term would
#              otherwise punish a label flip. The best iterate by TOTAL J is kept (per-date misfit may rise: that is the
#              trade-off the penalties make).
# Output:      <models>/basin_best/<out-name>_offset<arm>.npz -- same keys as refine_k2_perdate.py where they apply:
#                params_phys_start [T,2,4] (per-date result, slot-aligned), params_phys_best [T,2,4] (joint), x km, y km,
#                depth km, dV m^3; misfit_start/_best [T] (mm^2); rms_phys_best [T] (mm, residual NOT removed, own
#                offset); offset_best_mm [T]; chosen_start [T] (copied from the per-date file, 0 = start A, >0 = guard);
#                J_terms_start/_best (data, curvature, dV-L1, total; weighted); n_slot_swaps; sigma_mm; timing_s; settings
# Notes:       Units: LOS mm (+ toward satellite), km and m^3 for parameters. Inputs are read only; the output file is never
#              overwritten (raises if it exists). Only the per-date result is used as start (no truth anywhere).
# Date:        2026-12-07

import argparse
import datetime
import json
import os
import time

import numpy as np
import torch

from plot_insar_results import build_model
from refine_k2_perdate import affine_rescale, find_models_dir, objective, to_params_km


def params_to_u(params_km, ranges, eps=1e-7):
    """[T, K, 4] (x km, y km, depth km, dV m^3) -> [T, 4K] pre-sigmoid u, inverting PILA's affine rescale.
    z is clipped to [eps, 1-eps] so a railed parameter maps to a large-but-finite u (counted and returned)."""
    scale_to_si = np.array([1e3, 1e3, 1e3, 1.0])                      # km -> m for geometry; dV already m^3
    lo = np.array([ranges[name][0] for name in ('xcen', 'ycen', 'd', 'dV')])
    hi = np.array([ranges[name][1] for name in ('xcen', 'ycen', 'd', 'dV')])
    z = (params_km * scale_to_si - lo) / (hi - lo)
    n_clipped = int(((z < eps) | (z > 1 - eps)).sum())
    z = np.clip(z, eps, 1 - eps)
    u = np.log(z / (1 - z))
    return torch.tensor(u.reshape(u.shape[0], -1), dtype=torch.float64), n_clipped


def align_slots(params_km, box_widths):
    """Truth-free slot ordering over time for K=2 (2 permutations per date). Globally optimal (Viterbi / dynamic
    programming): choose keep/swap for every date so the summed step distance between consecutive dates is minimal.
    Distance = sum over both slots of the Euclidean step in (x, y, depth, dV), each divided by its prior-box width
    (box_widths [4], km, km, km, m^3) so depth jitter and dV are weighted like the box they live in. A greedy scheme
    could lock one noisy date's wrong choice onto all later dates; the DP cannot. Returns aligned [T, 2, 4], swaps [T]."""
    scaled = params_km / box_widths                                       # [T, 2, 4] dimensionless
    candidates = np.stack([scaled, scaled[:, ::-1]], axis=1)              # [T, 2 perms, 2 slots, 4]
    n_dates = len(params_km)
    cost = np.zeros((n_dates, 2))
    back = np.zeros((n_dates, 2), dtype=int)
    for date in range(1, n_dates):
        for current in range(2):
            steps = [cost[date - 1, prev] + np.linalg.norm(candidates[date, current] - candidates[date - 1, prev],
                                                           axis=1).sum() for prev in range(2)]
            back[date, current] = int(np.argmin(steps))
            cost[date, current] = min(steps)
    swapped = np.zeros(n_dates, dtype=bool)
    state = int(np.argmin(cost[-1]))
    for date in range(n_dates - 1, -1, -1):
        swapped[date] = bool(state)
        state = back[date, state]
    if swapped[0]:                                                        # global relabel is arbitrary: keep date 0
        swapped = ~swapped
    aligned = params_km.copy()
    aligned[swapped] = params_km[swapped][:, ::-1]
    return aligned, swapped


def curvature_penalty(z_phy, dt_days, time_aware):
    """Mean squared second (divided) difference over interior dates and all dims of z [T, D] in (0,1).
    time_aware: 2/(a+b) * ((z[i+1]-z[i])/b - (z[i]-z[i-1])/a) * mean(dt)^2 (= index form on a uniform grid)."""
    if not time_aware:
        second = z_phy[2:] - 2.0 * z_phy[1:-1] + z_phy[:-2]
        return second.pow(2).mean()
    before = dt_days[:-1][:, None]                                     # a = t[i] - t[i-1]
    after = dt_days[1:][:, None]                                       # b = t[i+1] - t[i]
    slope_after = (z_phy[2:] - z_phy[1:-1]) / after
    slope_before = (z_phy[1:-1] - z_phy[:-2]) / before
    second = 2.0 / (before + after) * (slope_after - slope_before) * dt_days.mean() ** 2
    return second.pow(2).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, help='run dir <save-root>/<tag> of a basin-hop K=2 run')
    parser.add_argument('--start-name', default='refine', help='per-date refinement out-name used as the start')
    parser.add_argument('--offset', default='free', choices=['free', 'none'])
    parser.add_argument('--curvature-weight', type=float, default=75000.0, help='training-units curvature weight')
    parser.add_argument('--dv-l1-weight', type=float, default=2400.0, help='training-units dV-L1 (u-space) weight')
    parser.add_argument('--curvature-time', default='time', choices=['time', 'index'])
    parser.add_argument('--steps', type=int, default=600, help='Adam steps (whole series at once)')
    parser.add_argument('--lr', type=float, default=0.02, help='Adam learning rate in u-space')
    parser.add_argument('--out-name', default='joint')
    parser.add_argument('--out-dir', default=None, help='write here instead of <models>/basin_best (smoke tests)')
    args = parser.parse_args()
    t_total = time.time()
    torch.set_default_dtype(torch.float64)
    free = args.offset == 'free'

    # --- Load run, decoder, fit dump and the per-date start ---
    models = find_models_dir(args.run_root)
    ckpt = os.path.join(models, 'basin_best', 'model_basin_best.pth')
    dump = os.path.join(models, 'basin_best', 'fit_K2.npz')
    start_file = os.path.join(models, 'basin_best', f'{args.start_name}_offset{args.offset}.npz')
    out_path = os.path.join(args.out_dir or os.path.join(models, 'basin_best'), f'{args.out_name}_offset{args.offset}.npz')
    for path in (ckpt, dump, start_file):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        raise FileExistsError(f'{out_path} exists; not overwriting')
    print(f"[1/5] Loading {ckpt}, its fit dump and the per-date start {os.path.basename(start_file)}...")
    config = torch.load(ckpt, map_location='cpu', weights_only=False)['config']
    config = config.config if hasattr(config, 'config') else config
    model = build_model(config, ckpt, 'cpu')
    physics = model.physics_model.double()
    n_sources = int(physics.n_sources)
    if n_sources != 2:
        raise ValueError(f'slot alignment is written for K=2, run has K={n_sources}')
    sigma_mm = physics.x_scale.flatten()
    if sigma_mm.numel() != 1:
        raise ValueError('expected one global standardisation scale (x_scale_global); got a per-point scaler')
    sigma_mm = float(sigma_mm[0])
    with np.load(dump) as fit:
        rows, cols = np.nonzero(fit['mask'])
        data_mm = torch.tensor(fit['data_mm'][:, rows, cols], dtype=torch.float64)          # [T, N]
        recon_mm = torch.tensor(fit['xPB_mm'][:, rows, cols], dtype=torch.float64)
        src_mm = torch.tensor(fit['xP_src_mm'][:, :, rows, cols], dtype=torch.float64)       # [T, K, N]
        dates = fit['dates']
    target_mm = data_mm - (recon_mm - src_mm.sum(dim=1))           # data - frozen low-rank residual (as per-date)
    with np.load(start_file) as start:
        params_perdate = start['params_phys_best']
        misfit_perdate = start['misfit_best']
        chosen_start = start['chosen_start']
        if not np.array_equal(start['dates'], dates):
            raise ValueError('per-date start and fit dump have different dates')
    def to_ordinal(date_value):
        text = str(date_value).replace('-', '')                         # accepts YYYY-MM-DD and YYYYMMDD
        return datetime.date(int(text[:4]), int(text[4:6]), int(text[6:8])).toordinal()
    dt_days = torch.tensor(np.diff([to_ordinal(d) for d in dates]).astype(float))
    if bool((dt_days <= 0).any()):
        raise ValueError('acquisition dates are not strictly increasing')
    print(f"  Loaded: data shape={tuple(data_mm.shape)}, dtype={data_mm.dtype}; sigma={sigma_mm:.3f} mm; "
          f"dt {float(dt_days.min()):.0f}-{float(dt_days.max()):.0f} d (mean {float(dt_days.mean()):.1f})")

    # --- Slot alignment + start in u-space, with a round-trip check against the per-date misfit ---
    print("[2/5] Aligning slots over time and converting the start to u-space...")
    ranges = affine_rescale(physics)
    box_widths = np.array([(ranges[name][1] - ranges[name][0]) / (1e3 if name != 'dV' else 1.0)
                           for name in ('xcen', 'ycen', 'd', 'dV')])
    params_aligned, swapped = align_slots(params_perdate, box_widths)
    u_start, n_clipped = params_to_u(params_aligned, ranges)
    misfit_start = objective(physics, u_start, target_mm, n_sources, free)[0].detach()
    rel_err = float(np.max(np.abs(misfit_start.numpy() - misfit_perdate) / np.maximum(np.abs(misfit_perdate), 1e-12)))
    # a swap that persists to the end is one relabelling of the series (harmless); count real label CHANGES
    n_label_changes = int((swapped[1:] != swapped[:-1]).sum())
    print(f"  {int(swapped.sum())} dates swapped = {n_label_changes} label change(s) over time; {n_clipped} parameter values clipped at the box edge; "
          f"max relative misfit change vs per-date file {rel_err:.1e}")
    if n_label_changes > 0:
        print(f"  WARNING: {n_label_changes} slot label change(s) over time; the curvature term treats each as a jump")
    if n_clipped > 0:
        print(f"  WARNING: {n_clipped} start values sit on the prior-box edge (railed); their sigmoid gradient is ~0")
    if rel_err > 1e-4:
        raise RuntimeError('start does not reproduce the per-date misfit; refusing to refine')

    # --- Joint objective (training units) ---
    dv_dims = [4 * k + 3 for k in range(n_sources)]
    lo_dv, hi_dv = ranges['dV']
    z0_dv = (0.0 - lo_dv) / (hi_dv - lo_dv)
    if not 0.0 < z0_dv < 1.0:
        raise ValueError(f'dV = 0 is outside the dV box {ranges["dV"]}; dV-L1 centre undefined')
    u0_dv = float(np.log(z0_dv / (1 - z0_dv)))
    time_aware = args.curvature_time == 'time'

    def joint_terms(u):
        misfit = objective(physics, u, target_mm, n_sources, free)[0]
        data_term = misfit.mean() / sigma_mm ** 2
        curv_term = args.curvature_weight * curvature_penalty(torch.sigmoid(u), dt_days, time_aware)
        dv_term = args.dv_l1_weight * (u[:, dv_dims] - u0_dv).abs().sum(dim=1).mean()
        return data_term + curv_term + dv_term, (data_term, curv_term, dv_term), misfit

    with torch.no_grad():
        total0, terms0, _ = joint_terms(u_start)
    terms_start = np.array([float(t) for t in terms0] + [float(total0)])
    print(f"  J at start: data {terms_start[0]:.1f} + curvature {terms_start[1]:.1f} + dV-L1 {terms_start[2]:.1f} "
          f"= {terms_start[3]:.1f} (curvature {100 * terms_start[1] / terms_start[0]:.1f} %, "
          f"dV-L1 {100 * terms_start[2] / terms_start[0]:.1f} % of data)")

    # --- Adam on the whole series ---
    print(f"[3/5] Joint refinement: {args.steps} Adam steps, lr {args.lr}, curvature {args.curvature_weight:g} "
          f"({args.curvature_time}), dV-L1 {args.dv_l1_weight:g}, offset {args.offset}...")
    t0 = time.time()
    u = u_start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([u], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.02)
    best_u, best_total = u_start.clone(), float(total0)
    for step in range(args.steps):
        optimizer.zero_grad()
        total, _, _ = joint_terms(u)
        total.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            current = float(joint_terms(u)[0])
            if current < best_total:
                best_total, best_u = current, u.detach().clone()
        if (step + 1) % 100 == 0:
            print(f"  step {step + 1}: J {current:.1f} (best {best_total:.1f}; {time.time() - t0:.1f}s)")
    seconds = time.time() - t0

    # --- Diagnostics and save ---
    print("[4/5] Scoring the joint result...")
    with torch.no_grad():
        total_b, terms_b, misfit_best = joint_terms(best_u)
        _, phys_best_mm, _, offset_best = objective(physics, best_u, target_mm, n_sources, free)
        raw_resid = data_mm - phys_best_mm
        raw_offset = raw_resid.mean(dim=1) if free else torch.zeros_like(offset_best)
        rms_phys = (raw_resid - raw_offset[:, None]).pow(2).mean(dim=1).sqrt()
        params_best = to_params_km(physics, torch.sigmoid(best_u), n_sources).numpy()
    terms_best = np.array([float(t) for t in terms_b] + [float(total_b)])
    if terms_best[3] > terms_start[3] * (1 + 1e-9):
        raise RuntimeError('joint J above its start (best-iterate bookkeeping bug)')
    print(f"  J: {terms_start[3]:.1f} -> {terms_best[3]:.1f} (data {terms_start[0]:.1f} -> {terms_best[0]:.1f}, "
          f"curvature {terms_start[1]:.1f} -> {terms_best[1]:.1f}, dV-L1 {terms_start[2]:.1f} -> {terms_best[2]:.1f}); "
          f"median per-date misfit {float(misfit_start.median()):.0f} -> {float(misfit_best.median()):.0f} mm^2; "
          f"{seconds:.1f}s")
    np.savez_compressed(out_path, params_phys_start=params_aligned, params_phys_best=params_best,
                        misfit_start=misfit_start.numpy(), misfit_best=misfit_best.numpy(),
                        rms_phys_best=rms_phys.numpy(), offset_best_mm=offset_best.numpy(),
                        chosen_start=chosen_start, slot_swapped=swapped, n_slot_swaps=int(swapped.sum()), n_label_changes=n_label_changes,
                        J_terms_start=terms_start, J_terms_best=terms_best, sigma_mm=sigma_mm, dates=dates,
                        timing_s=seconds, start_params_clipped=n_clipped,
                        settings=json.dumps(dict(offset=args.offset, start=os.path.basename(start_file),
                                                 curvature_weight=args.curvature_weight, dv_l1_weight=args.dv_l1_weight,
                                                 curvature_time=args.curvature_time, steps=args.steps, lr=args.lr,
                                                 objective='mean_t misfit/sigma^2 + w_curv*C(z) + w_dV*D(u)')))
    print(f"[5/5] Saved {out_path} (total {time.time() - t_total:.1f}s)")
    print(f"Done. Output saved to {os.path.dirname(out_path)}/")


if __name__ == '__main__':
    main()
