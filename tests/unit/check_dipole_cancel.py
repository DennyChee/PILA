#!/usr/bin/env python
# Usage:       cd PILA && python tests/unit/check_dipole_cancel.py
# Description: Scripted pass/fail checks for the dipole-cancellation penalty (option B,
#              PhysVAETrainerSMPL._dipole_cancel_loss) on the real Marapi K=2 grid decoder: cancelled fraction of
#              the physical cases (trap, co-located, stacked, offset, same/opposite sign), threshold behaviour,
#              dead-slot / both-dead safety (no NaN, no penalty), gradient direction at the trap, masking.
# Date:        2026-12-08
# Needs:       the legacy K=2 config at CONFIG_PATH (saved_legacy_20261123); top-level model/ + trainer/ (not pila/)
import json
import os
import sys
import types

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)
from model.model_phys_smpl import Physics_MultiMogi_LOS_Grid  # noqa: E402
from trainer.trainer_phys_smpl import PhysVAETrainerSMPL  # noqa: E402

CONFIG_PATH = os.path.join(REPO_ROOT, 'saved_legacy_20261123/multisource_k2_tune/k2tune_snrE1n025bh_observe_seed1/'
                           'E1_S3_K2_separated_n025/K2/E1_S3_K2_separated_n025_K2/1023_133902/models/config.json')
results = []


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


print("[1/5] Building the K=2 grid decoder and a minimal penalty host...")
if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(CONFIG_PATH)
with open(CONFIG_PATH) as handle:
    cfg = json.load(handle)
physics = Physics_MultiMogi_LOS_Grid(cfg).double()
ranges = physics.z_phy_ranges
# Only the attributes _dipole_cancel_loss reads (avoids building a full trainer + data loader).
host = types.SimpleNamespace(cancel_threshold=0.7, cancel_eps_mm=0.5, nuisance_ramp=False)
cancel_loss = lambda fields, mask=None: PhysVAETrainerSMPL._dipole_cancel_loss(host, fields, mask)  # noqa: E731


def to_z(x_km, y_km, depth_km, dv_m3):
    """Physical source -> decoder z in (0, 1) (linear box mapping of the legacy config)."""
    return [(x_km - ranges['xcen']['min']) / (ranges['xcen']['max'] - ranges['xcen']['min']),
            (y_km - ranges['ycen']['min']) / (ranges['ycen']['max'] - ranges['ycen']['min']),
            (depth_km - ranges['d']['min']) / (ranges['d']['max'] - ranges['d']['min']),
            (dv_m3 - ranges['dV']['min']) / (ranges['dV']['max'] - ranges['dV']['min'])]


def fields_of(source_1, source_2, grad=False):
    z = torch.tensor([to_z(*source_1) + to_z(*source_2)], dtype=torch.float64, requires_grad=grad)
    return z, physics.per_source_los_mm(z)                  # [1, 2, N] mm


def cancel_frac(source_1, source_2):
    """Cancelled fraction from the penalty itself: penalty = (C - thr)^2 with thr = 0 -> C = sqrt(penalty) if C > 0."""
    _z, fields = fields_of(source_1, source_2)
    host.cancel_threshold = 0.0
    penalty, frac_max = cancel_loss(fields)
    host.cancel_threshold = 0.7
    return frac_max, float(penalty)


print("[2/5] Cancelled fraction of the physical cases (threshold 0.7: penalise above)...")
cases = [  # (name, source 1, source 2, expected penalised?)
    ('trap: co-located +1e7/-0.8e7', (0, 0, 5, 1e7), (0, 0, 5, -8e6), True),
    ('co-located equal and opposite', (0, 0, 5, 1e7), (0, 0, 5, -1e7), True),
    ('co-located same sign', (0, 0, 5, 1e7), (0, 0, 5, 1e7), False),
    ('co-located big + tiny opposite', (0, 0, 5, 1e7), (0, 0, 5, -1e6), False),
    ('stacked 2/6 km opposite (real)', (0, 0, 2, -1e7), (0, 0, 6, 1e7), False),
    ('stacked 2/8 km opposite (real)', (0, 0, 2, -1e7), (0, 0, 8, 1e7), False),
    ('stacked 3/5 km opposite (grey zone)', (0, 0, 3, -1e7), (0, 0, 5, 1e7), True),
    ('offset 5 km opposite (real)', (-2.5, 0, 5, 1e7), (2.5, 0, 5, -1e7), False),
    ('offset 12 km same sign (truth)', (-6, 0, 4, 4.4e6), (6, 0, 5, 6.8e6), False),
]
for name, source_1, source_2, expect in cases:
    frac, _ = cancel_frac(source_1, source_2)
    check(f"{name}: C={frac:+.2f}", (frac > 0.7) == expect, '(penalised)' if expect else '(allowed)')

print("[3/5] Dead slots: no NaN, no penalty...")
_z, fields = fields_of((0, 0, 5, 1e7), (0, 0, 5, 0.0))
penalty, frac = cancel_loss(fields)
check("one dead slot: penalty 0, C ~ 0", float(penalty) == 0.0 and abs(frac) < 1e-3, f"C={frac:.2e}")
fields = torch.zeros(1, 2, physics.n_obs, dtype=torch.float64, requires_grad=True)
penalty, frac = cancel_loss(fields)
penalty.backward()
check("both dead: penalty 0, finite grad", float(penalty) == 0.0 and torch.isfinite(fields.grad).all().item(), f"C={frac:.2e}")

print("[4/5] Gradient at the trap pushes the pair out of cancellation...")
z, fields = fields_of((0, 0, 5, 1e7), (0, 0, 5, -8e6), grad=True)
penalty, frac = cancel_loss(fields)
penalty.backward()
check("trap penalty = (C - 0.7)^2", abs(float(penalty) - (frac - 0.7) ** 2) < 1e-12, f"C={frac:.3f}, penalty={float(penalty):.4f}")
check("trap gradient finite and non-zero", torch.isfinite(z.grad).all().item() and z.grad.abs().max().item() > 0)
# A small descent step on z must reduce the penalty.
with torch.no_grad():
    z_step = z - 1e-3 * z.grad / z.grad.norm()
penalty_after, frac_after = cancel_loss(physics.per_source_los_mm(z_step))
check("descent step lowers the penalty", float(penalty_after) < float(penalty),
      f"{float(penalty):.4f} -> {float(penalty_after):.4f}")

print("[5/5] Masking and batch handling...")
_z, fields_trap = fields_of((0, 0, 5, 1e7), (0, 0, 5, -8e6))
_z, fields_ok = fields_of((-6, 0, 4, 4.4e6), (6, 0, 5, 6.8e6))
batch = torch.cat([fields_trap, fields_ok], dim=0)                  # [2 dates, 2, N]
penalty_batch, _ = cancel_loss(batch)
penalty_trap, _ = cancel_loss(fields_trap)
check("batch penalty = mean over dates", abs(float(penalty_batch) - float(penalty_trap) / 2) < 1e-12)
mask = torch.ones(2, physics.n_obs, dtype=torch.float64)
penalty_mask, _ = cancel_loss(batch, mask)
check("all-ones mask == no mask", abs(float(penalty_mask) - float(penalty_batch)) < 1e-12)

mask_dead = torch.ones(2, physics.n_obs, dtype=torch.float64)
mask_dead[1] = 0.0                                                   # date 2 fully masked
penalty_dead_row, _ = cancel_loss(batch, mask_dead)
check("fully masked date: finite penalty (no 0/0)", torch.isfinite(penalty_dead_row).item())

print(f"Done. {sum(results)}/{len(results)} checks passed.")
sys.exit(0 if all(results) else 1)
