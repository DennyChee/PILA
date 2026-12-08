#!/usr/bin/env python
# Usage:       cd PILA && python tests/unit/check_responsibility_routing.py
# Description: Scripted pass/fail checks for the responsibility-routing (option A) gradient
#              trick in _MultiMogiMixin.forward: value unchanged, gradients equal share-weighted
#              residual, K=1 / floor=1 limits, and the intended "own footprint" behaviour.
# Date:        2026-12-08
# Needs:       the legacy K=2 config at CONFIG_PATH (saved_legacy_20261123); top-level model/ package (not pila/)
import copy, json, os, sys
import torch

sys.path.insert(0, os.getcwd())
from model.model_phys_smpl import Physics_MultiMogi_LOS_Grid  # noqa: E402

CONFIG_PATH = ('saved_legacy_20261123/multisource_k2_tune/k2tune_snrE1n025bh_observe_seed1/'
               'E1_S3_K2_separated_n025/K2/E1_S3_K2_separated_n025_K2/1023_133902/models/config.json')
results = []
def check(name, ok, detail=''):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

print("[1/5] Building K=2 grid decoders (routing off / on floor 0.1 / on floor 1.0)...")
with open(CONFIG_PATH) as f:
    base_cfg = json.load(f)
print(f"  physics type: {base_cfg['arch']['args'].get('physics')}, n_sources={base_cfg['arch']['args'].get('n_sources')}")
def build(enabled, floor):
    cfg = copy.deepcopy(base_cfg)
    cfg['arch']['args']['responsibility_routing'] = {'enabled': enabled, 'floor': floor}
    return Physics_MultiMogi_LOS_Grid(cfg).double()
model_off, model_on, model_uniform = build(False, 0.1), build(True, 0.1), build(True, 1.0)
model_floor0 = build(True, 0.0)
check("routing flag off by default", not model_off.routing_enabled)

torch.manual_seed(0)
# Two sources: slot 1 west, slot 2 east (z in (0,1): xcen, ycen, depth, dV).
z_true = torch.tensor([[0.25, 0.5, 0.4, 0.8, 0.75, 0.5, 0.4, 0.8]], dtype=torch.float64)
with torch.no_grad():
    data = model_off(z_true)
print(f"  data shape={tuple(data.shape)}, dtype={data.dtype}")

print("[2/5] Forward value unchanged...")
z_test = torch.tensor([[0.30, 0.55, 0.45, 0.70, 0.60, 0.40, 0.50, 0.75]], dtype=torch.float64)
out_off, out_on = model_off(z_test), model_on(z_test)
max_diff = (out_off - out_on).abs().max().item()
check("forward value identical (on vs off)", max_diff < 1e-10, f"max|diff|={max_diff:.2e}")

print("[3/5] Gradient = -2 J_k^T (share_k * residual) ...")
def grads(model, z):
    z = z.clone().requires_grad_(True)
    loss = ((model(z) - data) ** 2).sum()
    loss.backward()
    return z.grad.clone(), loss.item()
g_off, loss_off = grads(model_off, z_test)
g_on, loss_on = grads(model_on, z_test)
check("loss value identical", abs(loss_off - loss_on) < 1e-8 * max(1, loss_off), f"{loss_off:.6g} vs {loss_on:.6g}")
# Manual reference: per-source field, shares, residual in normalised units.
with torch.no_grad():
    per_src = model_on.per_source_los_mm(z_test)
    shares = model_on.responsibility_shares(per_src)
    residual = model_off(z_test) - data                                   # normalised
x_scale = model_on.x_scale.double()
manual = torch.zeros_like(z_test)
for k in range(2):
    zk = z_test.clone().requires_grad_(True)
    field_k = model_on.per_source_los_mm(zk)[:, k, :] / x_scale           # normalised field of source k
    (2.0 * (shares[:, k, :] * residual) * field_k).sum().backward()
    manual[:, 4 * k:4 * k + 4] = zk.grad[:, 4 * k:4 * k + 4]
rel = ((g_on - manual).abs().max() / manual.abs().max()).item()
check("autograd grad == manual share-weighted grad", rel < 1e-8, f"rel err={rel:.2e}")
check("shares sum to 1 per pixel", (shares.sum(1) - 1).abs().max().item() < 1e-12)
check("min share = floor/K", shares.min().item() >= 0.1 / 2 - 1e-12, f"min={shares.min().item():.4f}")

print("[4/5] Limits: floor=1 -> joint grad / K ...")
g_uni, _ = grads(model_uniform, z_test)
rel_uni = ((g_uni - g_off / 2).abs().max() / g_off.abs().max()).item()
check("floor=1 grad == joint grad / 2", rel_uni < 1e-8, f"rel err={rel_uni:.2e}")

print("[5/5] Behaviour: west slot correct, east slot wrong -> west slot's pull ...")
z_case = z_true.clone()
z_case[0, 4:8] = torch.tensor([0.75, 0.80, 0.40, 0.80], dtype=torch.float64)  # east source moved north
g_case_off, _ = grads(model_off, z_case)
g_case_on, _ = grads(model_on, z_case)
west_off = g_case_off[0, :4].norm().item(); west_on = g_case_on[0, :4].norm().item()
east_off = g_case_off[0, 4:].norm().item(); east_on = g_case_on[0, 4:].norm().item()
print(f"  |grad west| off={west_off:.3e} on={west_on:.3e} (ratio {west_on / west_off:.3f})")
print(f"  |grad east| off={east_off:.3e} on={east_on:.3e} (ratio {east_on / east_off:.3f})")
check("correct west slot is pulled less with routing", west_on / west_off < 1.0)
check("wrong east slot keeps most of its pull", east_on / east_off > 0.5)
# Dead slot: east dV at z=0.5 (dV ~ 0 if box symmetric) -> floor 0 gives ~no gradient, floor 0.1 some.
z_dead = z_true.clone(); z_dead[0, 7] = 0.5
g_dead_f0, _ = grads(model_floor0, z_dead); g_dead_f1, _ = grads(model_on, z_dead); g_dead_off, _ = grads(model_off, z_dead)
print(f"  dead east slot dV grad: off={g_dead_off[0, 7].item():.3e}, floor0.1={g_dead_f1[0, 7].item():.3e}, "
      f"floor0={g_dead_f0[0, 7].item():.3e}")
check("dead slot still gets dV gradient with floor 0.1", abs(g_dead_f1[0, 7].item()) > 1e-3 * abs(g_dead_off[0, 7].item()))

print(f"Done. {sum(results)}/{len(results)} checks passed.")
