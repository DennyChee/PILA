#!/usr/bin/env python
# Usage:       python tests/unit/test_dv_flux_band.py
# Description: Pass/fail sanity checks for the time-aware dV flux-band penalty
#              (PhysVAETrainerSMPL._init_dv_flux_band / _dv_flux_band_loss) and the
#              acquisition-time plumbing of the sequence loader (t_years).
#              1  dV changes inside the band -> penalty exactly 0, frac_outside 0
#              2  a known excess gives the exact analytic penalty (z-units)
#              3  the band scales with REAL time: same dV change is inside for dt=24 d,
#                 outside for dt=12 d (the index-blind curvature cannot tell these apart)
#              4  z <-> m^3 round trip through the affine dV map of mogi_paras_symdV.json
#              5  gradient sign pushes an over-band change back down (and under-band up)
#              6  negative (withdrawal) bands, volume floor, and K=2 sources (sum over K)
#              7  disabled / seq_len<2 / no t_years -> 0
#              8  init guards: include_dv conflict, Okada, null template, chamber_ratio
#                 conversion (magma -> chamber), relative flux_file path
#              9  _dates_to_decimal_years: irregular dates exact, unsorted/unparseable raise
#              10 sequence loader t_years == h5 dates on a real synthetic cube
#              11 top-level and pila/ package copies of both methods are identical
# Date:        2026-12-01

import inspect
import json
import os
import sys
import tempfile
import types

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/unit -> repo root
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from trainer.trainer_phys_smpl import PhysVAETrainerSMPL                 # noqa: E402
from datasets.displacementGPS import _dates_to_decimal_years             # noqa: E402

N_FAILED = 0


def check(condition, message):
    """Print PASS/FAIL for one check and count failures (script exits non-zero if any fail)."""
    global N_FAILED
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        N_FAILED += 1


# --- Fake trainer state: only the attributes the two methods read ---------------------
DV_MIN_M3, DV_MAX_M3 = -2.0e8, 2.0e8            # configs/mogi_paras_symdV.json (scale 1, shift 0)
DV_SPAN_M3 = DV_MAX_M3 - DV_MIN_M3              # 4e8 m^3 per unit z
DAYS_PER_YEAR = 365.25


def make_fake_trainer(q_min_m3_per_yr, q_max_m3_per_yr, floor_m3=0.0, dv_dims=(3,)):
    """Minimal stand-in for PhysVAETrainerSMPL holding the flux-band attributes."""
    return types.SimpleNamespace(
        dv_flux_enabled=True, device=torch.device('cpu'),
        dv_flux_q_min_m3_per_yr=q_min_m3_per_yr, dv_flux_q_max_m3_per_yr=q_max_m3_per_yr,
        dv_flux_floor_m3=floor_m3, _dv_phys_range=DV_SPAN_M3, _dv_dims=list(dv_dims))


def dv_m3_to_z(dv_m3):
    """Physical dV (m^3) -> latent z in (0,1) via the affine symdV map (inverse of rescale)."""
    return (np.asarray(dv_m3, dtype=np.float64) - DV_MIN_M3) / DV_SPAN_M3


def build_inputs(dv_series_m3, t_days, n_params=4, dv_dim=3):
    """One window: dV series (m^3) + times (days) -> z_phy [L, n_params], t_years [1, L]."""
    seq_len = len(dv_series_m3)
    z_phy = torch.full((seq_len, n_params), 0.5, dtype=torch.float64)
    z_phy[:, dv_dim] = torch.tensor(dv_m3_to_z(dv_series_m3))
    t_years = torch.tensor(np.asarray(t_days, dtype=np.float64) / DAYS_PER_YEAR).unsqueeze(0)
    return z_phy, t_years, seq_len


band_loss = PhysVAETrainerSMPL._dv_flux_band_loss
Q_MAX_M3_PER_YR = 3.0e7                          # => 12 days allows 9.856e5 m^3

print("[1/11] Inside band -> exactly zero")
fake = make_fake_trainer(0.0, Q_MAX_M3_PER_YR)
allowed_12d_m3 = Q_MAX_M3_PER_YR * 12.0 / DAYS_PER_YEAR
z_phy, t_years, seq_len = build_inputs([0.0, 0.5 * allowed_12d_m3, 0.9 * allowed_12d_m3 + 0.5 * allowed_12d_m3],
                                       [0.0, 12.0, 24.0])
penalty, frac_outside = band_loss(fake, z_phy, t_years, seq_len)
check(penalty.item() == 0.0 and frac_outside == 0.0, f"penalty={penalty.item():.3e}, frac={frac_outside}")

print("[2/11] Known excess -> analytic value")
excess_m3 = 2.0e6
z_phy, t_years, seq_len = build_inputs([0.0, allowed_12d_m3 + excess_m3], [0.0, 12.0])
penalty, frac_outside = band_loss(fake, z_phy, t_years, seq_len)
expected_penalty = (excess_m3 / DV_SPAN_M3) ** 2
check(abs(penalty.item() - expected_penalty) / expected_penalty < 1e-6 and frac_outside == 1.0,
      f"penalty={penalty.item():.6e} vs expected {expected_penalty:.6e}")

print("[3/11] Band scales with real time (same dV change, different dt)")
dv_change_m3 = 1.5 * allowed_12d_m3              # too much for 12 d, fine for 24 d
z_12, t_12, n_12 = build_inputs([0.0, dv_change_m3], [0.0, 12.0])
z_24, t_24, n_24 = build_inputs([0.0, dv_change_m3], [0.0, 24.0])
penalty_12d = band_loss(fake, z_12, t_12, n_12)[0].item()
penalty_24d = band_loss(fake, z_24, t_24, n_24)[0].item()
check(penalty_12d > 0.0 and penalty_24d == 0.0, f"12 d penalty={penalty_12d:.3e}, 24 d penalty={penalty_24d:.3e}")
# 90-day gap allows exactly 7.5x the 12-day change
z_90, t_90, n_90 = build_inputs([0.0, 7.5 * allowed_12d_m3 * 0.999], [0.0, 90.0])
check(band_loss(fake, z_90, t_90, n_90)[0].item() == 0.0, "90-day gap admits 7.5x the 12-day change")

print("[4/11] z <-> m^3 round trip (affine map)")
dv_test_m3 = np.array([-1.7e8, -3.0e6, 0.0, 4.2e7, 1.99e8])
dv_back_m3 = dv_m3_to_z(dv_test_m3) * DV_SPAN_M3 + DV_MIN_M3
check(np.max(np.abs(dv_back_m3 - dv_test_m3)) < 1e-3, f"max round-trip error {np.max(np.abs(dv_back_m3 - dv_test_m3)):.2e} m^3")
check(abs(dv_m3_to_z(0.0) - 0.5) < 1e-12, "dV=0 maps to z=0.5 for the symmetric prior")

print("[5/11] Gradient sign")
z_phy, t_years, seq_len = build_inputs([0.0, allowed_12d_m3 + excess_m3], [0.0, 12.0])
z_phy.requires_grad_(True)
band_loss(fake, z_phy, t_years, seq_len)[0].backward()
check(z_phy.grad[1, 3] > 0 and z_phy.grad[0, 3] < 0,
      "over-band: descent lowers dV[i+1] and raises dV[i] (shrinks the change)")
check(torch.all(z_phy.grad[:, :3] == 0).item(), "geometry latents receive zero gradient")
z_phy, t_years, seq_len = build_inputs([0.0, -excess_m3], [0.0, 12.0])   # deflation below Q_min=0
z_phy.requires_grad_(True)
band_loss(fake, z_phy, t_years, seq_len)[0].backward()
check(z_phy.grad[1, 3] < 0, "under-band (deflation with Q_min=0): descent raises dV[i+1]")

print("[6/11] Withdrawal band, volume floor, K=2 sources")
fake_withdraw = make_fake_trainer(-2.0e7, -1.0e7)
withdraw_ok_m3 = -1.5e7 * 12.0 / DAYS_PER_YEAR
z_phy, t_years, seq_len = build_inputs([0.0, withdraw_ok_m3], [0.0, 12.0])
check(band_loss(fake_withdraw, z_phy, t_years, seq_len)[0].item() == 0.0, "deflation inside a negative band -> 0")
z_phy, t_years, seq_len = build_inputs([0.0, 0.0], [0.0, 12.0])
check(band_loss(fake_withdraw, z_phy, t_years, seq_len)[0].item() > 0.0, "no change is OUTSIDE a strictly negative band")
fake_floor = make_fake_trainer(0.0, Q_MAX_M3_PER_YR, floor_m3=excess_m3)
z_phy, t_years, seq_len = build_inputs([0.0, allowed_12d_m3 + 0.99 * excess_m3], [0.0, 12.0])
check(band_loss(fake_floor, z_phy, t_years, seq_len)[0].item() == 0.0, "volume floor widens both edges")
fake_k2 = make_fake_trainer(0.0, Q_MAX_M3_PER_YR, dv_dims=(3, 7))
z_k2 = torch.full((2, 8), 0.5, dtype=torch.float64)
z_k2[:, 3] = torch.tensor(dv_m3_to_z([0.0, allowed_12d_m3 + excess_m3]))    # source 1 over band
z_k2[:, 7] = torch.tensor(dv_m3_to_z([0.0, 0.5 * allowed_12d_m3]))           # source 2 inside
penalty_k2, frac_k2 = band_loss(fake_k2, z_k2, torch.tensor([[0.0, 12.0 / DAYS_PER_YEAR]], dtype=torch.float64), 2)
check(abs(penalty_k2.item() - expected_penalty) / expected_penalty < 1e-6 and frac_k2 == 0.5,
      f"K=2: penalty sums over sources (={penalty_k2.item():.3e}), frac_outside={frac_k2}")

print("[7/11] Disabled / inapplicable -> 0")
z_phy, t_years, seq_len = build_inputs([0.0, 1e8], [0.0, 12.0])
fake_off = make_fake_trainer(0.0, Q_MAX_M3_PER_YR)
fake_off.dv_flux_enabled = False
check(band_loss(fake_off, z_phy, t_years, seq_len)[0].item() == 0.0, "disabled -> 0")
check(band_loss(fake, z_phy, None, seq_len)[0].item() == 0.0, "no t_years -> 0 (trainer loop raises separately)")
check(band_loss(fake, z_phy[:1], t_years[:, :1], 1)[0].item() == 0.0, "seq_len=1 -> 0")
check(band_loss(fake, z_phy, t_years, None)[0].item() == 0.0, "non-sequence loader -> 0")

print("[8/11] Init guards and magma -> chamber conversion")
init_band = PhysVAETrainerSMPL._init_dv_flux_band


def make_init_state(**overrides):
    """Fake trainer state as it exists in __init__ just before _init_dv_flux_band."""
    state = dict(no_phy=False, _dv_name='dV', _dv_dims=[3], _dv_phys_range=DV_SPAN_M3,
                 temporal_smoothness_include_dv=False, temporal_smoothness_weight=15000.0,
                 dv_flux_weight=5000.0)
    state.update(overrides)
    return types.SimpleNamespace(**state)


def raises(callable_fn, exception_type):
    """True if callable_fn() raises exception_type."""
    try:
        callable_fn()
    except exception_type:
        return True
    return False


with tempfile.TemporaryDirectory() as tmp_dir:
    flux_path = os.path.join(tmp_dir, 'test_volcano.json')
    with open(flux_path, 'w') as flux_handle:
        json.dump({"q_min_magma_m3_per_yr": -1.0e7, "q_max_magma_m3_per_yr": 4.0e7,
                   "chamber_ratio": 2.0, "volume_floor_m3": 1.0e5}, flux_handle)
    state = make_init_state()
    init_band(state, {'enabled': True, 'weight': 5000.0, 'flux_file': flux_path})
    check(state.dv_flux_q_min_m3_per_yr == -5.0e6 and state.dv_flux_q_max_m3_per_yr == 2.0e7,
          "chamber Q = magma Q / chamber_ratio (sign kept)")
    check(state.dv_flux_floor_m3 == 1.0e5, "floor read in chamber m^3")
    check(raises(lambda: init_band(make_init_state(temporal_smoothness_include_dv=True),
                                   {'flux_file': flux_path}), ValueError),
          "flux band + dV curvature together is rejected")
    check(not raises(lambda: init_band(make_init_state(temporal_smoothness_include_dv=True,
                                                       temporal_smoothness_weight=0.0),
                                       {'flux_file': flux_path}), ValueError),
          "include_dv with curvature weight 0 is allowed (curvature is off)")
    check(raises(lambda: init_band(make_init_state(_dv_name='opening'), {'flux_file': flux_path}), ValueError),
          "Okada ('opening') is rejected")
    check(raises(lambda: init_band(make_init_state(), {'flux_file': 'configs/magma_flux/TEMPLATE.json'}),
                 ValueError), "unfilled TEMPLATE.json (nulls) is rejected with a clear ValueError")
    check(raises(lambda: init_band(make_init_state(), {'flux_file': 'configs/magma_flux/does_not_exist.json'}),
                 FileNotFoundError), "missing flux file -> FileNotFoundError")
    check(raises(lambda: init_band(make_init_state(dv_flux_weight=0.0), {'flux_file': flux_path}), ValueError),
          "enabled with weight 0 is rejected")
    bad_path = os.path.join(tmp_dir, 'bad_ratio.json')
    with open(bad_path, 'w') as flux_handle:
        json.dump({"q_min_magma_m3_per_yr": 0.0, "q_max_magma_m3_per_yr": 1.0e7, "chamber_ratio": 0.5}, flux_handle)
    check(raises(lambda: init_band(make_init_state(), {'flux_file': bad_path}), ValueError),
          "chamber_ratio < 1 is rejected")

print("[9/11] Date -> decimal-year conversion")
t_years_irregular = _dates_to_decimal_years(['2020-01-01', '2020-01-07', '2020-01-19', '20200418'])
check(np.allclose(np.diff(t_years_irregular) * DAYS_PER_YEAR, [6.0, 12.0, 90.0]),
      f"6/12/90-day gaps recovered (mixed YYYY-MM-DD / YYYYMMDD): {np.diff(t_years_irregular) * DAYS_PER_YEAR}")
check(raises(lambda: _dates_to_decimal_years(['2020-01-13', '2020-01-01']), ValueError), "unsorted dates rejected")
check(raises(lambda: _dates_to_decimal_years(['2020-01-01', '2020-01-01']), ValueError), "duplicate dates rejected")
check(raises(lambda: _dates_to_decimal_years(['2020-01-01', 'epoch_2']), ValueError), "unparseable date -> ValueError (loader then sets t_years=None)")

print("[10/11] Sequence loader delivers t_years matching the h5 dates")
import h5py                                                                  # noqa: E402
from datasets.displacementGPS import DisplacementInSARSeqh5                  # noqa: E402
cube_path = 'synthetic/cubes/marapi_mogi_move_loc/marapi_mogi_move_loc.h5'
insar_args = {'timeseries': cube_path, 'geometry': 'synthetic/marapi_grid/geo_geometryRadar.h5',
              'mask': 'synthetic/marapi_grid/geo_maskTempCoh.h5', 'lat0': -0.38, 'lon0': 100.47,
              'multilook': 1, 'coh_valid_frac': 0.5, 'verbose': False}
if os.path.exists(cube_path):
    with h5py.File(cube_path, 'r') as h5_handle:
        h5_dates = [date.decode() for date in h5_handle['date'][:]]
    dataset = DisplacementInSARSeqh5(insar_args, seq_len=7, mode='inference')
    sample = dataset[2]                                     # epochs 14..20
    expected_t_years = _dates_to_decimal_years(h5_dates)[14:21]
    check(sample['t_years'].shape == (7,) and sample['t_years'].dtype == torch.float64, "t_years shape [7], float64 (exact dt)")
    check(np.allclose(sample['t_years'].numpy(), expected_t_years, atol=1e-6),
          f"t_years matches h5 dates (gaps {np.round(np.diff(sample['t_years'].numpy()) * DAYS_PER_YEAR, 3)} d)")
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])
    check(batch['t_years'].shape == (2, 7), "default collate -> [batch, seq_len]")
else:
    check(False, f"cube missing: {cube_path}")

print("[11/11] Top-level and pila/ copies are identical")
import pila.trainer.trainer_phys_smpl as pila_trainer_module                 # noqa: E402
import pila.datasets.displacementGPS as pila_dataset_module                  # noqa: E402
import datasets.displacementGPS as top_dataset_module                        # noqa: E402
for method_name in ('_init_dv_flux_band', '_dv_flux_band_loss'):
    check(inspect.getsource(getattr(PhysVAETrainerSMPL, method_name))
          == inspect.getsource(getattr(pila_trainer_module.PhysVAETrainerSMPL, method_name)), f"{method_name} identical")
check(inspect.getsource(top_dataset_module._dates_to_decimal_years)
      == inspect.getsource(pila_dataset_module._dates_to_decimal_years), "_dates_to_decimal_years identical")

print(f"Done. {N_FAILED} check(s) failed.")
sys.exit(1 if N_FAILED else 0)
