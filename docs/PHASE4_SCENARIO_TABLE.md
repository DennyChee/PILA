# Phase 4 scenario catalogue — summary and test plan

Date: 2026-11-24 · Data: `runs/scenarios/phase4_v2/` (561 scenarios, `manifest.csv`, `catalogue_index.json`)
Figures: `figures/phase4_v2_scenario_figures/` · Generator: `scenarios/generate_phase4.py`

## Common settings
- Grid: Marapi TA69 128 × 128, ascending LOS (COMSOL: native 201 × 201). 30 dates per scenario.
- Noise: 3 realisations = 3 windows of real Marapi TA69 noise (ERA5 + turbulence), each with its own dates and
  reference pixel; signal and noise referenced to that pixel (MintPy style).
- Amplitude: each source's own peak |LOS| = 56.9 mm (4 × σ_ref). SNR = own peak / noise RMS. A and B at SNR 4.
- Layouts (A, B): fixed layout × noise 1/2/3 (noise effect on one geometry) + 6 random layouts, each its own draw
  of position, depth, move direction and Okada strike, with noise cycling 1/2/3 (geometry effect).

## Scenarios

| Family | Model | Behaviours (time profile × motion) | Per behaviour | Scenarios | What it tests |
|---|---|---|---|---|---|
| A single source | Mogi | 5 profiles (linear, sigmoid, step, pulse, deflate) × 4 motions (static, horizontal 4 km, vertical −2 km, horizontal + vertical) = 20 | 3 fixed + 6 random | 180 | recovery of position, depth and dV over time for different time histories and source motions |
| | Sun69 sill | 5 profiles × {static, radius 1 → 2.5 km} = 10 | 3 + 6 | 90 | same, plus a second physics model and a changing source size |
| | Okada dike | 4 profiles (no deflation) × {static, propagating} + low-dip sill = 9 | 3 + 6 | 81 | 8-parameter model, dike propagation, orientation (random strike) |
| B multi-source | Mogi K = 2 | static, staggered onset, opposite (inflate + deflate), pulse, moving = 5 | 3 + 6 | 45 | separating two sources that behave differently in time |
| | Mogi K = 3 | static, staggered, mixed (grow / deflate / move) = 3 | 3 + 6 | 27 | separating three sources |
| | noise-free copies | fixed layout of 2sources staggered / opposite / pulse / moving, 3sources staggered / mixed | 1 | 6 | method limits without noise (sources differ in time) |
| C SNR ladder | Mogi, Sun69, Okada, 2 × Mogi (static, linear, fixed layout) | SNR 8, 2, 1, 0.5 × noise 1/2/3 + 1 noise-free (SNR 4 = the A/B fixed-layout scenes) | 13 | 52 | detection / accuracy limit as signal weakens |
| D COMSOL | 40 chambers × {flat, cone surface} | linear growth, noise-free; fitted with K = 1 Mogi | 1 | 80 | model error: realistic chamber that no analytic model matches |
| **Total** | | | | **561** | |

## Full breakdown (every behaviour, with the tests run on it)

### Single-source grid at a glance (each cell = 1 behaviour = 9 scenarios)

| Model | Motion ↓ / time profile → | linear | sigmoid | step | pulse | deflate |
|---|---|---|---|---|---|---|
| Mogi | static | ✓ | ✓ | ✓ | ✓ | ✓ |
| Mogi | horizontal (4 km) | ✓ | ✓ | ✓ | ✓ | ✓ |
| Mogi | vertical (shallows 2 km) | ✓ | ✓ | ✓ | ✓ | ✓ |
| Mogi | horizontal + vertical | ✓ | ✓ | ✓ | ✓ | ✓ |
| Sun69 sill | static | ✓ | ✓ | ✓ | ✓ | ✓ |
| Sun69 sill | radius grows 1 → 2.5 km | ✓ | ✓ | ✓ | ✓ | ✓ |
| Okada dike | static | ✓ | ✓ | ✓ | ✓ | – (opening must stay ≥ 0) |
| Okada dike | propagating (length 3 → 7 km, rises 1 km) | ✓ | ✓ | ✓ | ✓ | – |
| Okada low-dip sheet (dip 30°) | static | ✓ | – | – | – | – |

Time profiles: **linear** = steady growth; **sigmoid** = gradual switch-on centred mid-stack; **step** = abrupt switch-on
at mid-stack; **pulse** = rises to a peak mid-stack, then back to ~0; **deflate** = steady subsidence.
Motions in the random layouts keep the same distance / depth change but take a random direction.

### A — single source (SNR 4; per behaviour: fixed layout × noise 1/2/3 + 6 random layouts)

| # | Model | Time profile | Motion | Folder name | Scenarios | PILA std | PILA K=2 | MCMC | vbICA-S | vbICA-T |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Mogi | linear growth | static | `mogi_linear_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 2 | Mogi | sigmoid (gradual switch-on at mid-stack) | static | `mogi_sigmoid_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 3 | Mogi | step (abrupt switch-on at mid-stack) | static | `mogi_step_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 4 | Mogi | pulse (up, then back down; peak at mid-stack) | static | `mogi_pulse_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 5 | Mogi | linear deflation | static | `mogi_deflate_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 6 | Mogi | linear growth | horizontal (4 km) | `mogi_linear_horizontal` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 7 | Mogi | sigmoid (gradual switch-on at mid-stack) | horizontal (4 km) | `mogi_sigmoid_horizontal` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 8 | Mogi | step (abrupt switch-on at mid-stack) | horizontal (4 km) | `mogi_step_horizontal` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 9 | Mogi | pulse (up, then back down; peak at mid-stack) | horizontal (4 km) | `mogi_pulse_horizontal` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 10 | Mogi | linear deflation | horizontal (4 km) | `mogi_deflate_horizontal` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 11 | Mogi | linear growth | vertical (shallows 2 km) | `mogi_linear_vertical` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 12 | Mogi | sigmoid (gradual switch-on at mid-stack) | vertical (shallows 2 km) | `mogi_sigmoid_vertical` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 13 | Mogi | step (abrupt switch-on at mid-stack) | vertical (shallows 2 km) | `mogi_step_vertical` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 14 | Mogi | pulse (up, then back down; peak at mid-stack) | vertical (shallows 2 km) | `mogi_pulse_vertical` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 15 | Mogi | linear deflation | vertical (shallows 2 km) | `mogi_deflate_vertical` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 16 | Mogi | linear growth | horizontal 4 km + vertical (shallows 2 km) | `mogi_linear_horizvert` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 17 | Mogi | sigmoid (gradual switch-on at mid-stack) | horizontal 4 km + vertical (shallows 2 km) | `mogi_sigmoid_horizvert` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 18 | Mogi | step (abrupt switch-on at mid-stack) | horizontal 4 km + vertical (shallows 2 km) | `mogi_step_horizvert` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 19 | Mogi | pulse (up, then back down; peak at mid-stack) | horizontal 4 km + vertical (shallows 2 km) | `mogi_pulse_horizvert` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 20 | Mogi | linear deflation | horizontal 4 km + vertical (shallows 2 km) | `mogi_deflate_horizvert` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 21 | Sun69 sill | linear growth | static | `sun69_linear_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 22 | Sun69 sill | sigmoid (gradual switch-on at mid-stack) | static | `sun69_sigmoid_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 23 | Sun69 sill | step (abrupt switch-on at mid-stack) | static | `sun69_step_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 24 | Sun69 sill | pulse (up, then back down; peak at mid-stack) | static | `sun69_pulse_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 25 | Sun69 sill | linear deflation | static | `sun69_deflate_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 26 | Sun69 sill | linear growth | radius grows 1 → 2.5 km | `sun69_linear_radius` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 27 | Sun69 sill | sigmoid (gradual switch-on at mid-stack) | radius grows 1 → 2.5 km | `sun69_sigmoid_radius` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 28 | Sun69 sill | step (abrupt switch-on at mid-stack) | radius grows 1 → 2.5 km | `sun69_step_radius` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 29 | Sun69 sill | pulse (up, then back down; peak at mid-stack) | radius grows 1 → 2.5 km | `sun69_pulse_radius` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 30 | Sun69 sill | linear deflation | radius grows 1 → 2.5 km | `sun69_deflate_radius` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 31 | Okada dike | linear growth | static | `okada_linear_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 32 | Okada dike | sigmoid (gradual switch-on at mid-stack) | static | `okada_sigmoid_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 33 | Okada dike | step (abrupt switch-on at mid-stack) | static | `okada_step_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 34 | Okada dike | pulse (up, then back down; peak at mid-stack) | static | `okada_pulse_static` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 35 | Okada dike | linear growth | propagating (length 3 → 7 km, centroid rises 1 km) | `okada_linear_propagate` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 36 | Okada dike | sigmoid (gradual switch-on at mid-stack) | propagating (length 3 → 7 km, centroid rises 1 km) | `okada_sigmoid_propagate` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 37 | Okada dike | step (abrupt switch-on at mid-stack) | propagating (length 3 → 7 km, centroid rises 1 km) | `okada_step_propagate` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 38 | Okada dike | pulse (up, then back down; peak at mid-stack) | propagating (length 3 → 7 km, centroid rises 1 km) | `okada_pulse_propagate` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| 39 | Okada dike | linear growth | low-dip sheet (dip 30°), static | `okada_linear_lowdipsill` | 9 | ✓ | – | ✓ | ✓ | ✓ |
| | | | | **Total A** | **351** | | | | | |

### B — multi-source Mogi (SNR 4; per behaviour: fixed × noise 1/2/3 + 6 random; plus a noise-free fixed-layout copy where the sources differ in time)

| # | K | Time profiles | Motion | Folder name | Noisy | Noise-free | PILA std | PILA K=2 | MCMC | vbICA-S | vbICA-T |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | both: linear growth | both static | `2sources_static` | 9 | – | ✓ | ✓ | ✓ | ✓ | ✓ |
| 2 | 2 | src 1 linear growth; src 2 sigmoid switch-on | both static | `2sources_staggered` | 9 | 1 | ✓ | ✓ | ✓ | ✓ | ✓ |
| 3 | 2 | src 1 linear growth; src 2 linear deflation | both static | `2sources_opposite` | 9 | 1 | ✓ | ✓ | ✓ | ✓ | ✓ |
| 4 | 2 | src 1 linear growth; src 2 pulse | both static | `2sources_pulse` | 9 | 1 | ✓ | ✓ | ✓ | ✓ | ✓ |
| 5 | 2 | both linear growth | src 1 horizontal 4 km + vertical (5 → 3 km); src 2 static | `2sources_moving` | 9 | 1 | ✓ | ✓ | ✓ | ✓ | ✓ |
| 6 | 3 | all linear growth | all static | `3sources_static` | 9 | – | ✓ | ✓ | ✓ | ✓ | ✓ |
| 7 | 3 | src 1 linear; src 2 sigmoid at 1/3; src 3 sigmoid at 2/3 | all static | `3sources_staggered` | 9 | 1 | ✓ | ✓ | ✓ | ✓ | ✓ |
| 8 | 3 | src 1 linear; src 2 linear deflation; src 3 linear | src 3 horizontal 4 km; others static | `3sources_mixed` | 9 | 1 | ✓ | ✓ | ✓ | ✓ | ✓ |
| | | | | **Total B** | | **78** | | | | | |

### C — SNR ladder (fixed layout; SNR 4 = the fixed-layout scenes of A / B)

| Base scene | Model | Time profile | Motion | SNR 8 | SNR 2 | SNR 1 | SNR 0.5 | Noise-free | Scenarios | PILA std | PILA K=2 | MCMC | vbICA-S | vbICA-T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `mogi_linear_static` | Mogi | linear growth | static | 3 | 3 | 3 | 3 | 1 | 13 | ✓ | – | ✓ | ✓ (noisy only) | ✓ (noisy only) |
| `sun69_linear_static` | Sun69 sill | linear growth | static | 3 | 3 | 3 | 3 | 1 | 13 | ✓ | – | ✓ | ✓ (noisy only) | ✓ (noisy only) |
| `okada_linear_static` | Okada dike | linear growth | static | 3 | 3 | 3 | 3 | 1 | 13 | ✓ | – | ✓ | ✓ (noisy only) | ✓ (noisy only) |
| `2sources_static` | 2 × Mogi | both linear growth | static | 3 | 3 | 3 | 3 | 1 | 13 | ✓ | ✓ | ✓ | ✓ (incl. noise-free, N = 1) | ✓ (noisy only) |
| **Total C** | | | | | | | | | **52** | | | | | |

### D — COMSOL (noise-free, linear growth, native 201 × 201 grid, fitted with K = 1 Mogi)

| Surface | Chambers | Scenarios | PILA std | PILA K=2 | MCMC | vbICA-S | vbICA-T |
|---|---|---|---|---|---|---|---|
| flat | 40 | 40 | ✓ | – | ✓ | – (rank 1) | – (rank 1) |
| cone | 40 | 40 | ✓ | – | ✓ | – (rank 1) | – (rank 1) |
| **Total D** | | **80** | | | | | |


## Tests (methods) per scenario

| Family | Scenarios | PILA standard | PILA K = 2 recipe | MCMC (per date) | vbICA S-mode | vbICA T-mode |
|---|---|---|---|---|---|---|
| A single source | 351 | ✓ | – | ✓ | ✓ | ✓ |
| B multi-source | 72 | ✓ | ✓ | ✓ | ✓ | ✓ |
| B noise-free (sources differ in time) | 6 | ✓ | ✓ | ✓ | ✓ (N capped at rank) | ✓ (N capped at rank) |
| C SNR ladder, noisy | 48 | ✓ | ✓ (2-source base only, 12) | ✓ | ✓ | ✓ |
| C noise-free, 1 source | 3 | ✓ | – | ✓ | – (rank 1) | – (rank 1) |
| C noise-free, 2 sources | 1 | ✓ | ✓ | ✓ | ✓ (N = 1) | – (both sources share the linear profile: one time course) |
| D COMSOL | 80 | ✓ (K = 1 Mogi) | – | ✓ (K = 1 Mogi) | – (rank 1) | – (rank 1) |
| **Runs (scenarios)** | **561** | **561** | **91** | **561** | **478** | **477** |

Method settings (decisions 2026-11-23/24):
- **All methods:** oracle K (told the true number of sources); same fixed prior box (x, y ±15 km; depth 0.5–12 km;
  dV ±2e8 m³; Okada strike 0–360°, dip 20–90°, opening 0–10 m); 8 restarts, keep the one with the lowest own
  misfit (never truth); no truth initialisation; **no per-date offset**; wall time reported + timing comparison.
- **PILA standard:** single-source standard cell, curvature 15000 + dV L1 (u-space) 300.
- **PILA K = 2 recipe:** KL off, 400 epochs, residual-guided basin hop (defined for multi-source Mogi; on K = 3
  it is untested).
- **MCMC:** per-date SA + MCMC (`iclassic_multi.m`, K summed sources), σ = std(data).
- **vbICA:** N = 5 (capped at the data rank), 8 seeds, best free energy; S-mode and T-mode reported separately.
  ICs grouped per source by hand (blind sheets, first) and by the automatic `overlap_cluster` rule; each group's
  rebuilt per-date signal is inverted with the same per-date MCMC.
  Rule (user 2026-11-24): vbICA runs whenever the data hold more than one pattern to separate. S-mode runs when the
  sources have different spatial patterns, T-mode when they have different temporal evolutions (including
  noise-free scenes); N is capped at the data rank.

## Scoring
Errors only (no pass / fail): location error (km), depth error (%), amplitude error (%), false / missed
detections, per date and per source, stratified by per-source SNR. Dates where a source's amplitude is 0
(before a step / sigmoid onset, after a pulse) have no visible source and are not scored for location.
COMSOL: scored against the chamber reference (axis at 0, 0; centroid depth; cavity dV) and the best-fit Mogi.
