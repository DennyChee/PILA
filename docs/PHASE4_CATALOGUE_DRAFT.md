# Phase 4 — Synthetic scenario catalogue (DRAFT for review)

Date: 2026-11-24 · Status: **DRAFT — nothing generated yet.** Builds on the Phase 4 decisions of 2026-11-23
(fixed prior box, 8 restarts per method picked by own misfit, MCMC samples sigma, vbICA N sweep + manual blind
grouping, errors-only scoring, TA69 ERA5 noise, 3 noise realisations, families = single / multi-Mogi / SNR ladder / COMSOL).

Items marked **[DECIDE]** need your answer before any code is written.

### Decisions 2026-11-24 (override anything below that disagrees)
- **No per-date offset** for any method (never used in past runs). Pipeline default switched to `--offset none`.
- **MCMC noise scale = std(data)**, as in every past run (incl. MCMC on vbICA ICs). No sampled sigma.
- **vbICA N = 5 fixed** (no N sweep). Restarts = seeds at N = 5, best NFE.
- **IC grouping: BOTH** — user by hand (blind sheets, done first, as the check) AND automatic `overlap_cluster`; both reported.
- **COMSOL: noise-free, ALL chambers** (40 chambers x {flat, cone} = 80 fields).
- **Timing:** every method's wall time reported + a timing comparison post-processing step (tables/figures).
- Noise: 3 realisations now; later tests may add realisations drawn from other existing processed stacks.
- **vbICA is NOT run on a single static field with one time profile** (rank-1 data, nothing to separate):
  all 80 COMSOL fields and the noise-free K = 1 SNR-ladder scenes. Recorded as "not applicable", not as a failure.
- **Exception (user 2026-11-24): noise-free B2-static (K = 2) — run vbICA S-mode.** The data are rank 1, so
  S-mode runs with N capped at the data rank (N = 1, not 5; the adapter refuses N > rank). The single IC holds
  both sources; the per-epoch K = 2 MCMC on that IC's rebuilt signal does the spatial separation.
  T-mode = not applicable there (one time course).
- **vbICA runs in BOTH S-mode and T-mode**, scored as two separate vbICA entries (vbICA-S, vbICA-T).
  Each mode: N = 5, 8 seeds, best NFE.
  Build items: decmode switch in `methods/vbica/export.py` + mode tag in the run/output paths (past Agung
  T-mode runs overwrote S-mode files when tags collided); T-mode branch in `export_ic_fields.m` (currently
  errors on anything but S-mode); same grouping (hand + overlap_cluster) and per-epoch MCMC for both modes.
  Caveat: earlier Agung T-mode runs without whitening diverged depending on the initialisation
  (see the Agung no-whitening notes), so T-mode needs its own pilot.
- vbICA DOES run on the noisy single-source static scenes (user 2026-11-24).
- Family E (K = 0 noise-only) dropped.
- FUTURE WORK (not this catalogue): multi-source scenarios built from COMSOL chamber fields.
- Compute (vbICA): ~174 synthetic scenarios x 2 modes x 8 seeds x ~30 min = **~1,400 core-h** (+ per-epoch MCMC
  on grouped ICs for both modes, ~2 x 250 core-h).

---

## 0. Common settings (all synthetic families)

**Gist:** every scenario uses the same map, the same dates and the same kind of noise, so differences come from the sources, not the setup.

| Setting | Proposal | Note |
|---|---|---|
| Grid | TA69 grid, 128 × 128, ascending LOS (inc/heading from the TA69 geometry) | same grid as the v2 albums and the test matrix |
| Track | **ascending only** | the ERA5 covariance exists for TA69 (asc) only. **[DECIDE]** add a desc/joint family later? |
| Dates | 30 acquisitions, 12-day spacing, date 0 = reference date (all fields 0 there) | as albums_nonstatic |
| Reference pixel | one fixed corner pixel, applied to signal AND noise (MintPy style) | |
| Units | LOS metres in npz, + toward satellite; truth SI (m, m³) | scenario schema `pila-truth/1` |
| Noise | TA69 ERA5-calibrated covariance (`noise_covariance_final.npz`, 32×32 at multilook 4, upsampled) + calibrated turbulence, drawn per date, referenced | σ_ref = 14.23 mm (RMS of one noise map) |
| Realisations | 3 per scenario (seeds fixed; the SAME 3 noise cubes reused across scenarios = paired comparison) | |
| SNR definition | per source: max over dates of its own peak \|LOS\| ÷ σ_ref | reported per source; used for stratification |
| Prior box | fixed: x,y ±15 km, depth 0.5–12 km, dV ±2e8 m³; Okada strike 0–360, dip 20–90, opening 0–10 m | **truth always drawn strictly inside the box, ≥1 km / ≥10 % from every edge** |
| Layouts | each behaviour in **2 layouts**: a fixed "G" layout (reproducible, readable figures) + one random draw (fixed seed, drawn with rules set in advance) | |

---

## 1. Family A — single source (K = 1)

**Gist:** one source per scene, three physics models, each doing something simple over time (grow, move, switch on), at a comfortable SNR (peak ≈ 4 × σ_ref ≈ 57 mm).

| id | Model | Behaviour over the 30 dates |
|---|---|---|
| A-mogi-grow | Mogi | fixed position, dV grows linearly |
| A-mogi-sigmoid | Mogi | fixed position, dV switches on (sigmoid at mid-stack) |
| A-mogi-deflate | Mogi | fixed position, dV decreases (deflation) |
| A-mogi-move | Mogi | moves 4 km horizontally, constant dV |
| A-mogi-movedepth | Mogi | moves 4 km and shallows 5 → 3 km while growing |
| A-sun69-grow | Sun69 | fixed sill, dV grows |
| A-sun69-move | Sun69 | sill moves 3 km and grows |
| A-sun69-radius | Sun69 | radius grows 1 → 2.5 km at fixed depth |
| A-okada-open | Okada dike | fixed geometry, opening grows |
| A-okada-propagate | Okada dike | top shallows / length grows (dike propagation), opening constant |
| A-okada-sill | Okada, dip ≈ 20° | low-dip sheet opening (dip at the prior lower edge + margin) |

Count: 11 behaviours × 2 layouts × 3 noise = **66 scenarios**.
**[DECIDE]** Is this behaviour list right (add/remove)? Okada fixed-strike or random strike in the random layout?

## 2. Family B — multi-source Mogi (K = 2, K = 3)

**Gist:** two or three Mogi sources at once, where each source does something different in time, to test whether the methods can pull them apart.

| id | K | Behaviour |
|---|---|---|
| B2-static | 2 | both constant positions, both grow (control) |
| B2-staggered | 2 | 1st grows; 2nd switches on (sigmoid) mid-stack |
| B2-opposite | 2 | 1st inflates; 2nd deflates |
| B2-pulse | 2 | 1st grows; 2nd Gaussian pulse at mid-stack |
| B2-moving | 2 | 1st moves 4 km + shallows while growing; 2nd grows |
| B3-static | 3 | all constant, all grow |
| B3-staggered | 3 | onsets at 0, 1/3, 2/3 of the stack |
| B3-mixed | 3 | one grows, one deflates, one moves |

Each source's own peak = 4 × σ_ref. Separation 6–15 km in the random layout (rule fixed in advance).
Count: 8 × 2 layouts × 3 noise = **48 scenarios**.

## 3. Family C — SNR ladder

**Gist:** the same scene with weaker and weaker signal (or stronger noise), to find where each method stops working.

Base scenes (G layout only): A-mogi-grow, A-sun69-grow, A-okada-open, B2-static.
Noise scale so that per-source SNR = **∞ (noise-free), 8, 4, 2, 1, 0.5** (noise scaled, signal fixed).
Count: 4 bases × (5 noisy levels × 3 realisations + 1 noise-free) = **64 scenarios**.

## 4. Family D — COMSOL (non-analytic sources, scored separately)

**Gist:** deformation from a realistic finite-element magma chamber, which no method's physics model matches exactly, to see how wrong each method gets under model error.

Source fields: `data/comsol/wk6_per_chamber/` (80 static per-chamber fields, 201 × 201 grid, LOS asc + desc given).
Proposal: pick **5 chambers** (span of shapes), turn each static field into a time series with a linear growth
profile (30 dates), add the same TA69 noise at peak = 4 × σ_ref, invert with **Mogi** (MCMC = best-fit Mogi reference, as before).
Count: 5 × 3 noise = **15 scenarios**.

Caveats / **[DECIDE]**:
- The COMSOL grid is 201 × 201, not the TA69 grid. Rule: **never resample inputs** → the noise must be drawn on the
  201 grid from the stationary part of the covariance model (pixel-by-pixel covariance is TA69-grid specific). OK?
- Which 5 chambers? (Proposal: I list the 80 with shape/depth/aspect and you choose.) flat vs cone (topography)?
- Score against what? Proposal: report the fit + location error vs the chamber centroid, and the classical
  best-fit Mogi as the reference (no "true Mogi parameters" exist).

## 5. ~~Optional Family E~~ (DROPPED 2026-11-24) — K = 0 noise-only (false-alarm test)

**Gist:** scenes with no source at all, to see what each method "finds" in pure atmosphere.
Not in your round-3 list of four. Cheap: 3 realisations (+ 3 with a long-wavelength ramp) = **6 scenarios**. **[DECIDE]** include?
(With oracle K, methods are told K = 1 here, so this measures what a false source looks like, not whether one is detected.)

---

## 6. Totals and methods per family

| Family | Scenarios | PILA standard | PILA K=2 recipe | MCMC | vbICA |
|---|---|---|---|---|---|
| A single | 66 | ✓ | – | ✓ | ✓ |
| B multi-Mogi | 48 | ✓ | ✓ | ✓ | ✓ |
| C SNR ladder | 64 | ✓ | ✓ (B2-static base only, 16) | ✓ | ✓ |
| D COMSOL | 15 | ✓ | – | ✓ | ✓ |
| E K=0 (opt.) | 6 | ✓ | – | ✓ | ✓ |
| **Total** | **193 (+6)** | | | | |

## 7. Compute estimate (8 restarts per method per scenario)

**Gist:** PILA is cheap, MCMC is moderate (Okada is the expensive part), and vbICA is by far the biggest cost because of the N sweep.

Unit costs measured in the test matrix (1 core, 12 dates) and scaled to 30 dates:

| Method | Unit cost | Per scenario (8 restarts) | Catalogue total |
|---|---|---|---|
| PILA standard (150 ep) | ~45 s / run | ~6 min | ~20 core-h |
| PILA K=2 recipe (400 ep) | ~2 min / run | ~16 min (64 scen.) | ~17 core-h |
| MCMC, NBay 2000, per date per start | Mogi K1 ~6.5 s · Sun69 ~9 s · K2 ~11 s · K3 ~16 s · Okada ~50 s | Mogi 26 min … Okada 3.3 h | **~250 core-h** (Okada ≈ half) — + extra for sampling σ |
| vbICA, 6000 steps | ~30 min / run | N sweep 4 × 8 seeds = 32 runs ≈ **16 h** | **~3,000 core-h** ✗ |
| vbICA → per-epoch MCMC on grouped signal | same as MCMC | | ~250 core-h |

**[DECIDE] vbICA budget.** 32 runs/scenario is too much. Options:
1. **(Recommended)** 8 runs/scenario in total = 4 N values × 2 seeds, pick the best NFE → ~750 core-h (parallel on PBS, ~1–2 days of queue).
2. 4 N values × 1 seed, then 8 seeds only at the best N → 12 runs, ~1,100 core-h.
3. Reduce max steps (needs a convergence check first).

**[DECIDE] Manual IC grouping workload.** With your choice of manual blind grouping, you'd review one decision sheet per
vbICA scenario that has more than one source IC: ~190 sheets (×1 best-NFE run each). Options:
1. **(Recommended)** you group manually on the B family + SNR K=2 base (~64 sheets, where grouping matters); for K = 1 families
   use the automatic `overlap_cluster` rule, with you spot-checking ~10 % of sheets.
2. Manual on everything (~190 sheets).
3. Manual on a 20 % random subset; everything else automatic; report both on that subset.

## 8. Job splitting (PBS: account eos_btaisne, qintel_wfly)

- One PBS job per (scenario, method) holding all 8 restarts, run serially. 8 CPU / 32 GB as in the test matrix,
  or 1 CPU per job if you prefer more jobs and less waiting. ~193 × 3 methods ≈ 600 jobs (+64 for PILA K=2 recipe).
- Long jobs (vbICA, Okada MCMC) are submitted first; dependent jobs (vbICA → per-epoch MCMC, compare) last (your PBS rule).
- Before the full run: **QA gate** (independent agent + your review) → **pilot** of 1 scenario per family per method.

## 9. What gets built after you approve this

1. `scenarios/generate.py` + `scenarios/specs/phase4/*.json` (one spec per behaviour; layouts/seeds in the spec).
2. QA script (separate from the generator; exit non-zero on FAIL): independent re-render, per-date intent, PILA loader round-trip, noise stats vs TA69, SNR labels, box margins.
3. `iclassic_multi.m` NoiseScale='sample'; 8-restart orchestration + own-misfit selection for all methods.
4. vbICA N sweep + blind decision sheets.
5. Errors-only report tables stratified by per-source SNR; per-album param-recovery figures (vbICA layout).
