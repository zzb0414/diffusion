# LADDER: is the added-noise ladder needed, and why does its effect flip between domains? (pre-registration, 2026-12-04)

## Why

Ours (SUBM3D, `baselines/slab_ours.py --mode subm`) trains on subset means of m repetitions (noise σ̂/√m, m = 1..N−1,
p(m) ∝ m) and, with probability 1 − p_raw = 0.5, adds Gaussian noise to a total level log-uniform in [σ̂/√m, σ_max =
0.4]. The ladder only adds noise above the input's level; the levels inference uses (σ̂/√a) come from the subset means.

Two results disagree:
- **Prostate (PRO2 AB-LADDER, 2026-12-04, 24 exams, cross-validated):** no ladder (`--p-raw 1`) / ours = 1.059× at
  a = 1 and 1.137× at a = 11 (ours better in 3/24 and 0/24 exams); pre-registered prediction was the opposite. Per
  checkpoint (exploratory) the gap at a = 6–11 shrinks from 1.44–1.47× at it500 to 1.11–1.14× at it3000.
- **ASL (LEVER P10, 2026-11-12, trained on ids 1 + 5 = 68 slices, scored on subject B):** no ladder / ours = 0.73×
  (1104c) and 0.78× (1110) at a = 1 (0/34 slices), ≈ 1.00 at a ≥ 5.

Noise levels are similar (median σ̂ 0.083 ASL, 0.082 prostate); training volume is not (68 vs 3,459 slices).

**Hypotheses (not exclusive):**
- **H-AUG (data volume):** single-repetition inputs are rare in training (p(m = 1) = 1/45 for N = 10, 1/66 for N = 12);
  the ladder lifts larger subsets to the single-repetition level, multiplying the distinct inputs there. This matters
  when training data are scarce (ASL) and not when they are plentiful (prostate).
- **H-DIL (dilution):** half of the samples are spent at levels above σ̂ that inference never uses; with a fixed budget
  the relevant levels are learned more slowly. Costs most where data are plentiful.
- **H-CAP (the fix both imply):** a ladder capped at the slice's single-repetition level σ̂ keeps the augmentation at
  inference levels and drops the wasted part.

## Arms (all SUBM3D, `--slab 2 --aug`, 3,000 iterations, seeds 101 and 102; one factor changed)

| Arm | Flags | |
|---|---|---|
| L (ours) | p_raw 0.5, ladder top σ_max = 0.4 | current method |
| NL | `--p-raw 1` | no added noise |
| CAP | `--ladder-cap` (p_raw 0.5) | ladder top = the slice's σ̂ (total noise in [σ̂/√m, σ̂]); same random draws otherwise |

`--ladder-cap` is new (`SlabDSM._tweedie_total`); checks done before this pre-registration: the default path is
bit-identical to the previous file (CPU, 10 iterations, every weight equal); the capped sampler stays in [σ̂/√m, σ̂]
with half the draws unperturbed.

## Tests

**T1 — ASL, current roles (decisive for ASL).** Train on subjects A, B, D, both coils (ids 1, 3, 5, 6, 8, 11, 12; 238
slices); score subject C (ids 9, 10; 68 slices), a ∈ {1, 2, 3, 5, 7, 9}. Arms L, NL, CAP.

**T-CAP — prostate, full training set.** CAP trained on the PRO1 training set (38 exams, same flags as PRO2's OURS_NL);
scored on the 24 pool exams (PRO1 val + test), every checkpoint (500–3000) so that the PRO2 cross-validated protocol can
be re-run with CAP if it is adopted. L = PRO1 OURS_s101/s102 and NL = PRO2 OURS_NL_s101/s102 (existing).

**T4 — ASL noise shift (secondary).** Train on coil1 of A, B, D (ids 1, 5, 6, 11); score C coil1 (id 9, no shift) and
C coil2 (id 10, coil shift). Arms L, NL, CAP.

**T2 — prostate data volume (secondary).** Train on 2 exams (P041, P043: 6 scans, ≈ ASL's volume; the first two exams
of PRO2's 5-exam learning-curve set). Arms L, NL, CAP; scored on the 24 pool exams.

**T3 — prostate budget (secondary).** L trained for 6,000 iterations (full training set); scored at it6000.

## Read-out (all tests)

- Final checkpoint (it3000; it6000 for T3), dial r = 0 (no selection anywhere; PRO2 selected r = 0 for ours in every
  fold). Signal region. Seeds averaged in log per slice.
- **ASL:** unit = slice (68 for T1; 34 per scan for T4). **Prostate:** unit = exam (24); per exam the geometric mean
  n_eff over its slices.
- Ratio = geometric mean over units; two-sided Wilcoxon signed-rank over units; 90% bootstrap CI over units (2,000
  resamples, seed 20261204). Slices with undefined n_eff (≤ 0 or NaN) in any arm of a comparison are excluded from that
  comparison; counts reported.

## Primary family (Holm over 6)

| # | Comparison | Prediction |
|---|---|---|
| P1 | NL / L, ASL T1, a = 1 | < 1 (LEVER: 0.73–0.78 with 68 training slices; H-AUG predicts a smaller loss with 238) |
| P2 | NL / L, ASL T1, a = 9 | ≈ 1 |
| P3 | CAP / L, ASL T1, a = 1 | ≥ 1 (keeps the augmentation at inference levels) |
| P4 | CAP / L, ASL T1, a = 9 | ≥ 1 |
| P5 | CAP / L, prostate T-CAP, a = 1 | > 1 |
| P6 | CAP / L, prostate T-CAP, a = 11 | > 1 (between 1 and NL's 1.14) |

## Decision rules (fixed now)

- **Adopt CAP as the method** if no primary among P3–P6 is a Holm-significant loss and at least one of P3–P4 (ASL) and
  one of P5–P6 (prostate) is a Holm-significant win (architecture rule: a gain on ASL and a second domain).
- **Adopt NL (drop the ladder)** only if P1 and P2 are not Holm-significant losses (the prostate gain is known).
- If both qualify, the one with the larger geometric-mean ratio over L across P1–P6's depths wins; otherwise keep L and
  report the ladder's effect as data-dependent, with T2 / T3 / T4 as mechanism evidence.
- An adopted change makes the method's ⚠ items in `docs/ABLATION_MAP_PATH_TO_PROPOSED_METHOD.md` due for re-run, and
  the PRO2 main table is re-run with the new arm under the PRO2 protocol (T-CAP scores every checkpoint for this).

## Secondary read-outs (descriptive, no Holm)

- T1 at every a; T-CAP and NL / L on prostate at a ∈ {1, 2, 3, 6, 9, 11}.
- T4: NL / L and CAP / L per test scan at every a. H-AUG / ladder range: under the coil shift (id 10) L ≥ CAP if C
  coil2's σ̂ exceeds the training σ̂ range (CAP's ladder only reaches the training slices' σ̂); σ̂ ranges reported.
- T2: NL / L and CAP / L at 2 exams. H-AUG predicts NL / L < 1 at a = 1 here (as on ASL), > 1 at 38 exams.
- T3: L(6000) / L(3000) and NL(3000) / L(6000). H-DIL predicts L(6000) closes at least half of the a = 11 gap.

## Compute and order

One GPU queue (`runs/ladder/queue_ladder.sh`), sequential, resumable; smoke tests first (50 iterations of CAP on ASL
and on prostate). Order: T1 (≈ 2 h), T-CAP (≈ 4 h), T4 (≈ 1.5 h), T2 (≈ 7 h), T3 (≈ 4 h). It runs before PRO2's
remaining a = 11 secondary outputs and the BM4D secondary queue (user, 2026-12-04: these tests first). Report:
`baselines/ladder_report.py` (dry run before scoring: every arm := L gives ratios of exactly 1) →
`docs/experiments/29_LADDER_NOISE_LADDER.md`.
