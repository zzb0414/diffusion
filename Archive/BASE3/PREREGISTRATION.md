# BASE3: the main-table baselines under the current protocol (pre-registration, 2026-11-13)

## Why

The user nominated (2026-11-13) three headline baselines: BM3D, DDM2 and Rep2Rep-Shuffle + CDLNet.
- BASE / BASE-DDM2 ran with dataset-1 cross-validation on the old reconstruction.
- R2R / CDL2x2 run on the current protocol.

BASE3 puts all of them on one protocol and one harness (`baselines/base3.py`), rerunnable on the final dataset with
one command.

**Rule:** every baseline gets the best inputs we have (σ̂ from the repetitions; cross-fitted strength) and is
reported as published and with the dial.

## Protocol

**Data:**
- Learned methods train on ds1 + 1104a.
- Test: 1104c (id 6, primary) and 1110 (id 8, secondary).
- Excluded: 1102, 1103, 1104b.

**Scoring:**
- **Estimator:** split-half n_eff, signal region.
- **Splits:** every method on the same fixed subset of A/B splits per a ∈ {1, 2, 3, 5, 7, 9} (`_common.splits`):
  - all splits when there are ≤ 10 of them (a = 1, 9);
  - otherwise 10, drawn with seed 20261029 + a.
- The subset scorer reproduces `rep2rep.score_slice` exactly with all splits: worst relative difference 0.0
  (`base3.py check`).
- On a subset, plain averaging scores a only in expectation.

**Inputs:** methods see only the A half. Image methods act on the A-half mean, at noise σ̂/√a.

**Selection:**
- Strength parameter (BM3D/BM4D p), checkpoint and r cross-fitted over the 5 slice folds of the test scan, as in
  R2R.
- Per slice: the mean log n_eff over seeds.
- Ratio: geometric mean over slices; Wilcoxon; 90% bootstrap CI.

## Methods

| Method | Variant | As published | + dial |
|---|---|---|---|
| Plain averaging | — | r = 1 | — |
| **BM4D** (primary classical; the 5-slice slab matches the context our model sees) | bm4d 4.2.5 on the A-mean slab, Re/Im separately, σ_psd = p·σ̂/√a, p ∈ {0.5, 0.75, 1, 1.5}, centre slice | r = 0 | r cross-fitted |
| BM3D (secondary classical) | bm3d 4.0.3 on the centre slice; same σ and p grid | r = 0 | r cross-fitted |
| **DDM2** | Retrained on the current split. Stage I: classic N2N per repetition (blind 2D U-Net, ds1 + 1104a, same budget). Stage II: residual std. Stage III: diffusion model on the stage-I outputs, reverse-sampled from the matched level (BASE-DDM2 settings), 2 seeds | sampled, r = 0, last checkpoint | r and checkpoint cross-fitted |
| **Rep2Rep-Shuffle + CDLNet** | CDL_SHUF from CDL2x2 (scalar σ̂). If the noise-map run (NMAP, separate pre-registration) exists, the better of scalar / map per a by cross-fitting | last checkpoint, r = 0 | checkpoint and r cross-fitted |
| **Ours** | LEVER AUG (SUBM3D + dihedral augmentation): selector + dial | — | — |

**Reference rows (not tested):**
- SUBM3D: ours without augmentation.
- SHUF3D_AUG: their training in our U-Net, augmented.

## Primary tests (Holm over 6)

Ours / baseline (+dial; the strongest version of each baseline) on 1104c, at a = 1 and at a = 9, for each of:
BM4D, DDM2, Rep2Rep-Shuffle + CDLNet.

Predictions:
- **Ours > 1 against BM4D and Rep2Rep-Shuffle + CDLNet at both depths.**
- **Against DDM2, open at a = 1.** BASE-DDM2 lost to DDM2 at a = 1 on datasets 2–3 and tied on dataset 1.
- **Against DDM2, > 1 at a = 9.**

## Secondary (descriptive)

- Absolute n_eff for every method: both scans, every a, as published and + dial.
- BM3D vs BM4D.
- The dial's gain for each baseline.

## Phases

- **A (CPU, now):** BM3D, BM4D, using 12 worker processes alongside the CDL2x2 GPU queue.
- **B (GPU, after CDL2x2 and NMAP, one job at a time):**
  - rescore the learned rows (AUG, SUBM3D, SHUF3D_AUG, CDL_SHUF, NMAP) on the subset (`base3.py model`);
  - retrain and score DDM2 on the current split.
- **C:** report (`baselines/base3_report.py`, written before phase B results exist).

## Safety

- Outputs go to `runs/base3/` only, and every script refuses to overwrite.
- No existing file is changed.
- The user's `runs/base/` is untouched.

## Amendment 1 (2026-11-19): DDM2 bug fix and rerun

- **Bug.** `baselines/ddm2.py: stage12` called the blind stage-I model at sigma = 1.0. In `ddm2_cur.py`, stage I is trained with the score parametrisation (x0 = y + sigma^2 * net(y)) at each slice's sigma_y, so the output scale was wrong by a factor of about 100.
  - The stage-II sigma_m then landed far above the stage-III ladder (about 8 on ASL instead of about 0.14).
  - Stage III was trained on amplified noise and learned the identity: its loss stayed flat at sigma_ref^2.
  - The older BASE-DDM2 used param "direct" and is not affected.
- **Fix** (commit be37213): stage I is called at the slice's sigma_hat. With that, sigma_m is 0.13-0.16 on ds6 against sigma_hat 0.13-0.14.
- **Rerun.**
  - Stage I checkpoints are reused, since stage I training never calls stage12.
  - Stage III is retrained for seeds 101 and 102, and the evaluations are redone at iterations 1000, 2000 and 3000 on datasets 6 and 8.
  - Everything else is unchanged: settings, splits, seeds, the DDM2 rows of the primary tests (Holm over 6) and the report.
- **The invalid DDM2 results are removed** (user, 2026-11-19), and the report is regenerated.

## Amendment 2 (2026-11-23, after the BASE3 test was read): DDM2 aligned with the official implementation
- Same reason and code as PRO1 Amendment 6 (`baselines/ddm2_off.py`; audit in docs/experiments/27).
- DDM2OFF_s101 and s102 use the existing stage I (`runs/ddm2cur/s<seed>/stage1`, it 2000) and are trained on
  datasets 1 + 5.
- Scored at checkpoints 1000, 2000 and 3000 on datasets 6 and 8 (`ddm2_off.py asl`).
- Selection is cross-fitted as before.
- The DDM2 rows of the primary tests (Holm over 6) use DDM2OFF. The earlier DDM2 results are kept as the "simplified
  DDM2 variant", descriptive only.

## Amendment 3 (2026-11-25, after the BASE3 test was read; before any score of the new runs): DDM2 as published
- Same reason, code and decision as PRO1 Amendment 9 (`baselines/ddm2_faithful.py`). DDM2OFF (Amendment 2) is
  superseded: its stage I is not the official one and leaks the repetition's own noise. Its results stay in the
  record, descriptive only.
- **Runs.** `runs/base3/DDM2F_nb_s101` (DDM2 as published) and `runs/base3/DDM2F_bs_s101` (our single-image
  adaptation). Seed 101, trained on datasets 1 + 5 (80 × 80; attention at 10 × 10).
- **Gate.** As PRO1 Amendment 9, on training dataset 1 (ASL has no validation set; the test datasets stay untouched
  until scoring). The stage-I leak must be ≤ 0.05.
- **Scoring.** Datasets 6 and 8. `nb` at a = 9, `bs` at a = 1. Dial r cross-fitted over the folds as before (no
  checkpoint choice: final checkpoints).
- **Primary tests (Holm over 6), DDM2 rows.**
  - Ours / DDM2 + dial on 1104c at a = 9 uses `nb`.
  - At a = 1 it uses `bs`, labelled "DDM2, our single-image adaptation".
  - The other rows are unchanged.
- **Prediction.** Ours stays above both.

## Amendment 4 (2026-11-26, before any ASL DDM2F training or score): larger blind spot for the single-image adaptation
- Same reason and change as PRO1 Amendment 10. On ASL dataset 1, the best linear predictor of a pixel's own noise
  keeps 0.070 of it with a 5 × 5 block and 0.022 with 9 × 9.
- `bs` therefore uses R = 4 (run `runs/base3/DDM2F_bs4_s101`). The R = 2 ASL run was never trained.
- The gate is checked right after stage I. The R = 6 fallback is as in PRO1 Amendment 10; everything else is as in
  Amendment 3.
