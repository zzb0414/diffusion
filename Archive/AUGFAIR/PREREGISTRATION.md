# AUGFAIR: does our augmented training still beat theirs when theirs is augmented too? (pre-registration, 2026-11-13)

## Why

LEVER (WEEKEND_ITERATIONS.md, "RUN 2026-11-12 — LEVER") met its claim rule with AUG, SUBM3D plus dihedral
augmentation: 1.036 against SHUF3D + dial at a = 9 on 1104c. But only our arm was augmented. Augmentation is not
specific to our objective, so that comparison favours us. The user asked (2026-11-13) to keep comparisons fair.

## Arm

**SHUF3D_AUG:** `baselines/rep2rep.py train --pairing shuf --slab 2 --aug`, seeds 101 and 102.
- The augmentation is the same as LEVER AUG: one random in-plane dihedral transform (rot90 × k, optional flip) per
  slab and sample, drawn from a separate generator seeded with the run seed.
- The input and the target come from the same transformed slab.
- Everything else is SHUF3D as in R2R.

**Check (done before any run):** without `--aug`, a 20-iteration run matches the committed code to within GPU
run-to-run nondeterminism (max weight difference 3e-5, against 6e-5 between two runs of the same code). With
`--aug`, the weights differ by 2.5e-2. The random draws of the default path are unchanged by construction.

## Evaluation

As in LEVER:
- **Scorer and scans:** split-half n_eff, signal region; 1104c (id 6, primary) and 1110 (id 8, secondary).
- **Checkpoints:** 1000, 2000 and 3000.
- **Selection:** checkpoint and r cross-fitted over slice folds.
- **Statistics:** Wilcoxon; 90% bootstrap CI.

## Primary (Holm over 2)

- **F1: AUG / SHUF3D_AUG + dial, 1104c, a = 9.**
  - Prediction: a tie, ratio in 0.97–1.02.
  - Reason: unaugmented SUBM3D / SHUF3D + dial was 0.981, and augmentation should help both objectives by a
    similar amount.
- **F2: AUG / SHUF3D_AUG + dial, 1104c, a = 1.**
  - Prediction: > 1.
  - Reason: G3 (WHY) predicts our subset-size coverage and noise ladder win at low SNR whatever the data. This is
    the theory-backed claim.

## Secondary (descriptive, both scans, every a)

- AUG / SHUF3D_AUG + dial.
- SHUF3D_AUG / SHUF3D + dial: what augmentation gives their training.
- AUG / SUBM3D (from LEVER): what augmentation gives ours.

## Claim rules

- **"Our training beats theirs at low SNR":** F2 passes after Holm, and AUG / SHUF3D_AUG + dial at a = 1 on 1110
  is ≥ 1.
- **"Our training beats theirs":** F1 passes after Holm, the 90% CI upper bound is ≥ 1 at every a on 1104c, and
  the estimate at a = 9 on 1110 is ≥ 1 (the LEVER rule).
- **Otherwise:** under equal augmentation the training objectives tie. Our measured advantage over their method
  then comes from decoding (the dial), the ground-truth-free selector and low-SNR coverage, as stated in WHY.

## Safety

- Outputs go to `runs/augfair/` only, and every script refuses to overwrite.
- One GPU job at a time.
- The `rep2rep.py` change is additive; the default is unchanged (see the check above).
