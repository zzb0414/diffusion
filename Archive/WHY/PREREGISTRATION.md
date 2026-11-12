# WHY: what Rep2Rep-Shuffle misses by design, and whether our design hits it (pre-registration, 2026-11-12)

## Motivation

The user asked (2026-11-12) for reasons rather than win maps: name what their method misses by construction, derive
what that predicts, and test whether our design addresses it. Their method:
- **Training:** a random input subset, complementary target, direct x0 output, the net told σ/√m.
- **Noise level:** σ from the wavelet MAD.
- **Inference:** denoise the R-mean, nothing else.
- **Budget:** fixed (10,000 epochs).

## Gaps and predictions

### G1. No deployment-time correction of a miscalibrated denoiser (ours: the dial)

A learned denoiser D is not the exact posterior mean. With finite data it is biased (over-smoothed).

For the estimate e(r) = D + r(y − D), with y the a-mean at noise variance v = σ²/a:
- **Mean squared error:** MSE(r) = (1 − r)²·B + r²·v + 2r(1 − r)·C, where B = E‖D − x‖² and
  C = E⟨D − x, y − x⟩.
- **Sign of C:** C ≥ 0 when D keeps residual noise; C ≈ 0 for a pure over-smoother.
- **Optimum:** r* = (B − C)/(B + v − 2C). For a pure over-smoother this is B/(B + v).
- When B is negligible against v, r* → 0.
- r* grows as v falls (larger a) and as the bias B grows (a worse or more over-smoothed model).
- A model that keeps residual noise (C > 0) wants a smaller r* than one that over-smooths.
- Their published inference fixes r = 0.

Predictions:
- **G1a:** r* is non-decreasing in a for every arm. Checked retrospectively on R2R / SLAB.
- **G1b (prospective):** the dial gain grows when the model is worse. Their objective (SHUF, 2D) is trained on 25%
  and 50% of the training slices. Gain at a = 9 on 1104c, per slice: n_eff(+dial) / n_eff(r = 0).
  - Predicted order: F25 > F100.
  - **T2:** the paired per-slice log-gain difference F25 − F100 > 0, Wilcoxon.

### G2. The noise level comes from the wavelet MAD (ours: σ̂ from the repetitions)

Measured before this pre-registration:
- MAD / σ̂ = 0.67–0.75 on every scan (single repetition and 9-mean).
- It under-reads our coloured noise by about 30%, but consistently: train coil 0.70–0.71, 1110 0.673, a 5% shift.

Prediction: on these data, conditioning on the MAD instead of σ̂ costs < 2%. **Not run.** It is reported as a
real but non-binding gap here. It binds where the noise label must be absolute, as in our noise ladder (it adds
noise to a known total level) and the split-half estimator.

### G3. The training levels do not match the deployment levels (ours: designed m-distribution plus a continuous ladder)

The paper's rule draws |s1| ~ Binomial(10, ½) conditioned to 1..9, so P(m = 1) = P(m = 9) = 0.0098 while
P(m = 5) = 0.247. A noise-conditioned net is reliable where it was trained, so performance at averaging depth a
should track the training mass near m = a.

The sign of log(P_X(a) / P_SHUF(a)) predicts the sign of log(X / SHUF):
- **Retrospective (SHUFC, the released-code rule):** predicted + at a = 1, 2, 3 (+2.22, +1.52, +0.82) and − at
  a = 5, 7, 9 (−0.59, −2.08, −4.02).
- **G3 (prospective), arm SHUFU:** their objective with m ~ U{1..9} (P = 0.111).
  - log(P_U / P_SHUF) = +2.43, +0.93, −0.05, −0.80, −0.05, +2.43 at a = 1, 2, 3, 5, 7, 9.
  - Predicted: SHUFU / SHUF > 1 at a = 1, 2, 9; < 1 at a = 5; no prediction at a = 3, 7.
  - **T1a:** a = 1, > 1. **T1b:** a = 5, < 1. Both as published (r = 0), 1104c.
  - a = 2 and 9 and 1110: secondary sign checks.

### G4. A fixed training budget without a ground-truth-free selector (ours: split-half n_eff, cross-fitted)

Prediction (retrospective): their deployable model is the last checkpoint at r = 0. It is worse than the
cross-fitted choice, and the gap is largest at high a, where over-smoothing grows with training. Reported per a.

## Primary tests (Holm over 3; one-sided direction pre-stated, two-sided Wilcoxon p reported)

- **T1a:** SHUFU / SHUF, a = 1, 1104c, > 1.
- **T1b:** SHUFU / SHUF, a = 5, 1104c, < 1.
- **T2:** dial gain F25 > F100 at a = 9, 1104c.

A test passes only if the direction is as predicted and Holm p < 0.05.

## Arms (2D, the R2R protocol: U-Net 32/32, 3000 iterations, MSE, direct output, seeds 101 and 102)

| Arm | Change from R2R-SHUF |
|---|---|
| SHUFU | m ~ U{1..9}, a uniformly random subset of that size → input; complement → target |
| SHUF_F50 | 50% of the training slices: a nested random subset of (dataset, slice) units, fixed permutation seed 20261112 |
| SHUF_F25 | 25% (a subset of F50) |

Code: `baselines/rep2rep_why.py`, a wrapper around `rep2rep.py` that changes no existing file. Report:
`baselines/why_report.py`. Outputs go to `runs/why/`.

## Safety

- New outputs only; every script refuses to overwrite.
- The queue starts only after the LEVER queue has finished.
- One GPU job at a time.
