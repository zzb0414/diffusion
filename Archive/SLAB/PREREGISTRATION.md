# SLAB: our recipes with slab context vs Rep2Rep-Shuffle (pre-registration, 2026-11-12)

## Why

R2R (`Archive/R2R/PREREGISTRATION.md`; results in WEEKEND_ITERATIONS.md, "RUN 2026-11-12 — R2R") gave a split
decision on 1104c:
- PER beats R2R-SHUF3D (as published) at a = 1: 1.054×.
- SHUF3D wins at a = 9: PER 0.956×.

Two things separate the recipes:
- **Training objective:** a wash. 2D SHUF + dial ties SUBM at a = 9.
- **Slab context:** SHUF3D / SHUF = 1.04–1.06 at a ≤ 5.

SLAB adds the same 5-slice slab to our two recipes. The user approved this on 2026-11-12 ("please take a try on
SUBM").

## Arms

New trainings use the R2R protocol:
- **Training data:** datasets 1 + 5 (subject A, coil1).
- **Network and budget:** U-Net 32/32, Adam 1e-3, batch 8, grad clip 1, 3000 iterations, MSE, checkpoints at
  1000, 2000 and 3000.
- **Seeds:** 101 and 102.
- **Slab:** z ± 2 slices of the same repetition group as channels (clamped at the edge), output slice z; this is
  `rep2rep.neighbours`.

| Arm | Training | Inference |
|---|---|---|
| SUBM3D (new) | SUBM: m ∝ m, input = subset mean, target = complementary mean; Tweedie / score, noise ladder p_raw 0.5, ladder bottom min σ̂ / 3 | Denoise the a-mean at σ̂/√a; dial r |
| PER3D (new) | PER: input = one repetition, target = leave-one-out mean; Tweedie / score, noise ladder p_raw 0.5, ladder bottom min σ̂ | Denoise each repetition, average; dial r |
| HYB3D (selection only) | — | Per a and fold, cross-fitted choice among PER3D and SUBM3D (and their checkpoint and r) |
| PER, SUBM, SHUF3D, SHUF3D + dial | Existing R2R runs and evaluations, unchanged | As in R2R |

Implementation: `baselines/slab_ours.py`.

Checks run before any training:
- `verify`: with slab 0, the losses equal `N2N_DSM.loss_subset(m_dist="linear")` and `loss_multireal` exactly
  (relative difference 0).
- `eval --check`: with slab 0, the evaluator reproduces the existing PER_s101 and SUBM_s101 evaluations exactly
  (relative difference 0).

## Evaluation

As R2R:
- **Scorer:** split-half n_eff in the signal region.
- **Test scans:** 1104c (id 6, primary) and 1110 (id 8, secondary).
- **Selection:** checkpoint and r cross-fitted over slice folds. R2R arms "as published" use r = 0.
- **Statistics:** mean log n_eff over seeds; geometric-mean ratio over slices; Wilcoxon; 90% bootstrap CI.

## Primary (Holm over 2)

- **P1:** PER3D / SHUF3D (as published), 1104c, a = 1. Do we beat their published method on single-repetition
  maps?
- **P2:** SUBM3D / SHUF3D + dial, 1104c, a = 9. With context and decoding equal, does our training objective beat
  theirs?

Predictions:
- **P1 > 1:** PER alone is already at 1.054, and the slab gained them 5%.
- **P2 ≈ 1 (open):** the 2D objectives tied.

## Secondary (descriptive, both scans, a ∈ {1, 2, 3, 5, 7, 9})

- PER3D / PER and SUBM3D / SUBM: the slab gain for our recipes.
- PER3D, SUBM3D and HYB3D each over SHUF3D (as published).
- HYB3D / SHUF3D + dial.

**Claim rule.** "Our recipe beats Rep2Rep-Shuffle" is stated only if both hold:
- P1 > 1 after Holm;
- HYB3D / SHUF3D (as published) has a 90% CI lower bound ≥ 1 at every a on 1104c.

Otherwise the result is reported as is.

## Not run here (proposals for beating their training; see `docs/COMPETITOR_REP2REP.md`)

- Precision-weighted targets: `loss_subset(m_weight="precision")`, already implemented.
- Dihedral augmentation: the `--aug` option.
- Mixing PER and SUB samples in one objective.
- A spatial noise-map channel.
- More training subjects.

## Safety

- New outputs only, in `runs/slab/`; every script refuses to overwrite.
- `baselines/slab_ours.py` and `baselines/slab_report.py` are new files; no existing code changes.
- One GPU job at a time.
