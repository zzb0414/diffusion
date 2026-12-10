# PRO3: prostate DWI at the final recipe — capped ladder, 6,000 iterations (pre-registration)

Written and approved by the user 2026-12-07 (scope list reviewed: reduced learning curve, checkpoints scored every
1,000 iterations, DDM2 as published). Binding from this commit; no PRO3 training has started.

## Why
LADDER adopted the capped ladder (doc 29) and PRO2 Amendment 4 re-ran the main table with it (all six primaries win).
Two things remain inconsistent with the final recipe: (1) the ablations still use the uncapped ladder as their
reference, (2) every prostate model was trained for 3,000 iterations although the models are still improving there
(capped runs: it2500 = 0.94 / 0.97 of it3000 at a = 1 / 11, constant learning rate; LADDER T3: +6–9% at 6,000). The user
set the final budget to 6,000 iterations for every learned method (2026-12-07). No new prostate data will come, so PRO3
is the final prostate result; PRO2 (3,000 iterations) stays as the record and supplies the budget-sensitivity note.

## Fixed from PRO2 (unchanged)
Data, training set (38 exams), the 24-exam pool and its 4 folds (`runs/pro2/folds.json`), selection rule (per fold,
checkpoint × dial r maximizing mean log n_eff over the 18 other pool exams), pooled undefined-n_eff exclusion, unit =
exam, ratios, two-sided Wilcoxon, 90% bootstrap CI, verdict rule, TOST bounds 0.95–1.05, Holm families, walk decoder
and secondary metrics (Amendments 2–3).

## What changes
- **Method:** ours = SUBM3D with the capped ladder (`slab_ours.py --mode subm --slab 2 --aug --ladder-cap`).
- **Budget:** 6,000 iterations for every trained model, checkpoints saved every 500, **scored every 1,000** (1000 …
  6000, val + test groups = the 24 pool exams); selection over these 6 checkpoints × r.
- **Ablations** are one-factor changes from the capped ours (each keeps `--ladder-cap` unless the factor is the ladder).

## Methods and runs (seeds 101 and 102 each; `runs/pro3/`)
| Run | Role | Flags beyond ours | |
|---|---|---|---|
| OURS | method | — | train |
| CDL_SHUF | primary competitor (Rep2Rep-Shuffle + CDLNet) | `cdlnet.py --train shuf --slab 2` (its own recipe), 6,000 iterations | train |
| PER | descriptive (denoise each repetition) | `--mode per --p-raw 1`: PER's inputs are single repetitions at σ̂, so the cap at σ̂ means no added noise; `--p-raw 1` is exactly that | train |
| OURS_PD | ablation: direct regressor | `--param direct` | train |
| OURS_PR | ablation: residual without σ² | `--param residual` | train |
| OURS_TK1 | ablation: one-repetition target (equivalence) | `--target-k 1` | train |
| OURS_NL | ablation: no ladder | `--p-raw 1` (no `--ladder-cap`: no added noise either way) | train |
| OURS_FULL | ablation: full (uncapped) ladder to 0.4 | no `--ladder-cap` = LADDER T3 runs `runs/ladder/T3_L_s101/s102` (6,000 iterations, same flags) | score only |
| OURS_UNI | descriptive: uniform m | `slab_ours_mdist.py --m-dist uniform` | train |
| OURS_LC05 | learning curve, reduced: 5 training exams | `--datasets` = PRO2's 5-exam set (`runs/pro2/train_ids_lc05.txt`) | train |
| OURS_ANC / OURS_ODE | ablation / descriptive: walk decoding | ours' fold checkpoint, η = 1 (both seeds) / η = 0 (s101) | decode only |

**Reused, unchanged:** BM4D (no training; existing outputs and p grid), DDM2 as published at a = 11 and our a = 1
adaptation (official budgets, user 2026-11-25 and 2026-12-07; final checkpoints, dial r selected per fold), plain
averaging. Their scores are PRO1's.

## Read-out
- **Primary (Holm over 6):** ours / BM4D (BM4D slices), ours / Rep2Rep-Shuffle + CDLNet, ours / DDM2, each + dial at
  a = 1 and 11. Prediction: all six win (PRO2 Amendment 4: 1.20–4.02×); the gap to CDLNet may shrink if CDLNet gains
  more from the longer budget.
- **Ablations (Holm over 12):** ours / PD, PR, ANC, NL, FULL at a = 1 and 11 (directional, "ours better" except NL and
  FULL: two-sided, no direction predicted for NL at a = 11, where PRO2 had NL ahead); TK1 as equivalence at a = 1 and 11.
- **Descriptive:** ours / PER, UNI, ODE; ours / LC05 at a = 1, 3, 11 (learning curve, reduced: if LC05 is more than 5%
  below ours at any of these a, the 10- and 20-exam arms become a candidate for a later decision by the user);
  budget sensitivity: every learned method's selected n_eff at 6,000 vs its PRO2 value at 3,000, and each PRO3 run's
  it5000 → it6000 change (reported; > 3% at it6000 is stated as "not converged").
- **Secondary metrics:** as PRO2 (Amendments 2–3) for every retrained method at a ∈ {1, 6} and ours at 11; REF and AVG
  reused. BM4D and DDM2 outputs are reused if their per-fold selected configuration equals PRO2's; otherwise recomputed
  (BM4D on CPU at night, user rule).

## Compute and order
One GPU queue (`runs/pro3/queue_pro3.sh`), one job at a time, resumable: smoke tests (50 iterations of each new flag
combination on prostate), the 20 trainings (≈ 45 h) each followed by scoring at 1000 … 6000 on val + test, scoring of
the T3 runs, then selection, walks, secondary outputs. Report: `prostate/pro3.py report` → doc 30. Dry run before
scoring: with every PRO3 name mapped to its PRO2 counterpart (OURS → PRO2's capped runs, FULL → PRO2's ours) and
PRO2's checkpoint grid, the PRO3 report reproduces PRO2 Amendment 4's primary estimates exactly and FULL / ours equals
the inverse of the capped / uncapped ratio.

## Code
`baselines/slab_ours.py`: `--ladder-cap` now goes through `LOSS["subm"]` (so `slab_ours_mdist.py` can supply uniform m)
and is refused for `--mode per`; default, capped and PER training are bit-identical to the previous file (CPU, 10
iterations, every weight). `baselines/slab_ours_mdist.py`: the uniform / linear loss accepts `ladder_cap` (linear +
cap equals `loss_subm(ladder_cap=True)` exactly). `prostate/pro3.py`: the PRO2 protocol code with PRO3 paths, names
and checkpoint grid.

## Amendment 1 (2026-12-10): learning curve extended to 10 and 20 training exams

**Why.** The reduced learning curve met its pre-registered trigger: ours / LC05 = 1.047, 1.056, 1.056 at a = 1, 3, 11
(more than 5% at a = 3 and 11; doc 30). The user decided on 2026-12-10 to run the 10- and 20-exam arms. Written and
committed before these runs start; the main PRO3 results (doc 30) are final and are not re-scored.

**Runs (`runs/pro3/`, queue `runs/pro3/queue_pro3_lc.sh`).** OURS_LC10 and OURS_LC20, seeds 101 and 102: ours'
flags exactly (`slab_ours.py --mode subm --slab 2 --aug --ladder-cap`, 6,000 iterations); `--datasets` = PRO2's nested
sets `runs/pro2/train_ids_lc10.txt` / `train_ids_lc20.txt` (5 ⊂ 10 ⊂ 20 ⊂ 38, PRO2's fixed order). Scored at 1000 …
6000 on val + test (the 24 pool exams), selection per fold exactly as PRO3 (checkpoint × dial r).

**Read-out (descriptive, no Holm family).**
- ours / LC_n at a = 1, 3, 11 for n = 5 (existing), 10, 20: geometric mean over exams, 90% bootstrap CI, exams favouring
  ours, Wilcoxon p, as for LC05; absolute n_eff of each arm at every a.
- **"Enough data" statement:** the smallest n in {5, 10, 20} with ours / LC_n ≤ 1.02 at all three a (within 2% of the
  38-exam model). If none qualifies, the article states that the curve has not flattened by 20 exams.
- The it5000 → it6000 change of each run (> 3% stated as "not converged"), as in PRO3.
- Caveat stated with the result: every arm trains for the same 6,000 iterations, so smaller sets see each exam more
  often; the curve is "data at equal compute".
