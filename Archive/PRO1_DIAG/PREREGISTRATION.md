# PRO1_DIAG: two diagnostics on prostate validation (2026-11-23)

Exploratory and descriptive: validation exams only, no test data, nothing here enters the PRO1 primary tests.
Committed before either diagnostic runs. Same scorer, slices and Amendment 5 exclusion as PRO1.

## D1: can ours close PER's gap at a = 1? (user: "verify whether ours can close the gap")
- **Background.** On validation, a = 1: PER 7.47 / 7.58 vs ours 6.87 / 6.99 (seeds 101 / 102). PER's training task
  is exactly ours (SUBM) restricted to m = 1 (one repetition in, mean of the other 11 as target). Ours draws
  p(m) proportional to m, so m = 1 gets 1/66 of the draws. Every model is still improving at 3000 iterations at a = 1.
- **Arm.** OURS_UNI_s101: ours with m drawn uniformly over 1..11 (m = 1: 1/11), otherwise identical (slab 2, aug,
  seed 101, 3000 iterations, the 38 training exams); `baselines/slab_ours_mdist.py --m-dist uniform` (imports
  `slab_ours.py` unchanged; the linear copy is verified bit-identical to `loss_subm`). Validation scoring of all six
  checkpoints with `prostate/pro1.py model`.
- **Read-out.** Validation n_eff per a at the last checkpoint, r = 0 and selected r, against OURS_s101, PER_s101.
- **Predictions.** If the gap is about how training is shared out: a = 1 rises toward PER (>= 7.3), with at most a
  small cost at mid / high a (a = 3, 6: within 3% of OURS_s101). If a = 1 does not move, the gap is capacity or the
  ladder bottom (sigma_min / 3 for ours vs sigma_min for PER), not weighting.
- **Not a recipe change.** Adoption would need ASL as well (architecture-change rule) and a new pre-registration.

## D2: where does DDM2 lose? (user: is stage III harmful on our data?)
- **Model.** DDM2_s101, stage III checkpoint 1000 (the validation pick at most a), all validation slices.
- **Variants.** stage1: the stage-I output of every repetition alone; avg4: the mean of 4 stage-III samples per
  repetition (k = 0 is the official seed, checked against the official scoring); official: one sample.
  `prostate/pro1_ddm2_diag.py`, scored with `ddm2_cur.score_post`.
- **Read-out.** Validation n_eff per a (r = 0 and selected r) for stage1, official, avg4; ours and PER as reference.
- **Interpretation, fixed in advance.**
  - stage1 > official: stage III makes things worse on this data (it adds error rather than removing it).
  - avg4 recovers a large part of the official -> stage1 gap: sampling variance is the cost; for an exact posterior,
    the mean of 4 samples has MSE = mean MSE + variance / 4.
  - avg4 close to official: the deficit is systematic (bias), as on ASL (sampling share 12-18% there).
- **No follow-up experiments on DDM2 (user):** the result is reported with a hypothesis, nothing more.

## Order
GPU, after the PRO1 test scoring (`runs/pro1/queue_gpu_diag.sh`, 09:00-18:00 window, one job at a time):
D1 training, D1 validation scoring, D2.
