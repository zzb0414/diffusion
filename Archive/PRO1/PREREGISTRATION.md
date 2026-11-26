# PRO1: ours vs the main-table baselines on fastMRI prostate DWI (pre-registration)

Drafted 2026-11-18; decisions approved by the user 2026-11-18 (split, b = 1000 only, phase processing, BM4D on a
few slices overnight, smoke tests first). Smoke tests passed 2026-11-18 (below). Binding from this commit on;
nothing below has been run on the full data.

## Why
BASE3 established the main table on ASL (two subjects, one test scan). The article and the architecture-change rule
need a second domain: public data, many subjects, an exam-level test. PRO1 replicates BASE3 on fastMRI prostate DWI
with the same methods, scorer and tests.

## Data (fixed; `E:\data\python\diffusion\prostate\dataset\`, PQC 2026-11-18)
- **b = 1000 only** (user). Unit: one exam × one diffusion direction ("scan", ids "P<exam><x|y|z>"): N = 12 averages,
  complex, per-average low-res phase removed (σ = 4 px; user: start simple), authors' flip and 100×100 crop, then
  centre crop to **96×96** at load (U-Net needs multiples of 8; every method alike). Scans have 28–35 slices.
- Split (`dataset/split.json`, seed 20261118; user: 12 validation / 12 test): training = the 38 training-only exams
  (114 scans, 3459 slices); validation (selection only) 005 007 008 014 021 039 046 047 048 049 061 069; test 016 018
  023 024 026 032 038 052 053 065 068 073.

## Scoring
- `base3.score` (split-half n_eff, signal region), N = 12, a ∈ {1, 2, 3, 6, 9, 11}, 12 fixed splits per a
  (`_common.splits(a, 12, 12)`; all 12 for a = 1 and 11). Inputs: the A half only; image methods act on the A-half
  mean at σ̂/√a. Driver: `prostate/pro1.py` (per-slice checkpoints).
- **Selection on the validation exams** (replaces ASL's slice-fold cross-fitting): per method and per a, the
  configuration (checkpoint for learned methods, p for BM4D, seed kept separate) and dial r maximizing the mean
  log n_eff over the validation slices; then frozen and applied to test. "As published" versions use r = 0 and the
  last checkpoint, without selection.
- **Statistical unit: the test exam.** Per exam: geometric mean of n_eff over its scored slices (all directions).
  Ratio ours / baseline: geometric mean over the 12 exams; Wilcoxon signed-rank over exams (two-sided); 90% bootstrap
  CI resampling exams. Slice-level numbers descriptive only.

## Methods (as BASE3; budgets unchanged: 3000 iterations, checkpoints every 500, seeds 101 and 102)
| Method | Version |
|---|---|
| Plain averaging | r = 1 |
| **BM4D** (+ dial) | bm4d 4.2.5, 5-slice slab of the A-mean, Re/Im separately, σ_psd = p·σ̂/√a, p ∈ {0.5, 0.75, 1, 1.5}, single-threaded workers |
| **DDM2** (+ dial) | `ddm2_cur.py` stage I (2000 it used) + stage III, retrained on the training exams |
| **Rep2Rep-Shuffle + CDLNet** (+ dial) | `cdlnet.py --train shuf --slab 2` (CDL_SHUF, scalar σ̂), retrained |
| **Ours** | LEVER AUG: `slab_ours.py --mode subm --slab 2 --aug`, selector + dial, retrained |
Training data stay in CPU memory (`--data-on-cpu`; the 3.3 GB set does not fit next to the model on the 8 GB GPU);
the default path of every script is unchanged (verified bit-identical).

## Scored slices
- **Learned methods and plain averaging:** every slice of every validation and test scan.
- **BM4D comparison** (CPU ≈ 56 min per slice for all 4 p; user: a few slices, overnight): 1 central slice per scan
  (`--central 1`) for validation (36 slices) and test (36 slices: 3 per exam). The BM4D primary tests compare every
  method on exactly these test slices. **Re-picking (user):** if the BM4D comparison is uninformative (e.g. CI
  covering both a clear win and a clear loss), more central slices may be added (`--central 3`, then 5) on later
  nights; BM4D is not learned, so re-picking cannot leak training; every method is rescored on the same slices and
  every slice set used is reported.
- Overnight window for BM4D: 20:00–07:00 (`--window`), never alongside a GPU job.

## Primary tests (Holm over 6)
Ours / baseline (+ dial) on the 12 test exams at a = 1 and a = 11, for BM4D (on the BM4D slices), DDM2 and
Rep2Rep-Shuffle + CDLNet (on all slices). Predictions (from BASE3): ours > 1 against all three at a = 1; against BM4D
at a = 11 small or a tie (ASL 1.03, tie); against Rep2Rep-Shuffle + CDLNet and DDM2 at a = 11 > 1.

## Secondary (descriptive)
- Absolute n_eff for every method and a; as published and + dial.
- Learning curve (ours, seed 101): training on 5, 10, 20, 38 exams (nested seeded subsets, `prostate_ids(n_exams=)`),
  selection and test as above.
- Per-direction and per-exam spread; gain vs SNR per average.

## Order
1. GPU (one job at a time): ours s101, s102; CDL_SHUF s101, s102; DDM2 s101, s102; scoring on validation (all
   checkpoints), then test (selected only); learning curve.
2. CPU, nights only, GPU idle: BM4D validation then test (central 1).
3. Report script written and dry-run before test results are read.

## Smoke tests (2026-11-18, `runs/pro1_smoke/`)
Data (b = 1000, 96×96, finite), split disjoint 38/12/12, scorer exact (identity decoder n_eff = 1 and 11 over all
splits), ours 100 it (0.9 s/it), CDL_SHUF 50 it (0.36 s/it), DDM2 stage I + III 50 it each + scoring 2 validation
slices, one model slice scored in 0.5 s, BM4D one slice one p 14.1 min. ASL unchanged: `base3.py check`,
`slab_ours.py verify`, `cdlnet.py verify` exact; ASL split subset identical.

## Safety
Outputs only under `runs/pro1/`; scripts refuse to overwrite; library changes additive with defaults verified
bit-identical; code a running job reads is not changed.

## Amendment 1 (2026-11-19, before any test result was read)
- **BM4D grid extended to p ∈ {0.5, 0.75, 1, 1.5, 2, 3}** (user approved). On validation (central 1), p = 1.5 (the grid
  maximum) was best at every a, and at a = 1 n_eff was still rising steeply (p 1: 3.9, p 1.5: 5.0), so the original
  grid could underrate BM4D. p 2 and 3 are run on the same validation and test slices (`--p 2 3`, outputs
  `BM4D_c1_val_p23`, `BM4D_c1_test_p23`); selection on validation uses all six. A fairness fix in BM4D's favour;
  test BM4D slices were run but not read.
- **Compute schedule (user):** CPU jobs 18:00–09:00, GPU jobs 09:00–18:00. A job starts only if it fits its window,
  and never overlaps the other kind (`gpu.busy` / `cpu.busy` markers; `runs/pro1/queue_gpu.sh`, `queue_cpu.sh`).
- Descriptive visual review (user): `prostate/review_figs.py`, validation exams only, provisional settings.

## Amendment 2 (2026-11-19, before any test result was read): what the dial r does (showcase)
User framing: the dial x̂ = x̂₀ + r (A-mean − x̂₀) is a generic tool any method can use, and r = 0 means no re-blend.
The finding is which r each method selects across averaging depth a. This is a showcase, not an ablation.
- **Added method: PER** (per-repetition denoising, then averaging): `slab_ours.py train --mode per --slab 2 --aug`,
  seeds 101 and 102, same budget, checkpoints and training exams as ours. Scored by a separate driver
  (`prostate/pro1_per.py`, so `pro1.py` is untouched while queues run): denoise each A-half average at σ̂, average,
  dial, with `ddm2_cur.score_post` arithmetic (same splits, masks and references as base3.score). Selection as
  for the other learned methods (checkpoint and r on validation).
- **Read-outs (descriptive, test exams):**
  - n_eff(r) curves at a ∈ {1, 3, 11} for ours, PER, BM4D, CDLNet and DDM2;
  - selected r*(a) per method (validation), with the test n_eff at r = 0 and at r*(a).
- **Predictions:**
  - ours: r*(a) ≈ 0 at every a (curve flat or falling in r);
  - PER: r*(a) rising with a, n_eff at r = 0 falling well below r*(a) at high a;
  - BM4D and CDLNet: rising r*(a) (validation, provisional: 0 → 0.25 and 0 → 0.17);
  - DDM2: no prediction beyond ASL (best r = 1 there).
- **Secondary test (exam unit, as the primary tests; not in the Holm family):** ours / PER at selected r, a = 1 and
  11, Wilcoxon over the 12 test exams.
- **Order:** after the PRO1 primary GPU work (GPU window 09:00–18:00); PER scoring code smoke-tested first (r = 1
  must give n_eff = a over all splits).

## Amendment 3 (2026-11-19, before any DDM2 result entered selection or test): DDM2 bug fix

The bug and the fix are as in BASE3 Amendment 1 (commit be37213): stage I is called at the slice's sigma_hat instead of 1.0. On P014x slice 15, std(y - Phi_I) was 11.5 before the fix, against 0.056 after it (sigma_hat 0.070).
- Stage I checkpoints are reused.
- DDM2_s101 stage III is retrained and DDM2_s102 stage III is trained with the fix.
- All DDM2 validation scoring runs after the fix.
- The invalid DDM2 review outputs and figures are removed (user, 2026-11-19).
- The ASL rerun goes first, at the user's request.
- Nothing else changes.

## Amendment 4 (2026-11-20, before any BM4D test result was read): BM4D p = 4
- **BM4D grid extended with p = 4** (user approved). With p 2 and 3 on validation, the best p is interior for a >= 2
  (p 2 at a = 2-3, p 1.5 at a >= 6), but at a = 1 it is still the grid maximum (dial-best geometric-mean n_eff:
  p 2 5.53, p 3 5.79). p 4 is run on the same validation and test slices (`--p 4`, outputs `BM4D_c1_val_p4`,
  `BM4D_c1_test_p4`); selection on validation uses all seven strengths, at every a. Another fairness fix in BM4D's favour.
- The first p 2/3 validation run was invalid (worker processes ignored `--p` and recomputed the default grid,
  bit-identical to `BM4D_c1_val`); it was deleted and rerun after the fix (commit 0044b6d).

## Amendment 5 (2026-11-23, after validation selection, before any test result was read): undefined n_eff
- **Why it occurs.** Per slice, n_eff = sigma^2 / (MSE - sigma^2/(N - a)), where MSE (output vs the mean of the other
  N - a repetitions) is averaged over the splits. When the reference carries most of the measured error, the
  subtracted reference noise can exceed the MSE by chance, making the denominator <= 0 and n_eff undefined (the scorer
  writes inf). This is an estimator-noise effect, not a method failure. It is most likely near the corners of the a
  range: at large a, where the reference is a mean of few repetitions (here a = 9, reference of 3) and the output is
  already close to the truth. On validation, 10 of 1101 slices at a = 9 are undefined for at least one
  method/checkpoint/r, none at the other a.
- **Rule (user).** For each group (validation, test) and each a, a slice is excluded for **every** method if its
  n_eff is undefined for any scored candidate (any method, seed, checkpoint or p, and r). The comparison set is the
  same for all methods; BM4D comparisons use its central slices minus the excluded ones. The number of excluded
  slices per a (and per exam on test) is reported with every table, and the explanation above is disclosed.
- **Effect on selection.** With the rule, the a = 9 choices are checkpoint 3000 (ours, CDLNet, PER, DDM2 s102) and
  1000 (DDM2 s101), instead of 500 picked through an inf; other a are unchanged. The test models being scored
  (`runs/pro1/queue_gpu_test.sh`) are the same under either handling.

## Amendment 6 (2026-11-23, after the PRO1 test was read): DDM2 aligned with the official implementation
- **Why.** At the user's request, an audit (docs/experiments/27, 2026-11-23) compared our DDM2 (`ddm2_cur.py`) with
  the official code (github.com/StanfordMIMI/DDM2) and the paper. Stage III was not aligned. Ours trained on the
  stage-I output as target, with Gaussian noise. The official stage III regresses onto the noisy observation, and
  its input is the stage-I estimate plus the spatially shuffled stage-I residual. The sampler was also simplified.
  The change is made for correctness, not because of the test results; the user decided it is crucial.
- **Aligned DDM2** (`baselines/ddm2_off.py`, written from the paper and the code; the code has no licence, so nothing
  was copied):
  - Settings as official: per-volume max normalisation; stage-II matched state (the closest-t rule); VP schedule
    rev_warmup70 with T = 1000; one t per batch; centred, shuffled residual noise with the mean calibration;
    x0 output; loss MSE to the noisy X; sampler from the matched state with 4-flip averaging, clipping and
    posterior steps.
  - Checked numerically against the official modules of a local clone (`ddm2_off.py verify`): the schedule,
    training input and target, sampler (t_m = 1, 2, 37, 260) and stage-II rule are identical.
  - Deviations, all documented:
    - stage I as before (per-repetition N2N, the same checkpoints `runs/pro1/DDM2_s<seed>/stage1`, it 2000);
    - complex data are scaled only, with no 2t − 1 shift;
    - the protocol budget (3000 iterations, Adam 1e-3, 8 slices × 12 repetitions per batch as 2 accumulated halves,
      the U-Net 32/32 of every method).
- **Runs.** DDM2OFF_s101 and s102, on the 38 training exams.
- **Selection.** The rule of `pro1_select.py`: per seed and a, checkpoint (500–3000) and r, on validation.
  - Scored on every 3rd slice of each validation scan, not every slice. This is a compute limit: the official
    sampler takes about 5 s per slice, against about 1.3 s before.
  - Amendment 5 applies: exclusions from `selection.json` plus any undefined DDM2OFF slice.
  - Code `prostate/pro1_select_ddm2off.py`; outputs `selection_ddm2off.json`.
- **Test.** Every test slice, for the selected checkpoints and the last one.
- **Primary tests.** The DDM2 rows of the Holm family (ours / DDM2 + dial, a = 1 and 11) use DDM2OFF. The earlier
  DDM2 results stay in the record as "simplified DDM2 variant", descriptive only.
- **Prediction.** DDM2OFF scores above the simplified variant, and ours stays above DDM2OFF at a = 1 and 11.

## Amendment 7 (2026-11-24, before any DDM2OFF test score was read): ties at r = 1
- **Why.** In `selection_ddm2off.json`, both seeds select checkpoint 500 with r = 1 at a = 9 and 11. At r = 1 the
  output is x̂₀ + 1·(A-mean − x̂₀) = the plain average, whatever the checkpoint, so every checkpoint ties and the
  selection rule's tie order (first checkpoint listed) picked 500. On validation, the r = 1 scores of checkpoints 500
  and 3000 agree on every slice to 1.1e-15 (relative). Scoring checkpoint 500 on test (about 5 h per seed) would add
  no information.
- **Rule.** A selected (checkpoint, r = 1) is scored on test with the last checkpoint (3000) at r = 1, which is
  identical by construction. Test checkpoints are therefore the selected ones with r < 1, plus 3000:
  s101 {2500, 3000}, s102 {1000, 3000} (`runs/pro1/ddm2off_test_iters_a7_s<seed>.txt`). `selection_ddm2off.json`
  is unchanged; the report applies this mapping.
- The partial test scoring of s101 checkpoint 500 (started 2026-11-24 08:23) is stopped and not used; no score was read.

## Amendment 8 (2026-11-24, exploratory, before training): DDM2 with the official training budget
- **Why.** The aligned DDM2 (Amendment 6) was trained with the shared protocol budget (3000 iterations). The user
  asked where DDM2's limit is when trained with its own published budget, as a sensitivity analysis of the
  "same budget" fairness rule.
- **What changes (only stage III's optimisation).** Official `config/hardi_150.json`: 100 000 iterations, batch 32
  images (random slice-repetition pairs), Adam lr 1e-4, no gradient clipping, no EMA, checkpoints every 10 000.
  Unchanged: the network (U-Net 32/32 of every method; the official network is about 3.5× larger, a possible
  second run decided after this one), stage I (`runs/pro1/DDM2_s101`, 2000 iterations; official 10 000), stage II,
  the sampler and the scoring. One seed (101). Code `baselines/ddm2_off_full.py`; run `runs/pro1/DDM2FULL_s101`.
- **Selection.** Validation, every 3rd slice (as Amendment 6), checkpoints 20k, 50k, 100k; checkpoint and dial r per
  a by `prostate/pro1_select_ddm2full.py` (rule of Amendment 6, ties at r = 1 as Amendment 7).
- **Test.** All test slices for the selected checkpoints with r < 1, plus 100k.
- **Status.** Exploratory: not in the Holm family, which keeps DDM2OFF (budget-matched). Reported descriptively as
  ours / DDM2-full-budget (+ dial) per a: exam-level geometric mean, exams favouring ours, 90% bootstrap CI.
- **Prediction.** The longer budget raises DDM2's published n_eff above DDM2OFF's, and ours (3000 iterations) stays
  above DDM2-full-budget + dial at a = 1 and 11.

## Amendment 9 (2026-11-25, after the PRO1 test was read; before any score of the new runs): DDM2 as published
- **Why.** A behavioural review (user request; `baselines/ddm2_review_figs.py`, `baselines/ddm2_leak_check.py`)
  found that the stage I of Amendments 6–8 (blind per-repetition N2N) keeps about 26% of the repetition's own noise.
  The official stage I predicts a volume from its neighbouring volumes and keeps none. The official stage III
  regresses onto the noisy repetition, so it learns to copy the leaked noise back: the share of a repetition's own
  noise in DDM2's output is about 0.3 at 3k iterations and about 1.0 at 100k. Validation n_eff at a = 1 without the
  dial falls with training (1.78 at 500 iterations, 1.31 at 3k, 0.30 at 100k). DDM2OFF and DDM2FULL (Amendments 6–8)
  are therefore superseded. Their results stay in the record, descriptive only, labelled "DDM2 with a non-official
  stage I". Amendment 8 was stopped during validation and has no test score.
- **Decision (user, 2026-11-25).** DDM2 is run as published, scored at the full depth of each dataset only. DDM2's
  stage I needs neighbouring repetitions, so it is limited when a is small. Tuning a published model for small a is
  not this study's task. To support that statement, our own adaptation is scored at a = 1 only.
- **DDM2 as published (`nb`), `baselines/ddm2_faithful.py`.** Everything is official, except the adaptations listed
  in the file header:
  - **Stage I** predicts repetition j from its two neighbours j − 1 and j + 1, cyclic (official `data/mri_dataset.py`,
    padding 3 → one neighbour each side).
    - Training: 10k iterations, batch 32, Adam 1e-4, CosineAnnealingLR(T_max 100k, eta_min 1e-6), MSE, random
      flips.
    - Evaluation: the neighbours are taken within the input half only.
  - **Stage II** is unchanged (verified identical to the official code).
  - **Stage III:** 100k iterations, batch 32, Adam 1e-4, no clipping, no EMA. Stage I is applied on the fly to the
    flipped condition. Training input verified identical to the official one.
  - **Sampler:** the official one, final checkpoints (no checkpoint selection).
  - **Networks:** SR3's U-Net, vendored (`third_party/sr3`, Apache-2.0) with two marked changes. Verified equal to
    DDM2's own network (version v1) in both stages.
    - Settings: inner 32, multipliers 1 2 4 8 8, 2 residual blocks, GroupNorm 32.
    - Attention at 1/8 of the image size (12 at 96 × 96; official 16 at 128) and in the middle block.
    - About 24.4 M parameters.
  - **Adaptations:** complex data are scaled only (no shift); 2 input/output channels (re, im).
  - **Scored at a = 11.** Each repetition of the 11-repetition input half gets one sample; the estimate is their
    mean. Run `runs/pro1/DDM2F_nb_s101`.
- **Our adaptation for small a (`bs`).**
  - Stage I is a single-image blind-spot denoiser. It is trained on single repetitions with the same network,
    optimiser and budget as the official stage I, but its loss is taken only at the predicted pixel.
    - The 5 × 5 block around each predicted pixel is replaced by the mean of the ring at distance 3 (the noise is
      spatially correlated up to lag 2).
    - Grid spacing 6; 36 phases at inference.
    - Its output is independent of the image's own noise within distance 2, which the verification checks exactly.
  - Stage III and the sampler are as in `nb`. The stage-I output is precomputed on the unflipped image and flipped
    with it.
  - Scored at a = 1. Run `runs/pro1/DDM2F_bs_s101`.
- **Gate (before any validation or test score).**
  - `ddm2_faithful.py leak` on 2 validation scans. The median share of the repetition's own noise in the stage-I
    output must be ≤ 0.05 for both variants.
  - If `bs` fails, its blind-spot radius is increased and stage I and III are retrained. The gate result is logged
    either way.
- **Seed and data.** One seed (101); the 38 training exams.
- **Selection.** Dial r only (no checkpoint), per variant at its a, on every 3rd validation slice (as Amendment 6).
  The rule is that of `pro1_select.py`; Amendment 5 exclusions apply.
- **Test.** Every test slice: `nb` at a = 11, `bs` at a = 1.
- **Primary tests (Holm over 6), DDM2 rows.**
  - Ours / DDM2 + dial at a = 11 uses `nb` (DDM2 as published).
  - Ours / DDM2 + dial at a = 1 uses `bs`, labelled "DDM2, our single-image adaptation".
  - The BM4D and Rep2Rep-Shuffle + CDLNet rows are unchanged.
- **Predictions.** Ours stays above both rows. `nb` scores above DDM2OFF at a = 11 (published n_eff 2.61 on test).

## Amendment 10 (2026-11-26, after the bs gate failed; before any score of bs): larger blind spot for the single-image adaptation
- **Gate result (Amendment 9).** `nb` passed: the median own-noise share of stage I is −0.017 (p5 −0.056, p95 0.006;
  48 repetitions). `bs` (R = 2, 5 × 5 block) failed: the median is 0.079 (p5 0.029, p95 0.173), above 0.05. Its final
  sample keeps 0.43. Following Amendment 9, `bs` R = 2 (`runs/pro1/DDM2F_bs_s101`) is not scored. It stays in the
  record as a failed gate.
- **Cause.** On the gate scans, the prostate noise is correlated over a longer distance than ASL's, mainly along x
  (`baselines/ddm2_bs_radius.py`, `runs/pro1/DDM2F_bs_s101/bs_radius.json`).

  | lag | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|
  | along x | 0.27 | 0.17 | 0.12 | 0.11 | 0.07 | 0.07 | 0.04 | 0.05 |
  | along y | 0.30 | 0.06 | 0.08 | 0.01 | 0.02 | 0.02 | 0.01 | 0.01 |

  The best linear predictor of a pixel's own noise from the noise outside its block keeps this share on held-out
  slices (a measure of what stage I can exploit):

  | block | prostate | ASL |
  |---|---|---|
  | 5 × 5 | 0.050 | 0.070 |
  | 9 × 9 | 0.021 | 0.022 |

  The trained network exceeded this share at 5 × 5 (0.079).
- **Change: blind-spot radius R = 4.**
  - A 9 × 9 block, replaced by the mean of the ring at distance 5. Grid spacing 10; 100 phases at inference.
  - The same setting is used in both domains.
  - Verified: the output within distance 4 of a perturbed pixel is exactly unchanged (`ddm2_faithful.py verify`).
  - Everything else is as in Amendment 9.
  - Runs: `runs/pro1/DDM2F_bs4_s101` and `runs/base3/DDM2F_bs4_s101`; scores in `DDM2F_bs4_s101_a1`.
- **Gate placement.** Same metric and threshold (|median| ≤ 0.05 on stage I), now checked right after stage I
  (`leak --stage1-only`), before stage III is trained. The final sample's share is reported, not gated; for `nb` it is
  0.10 because the official sampler starts from the noisy repetition itself.
- **If R = 4 fails,** R = 6 is tried once (13 × 13 block, spacing 14). If that also fails, the a = 1 DDM2 row is
  reported as "adaptation not feasible", and the Holm family has 5 tests.
- Selection, test scoring, primary tests and predictions are unchanged (a = 1 DDM2 row = `bs4`).
