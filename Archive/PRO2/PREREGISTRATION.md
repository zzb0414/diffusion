# PRO2: prostate DWI — cross-validated main table, ablations, learning curve (pre-registration)

Written 2026-12-02; approved by the user 2026-12-02 (Parts 1–3, secondary metrics; BM4D secondary metrics on CPU at
night while the GPU is idle). Binding from this commit; no PRO2 result exists. Code smoke tests below.

## Why
PRO1 (12 test exams, read 2026-11-23/29) is the confirmatory prostate result and stays so. PRO2 extends it for the
article: (1) every test-eligible exam is tested once (24 instead of 12), (2) the components of the method are ablated
on a second domain (the ★ / ⚠ rows of `docs/ABLATION_MAP_PATH_TO_PROPOSED_METHOD.md` rest on ASL with the old
reconstruction), (3) the learning curve pre-registered in PRO1 (secondary) is run. The 12 PRO1 test exams re-enter
the pool; this is disclosed, and PRO2 is reported as an extension of PRO1, not a fresh confirmation.

**The method is frozen** at PRO1's "ours" (`slab_ours.py --mode subm --slab 2 --aug`, selector + dial). No PRO2 result
changes it; the final ASL re-run uses the same recipe.

## Data (unchanged from PRO1)
b = 1000, N = 12, 96×96, `dataset/split.json`. Training = the 38 training-only exams (every model, every fold). The
24 test-eligible exams (PRO1 validation ∪ test) form the cross-validation pool.

## Part 1 — cross-validated main table
- **Folds:** the 24 exams in 4 folds of 6, assigned at random (seed 20261202) before any scoring; `runs/pro2/folds.json`
  committed with this file.
- **Per fold:** selection (checkpoint, BM4D p, dial r; rules of PRO1) on the 18 other pool exams, applied to the 6
  test exams. Models are not retrained (training never sees the pool).
- **Methods:** as PRO1's main table: ours, BM4D (central-1 slices, existing outputs; no new CPU work), Rep2Rep-Shuffle +
  CDLNet, DDM2 as published at a = 11 and our single-image adaptation at a = 1 (final checkpoints as in PRO1 Am. 9–10:
  no checkpoint selection, dial r selected per fold), PER (Amendment 2 showcase), plain averaging.
- **Scoring needed:** every checkpoint of OURS / PER / CDL_SHUF s101–s102 on the PRO1 test exams (only it3000 exists);
  DDM2 rows reuse PRO1's val + test scores.
- **Primary (Holm over 6, exam unit, n = 24):** ours / baseline + dial at a = 1 and a = 11 for BM4D (on the BM4D
  slices), Rep2Rep-Shuffle + CDLNet and DDM2. Geometric mean over exams, two-sided Wilcoxon, 90% bootstrap CI.
- **Predictions:** the PRO1 verdicts hold with tighter CIs; ours / CDLNet at a = 11 may move from tie to win (PRO1:
  1.06×, 8/12) but no prediction is made either way.

## Part 2 — ablations (one factor at a time against ours; seeds 101 and 102; budget, data and selection as ours)
| ID | Factor | Variant | ASL evidence (old recon) → prediction on prostate |
|---|---|---|---|
| AB-PARAM-D | output parametrization | direct regressor x̂₀ = net(x, σ) | 0.875× vs score → ours better |
| AB-PARAM-R | output parametrization | residual x̂₀ = x + net(x, σ) (no σ²) | 0.857× → ours better |
| AB-DEC | decoding (inference only, ours' checkpoints) | ancestral sampling walk (one posterior sample per input; DEC "ANC", 20 steps, floor = ladder bottom) | 0.73× → ours better; ODE walk ≈ Tweedie (secondary) |
| AB-LADDER | noise conditioning | no added-noise ladder (`--p-raw 1`: trained at the data σ only) | −11–24% only under noise shift → small loss at a = 1, larger at high a (the a-mean is quieter than any training input) |
| AB-TARGET | training-target quality | complement target = mean of 1 random complement repetition instead of all N − m | k = 1 ≡ k = 9 (1.000×) → equivalent within ±5% |
| AB-MEAN | denoise the mean vs per repetition | PER (exists) | PRO1: ours 0.91× at a = 1, 1.27× at a = 11 → same pattern |
| AB-M | subset-size distribution | m uniform (OURS_UNI; s102 to be trained) | PRO1_DIAG (s101 only) → descriptive |

- **Read-out:** ours / variant + dial (each at its own selected checkpoint and r), cross-validated as Part 1, a = 1 and
  a = 11. **Ablation family (Holm over 10):** PARAM-D, PARAM-R, DEC, LADDER at a = 1 and 11 (directional predictions:
  ours better), TARGET as an equivalence test (90% CI of the ratio within 0.95–1.05 at both a). AB-MEAN and AB-M are
  descriptive (AB-MEAN's outcome is already known from PRO1).
- **AB-DEC details** (`prostate/pro2.py walk`): ours' checkpoint selected per fold (Tweedie selection, same a) is
  decoded by a 20-step geometric reverse walk from σ̂/√a to the ladder bottom, then Tweedie there (target r = 0; the
  dial acts afterwards, r selected per fold on the walk outputs). The slab model sees 5 slices: only the centre slice is
  walked (η = 1 ancestral, or η = 0 ODE); the 4 context slices follow the deterministic path at the same level,
  x_k(s) = x̂₀,k + (s/σ₀)(y_k − x̂₀,k), with x̂₀,k their own Tweedie estimate at σ₀, so every input carries the noise level
  the network is told. Scored at a ∈ {1, 11} only. ANC: both seeds; ODE: seed 101 (secondary). Where σ̂/√a is below
  the ladder bottom the walk has no steps (= Tweedie); the share of such slices is reported.
- **Run names** (`runs/pro2/`): OURS_PD, OURS_PR (param direct / residual), OURS_NL (`--p-raw 1`), OURS_TK1
  (`--target-k 1`), OURS_UNI_s102 (`slab_ours_mdist.py --m-dist uniform`; s101 from PRO1), OURS_LC05/10/20; walk
  outputs OURS_ANC / OURS_ODE. Everything else as ours (`--mode subm --slab 2 --aug --data-on-cpu`, 38 training exams).
- **Code:** additive flags in `baselines/slab_ours.py` (`--param {score,direct,residual}`, `--target-k`).

## Exclusion (PRO1 Amendment 5, pooled)
Per a, slices whose n_eff is undefined (inf) for any candidate (any method, seed, checkpoint / p, r) of Parts 1–3 are
excluded for every method in selection and test; counts reported.

## Part 3 — learning curve
Ours trained on the first 5, 10, 20 of the 38 training exams (nested, `prostate_ids(n_exams=)` fixed order; 38 =
OURS), seeds 101 and 102; selection and test as Part 1. Read-out: n_eff at a = 1, 3, 11 against training exams (log
scale), with averaging and the strongest baseline as reference lines. Descriptive; expectation: rising, flattening
before 38.

## Secondary metrics (user, 2026-12-02): realism and fidelity, both ground-truth free
n_eff measures distortion. Two secondary metrics cover the other axes; descriptive, no Holm family, every method of
Parts 1–2 at its selected configuration (DDM2 rows at their pre-registered a only), test exams of every fold.
- **Depth:** a = 1 and a = 6 (B half = 11 and 6 repetitions). At a = 11 the reference is a single repetition (too
  noisy); DDM2 as published (a = 11 only) is reported there, labelled low-sensitivity.
- **Split per slice:** one fixed split per slice and a (the first of `_common.splits(a, 12, 12)`): A → method output
  x̂, B → reference ȳ_B.
- **(i) Noise-matched KID (realism).** ȳ_B = truth + noise of covariance Σ/(N − a). x̂ is brought to the same noise
  level with noise of the data's own spatial colour: n = (1/(N − a)) Σ_{j∈B} s_j (y_j − ȳ_B) · √((N − a)/(N − a − 1)),
  s_j = ±1 at random (Rademacher, seed fixed per slice). If x̂ follows the true image distribution, x̂ + n and ȳ_B have
  the same distribution, so KID → 0 without ground truth; over-smoothing and hallucinated texture both raise it.
  Images: magnitude, per-slice scale = 99th percentile of |ȳ_B| in the signal region, clipped to [0, 1], replicated
  to 3 channels, resized to 299. Features: Inception-v3 pool3 with the standard FID weights (pt_inception-2015-12-05;
  exact package recorded at code time). KID: unbiased MMD², cubic polynomial kernel, 100 subsets of 1000 (or all
  slices if fewer); reported ×10³ with a 90% bootstrap CI over exams. Reference row: plain averaging (x̂ = ȳ_A; at
  a = 6 its noise equals the reference's, so n is skipped and KID ≈ 0 is the expected value, a built-in check). Sanity check (before scoring): two disjoint random halves of the reference set give
  KID ≈ 0 within its CI.
- **(ii) Slice identity (fidelity).** Structure = |·| − Gaussian(σ = 3 px) of |·|; for each output slice, the Pearson
  correlation of its structure with the structure of every slice's ȳ_B in the same scan, over the union signal mask.
  Read-outs per method and a: top-1 identification rate of the own slice (chance 1/Z), margin own − best other, and
  the mean output–output correlation between different slices against the same for the references (collapse toward a
  template raises it). The input ȳ_A is the reference row.
- **Expectation (not a test):** ours as a posterior-mean estimator has higher noise-matched KID than a sampler would at
  the same depth (perception–distortion trade-off), and the dial r moves each method along it; identity top-1 of ours ≥
  the input's. DDM2's identity at a = 1 as in the ASL check (low).
- **NAT (separate small step, after PRO2):** standard FID / KID (and PSNR / SSIM) against ground truth on the existing
  NAT outputs, as concept validation of the noise-matched KID; kept small (user).

## Compute and order
GPU one job at a time, continuous (`runs/pro2/queue_pro2_gpu.sh`, 235 jobs): Part 1 scoring of the missing test
checkpoints (36 jobs), 50-iteration smoke runs of the four new training variants, 15 trainings (≈ 80 min each), and
scoring of every new run on val + test at all 6 checkpoints (180 jobs, ≈ 10 min each); ≈ 2.3 days. Then a second queue:
per-fold selection, the walk decoder (≈ 1 h per checkpoint and η over the pool), the secondary metrics (GPU), and
BM4D's secondary metrics on CPU at night while the GPU is idle. The report script is dry-run on PRO1 data before any
PRO2 result is read.

## Smoke tests (2026-12-02, before this commit)
- `slab_ours.py verify` exact; 10 training iterations on CPU with default flags and with `--target-k 11` (= whole
  complement) bit-identical to the pre-PRO2 file (GPU training is not bit-reproducible run to run, ~1e-4 in the weights,
  for the old file as well).
- `pro2.py smoke`: walk decoder with 0 steps reproduces the Tweedie scores (worst relative difference 5e-8, 4 slices
  incl. both volume edges); ancestral walk 1.7 s per slice for a ∈ {1, 11}.
- FID Inception-v3 weights: `pytorch-fid` 0.3.0 (pt_inception-2015-12-05) in `_pydeps`, loads.
- BM4D secondary metrics: CPU, nights only, while the GPU is idle (user).

## Safety
Outputs under `runs/pro2/` only; scripts refuse to overwrite; library changes additive with defaults bit-identical;
code a running job reads is not changed.

## Amendment 1 (2026-12-02, before any PRO2 result exists; queue A had scored only PRO1 checkpoints on test)
- **DDM2 slices.** DDM2 (both rows) was scored in PRO1 Amendment 9 on every third slice of the 12 PRO1 validation exams
  (`--every 3`) and on every slice of the 12 PRO1 test exams; scoring the rest would take ≈ 23 GPU hours. Every
  comparison is therefore made on the slices **both** methods have scored (for DDM2: every third slice on 12 pool
  exams, all slices on the other 12); ours enters on exactly those slices; the unit stays the exam. DDM2's dial r is
  selected per fold on the slices it has. The same common-slice rule is applied to every comparison (it changes
  nothing where both methods cover all slices).
- **Walk comparisons** additionally exclude the slices whose n_eff is undefined in any walk output (at a ∈ {1, 11}),
  for both sides of that comparison only.
- **Report code** (`prostate/pro2.py select`, `report`): dry run on the PRO1 validation exams only (folds restricted to
  them, PRO1 candidates only; `runs/pro2/report_val_dry/`) passes: per-fold selection on all 12 validation exams with
  PRO1's exclusion set reproduces `runs/pro1/selection.json` exactly (42 method/seed/a entries), and every primary
  test runs end to end. No PRO2 score was read.

## Amendment 2 (2026-12-02, before any PRO2 result exists): secondary-metric implementation details
- **Code:** `prostate/pro2_secondary.py` (`configs`, `outputs`, `report`); smoke-tested on CPU (one scan, two slices
  per method: REF, AVG, ours, PER, CDLNet, ancestral walk, DDM2; sharding and the DONE marker).
- **Seed 101** for every learned method (one image per slice is needed; seeds are not averaged in image space).
- **Configuration:** each exam uses its fold's selected configuration and dial r (as in the primary read-out); the walk
  (ANC, ODE) uses ours' fold checkpoint and its own r, at a = 1 only (it is scored at a ∈ {1, 11}).
- **Depths:** a = 1 and 6 for every method; at a = 11, ours, averaging and DDM2 as published (low sensitivity, labelled).
- **Slices:** all pool slices; DDM2 every third slice of every pool exam (its PRO1 scoring pattern; ≈ 1/3 of the GPU
  time); BM4D the central slice of every scan (72), CPU, 8 shards, nights only while the GPU is idle (user). KID always
  against the references of the same slices.
- **Identity structure** is computed on the output itself (no added noise); the union signal mask is taken over the
  scan. Inception-v3 pool3 features with the FID weights (`pytorch-fid` 0.3.0), magnitude scaled per slice by the 99th
  percentile of |ȳ_B| in the signal mask, clipped to [0, 1]. Images are not stored (features and correlations only).
- **KID CI:** 200 bootstrap resamples of exams, 10 subsets each. Sanity: KID between the references of even- and
  odd-numbered exams (≈ 0 expected).

## Amendment 3 (2026-12-04, before any secondary metric is read): noise matching at a = 11
- **Problem:** at a = 11 the B half is one repetition (N − a = 1), so the matched-noise formula of the secondary metrics
  (factor √((N − a)/(N − a − 1))) is undefined; queue B stopped at `sec_AVG_a11` (ZeroDivisionError). No KID or identity
  number had been computed or read.
- **Rule (user, 2026-12-04):** for N − a = 1, n = s · (y_b − ȳ_all) · √(N/(N − 1)), with y_b the single B repetition, ȳ_all
  the mean of all N repetitions and s = ±1 (Rademacher, seed fixed per slice). Its covariance is Σ for independent
  repetitions (checked on synthetic white noise: same variance as the a = 6 formula), in the data's own colour. It
  overlaps the A half with weight 1/N; the a = 11 rows stay labelled low-sensitivity. a ≤ N − 2 is unchanged.
- **Scope:** averaging, ours and DDM2 as published at a = 11; run last in queue B (marker `runs/pro2/a11_go`, set after
  this amendment is committed). Code: `matched_noise` in `prostate/pro2_secondary.py`; smoke-tested on CPU (AVG, ours).

## Amendment 4 (2026-12-07, before any PRO2 number with the capped ladder is computed): ours := capped ladder
- **Trigger:** LADDER (`Archive/LADDER/PREREGISTRATION.md`, doc 29) met its adoption rule for the capped ladder (CAP:
  added noise only up to each slice's single-repetition level σ̂). Its decision rules make the PRO2 main table due for a
  re-run with the new arm under this protocol; the user approved the re-run (2026-12-07). T-CAP scored every checkpoint
  (500–3000, seeds 101 / 102, PRO1 training set, flags as ours plus `--ladder-cap`) on the 24 pool exams for this.
- **What is re-run:** per-fold selection (checkpoint × dial r, same rule) with the capped runs as a new candidate
  (`OURS_CAP`), and the primary family with ours := OURS_CAP: vs BM4D (BM4D slices), Rep2Rep-Shuffle + CDLNet and DDM2,
  each at a = 1 and 11, Holm over 6, same tests, units, CI and verdict rule. The pooled undefined-n_eff exclusion is
  recomputed over every candidate including OURS_CAP (counts reported next to the first report's).
- **Descriptive:** capped / uncapped ladder at a = 1 and 11 under cross-validated selection (LADDER P5 / P6 tested it at
  a fixed configuration); the first report's ours / CDLNet ratio on the new exclusion set; absolute n_eff with both.
- **Not re-run:** the ablations (PD, PR, NL, TK1, UNI, walks) and the learning curve keep the uncapped ladder as their
  reference: each is a one-factor change from it, so the first report stays their record. Re-training them on the
  capped ladder belongs to the final re-run (⚠ items in the ablation map). The first report and its selection are kept
  unchanged; outputs go to `runs/pro2/cap/`.
- **Secondary metrics:** OURS_CAP at a ∈ {1, 6, 11}, seed 101, its fold's selection (`configs --cap`; GPU, minutes);
  report in `runs/pro2/secondary/report_cap` with every row of the first secondary report (reproduced exactly: the new
  row uses its own random stream) plus OURS_CAP.
- **Prediction:** from LADDER P5 / P6 (1.07× at a = 1, 1.10× at a = 11 over the uncapped ladder), the ratios over every
  competitor rise by roughly that factor: wins stay wins; the a = 11 tie with CDLNet (1.028×) may become a win.
- **Checks before scoring (done):** with OURS_CAP mapped to the uncapped scores, `select --cap` reproduces the first
  selection and exclusion exactly, capped / uncapped = 1 exactly, and the primary estimates equal the first report's;
  `report --cap` of the secondary metrics without OURS_CAP outputs reproduces the first secondary summary exactly.
- **Code:** `prostate/pro2.py` (`select --cap`, `report --cap`), `prostate/pro2_secondary.py` (`configs --cap`,
  `outputs --method OURS_CAP`, `report --cap`).
