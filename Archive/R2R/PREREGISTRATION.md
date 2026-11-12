# R2R: Rep2Rep / Rep2Rep-Shuffle as baselines on an unseen subject (pre-registration, 2026-11-12)

## Question

Does our recipe beat the published repetition-to-repetition methods on our ASL data?
- **Rep2Rep:** Janjušević et al., MRM 2026, doi:10.1002/mrm.70155.
- **Rep2Rep-Shuffle:** Luo et al., MRM 2026, doi:10.1002/mrm.70600.

The user approved implementing and comparing them on 2026-11-12. Background is in `docs/COMPETITOR_REP2REP.md`.

## Arms

All arms use the ASL-SUBJ protocol:
- **Training data:** every slice of dataset 1 plus 1104a (subject A, coil1).
- **Network and budget:** the same U-Net (32/32), Adam 1e-3, batch 8, 3000 iterations, MSE loss, checkpoints at
  1000, 2000 and 3000.
- **Seeds:** 101 and 102.

| Arm | Training | Inference |
|---|---|---|
| PER (ours, existing `runs/subj/PER_s*`) | Per-repetition Tweedie N2N with a leave-one-out (LOO) target and the noise ladder | Denoise each repetition, then average; dial r |
| SUB (ours, existing) | Subset mean m ~ U{1..9}, complement target | Denoise the mean; dial r |
| SUBM (ours, existing `runs/coil/subj/SUBM_s*`) | As SUB, with m ∝ m | Denoise the mean; dial r |
| R2R-FIX | Fixed split: first 6 repetitions → input mean, last 4 → target mean (the paper's 3 + 2 of 5); MSE, direct output, conditioned on σ̂/√(group size), no added noise | Pre-Avg+Ada: denoise the a-mean at σ̂/√a |
| R2R-SHUF | Paper rule (Sec. 2.2): per sample, a uniformly random proper non-empty subset → input mean, the complement → target mean | Pre-Avg+Ada |
| R2R-SHUFC | Released-code rule (`pairing.make_pair`): each repetition labelled input / target / unused at random | Pre-Avg+Ada |
| R2R-SHUF3D | R2R-SHUF with a 5-slice slab (z ± 2 as input channels, output z), standing in for their 3D CDLNet with 5×5×5 kernels | Pre-Avg+Ada |

Implementation: `baselines/rep2rep.py`.

Deviations from the papers, applied to all arms equally:
- **Network:** our U-Net instead of CDLNet, to isolate the training scheme.
- **Noise level:** σ̂ from the repetitions, because the data have no noise scan.
- **3D:** a 2.5D slab instead of a 3D network.
- **Repetitions:** all 10 per scan in training. They train on the first 5 of 28; their 5-vs-14 study found little
  difference.
- **Training length and batch:** our budget (3000 iterations, batch 8), not theirs (10,000 epochs, batch 12, about
  24 h per model).
- **σ:** they estimate it per input by wavelet MAD.

**Amendment, 2026-11-12, before any result was inspected.** The first version guessed the pairing rules: 1-to-1 FIX,
1-to-1 SHUF, and an equal-group SHUFG. The user then provided the Shuffle paper; its full text and the released code
show disjoint group means.
- **FIX / SHUF / SHUFC:** redefined as above.
- **Discarded:** the s101 runs of the guessed arms, already trained and evaluated, were deleted without being
  looked at.
- **Unchanged:** primaries, scorer and selection.

## Evaluation

- **Scorer:** split-half n_eff in the signal region, with no ground truth.
  - The estimator is `_gr_eval.score_slice`; `baselines/rep2rep.py eval` reproduces it to 0 relative difference
    (smoke check).
- **Test scans:** subject B on 1104c (data id 6, coil1, primary) and 1110 (data id 8, coil2, secondary).
  - 1110 drifts, so report design ratios there and treat absolute n_eff as approximate.
- **Selection:** the checkpoint is chosen by cross-fitting over the test subject's slice folds, as in ASL-SUBJ
  (lowest mean 1/n_eff on the other folds).
  - The R2R arms are scored **as published**, i.e. dial r = 0 (the full estimate).
  - Our arms choose r by the same cross-fitting.
  - As a secondary analysis, the R2R arms also get our dial (r cross-fitted), so their training scheme is compared
    without the decoding difference.
- **Statistics:** per slice, mean log n_eff over seeds; ratio = geometric mean over slices; Wilcoxon signed-rank
  over slices; 90% bootstrap CI.

## Primary (Holm over 2)

- **P1:** PER / R2R-SHUF3D (as published), 1104c, a = 1, for single-repetition maps.
- **P2:** PER / R2R-SHUF3D (as published), 1104c, a = 9, for the averaged estimate.

Prediction:
- **P1 > 1:** at a = 1 their decoding is the full estimate and the dial helps most.
- **P2 open:** SUB-type designs tie PER at a = 9 on this subject; the 3D context may favour them.

## Secondary (descriptive)

- **Ours vs their published method:** every arm against R2R-SHUF3D at each a ∈ {1, 2, 3, 5, 7, 9}, on both test
  scans.
- **Ablations within R2R:**
  - SHUF / FIX (pairing);
  - SHUFC / SHUF (paper vs released-code pairing);
  - SHUF3D / SHUF (slab context);
  - R2R arms with vs without our dial.
- **If SHUF3D / SHUF > 1 clearly:** propose (not run) a slab version of our recipe as the next step.

## Safety

- **New outputs only:** `runs/r2r/` holds the new trainings and their evaluations. Our existing models are evaluated
  on 1110 into `runs/r2r/ours/`.
- **Nothing existing is overwritten:** every script refuses to overwrite.
- **Code changes are additive:** `_data.py` gains id 8. `baselines/rep2rep.py` and `baselines/r2r_report.py` are new.
- **One GPU job at a time.**
