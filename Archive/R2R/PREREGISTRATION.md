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
| R2R-FIX | Fixed pairs (0,1)…(8,9), 1-to-1, direct output, σ-conditioned, no added noise | Pre-Avg+Ada: denoise the a-mean at σ̂/√a |
| R2R-SHUF | Random pair i ≠ j per sample | Pre-Avg+Ada |
| R2R-SHUFG | Random disjoint equal groups, m ~ U{1..5}, conditioned on σ̂/√m (generous reading of "shuffle") | Pre-Avg+Ada |
| R2R-SHUF3D | R2R-SHUF with a 5-slice slab (z ± 2 as input channels, output z) in place of their 3D network | Pre-Avg+Ada |

Implementation: `baselines/rep2rep.py`.

Deviations from the papers, applied to all arms equally:
- **Network:** our U-Net instead of CDLNet, to isolate the training scheme.
- **Noise level:** σ̂ from the repetitions, because the data have no noise scan.
- **3D:** a 2.5D slab instead of a 3D network.
- **Shuffle pairing:** the exact rule in the Shuffle paper is unknown (its full text could not be retrieved), hence
  the SHUF and SHUFG variants.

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
  - SHUFG / SHUF (grouped pairing);
  - SHUF3D / SHUF (slab context);
  - R2R arms with vs without our dial.
- **If SHUF3D / SHUF > 1 clearly:** propose (not run) a slab version of our recipe as the next step.

## Safety

- **New outputs only:** `runs/r2r/` holds the new trainings and their evaluations. Our existing models are evaluated
  on 1110 into `runs/r2r/ours/`.
- **Nothing existing is overwritten:** every script refuses to overwrite.
- **Code changes are additive:** `_data.py` gains id 8. `baselines/rep2rep.py` and `baselines/r2r_report.py` are new.
- **One GPU job at a time.**
