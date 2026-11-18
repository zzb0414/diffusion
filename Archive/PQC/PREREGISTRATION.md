# PQC — quality control of the fastMRI prostate DWI exams (pre-registration)

Written 2026-11-18, before any exam other than 013 was reconstructed or checked. Exam 013 (pilot,
`docs/experiments/26_...`) informed the reconstruction and the thresholds below; it is re-processed with everything else.

## Data and reconstruction
- fastMRI prostate DWI exams 001–077 (public; archives in `E:\fastMRI\data`, read-only). An archive is unpacked one at
  a time; an exam's unpacked `.h5` is deleted once its reconstruction is saved and passes validation (user,
  2026-11-18); archives are kept until the reconstruction is frozen.
- Reconstruction: the authors' linear chain (cai2r/fastMRI_prostate, MIT): ramp regridding, GRAPPA 5×5 with one set
  of weights per slice from `calibration_data` applied to every average, coil combination with `coil_sens_maps`.
  No magnitude, no navigator correction (no effect on exam 013: k-space already corrected). Output: complex64
  (50 averages, slices, 200, 150) per exam.
- Average indices (authors' `compute_averages`): b0 = 0, 1; b50 direction d = 2+d, 8+d, 14+d, 20+d; b1000
  direction d = 5+d, 11+d, 17+d, 23+d, 26+d, 29+d, …, 47+d. **Assumption:** index order = acquisition order.

## Unit and preprocessing for QC
- QC unit: one exam × one b1000 direction (12 averages) = a "series"; b50 / b0 SNR reported only.
- Per-average phase: remove the phase of the Gaussian-smoothed (σ = 4 px) complex image of that average. QC uses the
  resulting complex images, flipped and centre-cropped to 100×100 as the authors do.
- Body mask: Gaussian-smoothed (σ = 3 px) magnitude mean of the 4 b50x averages > 0.3 × its 99th percentile (per exam).

## Metrics (per series unless stated)
1. **File integrity:** every dataset readable; recon finite.
2. **Recon validation (per exam):** our magnitude average vs the stored `b1000x` and `b50x`, after a least-squares
   scale: correlation. Exam 013: 0.98 / 0.996.
3. **SNR per average:** mean |complex mean| in the body mask / per-average noise sd (leave-one-out residual,
   √((n−1)/n) corrected, real channel).
4. **Repetition-independence gate:** the ASL gate (`asl_for_diffusion/check_2026-11-17/gate_20261117.py`): deviations
   from the mean in the body mask, lag correlations, lags 1–5, at full resolution and coarse (σ = 2 px); null from
   500 permutations of the average order. To control the 10 tests per series, the statistic is the maximum over
   lags and scales of |observed − null mean| / null sd, compared with the same maximum in the permutation null
   → one p per series.
5. **Estimator check:** the ASL check (`estimator_bias.py`, same terms and region), n = 12: a = 3 (blocked: 10
   contiguous windows; interleaved: {s, s+4, s+8}, s = 0..3) and a = 6 (blocked: 7 windows; interleaved: even / odd);
   300 permutations; one-sided p for interleaved/blocked; the smaller of the two p values, Bonferroni ×2.
6. **Excess variation:** residual noise sd in the body / outside the body (in the 100×100 crop). Reported only:
   coil-combination weighting also makes noise spatially varying, so this is not a clean physiology measure.
7. **Noise colour:** band power finest / coarsest (`_ratio_core.BANDS`) of the deviations. Reported only.

## Decision rules (fixed now)
- **Aside (not used at all):** an incomplete or unreadable file; recon validation correlation < 0.95 at b1000x or
  < 0.98 at b50x; or median b1000 SNR per average < 0.5 × the cohort median (gross outlier).
- **Series flagged:** gate p < 0.05 or estimator-check p < 0.05 (both as defined above).
- **Test-eligible exam:** not aside and none of its three b1000 series flagged. **Training-only:** not aside, at least
  one series flagged (the split-half estimator assumes independent averages; N2N training degrades gracefully).
- If fewer than 20 exams are test-eligible, stop and ask the user (motion may be typical of prostate DWI; then the
  threshold or the unit has to be reconsidered openly, not tuned silently).
- QC sees no denoising result; the test/train assignment of eligible exams is decided separately.

## Reported
Per exam: integrity, validation correlations and scales, SNR (b0, b50, b1000 per direction), gate and estimator p
per series, excess variation, colour, verdict. Cohort: counts per verdict with reasons, distributions. Text/JSON only.
