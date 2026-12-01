# DDM2HARDI — fidelity check of our DDM2 implementation on DDM2's own data (pre-registered 2026-12-01)

**Question.** DDM2 as published (`baselines/ddm2_faithful.py`, variant nb) falls below plain averaging on our data. On
ASL at a = 9 its outputs lose their slice's identity: top-1 0.33 against 1.00 for the input
(`runs/pro1/ddm2f_visual/followup_identity_a9.txt`). Is that our implementation, or the data? The user's decision
(2026-12-01): if the implementation behaves correctly on DDM2's own data, the matter is closed (no further
justification experiments).

**Data.** Stanford HARDI150 (dipy `fetch_stanford_hardi`; DDM2 `config/hardi_150.json`).
- The 150 b = 2000 volumes, 76 axial slices of 81 × 106.
- Official preprocessing: each volume / its max, × 2 − 1, magnitude. Our loader equals the official `MRIDataset`
  exactly (`baselines/ddm2f_hardi.py check`, `runs/hardi/fidelity/check.txt`).
- Per-volume SNR 3.8 (`runs/pro1/ddm2f_visual/followup_hardi.txt`).

**Model.** `ddm2_faithful.py` unchanged in behaviour (verify passes), with the HARDI data option:
- 1 channel; official network size 128, so attention at 16 → the 4th level, as the official config.
- Networks equal the official UNet at 81 × 106 (check).
- Official budgets: stage I 10k, stage III 100k. Seed 101.
- Trained on all slices and volumes, as the official training (self-supervised, single subject).
- Run: `runs/hardi/DDM2F_nb_s101`.

**Evaluation** (`ddm2f_hardi.py eval`, final checkpoints).
- 9 slices (14, 20, …, 62) × 10 volumes (evenly spaced); one sample each from its matched state.
- Reference of (slice, volume) = mean of the other 149 volumes.
- Structure = image minus Gaussian(3) blur.

**Criteria (all must pass for "implementation confirmed").**
- C1 identity: top-1 identification of the own slice by structure correlation ≥ 0.90, and ≥ the input's minus 0.05.
- C2 noise removed, not more: the median residual sd (input − output, signal mask) is 0.6–1.3 × the noise sd. The noise
  sd is the sd over the 10 b = 0 volumes, normalised per volume. The range is wide because that sd also contains
  b = 0 physiological variation.
- C3 no structure removed: the median correlation of the residual's structure with the reference's is within ±0.10.

**If it fails.** We investigate the implementation before any article claim about DDM2. Descriptive figure:
`runs/hardi/fidelity/hardi_examples.png`, for the user's visual comparison with the DDM2 paper.
