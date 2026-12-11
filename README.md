# diffusion

Diffusion models and Noise2Noise (N2N) denoising for 2-channel (Real/Imag) MRI-like images, in PyTorch.

This folder implements three generative/denoising backbones — DDPM, DDIM, and a score-based model (DSM/SMLD) — sharing one U-Net, and mounts a **Noise2Noise MRI-denoising** objective on top of them. Everything works with 2-channel complex images shaped `(B, 2, H, W)` and is treated channel-agnostically (no magnitude-domain/Rician assumptions).

## Repository layout

| File | Purpose |
|------|---------|
| [`unet.py`](unet.py) | 5-layer time-conditioned U-Net (`UNet`), shared backbone for DDRM & DSM. |
| [`ddpm.py`](ddpm.py) | `DDPM` — Ho et al. 2020: linear beta schedule, epsilon prediction, `perturb`/`loss`/`sample` (reverse diffusion) and `sample_ddim` (deterministic DDIM, Song et al. 2021). |
| [`dsm.py`](dsm.py) | `DSM` — Song & Ermon 2019: geometric sigma schedule, score matching, annealed predictor-corrector Langevin sampling. `DSMTrainer` for the multi-level batch regime. |
| [`train.py`](train.py) | `DiffusionTrainer` — shared `loss(x)`-driven loop that trains either a DDPM or DSM model. |
| [`n2n.py`](n2n.py) | `N2N_DDPM` / `N2N_DSM` — Tweedie Noise2Noise objectives on each backbone (total-noise labels, multi-realization and subset-averaging losses), plus `pack_pair`, `draw_pair_batch`, and denoise samplers (`denoise_to`, conditional/unconditional). |
| [`experiments/`](experiments/) | Shared ASL data loading, scoring and the GAP-series mechanism experiments — see its [README](experiments/README.md). |
| [`baselines/`](baselines/) | Competing methods re-implemented in this repository's harness (BM3D / BM4D, DDM2, Rep2Rep / Rep2Rep-Shuffle, CDLNet) and the main-table evaluation — see its [README](baselines/README.md). |
| [`prostate/`](prostate/) | Second domain: fastMRI prostate DWI (12 repetitions per slice) — dataset export, PQC quality control, cross-validated main tables (`pro1.py` … `pro3.py`), secondary metrics and figure scripts. |
| [`natural/`](natural/), [`resolution/`](resolution/) | Ground-truth validation on natural images and on fastMRI with added noise. |
| [`tools/`](tools/) | Housekeeping utilities (e.g. moving model weights to a data drive). |
| `runs/`, `checkpoints/`, `Archive/` | Per-run configs, logs and stdout; checkpoint manifests with sha256; pre-registrations (`Archive/<ID>/PREREGISTRATION*.md`, committed before each analysis was run). Weights, CSVs and figures stay local (see `.gitignore`). |

Working notes, the experiment log and drafts are kept locally (not in this repository).

## Quick start

The real-ASL pipeline starts from [`baselines/README.md`](baselines/README.md) (main-table evaluation) and
[`experiments/README.md`](experiments/README.md) (data loading and scoring). Early toy demos (Shepp–Logan DDPM / DSM) were
retired from the repository on 2026-11-17 (last present at tag `pre-trim-2026-11-17`).

## Models

### DDPM / DDIM (`ddpm.py`)
- Forward process `q(x_t | x_0) = N(sqrt(alpha_bar_t)·x_0, (1−alpha_bar_t)·I)`.
- Loss is epsilon prediction: `|| eps − eps_theta(x_t, t) ||²`.
- `sample` is the standard reverse iterative denoiser; `sample_ddim` runs the **same weights** through a deterministic few-step decoder (no retraining). `eta=0` is classic DDIM; `eta=1` + full steps recovers the DDPM posterior.

### DSM / SMLD (`dsm.py`)
- Additive Gaussian perturbation `x_tilde = x + sigma·eps` over a geometric sigma ladder.
- Loss is score matching: `|| sigma·s_theta(x_tilde, sigma) + eps ||²`.
- `sample` annealed predictor-corrector Langevin dynamics.

### Noise2Noise denoising (`n2n.py`)
The motivating setup for this folder: **only noisy images are available** — no clean reference. N2N needs two independent noisy realizations of the same object; a net trained to map one to the other learns the clean image in expectation.

- **Pair packing**: both realizations ride in one `(B, 4, H, W)` stack so the shared `DiffusionTrainer` trains either model unchanged.
- **Tweedie decode**: DDPM `x0_hat = (x_t − sqrt(1−alpha_bar)·eps)/sqrt(alpha_bar)`; DSM `x0_hat = x_tilde + sigma²·score`.
- **Anchored target**: regress the decode onto the symmetric mean `(y1+y2)/2` (whose conditional mean is the clean image), with a random half-shuffle of which realization is the decode input.
- `conditional_denoise(..., sigma_task, ...)` recovers a clean map from one held-out noisy image (diffuse-then-reverse / diffuse-then-anneal). `unconditional(...)` is reverse generation from pure noise.

#### Noise labels: condition on TOTAL noise
A training input is already noisy (σ_y), so perturbing it by σ_add leaves **total** noise √(σ_y² + σ_add²). The original losses labelled the sample by σ_add only, while the samplers read the label as total noise — a train/test mismatch that also made the label mean something different for every noise level. Pass the acquisition noise `sigma_y` (per Re/Im channel, estimated once per slice from the spread of its realizations) and the net is conditioned on, and Tweedie-decoded with, the total level; only √(σ_tot² − σ_y²) is ever added, and a raw map sits exactly at its own level (fractional levels via `N2N_DSM.level_coord` / `N2N_DDPM.t_of_lambda`, no rounding).

- `N2N_DSM.loss_multireal(x, sigma_y=...)` — one realization in, leave-one-out mean of the others as target.
- `N2N_DSM.loss_subset(x, sigma_y, ...)` — denoise the mean of a random m-subset; target = mean of the rest.
- `noise_norm=True, sigma_ref=...` — per-sample weight (σ_ref/σ_tot)^p (p = 1 L1, 2 MSE) so errors at every noise level count equally.
- `N2N_DDPM.loss(pair, sigma_y=...)` — the same fix for the DDPM backbone, in the VE-equivalent coordinate λ = √(1−ᾱ)/√ᾱ.
- `denoise_to(y, sigma_task, target_ratio)` (both backbones) — evaluate at the map's own noise, nothing injected, and take one deterministic DDIM step to `target_ratio × sigma_task`: `out = x0_hat + target_ratio·(y − x0_hat)`. `0` is the full Tweedie estimate. The best ratio depends on how many denoised maps are averaged afterwards, not on the training target (see the research notes, notes 2–4).

Without `sigma_y` every loss falls back to the legacy behaviour (kept bit-identical so logged runs reproduce); legacy samplers are marked as such.

## Results
**Metric.** No clean reference exists, so every method is scored by a split-half *effective number of averages*
n_eff: the number of plainly averaged repetitions that would give the same noise level. Plain averaging of a
repetitions has n_eff = a by construction; higher is better. Ratios below are ours / competitor (geometric mean,
90% bootstrap CI), each with a per-method strength dial r selected on held-out data. All analyses were
pre-registered (`Archive/<ID>/PREREGISTRATION*.md`) and committed before scoring.

**Method (final recipe).** Denoising score matching on repetition subsets: the input is the mean of m repetitions
(m drawn ∝ m), the target the mean of the complement, the network is conditioned on the total noise level, and the
added-noise ladder is capped at the single-repetition level σ̂ (`--ladder-cap`); Tweedie decoding, 6,000 iterations.

### fastMRI prostate DWI (final; PRO3, `runs/pro3/report/report.md`)
24 test exams in 4 cross-validation folds (unit = exam), 38 training exams, 12 repetitions per slice.

| ours / competitor | a = 1 | a = 11 (full depth) |
|---|---|---|
| BM4D | 1.52× (1.45–1.61) | 1.28× (1.20–1.37) |
| Rep2Rep-Shuffle + CDLNet | 1.33× (1.29–1.37) | 1.15× (1.12–1.18) |
| DDM2 (a = 1: single-image adaptation; a = 11: as published) | 4.39× (4.07–4.71) | 2.09× (1.99–2.20) |

All six primary comparisons win after Holm correction. Absolute n_eff of ours: 8.4 at a = 1 and 29.1 at a = 11
(plain averaging: 1 and 11). Ablations (same folds): direct regression 1.24× / 1.21×, residual parametrization
1.33× / 1.19×, sampling (ancestral walk) 1.39× / 1.64×, uncapped ladder 1.06× / 1.07× — all wins for ours; no ladder
1.05× at a = 1 but 0.97× at a = 11 (loss); a target from a single repetition is equivalent (1.04× / 1.02×).
Learning curve at equal compute (`runs/pro3/lc/report/report.md`): with 5 / 10 / 20 training exams the 38-exam
model is ahead by 4.7–5.6% / 1.6–1.7% / −0.7–0.4%, so about 10 training exams suffice.

### Real ASL (provisional)
10 repetitions per slice; unit = slice. These numbers use the earlier recipe (uncapped ladder, 3,000 iterations)
and will be replaced by a final re-run on more subjects.

| ours / competitor (development subject, 34 slices; `runs/base3/report_v3`) | a = 1 | a = 9 (full depth) |
|---|---|---|
| BM4D | 1.23× (1.14–1.34) | 1.03× (1.01–1.06), tie after Holm |
| Rep2Rep-Shuffle + CDLNet | 1.71× (1.60–1.83) | 1.09× (1.06–1.12) |
| DDM2 (a = 1: single-image adaptation; a = 9: as published) | 4.01× (3.59–4.50) | 2.99× (2.70–3.30) |

Capped vs uncapped ladder on the held-out test subject (68 slices, `runs/ladder/report/report.md`): 1.03× at
a = 1 and 1.10× at a = 9; absolute n_eff of the capped model 22.5 at a = 1 and 42.4 at a = 9 (plain averaging:
1 and 9).

## Data
The ASL data (`../asl_for_diffusion/`, organized by coil and role with a `manifest.json`) are not included. Model
weights live on a separate data drive; each `runs/**/ckpt/` folder is a directory junction to it (see
`tools/move_ckpts.py`).

## Notes
- Complex images are stored as two real channels (Real, Imag) in `[-1, 1]`.
- FID maps `(Re, Im, Re)` to RGB for Inception-v3; if `torchvision` is unavailable, FID degrades to `float('nan')`.
- Run any notebook in this folder as its working directory so the modules import.

## Known limits
- **Superseded runs.** Log entries before R3 (R0–R2, SR_SWEEP, FRONTIER, SRSTR_01) trained with legacy added-noise labels **and** a channel layout that paired Re/Re and Im/Im instead of Re/Im (`pack_joint` / `pack` built `[Re1..ReN, Im1..ImN]` where `loss_multireal` expects `[Re1, Im1, Re2, Im2, ...]`). Their conclusions do not carry over; their scripts and outputs were removed on 2026-10-29 (the log keeps their sections as history). The local ASL notebooks still contain that `pack_joint`.
- **DDPM total-noise path** is implemented and unit-tested (rung mapping, forward-marginal lifting, decoders) but not yet trained or validated on data.
- **Experiment scripts** hardcode the repo root as an absolute Windows path (`DIFF = r"..."` near the top) — edit it for your clone. The ASL data is not included.
- **Not committed:** model weights (sha256 in `checkpoints/*/MANIFEST.md`), per-slice CSVs and figures. CSVs and PNGs written on the originating workstation are encrypted at rest (E-SafeNet) and unreadable elsewhere; every number is in the plain-text logs. Earlier commits contain encrypted R3/R4 figures; they are no longer tracked.
- **Local checkpoints** were pruned on 2026-10-29 to the iterations that reported results use; since 2026-11-17 they live on a data drive behind junctions.