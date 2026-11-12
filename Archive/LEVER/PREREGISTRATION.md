# LEVER: training changes to beat Rep2Rep-Shuffle's training (pre-registration, 2026-11-12)

## Why

SLAB (WEEKEND_ITERATIONS.md, "RUN 2026-11-12 — SLAB") compared SUBM3D with SHUF3D + dial at equal context and
decoding:
- On 1104c, ours wins at a = 1–2 (1.07, 1.05) and trails at a ≥ 3 (0.98–0.99; at a = 9, 0.981, p = 0.89).
- On 1110 it trails by 3–5% at a = 5–9.

So our training does not beat theirs. The user approved trying training changes on 2026-11-12.

**Hypothesis H.** Their training puts every sample at a deployment noise level σ̂/√m. Ours (p_raw 0.5) spends half
its samples at added-noise levels that never occur at deployment. That costs us at high a, where their m
distribution (Binomial(10, ½)) also concentrates.

## Arms

All arms are SUBM3D (`baselines/slab_ours.py --mode subm --slab 2`) with one change each:
- **Protocol:** the same data, network, budget and selection.
- **Seeds:** 101 and 102.

| Arm | Change | Tests |
|---|---|---|
| P10 | `--p-raw 1.0`: no added noise; every sample at σ̂/√m | H, at full strength |
| P08 | `--p-raw 0.8` | H, partially; keeps some ladder for low a |
| PW | `--m-weight precision`: per-sample weight (N − m)/(N/2), the target precision | gradient variance from noisy targets (m ∝ m draws them most) |
| AUG | `--aug`: a random in-plane dihedral transform per slab | the data limit |

Checks before any run:
- **Defaults unchanged:** `verify` reproduces `loss_subset` and `loss_multireal` with relative difference 0.
- **PW verified:** the precision path equals `loss_subset(m_weight="precision")` with relative difference 0.

## Evaluation

As in SLAB and R2R:
- **Scorer and scans:** split-half n_eff, signal region; 1104c (id 6, primary) and 1110 (id 8, secondary).
- **Selection:** checkpoint and r cross-fitted over slice folds.
- **Statistics:** Wilcoxon; 90% bootstrap CI.

## Primary (Holm over 4)

For each arm X: **X / SHUF3D + dial, 1104c, a = 9.** With context and decoding equal, does the changed training
beat theirs at the averaging depth where we trail?

Predictions:
- **P10 and P08 > SUBM3D at a = 9, possibly < SUBM3D at a = 1** (if H holds).
- **PW and AUG:** open.

## Secondary (descriptive, both scans, every a)

- X / SUBM3D: the lever's own effect.
- X / SHUF3D + dial.

**Claim rule.** "Our training beats Rep2Rep-Shuffle's" is stated only if both of the following hold:
- **On 1104c:**
  - some arm wins its primary after Holm;
  - its 90% CI upper bound vs SHUF3D + dial is ≥ 1 at every a, i.e. no significant loss anywhere.
- **On 1110:** that arm's estimate vs SHUF3D + dial at a = 9 is ≥ 1.

Because the best of four arms is chosen here, the claim is provisional until it replicates on new subjects. Either
way, combining levers is a follow-up, not part of this run.

## Safety

- New outputs only, in `runs/lever/`; every script refuses to overwrite.
- `slab_ours.py` gains additive options whose defaults are verified identical, so SLAB stays reproducible.
- `baselines/lever_report.py` is new.
- One GPU job at a time.
