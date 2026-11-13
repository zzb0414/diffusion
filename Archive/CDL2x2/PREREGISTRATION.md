# CDL2x2: network (our U-Net vs CDLNet) × training (ours vs Rep2Rep-Shuffle's) (pre-registration, 2026-11-13)

## Why

The head-to-head so far ran their training in our U-Net. A reviewer can object that their method is CDLNet plus
Rep2Rep-Shuffle training, and that our training advantage might not carry over to their network. The user approved
the 2×2 on 2026-11-13.

The design separates three things:
1. what the network contributes;
2. what the training contributes;
3. whether the training effect depends on the network.

## Cells (2.5D slab K = 2, 3000 iterations, seeds 101 and 102, datasets 1 + 5; no augmentation in any cell)

| | Our training (SUBM: m ∝ m, complementary target, noise ladder p_raw 0.5) | Their training (Rep2Rep-Shuffle: m ~ Binomial, no ladder) |
|---|---|---|
| **U-Net** (6.6 M parameters) | SUBM3D (SLAB; existing) | SHUF3D (R2R; existing) |
| **CDLNet** (1.29 M) | CDL_SUBM (new) | CDL_SHUF (new) |

**CDLNet** (`baselines/cdlnet.py`) is written from the papers' description, not their code.
- **Structure:**
  - unrolled ISTA with K = 30, untied A(k) and B(k), synthesis D;
  - complex 5×5 kernels, stride 2, M = 84 subbands;
  - per-subband soft thresholds τ = relu(τ0 + σ·τ1);
  - image mean removed and added back.
- **Training details:** the filters are projected to norm ≤ 1 after every step. A = Bᴴ/L at initialization, with L
  from power iteration.
- **Input:** the slab enters as 5 complex channels and D synthesizes the centre slice. This is the same input as
  our U-Net and SHUF3D. Their published network is 3D (5×5×5), so this is the 2.5D analogue at matched parameter
  count.
- **Output:** CDLNet is a direct (x0) estimator under both trainings. For the U-Net, "our training" includes the
  Tweedie / score output; for CDLNet it does not.

**Checks (done):**
- 1.29 M parameters.
- Constant-offset equivariance within 9e-8.
- Large σ returns the image mean.
- Both losses give finite, non-zero gradients.
- The filter projection holds.
- A 100-iteration CPU smoke test decreases the loss.

The samples per step follow each recipe exactly: B × N for SUBM, B for SHUF.

## Amendment (2026-11-13, before any CDL2x2 run; approved by the user)

Their released code conditions CDLNet's thresholds on a spatial noise map ([B, 1, H, W], resized to the code
resolution), not on a scalar σ. This 2×2 deliberately gives both networks the same per-slice scalar σ̂, for equal
information and a clean network comparison.

Consequences:
- The CDLNet × theirs cell is therefore "their network and training with scalar conditioning", not their full
  published method.
- Voxel-wise conditioning (CDLNet per-pixel thresholds; a U-Net noise-map channel; map built only from the
  repetitions being denoised, as in GAP-K2) is a planned follow-up.
- Its scalar baseline is this 2×2.

Implementation differences from their released demo, found after reading it (none changed):
- **Iteration count:** they count the first analysis step in K.
- **Final synthesis:** they share D with the first synthesis layer.
- **Projection:** they project each (subband, channel) kernel separately.
- **Initialization:** they start from raw unit-norm filters, with no 1/L step.
- **Padding:** they use reflect padding.
- **Optimizer:** their demo uses Adam 1e-5 with clip 0.5. Here it is Adam 1e-3 with clip 1, matched to our 3000-iteration
  protocol.
- **Stride:** their demo defaults to stride 1 and the paper's stride is unknown. Here it is 2, as in the original
  CDLNet.

## Amendment 2 (2026-11-13, before any CDL2x2 evaluation)

The first run (CDL_SHUF seed 101, Adam 1e-3, clip 1) diverged between iterations 1500 and 2000: the training loss
went from 0.0023 to 1e32.
- The queue was stopped before any score was written.
- The run is kept as `runs/cdl/_discarded_lr1e-3_CDL_SHUF_s101`.

**CDLNet is now trained with Adam 1e-4 and gradient clip 0.5** (their demo: 1e-5, clip 0.5), and training aborts
on a non-finite loss.
- **Choice rule:** chosen on training-loss stability only; no test data were used.
- **Check:** 3000 iterations under their objective, seed 101, in a scratch directory. The loss fell 0.00275 →
  0.00189 with no divergence (U-Net SHUF3D: 0.00199 at 3000).
- **Scope:** the U-Net cells keep 1e-3 / clip 1. Each network is trained at a setting where it is stable, and both
  use the same budget.

## Evaluation

Split-half n_eff, signal region; 1104c (id 6, primary) and 1110 (id 8). Checkpoints 1000, 2000 and 3000;
checkpoint and r cross-fitted. Decoding is the same in every cell (+dial). Their deployable model (r = 0, last
checkpoint) is reported descriptively.

## Primary (Holm over 2)

- **C1, training effect inside their network: CDL_SUBM / CDL_SHUF + dial, 1104c, a = 1. Predicted > 1.**
  - G3 (WHY) says the advantage at low SNR comes from training coverage of small m plus the noise ladder. That is
    a property of the objective, so it should hold in any noise-conditioned network.
  - In the U-Net the same ratio is 1.068.
- **C2, network effect under their training: CDL_SHUF / SHUF3D + dial, 1104c, a = 9. Two-sided, no prediction.**
  - CDLNet has 5× fewer parameters and a sparsity prior. ASL training is data-limited (GAP-H), which could
    favour it.
  - The U-Net has more capacity.

## Secondary (descriptive, both scans, every a)

- All four cells, absolute n_eff.
- The training effect in each network.
- The network effect under each training.
- The interaction log(CDL_SUBM / CDL_SHUF) − log(SUBM3D / SHUF3D).
- r = 0 versions.

## Claim rules

- **"Our training's low-SNR advantage is network-independent":** C1 passes after Holm, and CDL_SUBM / CDL_SHUF at
  a = 1 on 1110 is ≥ 1.
- **Network:** a significant C2 is reported as a property of the networks on these data, in either direction.
  - If CDLNet wins, the U-Net head-to-head understated their method, and the headline comparisons must use the
    better network for both trainings.
  - If the U-Net wins, their published network is weaker here.

## Safety

- Outputs go to `runs/cdl/` only, and every script refuses to overwrite.
- The queue starts after AUGFAIR finishes (`runs/augfair/queue.done`) and aborts if AUGFAIR failed.
- One GPU job at a time.
- No existing file is changed.
