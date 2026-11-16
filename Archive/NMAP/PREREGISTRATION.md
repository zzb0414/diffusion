# NMAP: does voxel-wise noise conditioning add value over a scalar σ̂? (pre-registration, 2026-11-16)

## Why

Their released code conditions CDLNet's thresholds on a spatial noise map (CDL2x2 amendment). The user approved
(2026-11-13) testing voxel-wise conditioning on the current data, under both networks. It serves two purposes:
- **Fairness:** it completes the Rep2Rep-Shuffle + CDLNet baseline in BASE3.
- **Our own model:** it tests the long-deferred noise-map channel (GAP K/K2: explicit whitening gave +3–4%; the
  learned-channel follow-up was never run).

## The map (`baselines/nmap.py`)

map = σ · shape(input).
- **σ:** the arm's scalar total noise level, exactly as in its scalar twin.
- **shape:** taken from the network's own input centre slice.
  - finest diagonal Haar band of Re and Im;
  - local power smoothed with a Gaussian of 2 px at half resolution (4 px at full);
  - upsampled ×2;
  - normalized to mean square 1.
- **What it isolates:** the global level is unchanged, so only the voxel-wise variation is new information.
- **Leakage:** none at any a, including a = 1, because the shape comes from the input alone. This follows the
  published method, which uses a wavelet noise map of the input.
- **With the noise ladder:** the map comes from the perturbed input.

**Checks (done, CPU):**
- White noise gives mean square 1 with spatial CV 0.08.
- A 3× noise step is recovered as 3.06.
- The shape does not depend on the image's scale.
- With a constant map, the map CDLNet equals the scalar CDLNet exactly (0.0).
- All arms backpropagate.

## Arms (slab K = 2, 3000 iterations, seeds 101 and 102, datasets 1 + 5; no augmentation)

| Arm | Network | Training | How the map enters | Scalar twin |
|---|---|---|---|---|
| NMAP_CDL | CDLNet (Adam 1e-4, clip 0.5) | Rep2Rep-Shuffle | thresholds τ0 + map·τ1 per code pixel | CDL_SHUF |
| NMAP_UNET | U-Net (Adam 1e-3, clip 1), direct output | Rep2Rep-Shuffle | extra input channel; the level embedding stays scalar | SHUF3D |
| NMAP_OURS | U-Net, score output | our SUBM (noise ladder) | extra input channel | SUBM3D |

## Evaluation

As BASE3:
- **Splits:** the shared split subset, with `base3.score`.
- **Scans:** 1104c (primary) and 1110.
- **Selection:** checkpoint and r cross-fitted.
- **Scalar twins** are rescored on the same subset.

## Primary (Holm over 6, two-sided)

Map / scalar twin, + dial, 1104c, at a = 1 and a = 9, for each arm.

Expectations, not directional claims:
- **NMAP_OURS at a = 9:** small or positive (0–4%), as with K2's whitening.
- **Otherwise open.**
- **The map may hurt where the input is clean:** at high a the input's finest band holds signal edges, not only
  noise, so the shape there partly tracks structure. The published wavelet estimator shares this property.

## Use in BASE3

The Rep2Rep-Shuffle + CDLNet row (+dial) takes, per a by cross-fitting, the better of CDL_SHUF and NMAP_CDL. This
was pre-registered in BASE3.

## Safety

- Outputs go to `runs/nmap/` (models) and `runs/base3/NMAP_*` (scores) only, and every script refuses to overwrite.
- One GPU job at a time.
- No existing file is changed.
