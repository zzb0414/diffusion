# DDM2 fidelity check on HARDI150 (pre-registered: Archive/DDM2HARDI/PREREGISTRATION.md)

Slices [14, 20, 26, 32, 38, 44, 50, 56, 62], volumes [0, 16, 33, 49, 66, 82, 99, 115, 132, 149] (of the 150 b = 2000). Reference of (slice, volume) = mean of the other 149 volumes. Structure = image minus Gaussian(3) blur; correlations over the union signal mask. Chance top-1 = 1/9.

| method | top-1 (structure) | own − best other | output–output corr between slices | same for the references |
|---|---:|---:|---:|---:|
| input (1 volume) | 1.00 | +0.645 | 0.016 | 0.027 |
| DDM2 stage I | 1.00 | +0.752 | 0.028 | 0.027 |
| DDM2 (as published) | 1.00 | +0.733 | 0.022 | 0.027 |

Residual (input − DDM2 output), signal mask: sd / noise sd median 0.70 (noise sd = sd over the 10 b = 0 volumes, normalised per volume); correlation with the reference structure median +0.002.

- C1 identity (top-1 ≥ 0.90 and ≥ input − 0.05): PASS
- C2 noise removed, not more (residual sd / σ in 0.6–1.3): PASS
- C3 no structure removed (|corr| ≤ 0.10): PASS
- **Implementation confirmed on DDM2's own data: YES**
