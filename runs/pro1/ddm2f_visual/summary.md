# DDM2 visual check (descriptive; `baselines/ddm2f_visual.py`)

**Check 1 (recomputed n_eff = saved scores, same seeds and splits): PASS**

Dial r = 0.5 for DDM2 (validation selection); ours at r = 0 (its selection). n_eff per slice, signal region, mean over the scored splits. Intensity: slope / offset of |output| on |reference| (signal mask; reference = mean of the other N − a). Bands: share of the error power in low / mid / high radial frequency.

## Prostate validation, a = 11: DDM2 as published → `prostate_a11.png`

| slice | method | n_eff | CSV n_eff | slope | offset (rel.) | error power low / mid / high |
|---|---|---:|---:|---:|---:|---|
| prostate P005x slice 15 | averaging | 11.000 |  | 0.769 | +0.014 | 0.51 / 0.31 / 0.18 |
| prostate P005x slice 15 | DDM2 (r = 0) | 3.192 | 3.192 | 0.488 | +0.159 | 0.57 / 0.29 / 0.15 |
| prostate P005x slice 15 | DDM2 + dial | 8.601 | 8.601 | 0.626 | +0.080 | 0.53 / 0.30 / 0.17 |
| prostate P005x slice 15 | ours | 11.091 |  | 0.769 | +0.014 | 0.51 / 0.31 / 0.18 |
| prostate P007x slice 18 | averaging | 11.000 |  | 0.392 | +0.371 | 0.41 / 0.26 / 0.33 |
| prostate P007x slice 18 | DDM2 (r = 0) | 4.327 | 4.327 | 0.234 | +0.309 | 0.75 / 0.12 / 0.12 |
| prostate P007x slice 18 | DDM2 + dial | 12.192 | 12.192 | 0.318 | +0.323 | 0.57 / 0.20 / 0.23 |
| prostate P007x slice 18 | ours | 24.240 |  | 0.370 | +0.341 | 0.42 / 0.26 / 0.32 |

## Prostate validation, a = 1: DDM2, our single-image adaptation → `prostate_a1.png`

| slice | method | n_eff | CSV n_eff | slope | offset (rel.) | error power low / mid / high |
|---|---|---:|---:|---:|---:|---|
| prostate P005x slice 15 | averaging | 1.000 |  | 1.070 | +0.207 | 0.51 / 0.31 / 0.18 |
| prostate P005x slice 15 | DDM2 (r = 0) | 0.427 | 0.427 | 0.449 | +0.967 | 0.86 / 0.13 / 0.01 |
| prostate P005x slice 15 | DDM2 + dial | 1.093 | 1.093 | 0.736 | +0.449 | 0.81 / 0.16 / 0.03 |
| prostate P005x slice 15 | ours | 2.011 |  | 1.029 | -0.007 | 0.66 / 0.25 / 0.09 |
| prostate P007x slice 18 | averaging | 1.000 |  | 0.658 | +0.652 | 0.41 / 0.26 / 0.33 |
| prostate P007x slice 18 | DDM2 (r = 0) | 1.199 | 1.199 | 0.311 | +0.660 | 0.83 / 0.15 / 0.02 |
| prostate P007x slice 18 | DDM2 + dial | 2.060 | 2.060 | 0.535 | +0.481 | 0.72 / 0.17 / 0.10 |
| prostate P007x slice 18 | ours | 8.808 |  | 0.730 | +0.207 | 0.73 / 0.17 / 0.11 |

## ASL 1104c, a = 9: DDM2 as published → `asl_a9.png`

| slice | method | n_eff | CSV n_eff | slope | offset (rel.) | error power low / mid / high |
|---|---|---:|---:|---:|---:|---|
| ASL 1104c slice 15 | averaging | 9.000 |  | 0.137 | +0.370 | 0.25 / 0.25 / 0.50 |
| ASL 1104c slice 15 | DDM2 (r = 0) | 1.815 | 1.815 | 0.116 | +0.654 | 0.42 / 0.22 / 0.37 |
| ASL 1104c slice 15 | DDM2 + dial | 5.980 | 5.980 | 0.129 | +0.415 | 0.32 / 0.24 / 0.45 |
| ASL 1104c slice 15 | ours | 25.991 |  | 0.119 | +0.219 | 0.26 / 0.25 / 0.49 |
| ASL 1104c slice 19 | averaging | 9.000 |  | 0.121 | +0.376 | 0.19 / 0.28 / 0.53 |
| ASL 1104c slice 19 | DDM2 (r = 0) | 2.031 | 2.031 | 0.105 | +0.608 | 0.40 / 0.23 / 0.37 |
| ASL 1104c slice 19 | DDM2 + dial | 6.576 | 6.576 | 0.118 | +0.392 | 0.27 / 0.26 / 0.47 |
| ASL 1104c slice 19 | ours | 28.733 |  | 0.108 | +0.216 | 0.20 / 0.28 / 0.52 |

## ASL 1104c, a = 1: DDM2, our single-image adaptation → `asl_a1.png`

| slice | method | n_eff | CSV n_eff | slope | offset (rel.) | error power low / mid / high |
|---|---|---:|---:|---:|---:|---|
| ASL 1104c slice 15 | averaging | 1.000 |  | 0.448 | +1.525 | 0.25 / 0.25 / 0.50 |
| ASL 1104c slice 15 | DDM2 (r = 0) | 3.310 | 3.310 | 0.282 | +0.593 | 0.64 / 0.15 / 0.20 |
| ASL 1104c slice 15 | DDM2 + dial | 2.961 | 2.961 | 0.361 | +0.831 | 0.45 / 0.20 / 0.36 |
| ASL 1104c slice 15 | ours | 13.215 |  | 0.418 | +0.219 | 0.62 / 0.16 / 0.22 |
| ASL 1104c slice 19 | averaging | 1.000 |  | 0.383 | +1.630 | 0.19 / 0.28 / 0.53 |
| ASL 1104c slice 19 | DDM2 (r = 0) | 2.904 | 2.904 | 0.249 | +0.707 | 0.65 / 0.15 / 0.20 |
| ASL 1104c slice 19 | DDM2 + dial | 2.924 | 2.924 | 0.331 | +0.892 | 0.41 / 0.21 / 0.37 |
| ASL 1104c slice 19 | ours | 13.403 |  | 0.362 | +0.237 | 0.55 / 0.20 / 0.25 |

