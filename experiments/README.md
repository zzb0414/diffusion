# experiments/

Shared real-ASL data loading and scoring, plus the GAP-series mechanism experiments. Run scripts from the repository
root. The data (`../asl_for_diffusion/`, organized by coil and role, `manifest.json`) are not part of the repository.
Pre-registrations: `../Archive/<ID>/PREREGISTRATION*.md`. Report scripts append their results to the local experiment
notes (`docs/experiments/<NN>_<ID>_*.md`, not version-controlled).

All experiments here use total-noise labels and the correct Re/Im channel layout (from R3 on).

**Shared modules (imported by `baselines/`, `natural/`, `resolution/`):**

| Module | Content |
|---|---|
| `_data.py` | Scan ids → folders (`PATHS`), `load_datasets(ids)`, slice-index-grouped CV folds |
| `_ratio_core.py` | Per-slice split-half n_eff evaluation over the strength dial r (`RATIOS`, `A_SIZES`, `REGIONS`) |
| `_gr_eval.py` | Split-half unbiased n_eff for per-repetition and subset-mean models (used by `baselines/rep2rep.py`, `slab_ours.py`) |
| `_r3_train.py`, `_r3_eval.py` | R3 recipe definitions and checkpoint loading (still imported by `_data.py`, DDM2 and NAT) |
| `_r1_eval.py`, `_r2_displays.py`, `_headtohead.py` | Early helpers still imported: data / magnitude helpers, checkpoint scoring, `Scorer`, `blur_stack` |
| `_degrade.py` | Seeded noise synthesis with a measured noise profile (natural-image and TQ conditions) |

**Experiments kept here:**

| Experiment | Scripts |
|---|---|
| GROUND (training loop reused by GAP) | `_gr_train.py`, `_gr_eval.py`, `_gr_report.py` |
| GAP A1/A2 | `_scale_eval.py`, `_gap_report.py` |
| GAP F, G, H, I, J, J2, K, K2, L | `_tr_eval.py`, `_pr*.py`, `_h_report.py`, `_ns*.py`, `_ft*.py`, `_j2_traj.py`, `_wh*.py`, `_l_report.py` |
| ASL-COIL exploratory, ASL-SM2 / SUBJ, ASL-CROP | `_band_snr.py`, `_sm2_report.py`, `_subj_report.py`, `_crop_report.py` |

GAP B–E and M–N (fastMRI) live in `../resolution/`.

**Retired 2026-11-17:** early development (R1–R4), the frozen abstract's figure / text generators, exploratory
one-offs and old-protocol studies (MX_CV, CV reports, COIL / CLAIMS / GEN reports) moved to
`../../diffusion_early_code/` (last in the repository at tag `pre-trim-2026-11-17`). Earlier, on 2026-10-29, the
pre-R3 scripts were removed (copy in `../../diffusion_pruned_2026-10-29.tar.gz`).
