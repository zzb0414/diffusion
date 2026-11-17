# baselines/

Competing methods re-implemented in this repository's harness, scored with the split-half n_eff estimator on the
same A/B splits as our method. Pre-registrations: `../Archive/<ID>/PREREGISTRATION.md`. Run from the repository root.

**Current protocol (BASE3: main table).**

| File | Content |
|---|---|
| `base3.py` | One harness for the main table: classical (`--method bm3d / bm4d`, per-slice checkpoints in `<out>/parts/`), trained models (`model --kind slab / r2r / cdl`), `check` against `rep2rep.score_slice` |
| `base3_report.py` | BASE3 report: ours vs BM4D, DDM2, Rep2Rep-Shuffle + CDLNet (published and with the dial) |
| `ddm2_cur.py` | DDM2 on the current protocol (stage I blind N2N, stage III DSM, posterior sampling) |
| `rep2rep.py`, `rep2rep_why.py` | Rep2Rep / Rep2Rep-Shuffle re-implemented (their code is PolyForm Noncommercial: read to verify, never copied) and the WHY variants |
| `slab_ours.py` | Our recipes with 2.5D slab context |
| `cdlnet.py` | CDLNet (unrolled complex convolutional dictionary learning) under our or their training |
| `nmap.py` | Voxel-wise noise-map conditioning vs scalar σ̂ (NMAP) |
| `*_report.py` | Pre-registered reports: R2R, SLAB, LEVER, WHY, AUGFAIR, CDL2x2, NMAP, BASE3 |

**First round (BASE, old protocol, superseded by BASE3):** `_common.py` (paths, fixed split subset, scorer; still
shared), `classical.py`, `noise2score.py`, `_n2s_validate.py`, `dl_selfsup.py`, `ddm2.py` (also used by `ddm2_cur.py`),
`evaluate.py`, `report.py`.

**Dependencies.** `bm3d` 4.0.3, `bm4d` 4.2.5, `dipy` and others are installed outside the repository in
`../../_pydeps` (`pip install --no-deps --target _pydeps ...` from the Jupyter folder); `_common.py` adds it to the path.
BM4D must run with `profile.num_threads = 1` when several worker processes are used (`base3.py` does this): the
library's default uses all cores and ignores `OMP_NUM_THREADS`, which thrashes.
