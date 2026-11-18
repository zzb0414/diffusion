"""fastMRI prostate DWI: complex reconstruction per average (PQC pre-registration, Archive/PQC).

Uses the authors' linear chain from cai2r/fastMRI_prostate (MIT licence, commit 2e2e757, copy outside this
repository: FMP_REPO): ramp regridding, GRAPPA 5x5 with one set of weights per slice from `calibration_data`
applied to every average, coil combination with `coil_sens_maps`. Stops before the magnitude.

recon_exam(h5, out_stem) writes
  <out_stem>.npy      complex64 (50 averages, slices, 200, 150)
  <out_stem>_ref.npz  the authors' stored images needed later (b50x/y/z, b1000x/y/z, trace_b50) + header xml
and returns the validation numbers (correlation / scale of our magnitude average vs the stored b1000x, b50x).
"""
import os, sys, time
import numpy as np
import h5py

FMP_REPO = os.environ.get("FMP_REPO", r"E:\data\python\diffusion\prostate\third_party\fastMRI_prostate")
sys.path.insert(0, FMP_REPO)
from fastmri_prostate.data.mri_data import get_regridding_params            # noqa: E402
from fastmri_prostate.reconstruction.dwi.regridding import trapezoidal_regridding  # noqa: E402
from fastmri_prostate.reconstruction.grappa import Grappa                    # noqa: E402
from fastmri_prostate.reconstruction.utils import ifftnd                     # noqa: E402

# average indices (authors' compute_averages); index order assumed = acquisition order
IDX = {"b0": [0, 1]}
for _o, _d in enumerate("xyz"):
    IDX[f"b50{_d}"] = list(range(2 + _o, 23, 6))
    IDX[f"b1000{_d}"] = list(range(5 + _o, 26, 6)) + list(range(26 + _o, 50, 3))
assert sorted(sum(IDX.values(), [])) == list(range(50))
REF_KEYS = ("b50x", "b50y", "b50z", "b1000x", "b1000y", "b1000z", "trace_b50")


def flip_crop(v):
    """authors' flip_im (flipud per slice) + centre crop to 100x100, on (..., 200, 150)."""
    return v[..., ::-1, :][..., 50:150, 25:125]


def validate(img, ref):
    out = {}
    for k in ("b1000x", "b50x"):
        m = flip_crop(np.abs(img[IDX[k]]).mean(0)); r = ref[k]
        sc = float((m * r).sum() / (m * m).sum())
        out[k] = {"corr": float(np.corrcoef(m.ravel(), r.ravel())[0, 1]), "scale": sc,
                  "reldiff_scaled": float(np.linalg.norm(sc * m - r) / np.linalg.norm(r))}
    return out


def recon_exam(h5, out_stem, log=print):
    t0 = time.time()
    with h5py.File(h5, "r") as f:
        hdr_xml = f["ismrmrd_header"][()]
        hdr = get_regridding_params(hdr_xml)
        nav, ns = f["kspace"].shape[:2]
        k00 = f["kspace"][0, 0]
        g = Grappa(np.transpose(trapezoidal_regridding(k00, hdr), (2, 0, 1)), kernel_size=(5, 5), coil_axis=1)
        img = np.zeros((nav, ns) + k00.shape[1:], np.complex64)
        for s in range(ns):
            w = g.compute_weights(np.transpose(trapezoidal_regridding(f["calibration_data"][s], hdr), (2, 0, 1)))
            ks = f["kspace"][:, s]; smap = f["coil_sens_maps"][s]
            for a in range(nav):
                kg = g.apply_weights(np.transpose(trapezoidal_regridding(ks[a], hdr), (2, 0, 1)), w)
                im = np.transpose(ifftnd(kg, [0, -1]), (1, 2, 0))           # (coils, 200, 150)
                img[a, s] = np.sum(im * smap.conj(), axis=0)
        ref = {k: f[k][:] for k in REF_KEYS}
    if not np.isfinite(img).all():
        raise ValueError("non-finite reconstruction")
    np.save(out_stem + ".tmp.npy", img); os.replace(out_stem + ".tmp.npy", out_stem + ".npy")
    np.savez(out_stem + "_ref.npz", header=np.array(hdr_xml), **ref)
    v = validate(img, ref); v["seconds"] = round(time.time() - t0); v["shape"] = list(img.shape)
    return v
