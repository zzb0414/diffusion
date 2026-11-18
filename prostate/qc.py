"""PQC metrics for one reconstructed exam (definitions: Archive/PQC/PREREGISTRATION.md).

qc_exam(out_stem) reads <out_stem>.npy (complex, 50 averages) and returns a dict of metrics. Text/JSON only.
Gate and estimator check follow asl_for_diffusion/check_2026-11-17/{gate_20261117,estimator_bias}.py.
"""
import os, sys
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "experiments")]
from _ratio_core import BANDS                                        # noqa: E402
from recon import IDX, flip_crop                                     # noqa: E402

LAGS = (1, 2, 3, 4, 5)
NPERM_GATE, NPERM_EST = 500, 300


def cgauss(z, s):
    """complex Gaussian filter in-plane on (..., H, W)."""
    sig = (0,) * (z.ndim - 2) + (s, s)
    return gaussian_filter(z.real, sig) + 1j * gaussian_filter(z.imag, sig)


def dephase(x):
    """remove each average's low-resolution phase (sigma 4 px), then flip + crop to 100x100."""
    return flip_crop(x * np.exp(-1j * np.angle(cgauss(x, 4))))


def body_mask(img):
    m = gaussian_filter(np.abs(dephase(img[IDX["b50x"]]).mean(0)), (0, 3, 3))
    return m > 0.3 * np.percentile(m, 99)


def snr(x, mask):
    n = len(x); m = x.mean(0)
    r = x - (x.sum(0, keepdims=True) - x) / (n - 1)
    sd = np.std(r.real[:, mask]) * np.sqrt((n - 1) / n)
    sd_out = np.std(r.real[:, ~mask]) * np.sqrt((n - 1) / n)
    return float(np.abs(m)[mask].mean() / sd), float(sd / sd_out)


def lag_corr(v):
    C = np.real(v.conj().T @ v); d = np.sqrt(np.diag(C)); C = C / d[:, None] / d[None, :]
    return np.array([np.mean(np.diagonal(C, L)) for L in LAGS])


def gate(x, mask, rng):
    """max-statistic permutation gate over lags 1-5 x {all, coarse}; returns p and the observed lag correlations."""
    n = len(x); dev = x - x.mean(0, keepdims=True)
    vs = [np.moveaxis(dev, 0, -1)[mask], np.moveaxis(cgauss(dev, 2), 0, -1)[mask]]     # (voxels, n)
    obs = np.concatenate([lag_corr(v) for v in vs])
    perms = [rng.permutation(n) for _ in range(NPERM_GATE)]
    null = np.array([np.concatenate([lag_corr(v[:, q]) for v in vs]) for q in perms])
    mu, sd = null.mean(0), null.std(0)
    zo = np.max(np.abs(obs - mu) / sd); zn = np.max(np.abs(null - mu) / sd, axis=1)
    return float((1 + np.sum(zn >= zo)) / (1 + NPERM_GATE)), [round(float(o), 4) for o in obs]


def _terms(e, splits, N):
    m = e.mean(0); sm = gaussian_filter(np.abs(m), 3.0); reg = sm > np.median(sm)
    s2 = float(((np.abs(e - m) ** 2).sum(0) / (N - 1))[reg].mean())
    d = [float((np.abs(e[A].mean(0) - e[[j for j in range(N) if j not in A]].mean(0)) ** 2)[reg].mean()) for A in splits]
    a = len(splits[0])
    return s2, float(np.mean(d)) - s2 / (N - a)


FAM = {3: {"blocked": [list(range(s, s + 3)) for s in range(10)], "interleaved": [[s, s + 4, s + 8] for s in range(4)]},
       6: {"blocked": [list(range(s, s + 6)) for s in range(7)], "interleaved": [list(range(0, 12, 2)), list(range(1, 12, 2))]}}


def estimator_check(x, rng):
    """x (12, slices, H, W). Returns per a: blocked, interleaved n_eff/a, ratio, one-sided p; and min-p x 2."""
    N, Z = x.shape[0], x.shape[1]
    def ratio(fam, a, xx):
        r = {}
        for f, sp in fam.items():
            T = np.array([_terms(xx[:, z], sp, N) for z in range(Z)])
            r[f] = T[:, 0].mean() / T[:, 1].mean() / a
        return r["blocked"], r["interleaved"]
    out, ps = {}, []
    for a, fam in FAM.items():
        bl, il = ratio(fam, a, x)
        null = []
        for _ in range(NPERM_EST):
            b2, i2 = ratio(fam, a, x[rng.permutation(N)]); null.append(i2 / b2)
        p = (1 + sum(v >= il / bl for v in null)) / (1 + NPERM_EST); ps.append(p)
        out[f"a{a}"] = {"blocked": round(bl, 4), "interleaved": round(il, 4), "ratio": round(il / bl, 4), "p": round(p, 4)}
    out["p_min_bonf"] = min(1.0, 2 * min(ps))
    return out


def colour(x):
    dev = x - x.mean(0, keepdims=True); H, W = dev.shape[-2:]
    f = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :])
    ps = (np.abs(np.fft.fft2(dev)) ** 2).mean(axis=(0, 1))
    bp = [ps[(f >= lo) & (f < hi)].mean() for lo, hi in BANDS]
    return float(bp[-1] / bp[0])


def qc_exam(out_stem, seed=0):
    img = np.load(out_stem + ".npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    mask = body_mask(img)
    res = {"mask_fraction": float(mask.mean()), "finite": bool(np.isfinite(img[0]).all())}
    for k in ("b0", "b50x", "b50y", "b50z"):
        res[f"snr_{k}"] = snr(dephase(img[IDX[k]]), mask)[0]
    for d in "xyz":
        x = dephase(img[IDX[f"b1000{d}"]])
        s, exc = snr(x, mask)
        gp, lags = gate(x, mask, rng)
        est = estimator_check(x, rng)
        res[f"b1000{d}"] = {"snr": s, "excess_body_over_outside": exc, "gate_p": gp, "gate_lagcorr_all_then_coarse": lags,
                           "estimator": est, "colour_fine_over_coarse": colour(x),
                           "flagged": bool(gp < 0.05 or est["p_min_bonf"] < 0.05)}
    return res
