# -*- coding: utf-8 -*-
"""Follow-up checks on DDM2 (descriptive; user request 2026-12-01). Writes runs/pro1/ddm2f_visual/followup_<cmd>.txt.

  banding   Is the banding in the a = 1 prostate outputs a blind-spot grid artefact? Stage I of bs4 (blind spot
            9 x 9, grid spacing 10), bs (5 x 5, spacing 6, failed gate) and nb (DDM2 as published, no grid) on
            prostate validation slices. Per output, the high-pass residual (output - Gaussian(2)) is averaged per
            lattice phase (y mod P, x mod P); the spread of these phase means is compared with the spread expected
            from noise (same statistic at control periods). Ratio >> 1 at P = 10 (bs4) or 6 (bs) = grid artefact.
            Reported separately for rows (y phase) and columns (x phase).
  identity  ASL 1104c, a = 1: does each output keep its own slice's structure? For slices spaced 4 apart and the
            first repetitions, the correlation of each output with every slice's reference (mean of the other 9
            repetitions), raw and high-passed (structure). Own-slice minus best other-slice correlation, top-1
            identification, and output-output vs reference-reference similarity between slices.
  hardi     Per-volume SNR of DDM2's public datasets (Stanford HARDI150, Sherbrooke 3-shell; dipy) with the
            definition used for ours: mean magnitude in the signal mask / noise sd. Noise sd from the repeated
            b = 0 volumes (Stanford: 10) or, with one b = 0 (Sherbrooke), dipy's estimate_sigma (marked approximate).

    python baselines/ddm2f_followup.py banding | identity | hardi --data <dir>
"""
import os, sys, json, argparse
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "experiments"), os.path.join(REPO, "prostate")]
OUT = os.path.join(REPO, "runs", "pro1", "ddm2f_visual")


def mag(z):
    return np.sqrt(z[0] ** 2 + z[1] ** 2)


def phase_spread(res, P):
    """res (C, H, W) high-pass residual; returns (row, col) spread of the per-phase means (std over phases)."""
    H, W = res.shape[-2:]
    yy, xx = np.indices((H, W))
    rows = np.array([res[:, yy % P == p].mean() for p in range(P)])
    cols = np.array([res[:, xx % P == p].mean() for p in range(P)])
    return rows.std(), cols.std()


def banding(args):
    import torch, ddm2_faithful as F, ddm2_off as D, pro1
    dev = "cuda"
    x, meta, sig = pro1.load("val")
    xt = torch.from_numpy(x); c = D.norm_consts(xt, meta)
    pick = [i for i, (d, s) in enumerate(meta) if d.endswith("x") and s % 6 == 3][:24]
    L = [f"banding: {len(pick)} prostate validation slices (dir x), 12 repetitions each; phase-mean spread of the "
         "high-pass residual, divided by the median spread over control periods (7, 8, 9, 11, 13)", ""]
    res_all = {}
    for v in ("bs4", "bs", "nb"):
        n1, c1 = F.load_stage1(os.path.join(REPO, "runs", "pro1", f"DDM2F_{v}_s101"), dev)
        acc = {P: [] for P in (6, 7, 8, 9, 10, 11, 13)}
        for i in pick:
            Xn = (xt[i].float() / c[i].view(-1, 1, 1, 1)).to(dev)
            order = list(range(Xn.shape[0]))
            o = F.stage1_apply(n1, Xn, order).double().cpu().numpy()
            for j in range(o.shape[0]):
                r = o[j] - gaussian_filter(o[j], (0, 2, 2))
                for P in acc:
                    acc[P].append(phase_spread(r, P))
        med = {P: np.median(np.array(a), 0) for P, a in acc.items()}
        ctrl = np.median(np.array([med[P] for P in (7, 8, 9, 11, 13)]), 0)
        res_all[v] = {P: (med[P] / ctrl).tolist() for P in med}
        L.append(f"{v} (blind spot R = {c1['BS']['R'] if v != 'nb' else '-'}, spacing {c1['BS']['SP'] if v != 'nb' else '-'}): "
                 + "; ".join(f"P = {P}: rows {r[0]:.2f}, cols {r[1]:.2f}" for P, r in res_all[v].items() if P in (6, 10)))
        print(L[-1], flush=True)
    open(os.path.join(OUT, "followup_banding.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res_all, open(os.path.join(OUT, "followup_banding.json"), "w"), indent=1)


def identity(args):
    import torch, ddm2_faithful as F, ddm2_off as D, base3 as B3
    from _data import load_datasets
    from ddm2_review_figs import masks_s2
    dev = "cuda"
    x, meta, sig = load_datasets([6])
    c = D.norm_consts(x, meta)
    S = list(range(3, len(meta) - 2, 4))
    N = x.shape[1]
    A = args.a
    V = "bs4" if A == 1 else "nb"
    CB = [tuple(cb) for cb in B3.subset()[A]][:3]           # first 3 scored input halves
    J = tuple(range(len(CB)))                                # index of the input half
    mo, K = B3.load_model("slab", os.path.join(REPO, "runs", "lever", "AUG_s101", "foldall", "ckpt", "mse_003000.pkl"), dev)
    dec = B3.model_decoder(mo, dev); nb = B3.neighbours(meta, K).numpy()
    n1, _ = F.load_stage1(os.path.join(REPO, "runs", "base3", f"DDM2F_{V}_s101"), dev)
    n3, _ = F.load_stage3(os.path.join(REPO, "runs", "base3", f"DDM2F_{V}_s101"), dev)
    IN = f"input (average of {A})" if A > 1 else "input (1 repetition)"
    outs = {k: {} for k in (IN, "DDM2 stage I", "DDM2 (r = 0)", "ours")}
    refs, masks = {}, {}
    for i in S:
        ens = x[i].double().numpy()
        masks[i], _ = masks_s2(ens)
        Xn = (x[i].float() / c[i].view(-1, 1, 1, 1)).to(dev)
        g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * 6 + meta[i][1])
        est, _ = F.estimates(n1, n3, x[i], c[i], CB, g, dev)
        nbs = x[nb[i]].double().numpy()
        for q, cb in enumerate(CB):
            cb = sorted(cb); rest = [j for j in range(N) if j not in cb]
            s1 = (F.stage1_apply(n1, Xn, cb) * c[i][cb].view(-1, 1, 1, 1).to(dev)).double().cpu().numpy().mean(0)
            vnb = np.stack([nbs[k][cb].mean(0) for k in range(nbs.shape[0])])[:, None]
            refs[(i, q)] = ens[rest].mean(0)
            outs[IN][(i, q)] = ens[cb].mean(0)
            outs["DDM2 stage I"][(i, q)] = s1
            outs["DDM2 (r = 0)"][(i, q)] = est[q]
            outs["ours"][(i, q)] = dec(vnb, float(sig[i]) / np.sqrt(A))[0]
        print("slice", meta[i][1], "done", flush=True)
    U = np.zeros_like(next(iter(masks.values())))
    for m in masks.values():
        U |= m
    hp = lambda im: im - gaussian_filter(im, 3.0)
    corr = lambda a, b: float(np.corrcoef(a[U], b[U])[0, 1])
    L = [f"identity: ASL 1104c, a = {A} (DDM2 {V}), slices {[meta[i][1] for i in S]}, input halves {CB}; correlation of |output| "
         f"with each slice's reference |mean of the other {N - A}| over the union signal mask; 'structure' = after subtracting a "
         "Gaussian(3) blur. Chance top-1 = 1/8.", "",
         "| method | own − best other (raw) | top-1 (raw) | own − best other (structure) | top-1 (structure) | "
         "mean output–output corr between slices (structure) | same for the references |", "|---|---:|---:|---:|---:|---:|---:|"]
    summ = {}
    for k, o in outs.items():
        row = {}
        for tag, f in (("raw", lambda z: mag(z)), ("structure", lambda z: hp(mag(z)))):
            gaps, hits = [], []
            for (i, j), z in o.items():
                cs = {i2: corr(f(z), f(refs[(i2, j)])) for i2 in S}
                best_other = max(v for i2, v in cs.items() if i2 != i)
                gaps.append(cs[i] - best_other); hits.append(cs[i] > best_other)
            row[tag] = (float(np.mean(gaps)), float(np.mean(hits)))
        oo = np.mean([corr(hp(mag(o[(i, j)])), hp(mag(o[(i2, j)]))) for j in J for i in S for i2 in S if i2 > i])
        rr = np.mean([corr(hp(mag(refs[(i, j)])), hp(mag(refs[(i2, j)]))) for j in J for i in S for i2 in S if i2 > i])
        summ[k] = dict(raw=row["raw"], structure=row["structure"], out_out=float(oo), ref_ref=float(rr))
        L.append(f"| {k} | {row['raw'][0]:+.3f} | {row['raw'][1]:.2f} | {row['structure'][0]:+.3f} | {row['structure'][1]:.2f} | {oo:.3f} | {rr:.3f} |")
    print("\n".join(L))
    sfx = "" if A == 1 else f"_a{A}"
    open(os.path.join(OUT, f"followup_identity{sfx}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(OUT, f"followup_identity{sfx}.json"), "w"), indent=1)


def hardi(args):
    sys.path.insert(0, os.path.join(os.path.dirname(REPO), "_pydeps"))
    import nibabel as nib
    from dipy.io.gradients import read_bvals_bvecs
    L = ["hardi: per-volume SNR = mean magnitude in the signal mask (smoothed mean volume > its median within the "
         "head mask, as for ours) / noise sd. Ours for comparison (same definition): prostate b1000 1.22, ASL 0.56.", ""]
    for name, sub, nii, bval in (("Stanford HARDI150 (DDM2 hardi_150)", "stanford_hardi", "HARDI150.nii.gz", "HARDI150.bval"),
                                  ("Sherbrooke 3-shell (DDM2 s3sh)", "sherbrooke_3shell", "HARDI193.nii.gz", "HARDI193.bval")):
        d = os.path.join(args.data, sub)
        data = np.asarray(nib.load(os.path.join(d, nii)).dataobj, dtype=np.float64)
        bvals = np.loadtxt(os.path.join(d, bval))
        b0 = bvals < 50
        head = gaussian_filter(data[..., b0].mean(-1), 2) > 0.1 * np.percentile(data[..., b0].mean(-1), 99)
        if b0.sum() >= 3:
            sd = data[..., b0].std(-1, ddof=1)
            sigma = float(np.sqrt(np.mean(sd[head] ** 2))); how = f"sd over the {int(b0.sum())} repeated b = 0 volumes (head mask)"
        else:
            from dipy.denoise.noise_estimate import estimate_sigma
            sigma = float(np.median(estimate_sigma(data, N=1)[:1])); how = "dipy estimate_sigma (approximate)"
        L.append(f"## {name}: {data.shape}, noise sd {sigma:.2f} ({how})")
        for b in sorted(set(np.round(bvals[~b0], -2))):
            vol = data[..., np.isclose(np.round(bvals, -2), b)]
            mean = vol.mean(-1)
            sm = gaussian_filter(mean, 2)
            m = head & (sm > np.median(sm[head]))
            snr = vol[m].mean(0) / sigma
            L.append(f"- b = {b:.0f}: {vol.shape[-1]} volumes; per-volume SNR median {np.median(snr):.1f} "
                     f"(5–95% {np.percentile(snr, 5):.1f}–{np.percentile(snr, 95):.1f})")
        L.append(f"- b = 0: SNR {data[..., b0].mean(-1)[head & (gaussian_filter(data[..., b0].mean(-1), 2) > np.median(gaussian_filter(data[..., b0].mean(-1), 2)[head]))].mean() / sigma:.1f}")
        L.append("")
    print("\n".join(L))
    open(os.path.join(OUT, "followup_hardi.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("banding", "identity", "hardi")); ap.add_argument("--data"); ap.add_argument("--a", type=int, default=1)
    a = ap.parse_args()
    {"banding": banding, "identity": identity, "hardi": hardi}[a.cmd](a)
