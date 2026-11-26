# -*- coding: utf-8 -*-
"""PRO1 Amendment 9 gate follow-up (CPU, no model): choose the blind-spot radius R of the bs stage I.

On the gate's 2 validation scans (or ASL dataset 1), the noise of repetition j is X_j - ref_j (ref_j = mean of the
other N - 1). Prints (1) the noise autocorrelation along y and x at lags 1..8 (signal mask), and (2) the own-noise
share k (formula of ddm2_faithful.leak) of the linear blind-spot input itself: the mean of the ring at distance R + 1,
for R = 2..6. A network that sees only pixels at distance >= R + 1 inherits leakage of this order. Writes
runs/pro1/DDM2F_bs_s101/bs_radius.json.

    python baselines/ddm2_bs_radius.py [--asl]
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
REPO = os.path.dirname(HERE)


def ring_mean(X, R):
    k2 = 2 * R + 3
    rk = torch.ones(1, 1, k2, k2, dtype=X.dtype); rk[..., 1:-1, 1:-1] = 0
    B, C, H, W = X.shape
    tot = F.conv2d(F.pad(X, (R + 1,) * 4).reshape(-1, 1, H + k2 - 1, W + k2 - 1), rk).reshape(B, C, H, W)
    cnt = F.conv2d(F.pad(torch.ones(1, 1, H, W, dtype=X.dtype), (R + 1,) * 4), rk)
    return tot / cnt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--asl", action="store_true"); args = ap.parse_args()
    from _data import load_datasets, prostate_ids
    from ddm2_review_figs import masks_s2
    ids = [1] if args.asl else prostate_ids("val", "x", 2)
    x, meta, _ = load_datasets(ids)
    N = x.shape[1]
    ac = {ax: np.zeros(9) for ax in ("y", "x")}; nac = 0
    K = {R: [] for R in range(2, 7)}
    step = max(1, len(meta) // 2)
    for i in range(0, len(meta), step):
        ens = x[i].double().numpy(); mask, _ = masks_s2(ens)
        ref = (ens.sum(0)[None] - ens) / (N - 1)
        n = ens - ref                                               # (N, 2, H, W)
        for ax, dim in (("y", 2), ("x", 3)):
            for L in range(9):
                a = n; b = np.roll(n, -L, axis=dim)
                m = mask & np.roll(mask, -L, axis=dim - 2)
                ac[ax][L] += float((a[:, :, m] * b[:, :, m]).sum() / np.sqrt((a[:, :, m] ** 2).sum() * (b[:, :, m] ** 2).sum()))
        nac += 1
        X = torch.from_numpy(ens)
        for R in K:
            o = ring_mean(X, R).numpy()
            for j in range(N):
                aa, bb = (ens[j] - ref[j])[:, mask].ravel(), (o[j] - ref[j])[:, mask].ravel()
                K[R].append(float((aa * bb).sum() / (aa * aa).sum()) * N / (N - 1) - 1.0 / (N - 1))
    out = dict(source="ASL dataset 1" if args.asl else "PRO1 gate validation scans",
               autocorr={ax: [round(v / nac, 4) for v in a] for ax, a in ac.items()},
               ring_k={str(R): dict(median=round(float(np.median(v)), 4), p95=round(float(np.percentile(v, 95)), 4))
                       for R, v in K.items()})
    print(json.dumps(out, indent=1))
    d = os.path.join(REPO, "runs", "base3" if args.asl else "pro1", "DDM2F_bs_s101")
    json.dump(out, open(os.path.join(d, "bs_radius.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
