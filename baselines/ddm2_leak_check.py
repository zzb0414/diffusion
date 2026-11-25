# -*- coding: utf-8 -*-
"""Noise-leak check for the aligned DDM2 (CPU, PRO1 validation). Official DDM2 stage I predicts a volume from the OTHER
volumes (data/mri_dataset.py: X = held-out volume, condition = its neighbours), so Phi is independent of that volume's
noise. Our stage I (ddm2_cur, blind N2N) denoises the repetition itself, so Phi(X_j) keeps part of X_j's noise.

Per repetition j, with ref_j = mean of the other N-1 repetitions, the slope of (out_j - ref_j) on (X_j - ref_j) over
the signal mask is (k + 1/(N-1)) / (1 + 1/(N-1)), where k = share of X_j's own noise kept in out_j. We report k:
k = 1 is the raw input, k = 0 means no own noise kept (what the official stage I guarantees by construction).

    python baselines/ddm2_leak_check.py --slices 2
"""
import os, sys, argparse, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
import ddm2_off as D                                         # noqa: E402
import torch                                                 # noqa: E402
from ddm2_review_figs import masks_s2, neff_a1, OFF, FULL    # noqa: E402


def leak(out, ens, mask):
    N = ens.shape[0]
    ref = (ens.sum(0)[None] - ens) / (N - 1)
    a, b = (ens - ref)[:, :, mask].ravel(), (out - ref)[:, :, mask].ravel()
    slope = float((a * b).sum() / (a * a).sum())
    return slope * N / (N - 1) - 1.0 / (N - 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--slices", type=int, default=2); ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(); torch.set_num_threads(args.threads)
    import ddm2
    from _data import load_datasets, prostate_ids
    m1, _ = D._stage1(OFF, "cpu")
    nets = {"DDM2 3k": D.load_net(OFF, 3000, "cpu")[0], "DDM2 100k": D.load_net(FULL, 100000, "cpu")[0]}
    ids = prostate_ids("val", "x", 2)
    x, meta, sig = load_datasets(ids)
    c = D.norm_consts(x, meta)
    scans = {}
    for i, (d, s) in enumerate(meta):
        scans.setdefault(d, []).append(i)
    res = {}
    for i in [v[len(v) // 2] for v in scans.values()][:args.slices]:
        ens = x[i].double().numpy(); mask, s2 = masks_s2(ens)
        with torch.no_grad():
            phi, _ = ddm2.stage12(m1, x[i].float(), "cpu", float(sig[i]))
        cc = c[i].view(-1, 1, 1, 1); Xn, yn = x[i].float() / cc, phi / cc
        tm = D.match(Xn, yn).clamp_min(1)
        outs = {"input": ens, "stage I": phi.double().numpy()}
        for k, net in nets.items():
            outs[k] = (D.sample(net, Xn.clone(), tm, generator=torch.Generator().manual_seed(5)) * cc).double().numpy()
        res[f"{meta[i][0]} {meta[i][1]}"] = {k: dict(k_own_noise=round(leak(o, ens, mask), 3), neff_a1=round(neff_a1(o, ens, mask, s2), 2))
                                             for k, o in outs.items()}
        print(meta[i], json.dumps(res[f"{meta[i][0]} {meta[i][1]}"]), flush=True)


if __name__ == "__main__":
    main()
