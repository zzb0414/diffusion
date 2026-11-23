# -*- coding: utf-8 -*-
"""PRO1_DIAG D2 (Archive/PRO1_DIAG/PREREGISTRATION.md): where DDM2 loses on prostate (validation, descriptive).

Per validation slice, with the DDM2 model of the official scoring (prostate/pro1.py ddm2):
  stage1  the stage-I output Phi(y) of every repetition (at the slice's sigma_hat), scored as per-repetition outputs
  avg4    the mean of 4 stage-III samples per repetition (seed k = 0 is the official seed; k = 1..3 add 7919 k)
Both use ddm2_cur.score_post (same splits, masks, references, r grid as the official scoring). The k = 0 sample must
reproduce the official validation part (max relative deviation stored per slice; stops above 1e-3). Outputs <out>/{stage1,avg4}/neff.csv.

    python prostate/pro1_ddm2_diag.py --run runs/pro1/DDM2_s101 --iter 1000 --official runs/pro1/scores/val/DDM2_s101_it1000 --out runs/pro1/diag/DDM2_s101_it1000
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro1                                                  # noqa: E402  (paths, chdir to the repo, helpers)
import torch                                                 # noqa: E402
import base3, ddm2, ddm2_cur                                 # noqa: E402
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402

K_SAMPLES = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--iter", type=int, required=True)
    ap.add_argument("--official", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m1 = ddm2_cur.load_stage1(args.run, dev)
    blob = torch.load(os.path.join(args.run, "stage3", "ckpt", f"ddm2_{args.iter:06d}.pkl"), map_location=dev, weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    mdl = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net)
    net.load_state_dict(blob["state_dict"]); net.eval()
    x, meta, sig = pro1.load("val")
    combos = base3.subset(pro1.N)
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    rows = {"stage1": [], "avg4": []}
    t0 = time.time()
    for i in range(len(meta)):
        p = pro1.part_path(args.out, i)
        if not os.path.exists(p):
            d, s = meta[i]
            yt = torch.from_numpy(x[i]).float()
            seed = 20261116 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s     # as pro1.ddm2_eval
            with torch.no_grad():
                phi, sig_m = ddm2.stage12(m1, yt, dev, float(sig[i]))
                samples = []
                for k in range(K_SAMPLES):
                    g = torch.Generator(device=dev).manual_seed(seed + 7919 * k)
                    samples.append(torch.cat([mdl.walk_to(yt[j], float(sig_m[j]), 0.0, steps=ddm2.CFG["WALK_STEPS"],
                                                          eta=1.0, sigma_floor=ddm2.CFG["SIG_LO"], generator=g,
                                                          device=dev).cpu() for j in range(yt.shape[0])]).double().numpy())
            k0 = pro1.rows_of(ddm2_cur.score_post(samples[0], x[i], combos), d, s, float(sig[i]))
            off = json.load(open(pro1.part_path(args.official, i)))
            dev_k0 = max((abs(a[f] - b[f]) / (abs(b[f]) + 1e-12) if np.isfinite(b[f]) else float(a[f] != b[f]))
                         for a, b in zip(k0, off) for f in b if isinstance(b[f], float))
            assert len(k0) == len(off) and dev_k0 < 1e-3, f"k = 0 differs from the official part, slice {i}: {dev_k0}"
            out = {"k0_max_rel_dev": dev_k0,"stage1": pro1.rows_of(ddm2_cur.score_post(phi.cpu().double().numpy(), x[i], combos), d, s, float(sig[i])),
                   "avg4": pro1.rows_of(ddm2_cur.score_post(np.mean(samples, 0), x[i], combos), d, s, float(sig[i]))}
            pro1.save_part(args.out, i, out)
        o = json.load(open(p))
        for k in rows:
            rows[k] += o[k]
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(meta)} slices, {time.time() - t0:.0f} s", flush=True)
    for k, r in rows.items():
        pro1.write(os.path.join(args.out, k), r, dict(run=args.run, iter=args.iter, group="val", variant=k,
                                                      k_samples=K_SAMPLES if k == "avg4" else None))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
