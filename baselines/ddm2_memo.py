# -*- coding: utf-8 -*-
"""Memorization test (user 2026-11-19; descriptive, not pre-registered): is a method's output on subject B pulled
toward the anatomy of its training subject A, beyond the pull toward unseen subjects?

All BASE3 models train on subject A (ds1 = id 1, 1104a = id 5). Test: subject B (1104c = 6, 1110 = 8), a = 1
(each repetition alone), the 16 central slices. Decoys: subjects C (id 9) and D (id 11), coil1, never used in BASE3.

Per test slice s and template subject T (A: ids 1 and 5; C: 9; D: 11):
  matching  slice s' in s +- 4 and in-plane shift +- 4 px maximizing the correlation of |template mean| with
            |mean of all 10 B repetitions| inside the B signal mask (B data only, never a method output); the
            template is then scaled by least squares. For A, the better of ids 1 and 5 is used.
  pull      for repetition j: e = |X_j| - |R_j| (R_j = mean of the other 9 B repetitions), t = c T - |R_j|;
            beta_T = <e, t> / <t, t> inside the mask, averaged over j.
  score     memorization = beta_A - (beta_C + beta_D) / 2. Any smoother moves toward every smooth brain; the
            difference keeps only the pull toward the TRAINING subject. Expected ~0 for the input, the blur and an
            estimator that does not copy; > 0 if a method reproduces subject A's anatomy.
Regions: 'signal' (the BASE3 signal mask, mostly brain interior) and 'outline' (a +-3 px band around subject B's
brain boundary, where a wrong brain SHAPE shows; user 2026-11-19).
Methods: DDM2 (runs/ddm2cur/s101 it 3000, fixed; one sample per repetition), ours (AUG s101 it 3000), CDLNet
(CDL_SHUF s101 it 3000), Gaussian blur (sigma 1.5 px, no learning), input. Wilcoxon over slices, per scan.

    python baselines/ddm2_memo.py --out runs/base3/DDM2_memo
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _common                                               # noqa: E402,F401
import torch                                                 # noqa: E402
from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion, binary_fill_holes  # noqa: E402
from scipy.stats import wilcoxon                             # noqa: E402
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets                              # noqa: E402
from _ratio_core import cmag                                 # noqa: E402
import ddm2, ddm2_cur                                        # noqa: E402
import base3 as B3                                           # noqa: E402

TEST, A_IDS, DECOYS = (6, 8), (1, 5), {"C": 9, "D": 11}
SLICES = range(9, 25)
NAMES = {6: "1104c", 8: "1110"}


def match(tmpl_vol, target, mask, s):
    """best (corr, slice, dy, dx) of |template| slices near s against target (magnitude) in mask."""
    best = (-2, None, 0, 0)
    tv = target[mask] - target[mask].mean()
    for s2 in range(max(0, s - 4), min(len(tmpl_vol), s + 5)):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                t = np.roll(tmpl_vol[s2], (dy, dx), axis=(0, 1))[mask]
                t = t - t.mean()
                c = float((t * tv).sum() / np.sqrt((t * t).sum() * (tv * tv).sum() + 1e-12))
                if c > best[0]:
                    best = (c, s2, dy, dx)
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    os.chdir(_common.REPO)
    assert not os.path.exists(os.path.join(args.out, "memo.json")), "refusing to overwrite " + args.out
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tmpl = {}
    for k in A_IDS + tuple(DECOYS.values()):
        x, meta, _ = load_datasets([k])
        tmpl[k] = np.stack([cmag(x[i].double().numpy().mean(0)) for i in range(len(meta))])
    m1 = ddm2_cur.load_stage1("runs/ddm2cur/s101", dev)
    blob = torch.load("runs/ddm2cur/s101/stage3/ckpt/ddm2_003000.pkl", map_location=dev, weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    dd = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net)
    net.load_state_dict(blob["state_dict"]); net.eval()
    ours = B3.model_decoder(B3.load_model("slab", "runs/lever/AUG_s101/foldall/ckpt/mse_003000.pkl", dev)[0], dev)
    cdl = B3.model_decoder(B3.load_model("cdl", "runs/cdl/CDL_SHUF_s101/foldall/ckpt/mse_003000.pkl", dev)[0], dev)
    res, t0 = [], time.time()
    for ds in TEST:
        x, meta, sig = load_datasets([ds])
        nb = B3.neighbours(meta, B3.K_SLAB).numpy()
        xs = x.double().numpy()
        for s in SLICES:
            i = [n for n, (_, ss) in enumerate(meta) if ss == s][0]
            ens, sg = xs[i], float(sig[i]); N = ens.shape[0]
            allm = cmag(ens.mean(0))
            sm = gaussian_filter(allm, 3.0); mask = sm > np.median(sm)
            brain = binary_fill_holes(gaussian_filter(allm, 2.0) > 0.2 * np.percentile(allm, 99))
            regions = {"signal": mask, "outline": binary_dilation(brain, iterations=3) & ~binary_erosion(brain, iterations=3)}
            m = {}
            for name, ks in (("A", A_IDS), ("C", (DECOYS["C"],)), ("D", (DECOYS["D"],))):
                cand = [(match(tmpl[k], allm, mask, s), k) for k in ks]
                (cr, s2, dy, dx), k = max(cand, key=lambda z: z[0][0])
                T = np.roll(tmpl[k][s2], (dy, dx), axis=(0, 1))
                m[name] = dict(T=T, corr=cr, scan=k, slice=s2, shift=(dy, dx))
            yt = torch.from_numpy(ens).float()
            with torch.no_grad():
                phi, sig_m = ddm2.stage12(m1, yt, dev, sg)
                g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * ds + s)
                o_dd = torch.cat([dd.walk_to(yt[j], float(sig_m[j]), 0.0, steps=ddm2.CFG["WALK_STEPS"], eta=1.0,
                                             sigma_floor=ddm2.CFG["SIG_LO"], generator=g, device=dev).cpu()
                                  for j in range(N)]).double().numpy()
            nbs = xs[nb[i]]
            outs = {"DDM2": o_dd, "Ours": ours(nbs, sg), "CDLNet": cdl(nbs, sg),
                    "Blur": gaussian_filter(ens, (0, 0, 1.5, 1.5)), "Input": ens}
            row = dict(dataset=ds, slice=s, match={k: dict(corr=v["corr"], scan=v["scan"], slice=v["slice"],
                                                          shift=v["shift"]) for k, v in m.items()})
            for name, O in outs.items():
                row[name] = {}
                for rg, rm in regions.items():
                    betas = {k: [] for k in m}
                    for j in range(N):
                        R = cmag(np.delete(ens, j, 0).mean(0))
                        e = (cmag(O[j]) - R)[rm]
                        for k, v in m.items():
                            T = v["T"]
                            cT = (T[mask] @ R[mask]) / (T[mask] @ T[mask]) * T[rm]   # scale fitted in the signal mask
                            t = cT - R[rm]
                            betas[k].append(float(e @ t / (t @ t)))
                    b = {k: float(np.mean(v)) for k, v in betas.items()}
                    row[name][rg] = dict(beta=b, memo=b["A"] - (b["C"] + b["D"]) / 2)
            res.append(row)
            print(f"{NAMES[ds]} s{s}: match corr A {m['A']['corr']:.2f} C {m['C']['corr']:.2f} D {m['D']['corr']:.2f}; "
                  + "; ".join(f"{n} {row[n]['signal']['memo']:+.3f}/{row[n]['outline']['memo']:+.3f}" for n in outs) + f"  ({time.time() - t0:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(args.out, "memo.json"), "w"), indent=1)
    L = ["Memorization test (descriptive): memo = beta_A - mean(beta_C, beta_D), a = 1, 16 central slices; "
         "beta = projection of the output's error onto (template - reference); Wilcoxon (two-sided) over slices.", "",
         "| scan | method | median memo | mean memo | slices > 0 | p | median beta_A | median beta_C | median beta_D |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in TEST:
        q = [r for r in res if r["dataset"] == ds]
        for rg in ("signal", "outline"):
          for n in ("DDM2", "Ours", "CDLNet", "Blur", "Input"):
            v = np.array([r[n][rg]["memo"] for r in q])
            p = wilcoxon(v).pvalue if np.any(v != 0) else 1.0
            L.append(f"| {NAMES[ds]} {rg} | {n} | {np.median(v):+.3f} | {v.mean():+.3f} | {(v > 0).sum()}/{len(v)} | {p:.2g} | "
                     + " | ".join(f"{np.median([r[n][rg]['beta'][k] for r in q]):+.3f}" for k in ("A", "C", "D")) + " |")
        L.append(f"| {NAMES[ds]} | (template match corr, median) | A {np.median([r['match']['A']['corr'] for r in q]):.2f} | "
                 f"C {np.median([r['match']['C']['corr'] for r in q]):.2f} | D {np.median([r['match']['D']['corr'] for r in q]):.2f} | | | | |")
    open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
