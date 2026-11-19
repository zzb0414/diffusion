# -*- coding: utf-8 -*-
"""ASL visual review after the DDM2 fix (user 2026-11-19): BM4D, CDLNet (Rep2Rep-Shuffle), ours (AUG) and DDM2 side
by side on the BASE3 test scans (6 = 1104c, coil1; 8 = 1110, coil2), central slice. Descriptive only (BASE3 is
already reported); seed 101, checkpoint 3000.

Layout as prostate/review_figs.py: input = mean of repetitions 0..a-1, outputs at sigma_hat / sqrt(a), reference =
mean of the other N - a repetitions.
  fig 1 magnitude | fig 2 residual input - output (real channel, ±3σ/√a) | fig 3 error vs reference (zoom)
--dial: each method's r (BM4D: p and r) per a maximizing the geometric-mean n_eff (signal) over both scans' BASE3
evaluations (runs/base3/*/eval_*/neff.csv); descriptive, not the cross-fitted protocol. Without --dial: r = 0, BM4D p 1.

    CUDA_VISIBLE_DEVICES=-1 python baselines/review_figs_asl.py --out E:/data/python/diffusion/asl_figures/review_x [--dial]
"""
import os, sys, time, argparse, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "prostate"))
import review_figs as RF                                    # noqa: E402  (paths, chdir to the repo, ddm2_outputs)
import torch                                                # noqa: E402
import pandas as pd                                         # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from scipy.ndimage import gaussian_filter                   # noqa: E402
import base3                                                # noqa: E402
from _data import load_datasets                             # noqa: E402
from _ratio_core import cmag                                # noqa: E402

NAMES = {6: "1104c (coil1)", 8: "1110 (coil2)"}


SRC = {"BM4D": None, "CDLNet (R2R-shuf)": "runs/base3/CDL_SHUF_s101/eval_it3000/neff.csv",
       "Ours": "runs/base3/AUG_s101/eval_it3000/neff.csv", "DDM2": "runs/base3/DDM2_s101/eval_it3000/neff.csv"}


def pooled(name, ds, a, p, r):
    """Scan-level n_eff: geometric mean over the scan's slices of the BASE3 evaluation (all splits of the subset),
    signal region, at the r (and BM4D p) shown. Stable at every a, unlike a single split on one slice."""
    f = SRC[name] or f"runs/base3/BM4D/eval_p{p}/neff.csv"
    d = pd.read_csv(f)
    g = d[(d["region"] == "signal") & (d["dataset"] == ds) & (d["a"] == a)][f"neff_r{r:.4f}"]
    return float(np.exp(np.log(g.clip(lower=1e-6)).mean()))


def select(csvs):
    """{a: (p, r, geo n_eff)} over the signal rows of csvs ({p or None: path})."""
    best = {}
    for p, f in csvs.items():
        d = pd.read_csv(f); d = d[d["region"] == "signal"]
        rc = [c for c in d.columns if c.startswith("neff_r")]
        for a, g in d.groupby("a"):
            gm = np.exp(np.log(g[rc].clip(lower=1e-6)).mean())
            r = gm.idxmax()
            if a not in best or gm[r] > best[a][2]:
                best[a] = (p, float(r[6:]), float(gm[r]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="+", default=[6, 8])
    ap.add_argument("--a", type=int, nargs="+", default=[1, 3, 9])
    ap.add_argument("--dial", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    dev = "cpu"
    meths = {"BM4D": ("bm4d", None),
             "CDLNet (R2R-shuf)": ("model", base3.load_model("cdl", "runs/cdl/CDL_SHUF_s101/foldall/ckpt/mse_003000.pkl", dev)),
             "Ours": ("model", base3.load_model("slab", "runs/lever/AUG_s101/foldall/ckpt/mse_003000.pkl", dev)),
             "DDM2": ("ddm2", "runs/ddm2cur/s101")}
    sel = {}
    if not args.dial:
        sel = {n: {a: ((1.0 if n == "BM4D" else None), 0.0, None) for a in args.a} for n in meths}
    if args.dial:
        sel = {"BM4D": select({float(f.split("eval_p")[1].split(os.sep)[0].split("/")[0]): f
                               for f in glob.glob("runs/base3/BM4D/eval_p*/neff.csv")}),
               "CDLNet (R2R-shuf)": select({None: "runs/base3/CDL_SHUF_s101/eval_it3000/neff.csv"}),
               "Ours": select({None: "runs/base3/AUG_s101/eval_it3000/neff.csv"}),
               "DDM2": select({None: "runs/base3/DDM2_s101/eval_it3000/neff.csv"})}
    txt = [f"ASL review {time.strftime('%Y-%m-%d %H:%M')} (DDM2 fixed): BASE3 test scans {args.datasets}, central slice; "
           f"seed 101, it 3000; input = repetitions 0..a-1, reference = the others. "
           + ("r (BM4D p) per a = best geometric-mean n_eff over both scans (descriptive)." if args.dial
              else "r = 0, BM4D p 1 (as published).") + " Panel n_eff: the scan's pooled n_eff (geometric mean over its "
           "slices of the BASE3 evaluation, all splits, signal region), at the r / p shown; a single split on one slice "
           "is too noisy to show (it can even be undefined at a = 9, where the reference is one repetition)."]
    for n, s_ in (sel.items() if args.dial else []):
        txt.append(f"dial {n}: " + "; ".join(f"a={a} " + (f"p {p:g} " if p is not None else "") + f"r {r:.3f} "
                                             f"(geo n_eff {g:.2f})" for a, (p, r, g) in sorted(s_.items())))
    for ds in args.datasets:
        x, meta, sig = load_datasets([ds])
        x, sig = x.double().numpy(), sig.double().numpy()
        N = x.shape[1]
        i = len(meta) // 2
        nb = base3.neighbours(meta, base3.K_SLAB).numpy()
        nbs = x[nb[i]]; ens = nbs[base3.K_SLAB]; sg = float(sig[i])
        tag = f"ds{ds}_s{meta[i][1]}"
        rows = []
        for a in args.a:
            A, B = list(range(a)), list(range(a, N))
            inp = ens[A].mean(0); ref = ens[B].mean(0)
            vnb = nbs[:, A].mean(1)[:, None]
            outs = {}
            for name, (kind, obj) in meths.items():
                t0 = time.time()
                if kind == "bm4d":
                    outs[name] = base3.classical_decoder("bm4d", sel[name][a][0])(vnb, sg / np.sqrt(a))[0]
                elif kind == "model":
                    outs[name] = base3.model_decoder(obj[0], dev)(vnb, sg / np.sqrt(a))[0]
                else:
                    outs[name] = RF.ddm2_outputs(obj, ens[A], dev, 20261116 + 1000 * ds + meta[i][1], sg).mean(0)
                outs[name] = outs[name] + sel[name][a][1] * (inp - outs[name])   # dial (r = 0 without --dial)
                print(f"{tag} a={a} {name}: {time.time() - t0:.0f} s", flush=True)
            ne = {n: pooled(n, ds, a, sel[n][a][0], sel[n][a][1]) for n in outs}
            txt.append(f"{tag} a={a}: " + ", ".join(f"{n} {v:.2f}" for n, v in ne.items()) + f"  (scan pooled; plain averaging = {a})")
            rows.append((a, inp, outs, ref, ne))
        lab = lambda n, a: n + ((f" r{sel[n][a][1]:.2f}" + (f" p{sel[n][a][0]:g}" if sel[n][a][0] is not None else ""))
                                if args.dial else "")
        vmax = np.percentile(cmag(ens.mean(0)), 99.5)
        cols = len(meths) + 3
        f, ax = plt.subplots(len(rows), cols, figsize=(2.3 * cols, 2.4 * len(rows)), squeeze=False)
        for r, (a, inp, outs, ref, ne) in enumerate(rows):
            panels = [(f"input: mean of {a}", inp)] + [(f"{lab(n, a)}\nscan n_eff {ne[n]:.1f}", o) for n, o in outs.items()] \
                     + [(f"reference: mean of {N - a}", ref), (f"all {N}", ens.mean(0))]
            for c, (t, im) in enumerate(panels):
                ax[r, c].imshow(cmag(im), cmap="gray", vmin=0, vmax=vmax); ax[r, c].set_title(t, fontsize=8)
                ax[r, c].axis("off")
        f.suptitle(f"ASL {NAMES.get(ds, ds)} slice {meta[i][1]}: magnitude (one colour scale per scan)", fontsize=10)
        f.tight_layout(); f.savefig(os.path.join(args.out, f"review_{tag}_1_magnitude.png"), dpi=150); plt.close(f)
        f, ax = plt.subplots(len(rows), len(meths), figsize=(2.3 * len(meths), 2.4 * len(rows)), squeeze=False)
        for r, (a, inp, outs, ref, ne) in enumerate(rows):
            lim = 3 * sg / np.sqrt(a)
            for c, (n, o) in enumerate(outs.items()):
                ax[r, c].imshow((inp - o)[0], cmap="gray", vmin=-lim, vmax=lim)
                ax[r, c].set_title(f"{lab(n, a)}, a={a}\nremoved (input - output)", fontsize=8); ax[r, c].axis("off")
        f.suptitle(f"ASL {NAMES.get(ds, ds)}: residuals, real channel, ±3σ/√a (anatomy = removed signal)", fontsize=9)
        f.tight_layout(); f.savefig(os.path.join(args.out, f"review_{tag}_2_residual.png"), dpi=150); plt.close(f)
        H = ens.shape[-1]; z = slice(H // 4, 3 * H // 4)
        f, ax = plt.subplots(len(rows), len(meths) + 1, figsize=(2.3 * (len(meths) + 1), 2.4 * len(rows)), squeeze=False)
        for r, (a, inp, outs, ref, ne) in enumerate(rows):
            lim = 3 * sg / np.sqrt(a)
            for c, (n, o) in enumerate([("input", inp)] + list(outs.items())):
                ax[r, c].imshow((o - ref)[0][z, z], cmap="RdBu_r", vmin=-lim, vmax=lim)
                ax[r, c].set_title(f"{n}, a={a}\noutput - reference (zoom)", fontsize=8); ax[r, c].axis("off")
        f.suptitle(f"ASL {NAMES.get(ds, ds)}: error vs independent reference, real channel, ±3σ/√a, centre zoom", fontsize=9)
        f.tight_layout(); f.savefig(os.path.join(args.out, f"review_{tag}_3_error_zoom.png"), dpi=150); plt.close(f)
    open(os.path.join(args.out, "review_numbers.txt"), "w", encoding="utf-8").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
