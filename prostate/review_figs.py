# -*- coding: utf-8 -*-
"""PRO1 visual review (user 2026-11-19): BM4D, CDLNet (Rep2Rep-Shuffle), ours and DDM2 side by side on validation
exams only (never test). Descriptive; selection is not done yet, so fixed provisional settings are used and printed.

For each exam (direction, central slice) and a: input = mean of averages 0..a-1 (the A half), outputs of each method
at sigma_hat / sqrt(a) (r = 0, as published), reference = mean of the other 12 - a averages (independent of the input).
  fig 1  magnitude: input | methods | reference (12 - a) | all 12
  fig 2  residual input - output (real channel; phase is removed so signal is ~real): should be noise-like;
         anatomy here = signal the method removed
  fig 3  error output - reference (real channel), zoomed on the centre (prostate)
Per panel: single-split n_eff (signal region, r = 0; noisy: one split, one slice). Numbers also to review_numbers.txt.

    CUDA_VISIBLE_DEVICES=-1 python prostate/review_figs.py --out E:/data/python/diffusion/prostate/figures/review_2026-11-19
"""
import os, sys, json, time, argparse, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (os.path.join(REPO, "baselines"), os.path.join(REPO, "experiments")):
    sys.path.insert(0, p)
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import _common                                              # noqa: E402,F401
import torch                                                # noqa: E402
import matplotlib; matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from scipy.ndimage import gaussian_filter                   # noqa: E402
import base3                                                # noqa: E402
from _data import load_datasets, prostate_ids               # noqa: E402
from _ratio_core import cmag                                # noqa: E402

N = 12


def neff_single(est, ref, ens, a):
    """split-half n_eff of one estimate (2, H, W) against the B-half reference, signal region (base3.score arithmetic)."""
    mean = ens.mean(0)
    vpix = ((((ens - mean) ** 2).sum(0)) / (N - 1)).mean(0)
    sm = gaussian_filter(cmag(mean), 3.0)
    v = sm > np.median(sm)
    s2 = float(vpix[v].mean())
    mse = float(((est - ref) ** 2).mean(0)[v].mean() - s2 / (N - a))
    return s2 / mse if mse > 0 else float("inf")


def select_dial(dirs):
    """{a: (p, r, geometric-mean n_eff)} maximizing mean log n_eff (signal) over the scored validation slices in the
    parts of `dirs` (model parts: list of rows; classical parts: {p: rows})."""
    import glob
    acc = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "parts", "*.json")):
            obj = json.load(open(f))
            for pk, rows in (obj.items() if isinstance(obj, dict) else [(None, obj)]):
                for row in rows:
                    if row["region"] != "signal":
                        continue
                    for k, v in row.items():
                        if k.startswith("neff_r"):
                            acc.setdefault((row["a"], pk, float(k[6:])), []).append(np.log(max(v, 1e-6)))
    best = {}
    for (a, pk, r), v in acc.items():
        g = float(np.exp(np.mean(v)))
        if a not in best or g > best[a][2]:
            best[a] = (None if pk is None else float(pk), r, g)
    return best


def ddm2_outputs(run, reps, dev, seed, sigma):
    """DDM2 (ddm2_cur, as pro1.ddm2_eval): stage I -> II -> III per repetition, posterior sample; returns (n, 2, H, W)."""
    import ddm2, ddm2_cur
    from unet import UNet
    from n2n import N2N_DSM
    m1 = ddm2_cur.load_stage1(run, dev)
    blob = torch.load(os.path.join(run, "stage3", "ckpt", "ddm2_003000.pkl"), map_location=dev, weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    mdl = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net)
    net.load_state_dict(blob["state_dict"]); net.eval()
    yt = torch.from_numpy(reps).float()
    with torch.no_grad():
        phi, sig_m = ddm2.stage12(m1, yt, dev, sigma)
        g = torch.Generator(device=dev).manual_seed(seed)
        x0 = torch.cat([mdl.walk_to(yt[j], float(sig_m[j]), 0.0, steps=ddm2.CFG["WALK_STEPS"], eta=1.0,
                                    sigma_floor=ddm2.CFG["SIG_LO"], generator=g, device=dev).cpu()
                        for j in range(yt.shape[0])])
    return x0.double().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exams", nargs="+", default=["014", "048"])
    ap.add_argument("--dir", default="x")
    ap.add_argument("--a", type=int, nargs="+", default=[1, 3, 11])
    ap.add_argument("--iter", type=int, default=3000, help="checkpoint of ours / CDLNet (provisional: last)")
    ap.add_argument("--bm4d-p", type=float, default=1.5, help="provisional: best of the grid on validation")
    ap.add_argument("--ours", default="runs/pro1/OURS_s101"); ap.add_argument("--cdl", default="runs/pro1/CDL_SHUF_s101")
    ap.add_argument("--ddm2", default="runs/pro1/DDM2_s101", help="used only if stage III is finished")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dial", action="store_true", help="apply each method's dial r (and BM4D p) selected on the "
                    "central validation slices (runs/pro1/review/val_c1_*, BM4D_c1_val*)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    val = set(json.load(open(os.path.join(r"E:\data\python\diffusion\prostate\dataset", "split.json")))["val"])
    assert set(args.exams) <= val, "review figures use validation exams only"
    os.makedirs(args.out, exist_ok=True)
    dev = "cpu"
    meths = {"BM4D p%.2g" % args.bm4d_p: ("bm4d", None),
             "CDLNet (R2R-shuf)": ("model", base3.load_model("cdl", os.path.join(args.cdl, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), dev)),
             "Ours": ("model", base3.load_model("slab", os.path.join(args.ours, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), dev))}
    have_ddm2 = os.path.exists(os.path.join(args.ddm2, "stage3", "ckpt", "ddm2_003000.pkl"))
    if have_ddm2:
        meths["DDM2"] = ("ddm2", None)
    sel = {}
    if args.dial:
        it = f"_it{args.iter}"
        src = {"BM4D": ["runs/pro1/BM4D_c1_val", "runs/pro1/BM4D_c1_val_p23"],
               "CDLNet (R2R-shuf)": ["runs/pro1/review/val_c1_" + os.path.basename(args.cdl) + it],
               "Ours": ["runs/pro1/review/val_c1_" + os.path.basename(args.ours) + it],
               "DDM2": ["runs/pro1/review/val_c1_" + os.path.basename(args.ddm2) + "_it3000"]}
        meths = {("BM4D" if n.startswith("BM4D") else n): v for n, v in meths.items()}
        for n in meths:
            dirs = [d for d in src[n] if os.path.isdir(os.path.join(d, "parts"))]
            assert dirs, "no validation scores for " + n
            sel[n] = select_dial(dirs)
    txt = [f"PRO1 review {time.strftime('%Y-%m-%d %H:%M')}: validation exams {args.exams}, direction {args.dir}, "
           f"central slice; input = averages 0..a-1; reference = the other 12-a. Provisional settings: ours/CDL it "
           f"{args.iter} (seed 101), BM4D p {args.bm4d_p}, DDM2 {'s101 it 3000' if have_ddm2 else 'not yet trained'}; "
           f"r = {'selected on the 36 central validation slices (dial; BM4D p too)' if args.dial else '0'}. "
           f"n_eff = single split, signal region (noisy)."]
    for n, s_ in sel.items():
        txt.append(f"selection {n}: " + "; ".join(f"a={a} " + (f"p {p:g} " if p is not None else "") + f"r {r:.3f} "
                                                   f"(val geo n_eff {g:.2f})" for a, (p, r, g) in sorted(s_.items())))
    for ex in args.exams:
        sid = f"P{ex}{args.dir}"
        x, meta, sig = load_datasets([sid])
        x, sig = x.double().numpy(), sig.double().numpy()
        i = len(meta) // 2
        nb = base3.neighbours(meta, base3.K_SLAB).numpy()
        nbs = x[nb[i]]; K = base3.K_SLAB; ens = nbs[K]; sg = float(sig[i])
        rows = []
        for a in args.a:
            A, B = list(range(a)), list(range(a, N))
            inp = ens[A].mean(0); ref = ens[B].mean(0)
            vnb = nbs[:, A].mean(1)[:, None]                      # (2K+1, 1, 2, H, W)
            outs = {}
            for name, (kind, obj) in meths.items():
                t0 = time.time()
                if kind == "bm4d":
                    pp = sel[name][a][0] if args.dial else args.bm4d_p
                    outs[name] = base3.classical_decoder("bm4d", pp)(vnb, sg / np.sqrt(a))[0]
                elif kind == "model":
                    outs[name] = base3.model_decoder(obj[0], dev)(vnb, sg / np.sqrt(a))[0]
                else:
                    seed = 20261116 + 1000 * (3 * int(ex) + "xyz".index(args.dir)) + meta[i][1]
                    outs[name] = ddm2_outputs(args.ddm2, ens[A], dev, seed, sg).mean(0)
                if args.dial:
                    outs[name] = outs[name] + sel[name][a][1] * (inp - outs[name])   # dial: e = x0 + r (A-mean - x0)
                print(f"{sid} a={a} {name}: {time.time() - t0:.0f} s", flush=True)
            ne = {n: neff_single(o, ref, ens, a) for n, o in outs.items()}
            txt.append(f"{sid} slice {meta[i][1]} a={a:2d}: " + ", ".join(f"{n} {v:.2f}" for n, v in ne.items())
                       + f"  (plain averaging = {a})")
            rows.append((a, inp, outs, ref, ne))
        allm = cmag(ens.mean(0))
        vmax = np.percentile(allm, 99.5)
        cols = len(meths) + 3
        # fig 1: magnitude
        f, ax = plt.subplots(len(rows), cols, figsize=(2.3 * cols, 2.4 * len(rows)), squeeze=False)
        for r, (a, inp, outs, ref, ne) in enumerate(rows):
            lab = lambda n: n + ((f" r{sel[n][a][1]:.2f}" + (f" p{sel[n][a][0]:g}" if sel[n][a][0] is not None else ""))
                                 if args.dial else "")
            panels = [(f"input: mean of {a}", inp)] + [(f"{lab(n)}\nn_eff {ne[n]:.1f}", o) for n, o in outs.items()] \
                     + [(f"reference: mean of {N - a}", ref), ("all 12", ens.mean(0))]
            for c, (t, im) in enumerate(panels):
                ax[r, c].imshow(cmag(im), cmap="gray", vmin=0, vmax=vmax); ax[r, c].set_title(t, fontsize=8)
                ax[r, c].axis("off")
        f.suptitle(f"{sid} slice {meta[i][1]} (validation): magnitude", fontsize=10); f.tight_layout()
        f.savefig(os.path.join(args.out, f"review_{sid}_1_magnitude.png"), dpi=150); plt.close(f)
        # fig 2: residual input - output (what each method removed)
        f, ax = plt.subplots(len(rows), len(meths), figsize=(2.3 * len(meths), 2.4 * len(rows)), squeeze=False)
        for r, (a, inp, outs, ref, ne) in enumerate(rows):
            lim = 3 * sg / np.sqrt(a)
            for c, (n, o) in enumerate(outs.items()):
                ax[r, c].imshow((inp - o)[0], cmap="gray", vmin=-lim, vmax=lim)
                ax[r, c].set_title(f"{lab(n)}, a={a}\nremoved (input - output)", fontsize=8); ax[r, c].axis("off")
        f.suptitle(f"{sid}: residuals, real channel, ±3σ/√a (should be noise-like; anatomy = removed signal)", fontsize=9)
        f.tight_layout(); f.savefig(os.path.join(args.out, f"review_{sid}_2_residual.png"), dpi=150); plt.close(f)
        # fig 3: zoomed error vs the independent reference
        H = ens.shape[-1]; z = slice(H // 4, 3 * H // 4)
        f, ax = plt.subplots(len(rows), len(meths) + 1, figsize=(2.3 * (len(meths) + 1), 2.4 * len(rows)), squeeze=False)
        for r, (a, inp, outs, ref, ne) in enumerate(rows):
            lim = 3 * sg / np.sqrt(a)
            for c, (n, o) in enumerate([("input", inp)] + list(outs.items())):
                ax[r, c].imshow((o - ref)[0][z, z], cmap="RdBu_r", vmin=-lim, vmax=lim)
                ax[r, c].set_title(f"{n}, a={a}\noutput - reference (zoom)", fontsize=8); ax[r, c].axis("off")
        f.suptitle(f"{sid}: error vs independent reference, real channel, ±3σ/√a, centre zoom", fontsize=9)
        f.tight_layout(); f.savefig(os.path.join(args.out, f"review_{sid}_3_error_zoom.png"), dpi=150); plt.close(f)
    open(os.path.join(args.out, "review_numbers.txt"), "w", encoding="utf-8").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
