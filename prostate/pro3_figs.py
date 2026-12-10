# -*- coding: utf-8 -*-
"""PRO3 example images for visual review (presentation only; no new statistics).

Central slice of the first --n-exams test exams (x direction), a = 1 and a = 11. Every method is decoded with its
fold-selected configuration and dial r (seed 101, first fixed split of the secondary metrics), through the same
decoders as `pro3.py sec-outputs` (pro2_secondary.decoder_for with the PRO3 run directories).
Per a, three rows: magnitude (common window), 2x zoom on the centre, removed = |input| - |output| (±window/4).
Last column: mean of all 12 repetitions (visual reference only; not ground truth).

    python prostate/pro3_figs.py [--n-exams 3] [--cpu]      -> runs/pro3/figs/ex_<scan>_s<slice>.png (not committed)
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro3                                                   # noqa: E402  (configures paths; chdir to the repo)

METHODS = [("Ours", "OURS"), ("No ladder", "OURS_NL"), ("Full ladder", "OURS_FULL"), ("Rep2Rep-Shuffle\n+ CDLNet", "CDL_SHUF"),
           ("BM4D", "BM4D"), ("DDM2", "DDM2F"), ("PER", "PER")]
INK = "#222222"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-exams", type=int, default=3); ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    import torch
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    import pro2_secondary as S
    S.OUT, S.R2 = os.path.join(pro3.R3, "secondary"), pro3.R3
    S.RUNDIR.update(pro3.RUNDIR3); S.KIND["OURS_FULL"] = "slab"
    import ddm2_faithful as DF
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cf = json.load(open(os.path.join(S.OUT, "configs.json"), encoding="utf-8"))
    fold_of = {e: k for k, v in cf["folds"].items() for e in v}
    x, meta, sig = S.pro1.load("test", dirs="x", n_exams=args.n_exams)
    nb = S.base3.neighbours(meta, 2).numpy()
    cnorm = DF.D.norm_consts(torch.from_numpy(x), meta)
    out = os.path.join(pro3.R3, "figs"); os.makedirs(out, exist_ok=True)
    slice_seed = lambda i: 20261202 + 1000 * (3 * int(meta[i][0][1:4]) + "xyz".index(meta[i][0][4])) + meta[i][1]
    for i in S.pro1.selected(meta, 1):
        scan, sl = meta[i]; exam = scan[1:4]; k = fold_of[exam]
        ens = x[i]; full = S.cmag(ens.mean(0))
        sm = gaussian_filter(full, 3.0); vmax = np.percentile(full[sm > np.median(sm)], 99.5)
        H, W = full.shape; zy, zx = slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4)
        blocks = []
        for a in (1, 11):
            cb = S._common.splits(a, S.N, 12)[0]; van = ens[list(cb)].mean(0)
            row = [(f"input: {'1 repetition' if a == 1 else f'mean of {a}'}", van)]
            for lab, m in METHODS:
                c = cf["configs"].get(m, {}).get(str(a), {}).get(k)
                if c is None:
                    row.append((f"{lab}\n(not run at a = {a})", None)); continue
                f = S.decoder_for(m, a, c, device, slice_seed)
                est = f(x, nb, i, cb, float(sig[i]), c=cnorm) if m == "DDM2F" else f(x, nb, i, cb, float(sig[i]))
                cfgs = f"it{c['config']}" if m not in ("BM4D", "DDM2F") else ("p = %.3g" % float(c["config"]) if m == "BM4D" else "final")
                row.append((f"{lab}\n({cfgs}, r = {c['r']:.2f})", est + c["r"] * (van - est)))
                print(scan, sl, a, m, flush=True)
            blocks.append((a, row))
        ncol = len(blocks[0][1]) + 1
        fig, axs = plt.subplots(6, ncol, figsize=(1.9 * ncol, 12.2))
        for b, (a, row) in enumerate(blocks):
            van = S.cmag(row[0][1])
            for c_, (lab, img) in enumerate(row):
                r0 = 3 * b
                if img is None:
                    axs[r0, c_].set_title(lab, fontsize=7, color=INK); continue
                mg = S.cmag(img)
                axs[r0, c_].imshow(mg, cmap="gray", vmin=0, vmax=vmax); axs[r0, c_].set_title(lab, fontsize=7, color=INK)
                axs[r0 + 1, c_].imshow(mg[zy, zx], cmap="gray", vmin=0, vmax=vmax)
                d = van - full if c_ == 0 else van - mg
                axs[r0 + 2, c_].imshow(d, cmap="RdBu_r", vmin=-vmax / 4, vmax=vmax / 4)
            axs[3 * b, 0].set_ylabel(f"a = {a}", fontsize=10, color=INK)
            axs[3 * b + 1, 0].set_ylabel("2x zoom", fontsize=8, color=INK)
            axs[3 * b + 2, 0].set_ylabel("removed\n(input − output;\nfirst: input − mean 12)", fontsize=7, color=INK)
            axs[3 * b, -1].imshow(full, cmap="gray", vmin=0, vmax=vmax); axs[3 * b, -1].set_title("mean of all 12\n(reference)", fontsize=7, color=INK)
            axs[3 * b + 1, -1].imshow(full[zy, zx], cmap="gray", vmin=0, vmax=vmax)
        for ax in axs.flat:
            ax.set_xticks([]); ax.set_yticks([])
            if not ax.images:
                ax.axis("off")
        fig.suptitle(f"PRO3 test exam {exam} (fold {k}), central slice {sl}: magnitude, common window; removed rows ±{vmax / 4:.3g} "
                     "(red = input brighter). Fold-selected configuration and dial r, seed 101.", x=0.01, ha="left", fontsize=9, color=INK)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"ex_{scan}_s{sl:02d}.png"), dpi=130); plt.close(fig)
        print("wrote", scan, sl, flush=True)


if __name__ == "__main__":
    main()
