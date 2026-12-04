# -*- coding: utf-8 -*-
"""PRO2 figures for visual review (exploratory presentation of pre-registered results; no new statistics).

  stats     from runs/pro2/report/summary.json: forest plot of every ratio (fig1), n_eff gain over averaging vs depth a
            (fig2), learning curve (fig3)
  examples  CPU decoding of the central slice of test exams at a = 1 and 6 with each method's fold-selected
            configuration and dial r (seed 101, first fixed split, as in the secondary metrics) (fig4_<scan>)

Output: runs/pro2/figs/ (figures are not committed).
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
R2 = os.path.join(REPO, "runs", "pro2")
FIG = os.path.join(R2, "figs")
# Okabe-Ito (colour-blind safe); every series also has its own marker and a direct label
COL = {"ours": "#0072B2", "cdl": "#E69F00", "per": "#009E73", "ddm2": "#CC79A7", "avg": "#555555", "bm4d": "#D55E00",
       "nl": "#56B4E9", "uni": "#009E73", "tk1": "#E69F00", "pd": "#CC79A7", "pr": "#D55E00", "walk": "#999999"}
INK, MUTED = "#222222", "#777777"


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight"})


def stats(_):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    style(plt)
    d = json.load(open(os.path.join(R2, "report", "summary.json"), encoding="utf-8"))
    os.makedirs(FIG, exist_ok=True)

    # fig1: forest plot of every ratio (ours / X), 90% CI, log scale
    rows = []
    for fam, key in (("Primary (Holm over 6)", "primary"), ("Ablations (Holm over 10)", "ablations"),
                     ("Descriptive", "descriptive")):
        rows.append((fam, None))
        rows += [(k, v) for k, v in d[key].items()]
    short = lambda k: (k.replace("ours / ", "").replace(" + dial", "").replace("DDM2 (a = 1: our single-image adaptation; "
                       "a = 11: as published)", "DDM2").replace("Rep2Rep-Shuffle + CDLNet", "Rep2Rep-Shuffle")
                       .replace(" (BM4D slices)", " [BM4D slices]").replace(" (equivalence, bounds 0.95–1.05)", " [equiv.]"))
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(rows) + 0.8))
    y = 0; yt, yl = [], []
    for k, v in rows:
        y -= 1
        if v is None:
            ax.text(0.505, y, k, fontweight="bold", color=INK, va="center", transform=ax.get_yaxis_transform()); continue
        lo, hi, e = v["ci_lo"], v["ci_hi"], v["estimate"]
        win = lo > 1; loss = hi < 1
        c = COL["ours"] if win else (COL["bm4d"] if loss else MUTED)
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot([e], [y], "o", ms=5, color=c, mec="white", mew=1)
        ax.text(1.02, y, f"{e:.3f}× ({v['wins']}/{v['n']})", va="center", fontsize=8, color=INK,
                transform=ax.get_yaxis_transform())
        yt.append(y); yl.append(short(k))
        if "equiv" in k:
            ax.fill_betweenx([y - 0.4, y + 0.4], 0.95, 1.05, color="#eeeeee", zorder=0)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xscale("log"); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8); ax.set_ylim(y - 0.7, 0.3)
    ticks = [0.8, 0.9, 1, 1.2, 1.5, 2, 3, 4]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("n_eff ratio, ours / comparator (geometric mean over 24 exams, 90% bootstrap CI)\n"
                  "> 1: ours better. Blue: CI above 1; orange: CI below 1; grey: CI spans 1. Right: estimate (exams ours better)")
    ax.set_title("PRO2: cross-validated ratios (4 folds × 6 exams)", loc="left", color=INK)
    fig.savefig(os.path.join(FIG, "fig1_forest.png")); plt.close(fig)

    # fig2: gain over averaging (n_eff / a) vs depth a — two panels (comparators; ablations), one y-scale each
    A = [1, 2, 3, 6, 9, 11]
    ab = d["absolute"]
    g = lambda m, kind="dial": [ab.get(f"{m}_{kind}_a{a}") for a in A]
    panels = [("Comparators", [("Ours", "OURS", "ours", "o"), ("Rep2Rep-Shuffle + CDLNet", "CDL_SHUF", "cdl", "s"),
                               ("Per-repetition (PER)", "PER", "per", "^"), ("DDM2", "DDM2F", "ddm2", "D"),
                               ("Averaging", "AVG", "avg", "")]),
              ("Ablations of ours", [("Ours", "OURS", "ours", "o"), ("No noise ladder", "OURS_NL", "nl", "v"),
                                     ("Uniform m", "OURS_UNI", "uni", "^"), ("Target from 1 repetition", "OURS_TK1", "tk1", "s"),
                                     ("Direct regressor", "OURS_PD", "pd", "D"), ("Residual (no σ²)", "OURS_PR", "pr", "P"),
                                     ("ODE walk", "OURS_ODE", "walk", "x"), ("Ancestral walk", "OURS_ANC", "walk", "+")])]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (title, ms) in zip(axs, panels):
        for lab, m, c, mk in ms:
            v = g(m, "None" if m == "AVG" else "dial")
            pts = [(a, x / a) for a, x in zip(A, v) if x is not None]
            if not pts:
                continue
            xa, ya = zip(*pts)
            ls = ":" if m in ("OURS_ODE", "OURS_ANC") else "-"
            ax.plot(xa, ya, ls, marker=mk or None, ms=5, lw=2 if m == "OURS" else 1.4, color=COL[c], mec="white",
                    mew=0.8, label=lab, zorder=3 if m == "OURS" else 2)
        ax.set_xscale("log"); ax.set_xticks(A); ax.set_xticklabels(A); ax.minorticks_off()
        ax.set_xlabel("repetitions averaged at input, a (of N = 12)"); ax.set_title(title, loc="left", color=INK)
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("gain over averaging, n_eff / a\n(geometric mean over 24 exams, all slices, + dial)")
    fig.suptitle("PRO2: effective number of repetitions per acquired repetition", x=0.01, ha="left", color=INK)
    fig.savefig(os.path.join(FIG, "fig2_gain_vs_depth.png")); plt.close(fig)

    # fig3: learning curve, small multiples per depth a
    n_tr = [5, 10, 20, 38]
    keys = ["OURS_LC05", "OURS_LC10", "OURS_LC20", "OURS"]
    fig, axs = plt.subplots(1, 6, figsize=(12, 2.6))
    for ax, a in zip(axs, A):
        v = [ab[f"{k}_dial_a{a}"] / a for k in keys]
        ax.plot(n_tr, v, "-o", color=COL["ours"], ms=5, mec="white", mew=0.8, lw=2)
        for x_, v_ in zip(n_tr, v):
            ax.annotate(f"{v_:.2f}", (x_, v_), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=INK)
        lo, hi = min(v), max(v); pad = max(0.06 * hi, hi - lo)
        ax.set_ylim(lo - pad, hi + pad); ax.set_xscale("log"); ax.set_xticks(n_tr); ax.set_xticklabels(n_tr); ax.minorticks_off()
        ax.set_title(f"a = {a}", color=INK, fontsize=9)
    axs[0].set_ylabel("n_eff / a")
    fig.supxlabel("training exams (38 = full training set; seeds 101 and 102 averaged in log)", fontsize=9, color=INK)
    fig.suptitle("PRO2 learning curve (24 pool exams; y-axes are per panel and zoomed)", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_learning_curve.png")); plt.close(fig)
    print("wrote fig1–fig3 to", FIG)


def examples(args):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    style(plt); plt.rcParams["axes.grid"] = False
    import torch
    import pro2_secondary as S          # same decoders and configurations as the secondary metrics
    from scipy.ndimage import gaussian_filter
    torch.set_num_threads(4)
    cf = json.load(open(os.path.join(S.OUT, "configs.json"), encoding="utf-8"))
    fold_of = {e: k for k, v in cf["folds"].items() for e in v}
    x, meta, sig = S.pro1.load("test", dirs="x", n_exams=args.n_exams)
    nb = S.base3.neighbours(meta, 2).numpy()
    centre = S.pro1.selected(meta, 1)
    methods = [("Ours", "OURS"), ("No noise ladder", "OURS_NL"), ("Rep2Rep-Shuffle", "CDL_SHUF"), ("PER", "PER")]
    os.makedirs(FIG, exist_ok=True)
    for i in centre:
        scan, sl = meta[i]
        exam = scan[1:4]; k = fold_of[exam]
        ens = x[i]; full = S.cmag(ens.mean(0))
        mask = gaussian_filter(full, 3.0) > np.median(gaussian_filter(full, 3.0))
        vmax = np.percentile(full[mask], 99.5)
        rows = []
        for a in (1, 6):
            cb = S._common.splits(a, S.N, 12)[0]
            van = ens[list(cb)].mean(0)
            row = [(f"input: mean of {a}" if a > 1 else "input: 1 repetition", van)]
            for lab, m in methods:
                c = cf["configs"][m][str(a)][k]
                f = S.decoder_for(m, a, c, "cpu", lambda j: 0)
                est = f(x, nb, i, cb, float(sig[i]))
                row.append((f"{lab}\n(it{c['config']}, r = {c['r']:.2f})", est + c["r"] * (van - est)))
            rows.append((a, row))
        ncol = len(rows[0][1]) + 1
        fig, axs = plt.subplots(4, ncol, figsize=(2.0 * ncol, 8.4))
        for r_, (a, row) in enumerate(rows):
            van = row[0][1]
            for c_, (lab, img) in enumerate(row):
                axs[2 * r_, c_].imshow(S.cmag(img), cmap="gray", vmin=0, vmax=vmax)
                axs[2 * r_, c_].set_title(lab, fontsize=8, color=INK)
                if c_ == 0:
                    axs[2 * r_ + 1, c_].imshow(S.cmag(van) - full, cmap="RdBu_r", vmin=-vmax / 4, vmax=vmax / 4)
                    axs[2 * r_ + 1, c_].set_title("input − mean of 12", fontsize=8, color=INK)
                else:
                    axs[2 * r_ + 1, c_].imshow(S.cmag(van) - S.cmag(img), cmap="RdBu_r", vmin=-vmax / 4, vmax=vmax / 4)
                    axs[2 * r_ + 1, c_].set_title("removed: input − output", fontsize=8, color=INK)
            axs[2 * r_, 0].set_ylabel(f"a = {a}", fontsize=10, color=INK)
        axs[0, -1].imshow(full, cmap="gray", vmin=0, vmax=vmax); axs[0, -1].set_title("mean of all 12\n(visual reference)",
                                                                                     fontsize=8, color=INK)
        for ax in axs.flat:
            ax.set_xticks([]); ax.set_yticks([])
            if not ax.images:
                ax.axis("off")
        fig.suptitle(f"PRO2 test exam {exam} (fold {k}), central slice {sl}: magnitude (same window); "
                     f"difference rows ±{vmax / 4:.3g} (red = input brighter)", x=0.01, ha="left", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"fig4_examples_{scan}_s{sl:02d}.png")); plt.close(fig)
        print("wrote", scan, sl, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("stats")
    e = sp.add_parser("examples"); e.add_argument("--n-exams", type=int, default=2)
    a = p.parse_args()
    sys.path[:0] = [HERE]
    {"stats": stats, "examples": examples}[a.cmd](a)
