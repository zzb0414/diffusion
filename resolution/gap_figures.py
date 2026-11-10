# -*- coding: utf-8 -*-
"""Review figures for GAP-M (noise conditions) and GAP-N (training data), fastMRI content D, matrix 80. Written to
runs/gap/figures/ (not versioned).

  m_noise.png    one test image: clean, noise-std maps (DW, DL, DS; DLw's estimated map) and one noisy copy per condition
  m_outputs.png  same image, a = 9 (copies 0-8): mean of 9, PER, SUB, SUBM per condition; second row per condition = |error|
  n_outputs.png  same image under noise T: SUB and SUBM at a = 9 from each training-data condition, with |error|
  summary.png    (a) GAP-M SUB/PER per condition; (b) GAP-N absolute SUB n_eff and (c) SUB/PER vs training images
Example images use seed 101 and, per model, the (checkpoint, r) with the lowest split-half MSE over all test images at a = 9
(no ground truth). Titles carry the image's n_eff (sigma^2 / MSE vs ground truth, head mask). Summary numbers are those of
the reports (cross-fitted selection, both seeds, 90% bootstrap CIs over the 15 test volumes).

    python resolution/gap_figures.py [--img 59]
"""
import os, csv, argparse
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import data as D
import transplant as TP
from transplant_train import load
from transplant_eval import x0_of
import mean_report as R
import matrix_report as MR
from transplant_report import stat

ARMS = ("A", "SUB", "SUBM")
NAME = {"A": "PER", "SUB": "SUB", "SUBM": "SUBM"}
M_COND = {"DW": ("runs/gap/d", "DW", "W", False), "DL": ("runs/gap/m", "DL", "L", False),
          "DS": ("runs/gap/m", "DS", "S", False), "DLw": ("runs/gap/m", "DLw", "L", True)}
M_LABEL = {"DW": "DW  white", "DL": "DL  uneven, follows signal", "DS": "DS  uneven, shifted", "DLw": "DLw  DL + noise map"}
N_COND = {"1x8": ("runs/gap/f", "DTn1"), "8x1": ("runs/gap/n", "DTo8"), "4x8": ("runs/gap/f", "DTn4"),
          "32x1": ("runs/gap/n", "DTo32"), "62x1": ("runs/gap/n", "DTo62"), "62x8": ("runs/gap/d", "DT")}
N_IMAGES = {"1x8": 8, "8x1": 8, "4x8": 32, "32x1": 32, "62x1": 62, "62x8": 496}
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
ASL = 1.062
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False})


def choose(csv_path):
    """(iter, r) with the lowest split-half MSE summed over all test images at a = 9, for one model's eval CSVs."""
    s = defaultdict(float)
    for it in (1000, 2000, 3000):
        for r in csv.DictReader(open(csv_path.format(it=it), encoding="utf-8")):
            if r["a"] == "9":
                s[(it, float(r["r"]))] += float(r["mse_sh_head"])
    return min(s, key=s.get)


def estimate(run, evalcsv, clean, y, whiten, dev):
    it, r = choose(evalcsv)
    m, cfg = load(os.path.join(run, "ckpt", f"res_{it:06d}.pkl"), dev)
    Y = y[:9]; ybar = Y.mean(0); s = TP.SIG
    wm = TP.wmap(y) if whiten else np.ones(clean.shape)
    if cfg["arm"].startswith("SUB"):
        xh = x0_of(m, (ybar / wm)[None], s / 3.0, dev)[0].cpu().numpy() * wm
    else:
        xh = (x0_of(m, Y / wm, s, dev).cpu().numpy() * wm).mean(0)
    return xh + r * (ybar - xh), it, r


def neff(est, clean, head):
    return TP.SIG ** 2 / (np.abs(est - clean)[head] ** 2 / 2).mean()


def show(ax, im, vmax, title, cmap="gray"):
    ax.imshow(im, cmap=cmap, vmin=0, vmax=vmax); ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_m(x, i, out, dev):
    clean = TP.content(x[i], "test", i, "D", "W")
    head = np.abs(clean) > 0.05 * np.percentile(np.abs(clean), 99)
    vmax = np.percentile(np.abs(clean), 99.5)
    ys = {c: clean[None] + TP.fields("test", i, k, clean=clean) for c, (_, _, k, _) in M_COND.items()}
    # noise conditions
    f, ax = plt.subplots(2, 5, figsize=(12.5, 5.6))
    show(ax[0, 0], np.abs(clean), vmax, "clean (content D)")
    show(ax[1, 0], TP.region(clean).astype(float), 1, "signal region\n(gaussian(|x|, 3) > median)")
    smax = 1.5
    for j, c in enumerate(M_COND, 1):
        k = M_COND[c][2]
        env = np.ones(clean.shape) if k == "W" else TP.envelope(clean, k)
        if c == "DLw":
            env = TP.wmap(ys[c])
        lab = "noise std (true)" if c != "DLw" else "noise map (estimated\nfrom the 10 copies)"
        show(ax[0, j], env, smax, f"{M_LABEL[c]}\n{lab}", cmap="magma")
        show(ax[1, j], np.abs(ys[c][0]), vmax * 2.5, f"{c}: one noisy copy")
    f.colorbar(ax[0, 1].images[0], ax=ax[0, 1:].tolist(), shrink=0.8, label="relative noise std (mean square 1)")
    f.suptitle(f"GAP-M noise conditions, test image {i}. Same white draws in every condition, multiplied by the envelope", fontsize=11)
    f.savefig(os.path.join(out, "m_noise.png"), dpi=140, bbox_inches="tight"); plt.close(f)
    # outputs
    f, ax = plt.subplots(2 * len(M_COND), 5, figsize=(11.5, 2.35 * 2 * len(M_COND)))
    for row, c in enumerate(M_COND):
        base, tag, k, w = M_COND[c]
        y = ys[c]; ybar = y[:9].mean(0)
        show(ax[2 * row, 0], np.abs(ybar), vmax, f"{c}: mean of 9\nn_eff {neff(ybar, clean, head):.1f}")
        show(ax[2 * row + 1, 0], np.abs(ybar - clean), vmax / 3, "|error| (×3)", cmap="magma")
        for j, a in enumerate(ARMS, 1):
            est, it, r = estimate(f"{base}/{a}_{tag}_s101", f"{base}/eval/{a}_{tag}_s101_it{{it}}.csv", clean, y, w, dev)
            show(ax[2 * row, j], np.abs(est), vmax, f"{NAME[a]} (it {it}, r {r:.2f})\nn_eff {neff(est, clean, head):.1f}")
            show(ax[2 * row + 1, j], np.abs(est - clean), vmax / 3, "|error| (×3)", cmap="magma")
        show(ax[2 * row, 4], np.abs(clean), vmax, "clean")
        ax[2 * row + 1, 4].axis("off")
    f.suptitle(f"GAP-M outputs, test image {i}, a = 9 (copies 0–8), seed 101", fontsize=11)
    f.tight_layout(); f.savefig(os.path.join(out, "m_outputs.png"), dpi=130); plt.close(f)


def fig_n(x, i, out, dev):
    clean = TP.content(x[i], "test", i, "D", "T")
    y = clean[None] + TP.fields("test", i, "T", clean=clean)
    head = np.abs(clean) > 0.05 * np.percentile(np.abs(clean), 99)
    vmax = np.percentile(np.abs(clean), 99.5)
    order = ("1x8", "8x1", "4x8", "32x1", "62x1", "62x8")
    f, ax = plt.subplots(4, len(order) + 1, figsize=(2.1 * (len(order) + 1), 9.4))
    ybar = y[:9].mean(0)
    show(ax[0, 0], np.abs(clean), vmax, "clean")
    show(ax[1, 0], np.abs(ybar), vmax, f"mean of 9\nn_eff {neff(ybar, clean, head):.1f}")
    show(ax[2, 0], np.abs(ybar - clean), vmax / 3, "|error| (×3)", cmap="magma"); ax[3, 0].axis("off")
    for j, c in enumerate(order, 1):
        base, tag = N_COND[c]
        for k, a in enumerate(("SUB", "SUBM")):
            est, it, r = estimate(f"{base}/{a}_{tag}_s101", f"{base}/eval/{a}_{tag}_s101_it{{it}}.csv", clean, y, False, dev)
            v, s = c.split("x")
            show(ax[2 * k, j], np.abs(est), vmax, f"{a}, {v} subj × {s} sl\nn_eff {neff(est, clean, head):.1f}")
            show(ax[2 * k + 1, j], np.abs(est - clean), vmax / 3, "|error| (×3)", cmap="magma")
    f.suptitle(f"GAP-N outputs by training data (subjects × slices per subject), test image {i}, noise T, a = 9, seed 101", fontsize=11)
    f.tight_layout(); f.savefig(os.path.join(out, "n_outputs.png"), dpi=130); plt.close(f)


def summary_values(paths):
    MR.PATH = paths
    V = {}
    for c in paths:
        for m in ARMS:
            per = [R.per_volume(MR.read(c, m, s), 9) for s in (101, 102)]
            vols = sorted(per[0])
            V[(c, m)] = np.array([np.mean([p[v][0] for p in per]) for v in vols])
    return V


def fig_summary(out):
    pm = {c: f"{b}/eval/{{arm}}_{t}_s{{s}}_it{{it}}.csv" for c, (b, t, _, _) in M_COND.items()}
    pn = {c: f"{b}/eval/{{arm}}_{t}_s{{s}}_it{{it}}.csv" for c, (b, t) in N_COND.items()}
    VM, VN = summary_values(pm), summary_values(pn)
    f, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    # (a) GAP-M gain
    for j, c in enumerate(M_COND):
        st = stat(VM[(c, "SUB")] - VM[(c, "A")])
        ax[0].errorbar(j, st["estimate"], yerr=[[st["estimate"] - st["ci_lo"]], [st["ci_hi"] - st["estimate"]]],
                       fmt="o", ms=8, color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0)
        ax[0].annotate(f"{st['estimate']:.2f}", (j, st["ci_hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    ax[0].axhline(ASL, color=GREY, lw=1, ls="--"); ax[0].text(3.4, ASL + 0.01, "real ASL 1.06", ha="right", va="bottom", fontsize=9, color="#52514e")
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["DW\nwhite", "DL\nfollows signal", "DS\nshifted", "DLw\nDL + map"])
    ax[0].set_ylim(1.0, 1.65); ax[0].set_ylabel("gain SUB / PER at a = 9")
    ax[0].set_title("(a) GAP-M: uneven noise barely moves the gain", loc="left")
    # (b, c) GAP-N vs training images
    series = {"8 slices per subject": (("1x8", "4x8", "62x8"), BLUE), "1 slice per subject": (("8x1", "32x1", "62x1"), ORANGE)}
    for lab, (cs, col) in series.items():
        xs = [N_IMAGES[c] for c in cs]
        for k, (fn, axk) in enumerate(((lambda c: VN[(c, "SUB")], ax[1]), (lambda c: VN[(c, "SUB")] - VN[(c, "A")], ax[2]))):
            sts = [stat(fn(c)) for c in cs]
            est = [s_["estimate"] for s_ in sts]
            axk.plot(xs, est, "-", color=col, lw=2, label=lab)
            axk.errorbar(xs, est, yerr=[[e - s_["ci_lo"] for e, s_ in zip(est, sts)], [s_["ci_hi"] - e for e, s_ in zip(est, sts)]],
                         fmt="o", ms=8, color=col, ecolor=col, elinewidth=2, capsize=0, mec="white", mew=1.5)
            for c, xv, e in zip(cs, xs, est):
                axk.annotate(c.replace("x", "×"), (xv, e), xytext=(7, -12 if col == ORANGE else 6), textcoords="offset points", fontsize=8.5, color="#52514e")
    for axk in ax[1:]:
        axk.set_xscale("log"); axk.set_xticks([8, 32, 62, 496]); axk.set_xticklabels(["8", "32", "62", "496"])
        axk.set_xlabel("training images (subjects × slices)"); axk.legend(frameon=False, fontsize=9, loc="upper left")
    ax[1].set_ylabel("SUB n_eff at a = 9 (vs ground truth)")
    ax[1].set_title("(b) GAP-N: absolute SUB performance", loc="left")
    ax[2].axhline(ASL, color=GREY, lw=1, ls="--"); ax[2].text(496, ASL + 0.01, "real ASL 1.06", ha="right", va="bottom", fontsize=9, color="#52514e")
    ax[2].axhline(1.0, color=GREY, lw=0.6)
    ax[2].set_ylabel("gain SUB / PER at a = 9"); ax[2].set_title("(c) GAP-N: gain", loc="left")
    for a_ in ax:
        a_.grid(axis="y", color="#e4e3df", lw=0.8); a_.set_axisbelow(True)
    f.text(0.01, -0.03, "fastMRI content D (ASL per-frequency SNR), matrix 80; 15 test volumes; points = geometric mean over volumes "
           "(both seeds, cross-fitted checkpoint and r); bars = 90% bootstrap CI.", fontsize=8.5, color="#52514e")
    f.tight_layout(); f.savefig(os.path.join(out, "summary.png"), dpi=140, bbox_inches="tight"); plt.close(f)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--img", type=int, default=59); args = ap.parse_args()
    os.chdir(D.REPO)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join("runs", "gap", "figures"); os.makedirs(out, exist_ok=True)
    x, vol = D.load_clean("test")
    print("test image", args.img, "volume", int(vol[args.img]))
    fig_summary(out); print("summary")
    fig_m(x, args.img, out, dev); print("GAP-M")
    fig_n(x, args.img, out, dev); print("GAP-N")


if __name__ == "__main__":
    main()
