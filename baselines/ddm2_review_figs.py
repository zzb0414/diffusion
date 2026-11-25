# -*- coding: utf-8 -*-
"""Behavioural review of the aligned DDM2 (ddm2_off.py) on real PRO1 validation data, CPU only. Complements
ddm2_off_figs.py, which showed code equality with the official modules; this script asks whether the method behaves
sanely on our data, and whether the 100k-iteration run (Amendment 8) learns what it should.

  fig6_noise_match   stage II: noise level implied by the matched state t_m vs the measured noise sigma of the slice
  fig7_examples      two slices, one repetition as input: stage I, DDM2 3k, DDM2 100k, ours, reference; error maps;
                     per-slice n_eff at a = 1 (r = 0) recomputed here with the evaluation arithmetic
  fig8_checkpoints   100k run: training loss (3k run overlaid), sample of one repetition at every checkpoint, n_eff
  fig9_trajectory    one reverse walk: state, x0 prediction along the walk; error power spectrum by spatial frequency

    python baselines/ddm2_review_figs.py --out runs/pro1/ddm2off_verify/review
"""
import os, sys, re, json, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "experiments"))
import ddm2_off as D                                         # noqa: E402
import torch                                                 # noqa: E402
from scipy.ndimage import gaussian_filter                    # noqa: E402
import matplotlib                                            # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

INK, MUTED = "#1f1f1f", "#6b6b6b"
COL = {"input": "#9a9a9a", "stage I": "#7a5195", "DDM2 3k": "#e07b00", "DDM2 100k": "#c23b22", "ours": "#2a6fdb"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
R = os.path.join(REPO, "runs", "pro1")
OFF, FULL, OURS = os.path.join(R, "DDM2OFF_s101"), os.path.join(R, "DDM2FULL_s101"), os.path.join(R, "OURS_s101")


def mag(z):
    z = np.asarray(z)
    return np.sqrt(z[0] ** 2 + z[1] ** 2)


def masks_s2(ens):
    """as base3.score: signal mask and per-pixel per-channel variance across repetitions (signal region)."""
    N = ens.shape[0]
    m = ens.mean(0)
    vpix = (((ens - m) ** 2).sum(0) / (N - 1)).mean(0)
    sm = gaussian_filter(mag(m), 3.0)
    mask = sm > np.median(sm)
    return mask, float(vpix[mask].mean())


def neff_a1(out, ens, mask, s2):
    """n_eff at a = 1, r = 0 (published output) over the 12 leave-one-in splits, base3.score arithmetic."""
    N = ens.shape[0]
    ref = (ens.sum(0)[None] - ens) / (N - 1)
    d2 = ((out - ref) ** 2).mean(1)
    mse = float((d2[:, mask].mean(1) - s2 / (N - 1)).mean())
    return s2 / mse if mse > 0 else float("inf")


def psd_radial(e):
    """radially averaged power spectrum of a (2, H, W) error, averaged over channels; frequency in cycles/pixel."""
    H, W = e.shape[-2:]
    P = (np.abs(np.fft.fftshift(np.fft.fft2(e), axes=(-2, -1))) ** 2).mean(0) / (H * W)
    yy, xx = np.indices((H, W))
    rr = np.hypot(yy - H // 2, xx - W // 2).astype(int)
    prof = np.bincount(rr.ravel(), P.ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
    k = np.arange(len(prof)) / H
    keep = k <= 0.5
    return k[keep], prof[keep]


def loss_log(path, pat=r"iter (\d+) loss=([0-9.eE+-]+)"):
    it, l = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(pat, line)
        if m:
            it.append(int(m.group(1))); l.append(float(m.group(2)))
    return np.array(it), np.array(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--exams", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    import ddm2, base3
    from _data import load_datasets, prostate_ids
    dev, S, T, t0, summ = "cpu", D.S, D.T, time.time(), []
    m1, _ = D._stage1(OFF, dev)
    assert json.load(open(os.path.join(OFF, "stage3", "config.json")))["ckpt_cfg"]["stage1_run"] == \
        json.load(open(os.path.join(FULL, "stage3", "config.json")))["ckpt_cfg"]["stage1_run"], "stage I differs"
    ckpts = sorted(int(f[8:14]) for f in os.listdir(os.path.join(FULL, "stage3", "ckpt")) if f.startswith("ddm2off_"))
    nets = {"DDM2 3k": D.load_net(OFF, 3000, dev)[0], "DDM2 100k": D.load_net(FULL, ckpts[-1], dev)[0]}
    mo, K = base3.load_model("slab", os.path.join(OURS, "foldall", "ckpt", "mse_003000.pkl"), dev)
    dec = base3.model_decoder(mo, dev)

    ids = prostate_ids("val", "x", args.exams)
    x, meta, sig = load_datasets(ids)
    c = D.norm_consts(x, meta)
    nb = base3.neighbours(meta, K).numpy()
    print(f"data {tuple(x.shape)}; {time.time() - t0:.0f} s", flush=True)

    # ---------------- fig 6: stage II noise level vs measured noise, every image of the scans
    imp, meas, tms = [], [], []
    PHI = {}
    for i in range(len(meta)):
        with torch.no_grad():
            phi, _ = ddm2.stage12(m1, x[i].float(), dev, float(sig[i]))
        PHI[i] = phi
        cc = c[i].view(-1, 1, 1, 1)
        tm = D.match(x[i].float() / cc, phi / cc).clamp_min(1).numpy()
        tms.append(tm)
        imp.append(np.sqrt(1 - S["sap"][tm] ** 2) * c[i].numpy())        # implied noise std, data units
        meas.append(np.full(len(tm), float(sig[i])))
    imp, meas, tms = np.concatenate(imp), np.concatenate(meas), np.concatenate(tms)
    ratio = imp / meas
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].scatter(meas, imp, s=4, alpha=.4, color=COL["DDM2 3k"], lw=0)
    lim = [0, float(max(meas.max(), imp.max())) * 1.05]
    ax[0].plot(lim, lim, color=MUTED, lw=1, ls="--"); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("measured noise σ of the slice"); ax[0].set_ylabel("σ implied by matched t_m")
    ax[0].set_title("Stage II: implied vs measured noise (dashed: equal)", fontsize=9)
    ax[1].hist(ratio, bins=50, color=COL["DDM2 3k"]); ax[1].axvline(1, color=MUTED, ls="--", lw=1)
    ax[1].set_xlabel("implied / measured"); ax[1].set_title(f"median {np.median(ratio):.2f}, 5–95 % "
                                                            f"{np.percentile(ratio, 5):.2f}–{np.percentile(ratio, 95):.2f}", fontsize=9)
    ax[2].hist(tms, bins=50, color=MUTED); ax[2].set_xlabel("matched t_m (of T = 1000)")
    ax[2].set_title(f"t_m median {np.median(tms):.0f} → reverse walk of ~{np.median(tms):.0f} steps", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig6_noise_match.png"), dpi=150); plt.close(fig)
    summ.append(f"## Fig 6 — stage II noise match ({len(ratio)} images, {', '.join(ids)})\nimplied/measured noise σ: "
                f"median {np.median(ratio):.3f}, 5–95 % {np.percentile(ratio, 5):.3f}–{np.percentile(ratio, 95):.3f}; "
                f"t_m median {np.median(tms):.0f} (5–95 % {np.percentile(tms, 5):.0f}–{np.percentile(tms, 95):.0f})")
    print(summ[-1], flush=True)

    # ---------------- outputs on two central slices (one per scan), every repetition
    def outputs(i, seed=5):
        xi = x[i].float()
        cc = c[i].view(-1, 1, 1, 1)
        Xn, yn = xi / cc, PHI[i] / cc
        tm = D.match(Xn, yn).clamp_min(1)
        o = {"input": xi.double().numpy(), "stage I": PHI[i].double().numpy()}
        for k, net in nets.items():
            g = torch.Generator().manual_seed(seed)
            o[k] = (D.sample(net, Xn.clone(), tm, generator=g) * cc).double().numpy()
        vnb = x[nb[i]].double().numpy()                               # (2K+1, N, 2, H, W), a = 1
        o["ours"] = dec(vnb, float(sig[i]))
        return o, tm.numpy()

    scans = {}
    for i, (d, s) in enumerate(meta):
        scans.setdefault(d, []).append(i)
    pick = [v[len(v) // 2] for v in scans.values()][:2]
    OUT, NE = {}, {}
    for i in pick:
        OUT[i], _ = outputs(i)
        ens = x[i].double().numpy()
        mask, s2 = masks_s2(ens)
        NE[i] = {k: neff_a1(v, ens, mask, s2) for k, v in OUT[i].items()}
        print(meta[i], {k: round(v, 2) for k, v in NE[i].items()}, f"{time.time() - t0:.0f} s", flush=True)
    keys = ["input", "stage I", "DDM2 3k", "DDM2 100k", "ours"]
    fig, axs = plt.subplots(2 * len(pick), 6, figsize=(14, 4.6 * len(pick)))
    j = 0
    for r, i in enumerate(pick):
        ens = x[i].double().numpy()
        ref = (ens.sum(0) - ens[j]) / (ens.shape[0] - 1)
        vmax = float(np.percentile(mag(ref), 99.5))
        for col, k in enumerate(keys + ["ref"]):
            im = mag(ref) if k == "ref" else mag(OUT[i][k][j])
            axs[2 * r, col].imshow(im, cmap="gray", vmin=0, vmax=vmax); axs[2 * r, col].axis("off")
            axs[2 * r, col].set_title("reference: mean of the other 11" if k == "ref" else
                                      f"{k}\nslice n_eff (a = 1) {NE[i][k]:.2f}", fontsize=8)
        elim = float(np.percentile(mag(OUT[i]["input"][j] - ref), 99))
        for col, k in enumerate(keys):
            h = axs[2 * r + 1, col].imshow(mag(OUT[i][k][j] - ref), cmap="magma", vmin=0, vmax=elim)
            axs[2 * r + 1, col].axis("off"); axs[2 * r + 1, col].set_title(f"|{k} − reference|", fontsize=8)
        fig.colorbar(h, ax=axs[2 * r + 1, 4], fraction=0.046, pad=0.02)
        axs[2 * r + 1, 5].axis("off")
        axs[2 * r + 1, 5].text(0, .5, f"{meta[i][0]} slice {meta[i][1]}\nrepetition {j + 1} shown\n\nn_eff here is the\n"
                               "evaluation formula on\nthis slice only (all 12\nrepetitions, signal region)", fontsize=8, va="center")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig7_examples.png"), dpi=150); plt.close(fig)
    summ.append("## Fig 7 — examples, slice n_eff at a = 1 (r = 0), evaluation arithmetic\n" + "\n".join(
        f"- {meta[i][0]} slice {meta[i][1]}: " + ", ".join(f"{k} {v:.2f}" for k, v in NE[i].items()) for i in pick))

    # ---------------- fig 8: 100k run over checkpoints
    i = pick[0]
    ens = x[i].double().numpy(); mask, s2 = masks_s2(ens)
    cc = c[i].view(-1, 1, 1, 1); Xn, yn = x[i].float() / cc, PHI[i] / cc
    tm = D.match(Xn, yn).clamp_min(1)
    CK = {}
    for it in ckpts:
        net = D.load_net(FULL, it, dev)[0]
        g = torch.Generator().manual_seed(5)
        o = (D.sample(net, Xn.clone(), tm, generator=g) * cc).double().numpy()
        CK[it] = (o, neff_a1(o, ens, mask, s2))
        print(f"ckpt {it}: slice n_eff {CK[it][1]:.2f}; {time.time() - t0:.0f} s", flush=True)
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(3, 6)
    axl = fig.add_subplot(gs[0, :3]); axn = fig.add_subplot(gs[0, 3:])
    i1, l1 = loss_log(os.path.join(FULL, "stage3", "train.log"))
    i0, l0 = loss_log(os.path.join(OFF, "stage3", "train.log"))
    axl.plot(i1, l1, color=COL["DDM2 100k"], lw=1.5, label="100k run (batch 32, lr 1e-4)")
    axl.plot(i0, l0, "o-", color=COL["DDM2 3k"], ms=4, lw=1.5, label="3k run (batch 8, lr 1e-3)")
    axl.set_xscale("log"); axl.set_xlabel("iteration"); axl.set_ylabel("stage-III training loss (MSE)")
    axl.legend(frameon=False, fontsize=8); axl.set_title("Training loss", fontsize=9)
    its = np.array(ckpts)
    axn.plot(its, [CK[k][1] for k in ckpts], "o-", color=COL["DDM2 100k"], lw=1.5, ms=4, label="100k run checkpoints")
    axn.axhline(NE[i]["DDM2 3k"], color=COL["DDM2 3k"], ls="--", lw=1.5, label="3k run (final)")
    axn.axhline(NE[i]["ours"], color=COL["ours"], ls="--", lw=1.5, label="ours")
    axn.axhline(NE[i]["stage I"], color=COL["stage I"], ls=":", lw=1.5, label="DDM2 stage I alone")
    axn.set_xlabel("iteration"); axn.set_ylabel("slice n_eff, a = 1 (r = 0)"); axn.legend(frameon=False, fontsize=7)
    axn.set_title(f"One validation slice ({meta[i][0]} {meta[i][1]})", fontsize=9)
    ref = (ens.sum(0) - ens[0]) / (ens.shape[0] - 1)
    vmax = float(np.percentile(mag(ref), 99.5))
    show = [ckpts[0], ckpts[1], ckpts[2], ckpts[4], ckpts[6], ckpts[-1]] if len(ckpts) >= 7 else ckpts[:6]
    for col, it in enumerate(show):
        a = fig.add_subplot(gs[1, col]); a.imshow(mag(CK[it][0][0]), cmap="gray", vmin=0, vmax=vmax); a.axis("off")
        a.set_title(f"{it // 1000}k: n_eff {CK[it][1]:.2f}", fontsize=8)
    for col, (k, im) in enumerate((("input (rep. 1)", mag(ens[0])), ("stage I", mag(OUT[i]["stage I"][0])),
                                   ("3k run", mag(OUT[i]["DDM2 3k"][0])), ("ours", mag(OUT[i]["ours"][0])),
                                   ("reference", mag(ref)))):
        a = fig.add_subplot(gs[2, col]); a.imshow(im, cmap="gray", vmin=0, vmax=vmax); a.axis("off"); a.set_title(k, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig8_checkpoints.png"), dpi=150); plt.close(fig)
    summ.append(f"## Fig 8 — 100k run, slice {meta[i][0]} {meta[i][1]}\nslice n_eff (a = 1) by checkpoint: " +
                ", ".join(f"{k // 1000}k {CK[k][1]:.2f}" for k in ckpts) +
                f"\nloss: 3k run final {l0[-1]:.5f}; 100k run at 3k {l1[np.searchsorted(i1, 3000)]:.5f}, final {l1[-1]:.5f}")

    # ---------------- fig 9: one reverse walk, x0 predictions, error spectra
    jj = int(torch.argmin((tm - tm.median()).abs()).item())
    net = nets["DDM2 100k"]
    x_ = Xn[jj:jj + 1].clone(); m = int(tm[jj]); g = torch.Generator().manual_seed(5)
    snaps, x0s = [], []
    with torch.no_grad():
        for st in reversed(range(m)):
            lev = torch.full((1,), float(torch.tensor(S["sap"][st + 1], dtype=torch.float32)))
            x0 = D.flip_avg(net, x_, lev).clamp_(-1.0, 1.0)
            if st in (m - 1, (2 * m) // 3, m // 3, 0):
                snaps.append((st + 1, mag(x_[0].numpy() * c[i][jj].item()))); x0s.append((st + 1, x0[0].numpy() * c[i][jj].item()))
            mean = S["c1"][st] * x0 + S["c2"][st] * x_
            if st > 0:
                mean = mean + torch.randn(x_.shape, generator=g) * (0.5 * S["logvar"][st]).exp()
            x_ = mean
    final = x_[0].numpy() * c[i][jj].item()
    ref = (ens.sum(0) - ens[jj]) / (ens.shape[0] - 1)
    fig = plt.figure(figsize=(14, 7.2)); gs = fig.add_gridspec(2, 5)
    for col, (st, im) in enumerate(snaps[:4]):
        a = fig.add_subplot(gs[0, col]); a.imshow(im, cmap="gray", vmin=0, vmax=vmax); a.axis("off")
        a.set_title(f"state at t = {st}" + (" (input = noisy repetition)" if col == 0 else ""), fontsize=8)
    a = fig.add_subplot(gs[0, 4]); a.imshow(mag(final), cmap="gray", vmin=0, vmax=vmax); a.axis("off"); a.set_title("final sample (t = 0)", fontsize=8)
    for col, (st, x0) in enumerate(x0s[:3]):
        a = fig.add_subplot(gs[1, col]); a.imshow(mag(x0), cmap="gray", vmin=0, vmax=vmax); a.axis("off")
        e = float(((x0 - ref) ** 2).mean()); a.set_title(f"network x0 prediction at t = {st}\nMSE vs ref {e:.3g}", fontsize=8)
    a = fig.add_subplot(gs[1, 3:])
    for k in keys:
        f, p = psd_radial(OUT[i][k][jj] - ref)
        a.semilogy(f, p, color=COL[k], lw=1.8, label=k)
    f, p = psd_radial(x0s[0][1] - ref)
    a.semilogy(f, p, color=COL["DDM2 100k"], lw=1.2, ls="--", label="DDM2 100k: x0 prediction at t_m")
    a.axhline(s2 / (ens.shape[0] - 1), color=MUTED, lw=1, ls=":", label="reference's own noise (floor)")
    a.set_xlabel("spatial frequency (cycles/pixel)"); a.set_ylabel("error power vs reference")
    a.set_title("Where the error lives (repetition shown, whole image)", fontsize=9); a.legend(frameon=False, fontsize=7)
    fig.suptitle(f"DDM2 100k reverse walk, {meta[i][0]} slice {meta[i][1]}, repetition {jj + 1}, t_m = {m}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig9_trajectory.png"), dpi=150); plt.close(fig)
    e0 = float(((x0s[0][1] - ref) ** 2).mean()); ef = float(((final - ref) ** 2).mean())
    summ.append(f"## Fig 9 — reverse walk (100k), repetition {jj + 1}, t_m = {m}\nMSE vs reference: first x0 prediction "
                f"{e0:.4g}, final sample {ef:.4g} (ratio {ef / e0:.2f}); reference noise floor {s2 / (ens.shape[0] - 1):.4g}")
    open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write(
        f"# DDM2 behavioural review (ddm2_review_figs.py)\n{time.strftime('%Y-%m-%d %H:%M')}; runs {OFF} (3k), {FULL} "
        f"(checkpoints {ckpts[0]}–{ckpts[-1]}), ours {OURS} it3000; validation scans {', '.join(ids)}\n\n" + "\n\n".join(summ) + "\n")
    print("\n\n".join(summ)); print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
