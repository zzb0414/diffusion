# -*- coding: utf-8 -*-
"""Visual check of DDM2 as published (ddm2_faithful nb, full depth) and our single-image adaptation (bs4, a = 1),
with and without the dial, next to plain averaging and ours. Descriptive only (no selection, no new test).

Cases: prostate validation (2 exams, central slice of direction x, slice index divisible by 3 so it is in the DDM2F
validation scores) and ASL 1104c (dataset 6, 2 central slices; already scored test data).

Sanity checks written to summary.json / summary.md (readable without the figures):
  1. the per-slice n_eff recomputed here, with the same seeds and splits, must equal the saved scores (CSV);
  2. intensity: slope and offset of each output's magnitude on the reference magnitude (signal mask);
  3. error spectrum: share of the error power (output − reference, incl. the reference's own noise) in low / mid /
     high spatial-frequency bands (0–1/12, 1/12–1/4, 1/4–1/2 cycles / pixel).

    python baselines/ddm2f_visual.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "experiments")); sys.path.insert(0, os.path.join(REPO, "prostate"))
import torch                                                  # noqa: E402
import ddm2_faithful as F                                    # noqa: E402
import ddm2_off as D                                         # noqa: E402
import base3 as B3                                           # noqa: E402
from ddm2_review_figs import mag, psd_radial                 # noqa: E402
import matplotlib                                            # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

OUT = os.path.join(REPO, "runs", "pro1", "ddm2f_visual")
INK, MUTED = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
COL = {"averaging": "#8c8c8c", "DDM2 (r = 0)": "#c23b22", "DDM2 + dial": "#e8a33d", "ours": "#2a6fdb"}
RD = 0.5                                                      # dial r* of DDM2F, both variants (selection_ddm2f.json)


def estimates_full(n1, n3, xs, c, combos, g, dev):
    """ddm2_faithful.estimates, line for line (same RNG use), also returning the per-(repetition, t) samples and
    the stage-I outputs of the first input half."""
    Xn = (xs.float() / c.view(-1, 1, 1, 1)).to(dev)
    tm_of, want, s1 = [], {}, None
    for cb in combos:
        cb = sorted(cb)
        yb = F.stage1_apply(n1, Xn, cb)
        if s1 is None:
            s1 = (yb * c[cb].view(-1, 1, 1, 1).to(dev)).double().cpu().numpy()
        tm = D.match(Xn[cb], yb).clamp_min(1).cpu().tolist()
        tm_of.append(list(zip(cb, tm)))
        for p in tm_of[-1]:
            want.setdefault(p, None)
    keys = sorted(want)
    js = [k[0] for k in keys]
    out = D.sample(n3, Xn[js].clone(), torch.tensor([k[1] for k in keys], device=dev), generator=g)
    out = (out * c[js].view(-1, 1, 1, 1).to(dev)).double().cpu().numpy()
    idx = {k: n for n, k in enumerate(keys)}
    est = np.stack([np.mean([out[idx[p]] for p in pairs], 0) for pairs in tm_of])
    first = [out[idx[p]] for p in tm_of[0]]
    return est, first, s1, tm_of[0]


def halves(ens, combos, a):
    N = ens.shape[0]; H, W = ens.shape[-2:]
    WA = np.zeros((len(combos), N)); WB = np.zeros((len(combos), N))
    for i, cb in enumerate(combos):
        WA[i, list(cb)] = 1.0 / a
        WB[i, [j for j in range(N) if j not in cb]] = 1.0 / (N - a)
    return (WA @ ens.reshape(N, -1)).reshape(-1, 2, H, W), (WB @ ens.reshape(N, -1)).reshape(-1, 2, H, W), WA


def diagnostics(outs, ens, ref, a, mask, s2):
    """n_eff (signal), intensity slope/offset of |out| on |ref|, band shares of the excess error power."""
    N = ens.shape[0]
    res = {}
    for k, e in outs.items():
        d2 = ((e - ref) ** 2).mean(1)
        mse = float((d2[:, mask].mean(1) - s2 / (N - a)).mean())
        mo, mr = np.stack([mag(z) for z in e]), np.stack([mag(z) for z in ref])
        A = np.stack([mr[:, mask].ravel(), np.ones(mask.sum() * len(e))], 1)
        sl, off = np.linalg.lstsq(A, mo[:, mask].ravel(), rcond=None)[0]
        kf = psd_radial(e[0] - ref[0])[0]
        ps = np.mean([psd_radial(e[q] - ref[q])[1] for q in range(len(e))], 0)
        res[k] = dict(neff=s2 / mse if mse > 0 else float("inf"), slope=float(sl), offset_rel=float(off / mr[:, mask].mean()), psd=ps, k=kf)
    return res


def bands(ps, floor):
    ex = np.clip(ps - floor, 0, None)
    n = len(ex); cuts = [0, n // 6, n // 2, n]
    tot = ex.sum() + 1e-30
    return [float(ex[cuts[i]:cuts[i + 1]].sum() / tot) for i in range(3)]


def case(name, xs, c, combos, a, run, seed, ours_dec, nbs, sg, dev):
    n1, c1 = F.load_stage1(run, dev); n3, _ = F.load_stage3(run, dev)      # load_stage1 sets this run's blind spot
    g = torch.Generator(device=dev).manual_seed(seed)
    est, first, s1, pairs = estimates_full(n1, n3, xs, c, combos, g, dev)
    ens = xs.double().numpy() if torch.is_tensor(xs) else xs
    van, ref, WA = halves(ens, combos, a)
    vnb = np.stack([(WA @ nbs[k].reshape(ens.shape[0], -1)).reshape(-1, *ens.shape[1:]) for k in range(nbs.shape[0])])
    ours = ours_dec(vnb, sg / np.sqrt(a))
    outs = {"averaging": van, "DDM2 (r = 0)": est, "DDM2 + dial": est + RD * (van - est), "ours": ours}
    mask, s2 = F_masks(ens)
    dg = diagnostics(outs, ens, ref, a, mask, s2)
    for k in dg:
        dg[k]["bands"] = bands(dg[k]["psd"], 0.0)
    return dict(name=name, a=a, outs=outs, ref=ref, ens=ens, first=first, s1=s1, pairs=pairs, dg=dg, mask=mask,
                variant=c1["variant"])


def F_masks(ens):
    from ddm2_review_figs import masks_s2
    return masks_s2(ens)


def figure(cs, path, title):
    """Per case: images (row 1), what the method changed = output − input average (row 2), DDM2 internals (row 3)."""
    keys = ["averaging", "DDM2 (r = 0)", "DDM2 + dial", "ours"]
    fig, axs = plt.subplots(3 * len(cs), 6, figsize=(15, 7.6 * len(cs)))
    for n, C in enumerate(cs):
        r0 = 3 * n
        ref0 = C["ref"][0]; ens = C["ens"]
        vmax = float(np.percentile(mag(ens.mean(0)), 99.5))
        allm = ens.mean(0)
        imgs = [(f"input: average of {C['a']}", C["outs"]["averaging"][0])] + \
               [(k, C["outs"][k][0]) for k in keys[1:]] + \
               [(f"reference: mean of the other {ens.shape[0] - C['a']}", ref0), (f"mean of all {ens.shape[0]} (display only)", allm)]
        for col, (t, im) in enumerate(imgs):
            ax = axs[r0, col]; ax.imshow(mag(im), cmap="gray", vmin=0, vmax=vmax); ax.axis("off")
            k = t if t in C["dg"] else ("averaging" if col == 0 else None)
            sub = f"\nslice n_eff {C['dg'][k]['neff']:.2f}" if k else ""
            ax.set_title(t + sub, fontsize=8)
        lim = float(np.percentile(mag(C["outs"]["ours"][0] - C["outs"]["averaging"][0]), 99.5))
        for col, k in enumerate(keys[1:]):
            ax = axs[r0 + 1, col + 1]
            ax.imshow(mag(C["outs"][k][0] - C["outs"]["averaging"][0]), cmap="magma", vmin=0, vmax=lim); ax.axis("off")
            ax.set_title(f"|{k} − input average|", fontsize=8)
        ax = axs[r0 + 1, 0]
        ax.imshow(mag(C["outs"]["averaging"][0] - ref0), cmap="magma", vmin=0, vmax=lim); ax.axis("off")
        ax.set_title("|input average − reference|\n(noise of both halves)", fontsize=8)
        ax = axs[r0 + 1, 4]
        for k in keys:
            ax.semilogy(C["dg"][k]["k"], C["dg"][k]["psd"], color=COL[k], lw=1.5, label=k)
        ax.set_xlabel("spatial frequency (cycles / pixel)"); ax.set_title("error power vs reference\n(mean over the splits)", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        axs[r0 + 1, 5].axis("off")
        j0, _ = C["pairs"][0]; j1, _ = C["pairs"][1] if len(C["pairs"]) > 1 else C["pairs"][0]
        row = [(f"repetition {j0} (noisy input)", ens[j0]), (f"stage I output, repetition {j0}", C["s1"][0]),
               (f"DDM2 sample, repetition {j0}\n(start t = {C['pairs'][0][1]})", C["first"][0])]
        if len(C["pairs"]) > 1:
            row += [(f"repetition {j1}", ens[j1]), (f"stage I, repetition {j1}", C["s1"][1]),
                    (f"DDM2 sample, repetition {j1}\n(start t = {C['pairs'][1][1]})", C["first"][1])]
        for col in range(6):
            ax = axs[r0 + 2, col]; ax.axis("off")
            if col < len(row):
                ax.imshow(mag(row[col][1]), cmap="gray", vmin=0, vmax=vmax * (1 if C["a"] == 1 else 1.6)); ax.set_title(row[col][0], fontsize=8)
        axs[r0, 0].text(-0.08, 0.5, f"{C['name']}\na = {C['a']} ({C['variant']})", transform=axs[r0, 0].transAxes,
                        ha="right", va="center", fontsize=9, color=INK)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0.03, 0, 1, 0.98)); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pro1
    from _data import load_datasets
    t0 = time.time()
    summ, cases = {}, {}
    # ---------------- prostate validation
    x, meta, sig = pro1.load("val")
    xt = torch.from_numpy(x); c = D.norm_consts(xt, meta)
    mo, K = B3.load_model("slab", os.path.join(REPO, "runs", "pro1", "OURS_s101", "foldall", "ckpt", "mse_003000.pkl"), dev)
    dec = B3.model_decoder(mo, dev); nb = B3.neighbours(meta, K).numpy()
    scans = {}
    for i, (d, s) in enumerate(meta):
        if d.endswith("x"):
            scans.setdefault(d, []).append(i)
    pick = []
    for d in sorted(scans)[:2]:
        v = scans[d]; m = v[len(v) // 2]
        m = min((i for i in v if meta[i][1] % 3 == 0), key=lambda i: abs(i - m))
        pick.append(m)
    for a, v in ((11, "nb"), (1, "bs4")):
        run = os.path.join(REPO, "runs", "pro1", f"DDM2F_{v}_s101")
        combos = B3.subset(pro1.N)[a]
        csv = pd.read_csv(os.path.join(REPO, "runs", "pro1", "scores", "val", f"DDM2F_{v}_s101_a{a}", "neff.csv"))
        for i in pick:
            d, s = meta[i]
            seed = 20261116 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s
            C = case(f"prostate {d} slice {s}", xt[i], c[i], combos, a, run, seed, dec, x[nb[i]], float(sig[i]), dev)
            row = csv[(csv.scan == d) & (csv.slice == s) & (csv.a == a) & (csv.region == "signal")].iloc[0]
            C["csv"] = {"r0": float(row["neff_r0.0000"]), "r0.5": float(row["neff_r0.5000"])}
            cases.setdefault(f"prostate_a{a}", []).append(C)
            print(C["name"], a, {k: round(v_["neff"], 3) for k, v_ in C["dg"].items()}, "csv", C["csv"], f"{time.time() - t0:.0f} s", flush=True)
    # ---------------- ASL 1104c (dataset 6)
    xa, ma, sa = load_datasets([6])
    ca = D.norm_consts(xa, ma)
    mo, K = B3.load_model("slab", os.path.join(REPO, "runs", "lever", "AUG_s101", "foldall", "ckpt", "mse_003000.pkl"), dev)
    dec = B3.model_decoder(mo, dev); nba = B3.neighbours(ma, K).numpy()
    pa = [len(ma) // 2 - 2, len(ma) // 2 + 2]
    for a, v in ((9, "nb"), (1, "bs4")):
        run = os.path.join(REPO, "runs", "base3", f"DDM2F_{v}_s101")
        combos = B3.subset()[a]
        csv = pd.read_csv(os.path.join(REPO, "runs", "base3", f"DDM2F_{v}_s101", f"eval_a{a}", "neff.csv"))
        for i in pa:
            d, s = ma[i]
            C = case(f"ASL 1104c slice {s}", xa[i], ca[i], combos, a, run, 20261116 + 1000 * d + s, dec,
                     xa[nba[i]].double().numpy(), float(sa[i]), dev)
            row = csv[(csv.dataset == d) & (csv.slice == s) & (csv.a == a) & (csv.region == "signal")].iloc[0]
            C["csv"] = {"r0": float(row["neff_r0.0000"]), "r0.5": float(row["neff_r0.5000"])}
            cases.setdefault(f"asl_a{a}", []).append(C)
            print(C["name"], a, {k: round(v_["neff"], 3) for k, v_ in C["dg"].items()}, "csv", C["csv"], f"{time.time() - t0:.0f} s", flush=True)
    # ---------------- figures and summary
    titles = {"prostate_a11": "Prostate validation, a = 11: DDM2 as published", "prostate_a1": "Prostate validation, a = 1: DDM2, our single-image adaptation",
              "asl_a9": "ASL 1104c, a = 9: DDM2 as published", "asl_a1": "ASL 1104c, a = 1: DDM2, our single-image adaptation"}
    L = ["# DDM2 visual check (descriptive; `baselines/ddm2f_visual.py`)", "",
         f"Dial r = {RD} for DDM2 (validation selection); ours at r = 0 (its selection). n_eff per slice, signal region, "
         "mean over the scored splits. Intensity: slope / offset of |output| on |reference| (signal mask; reference = "
         "mean of the other N − a). Bands: share of the error power in low / mid / high radial frequency.", ""]
    for key, cs in cases.items():
        figure(cs, os.path.join(OUT, f"{key}.png"), titles[key])
        L += [f"## {titles[key]} → `{key}.png`", "", "| slice | method | n_eff | CSV n_eff | slope | offset (rel.) | error power low / mid / high |",
              "|---|---|---:|---:|---:|---:|---|"]
        for C in cs:
            for k, v in C["dg"].items():
                cv = C["csv"]["r0"] if k == "DDM2 (r = 0)" else (C["csv"]["r0.5"] if k == "DDM2 + dial" else None)
                L.append(f"| {C['name']} | {k} | {v['neff']:.3f} | {'' if cv is None else f'{cv:.3f}'} | {v['slope']:.3f} | "
                         f"{v['offset_rel']:+.3f} | {' / '.join(f'{b:.2f}' for b in v['bands'])} |")
                summ.setdefault(key, []).append(dict(slice=C["name"], method=k, neff=v["neff"], csv=cv, slope=v["slope"],
                                                     offset_rel=v["offset_rel"], bands=v["bands"]))
        L.append("")
    ok = all(abs(r["neff"] - r["csv"]) <= 1e-3 * max(1, r["csv"]) for v in summ.values() for r in v if r["csv"] is not None)
    L.insert(2, f"**Check 1 (recomputed n_eff = saved scores, same seeds and splits): {'PASS' if ok else 'MISMATCH — see table'}**")
    L.insert(3, "")
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
