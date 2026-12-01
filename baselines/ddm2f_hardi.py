# -*- coding: utf-8 -*-
"""DDM2 fidelity check on its own data (Archive/DDM2HARDI/PREREGISTRATION.md; user request 2026-12-01, option A).

Our DDM2 implementation (baselines/ddm2_faithful.py, variant nb = DDM2 as published) is trained on Stanford HARDI150
(DDM2's config hardi_150.json: the 150 b = 2000 volumes, per-volume max normalisation, x 2 - 1, native 81 x 106
slices, magnitude, official networks with image_size 128 / attention 16, official budgets) and checked for the
behaviour that failed on our data.

    python baselines/ddm2f_hardi.py check --official <DDM2 repo>   # loader and networks == official classes (real file)
    python baselines/ddm2f_hardi.py eval                           # pre-registered checks + figure
Training (queue): ddm2_faithful.py stage1 / stage3 --variant nb --datasets hardi150 --outdir runs/hardi/DDM2F_nb_s101
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "experiments"), os.path.join(os.path.dirname(REPO), "_pydeps")]
import torch                                                  # noqa: E402
import ddm2_faithful as F                                    # noqa: E402
import ddm2_off as D                                         # noqa: E402

RUN = os.path.join(REPO, "runs", "hardi", "DDM2F_nb_s101")
OUT = os.path.join(REPO, "runs", "hardi", "fidelity")
SL = list(range(14, 63, 6))                                   # 9 evaluation slices (brain)
VOL = np.linspace(0, 149, 10).astype(int).tolist()           # 10 evaluation volumes per slice
SIGMA_RAW = 50.53                                             # noise sd, sd over the 10 b = 0 volumes (followup_hardi.txt)


def check(args):
    sys.path.insert(0, args.official)
    import types
    cur = types.ModuleType("curses"); cur.raw = None; sys.modules.setdefault("curses", cur)
    from data.mri_dataset import MRIDataset
    from model.mri_modules.unet import UNet as OffUNet
    ok = []
    Xn, _, _, _ = F.load(["hardi150"], "cpu")
    ds = MRIDataset(F.HARDI, [10, 160], phase="train", padding=3, lr_flip=0.0)
    S, N = Xn.shape[:2]
    worst = 0.0
    for idx in (0, 75, 76 * 40 + 40, 76 * 149 + 3, 76 * 77 + 70):
        v, s = idx // S, idx % S
        r = ds[idx]
        mine_x = Xn[s, v]; mine_c = torch.cat([Xn[s, (v - 1) % N], Xn[s, (v + 1) % N]], 0)
        worst = max(worst, float((r["X"] - mine_x).abs().max()), float((r["condition"] - mine_c).abs().max()))
    assert worst == 0.0, worst
    ok.append(f"HARDI150 loader == official MRIDataset (X and its condition, 5 indices incl. cyclic ends; data {tuple(Xn.shape)}; max |diff| 0)")
    for name, inc, emb in (("stage I nb", 2, False), ("stage III", 1, True)):
        mine = (F.Stage1Net("nb", 128) if not emb else F.Stage3Net(128)).u
        off = OffUNet(in_channel=inc, out_channel=1, norm_groups=32, inner_channel=32, channel_mults=(1, 2, 4, 8, 8),
                      attn_res=[16], res_blocks=2, dropout=0.0, image_size=128, version="v1", with_noise_level_emb=emb)
        for (k1, p1), (k2, p2) in zip(mine.state_dict().items(), off.state_dict().items()):
            assert p1.shape == p2.shape, (k1, k2)
        off.load_state_dict(dict(zip(off.state_dict().keys(), mine.state_dict().values())))
        torch.manual_seed(1); xin = torch.randn(2, inc, 81, 106); lev = torch.rand(2, 1)
        with torch.no_grad():
            a = mine(xin, lev if emb else None); b = off(xin, lev if emb else None)
        d = float((a - b).abs().max())
        assert d == 0.0, (name, d)
        ok.append(f"{name}: ours == official UNet v1 at 81 x 106, image_size 128 (max |diff| 0; "
                  f"{sum(p.numel() for p in mine.parameters()) / 1e6:.2f} M parameters)")
    os.makedirs(OUT, exist_ok=True)
    txt = "HARDI CHECK OK:\n  " + "\n  ".join(ok)
    open(os.path.join(OUT, "check.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


def ev(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = "cuda"
    n1, _ = F.load_stage1(args.run, dev); n3, _ = F.load_stage3(args.run, dev)
    OUT_ = args.out
    Xn, _, _, _ = F.load(["hardi150"], dev)
    import nibabel as nib
    raw = np.asarray(nib.load(F.HARDI).dataobj).astype(np.float32)
    vmax = raw.max(axis=(0, 1, 2))[10:160]                    # per-volume max (normalisation)
    sig_n = 2 * SIGMA_RAW / vmax                              # noise sd in normalised units, per volume
    N = Xn.shape[1]
    outs = {"input (1 volume)": {}, "DDM2 stage I": {}, "DDM2 (as published)": {}}
    refs, keep = {}, {}
    t0 = time.time()
    for s in SL:
        Xs = Xn[s].to(dev)
        with torch.no_grad():
            y = F.stage1_apply(n1, Xs, list(range(N)))
            tm = D.match(Xs[VOL], y[VOL]).clamp_min(1)
            smp = D.sample(n3, Xs[VOL].clone(), tm, generator=torch.Generator(device=dev).manual_seed(20261201 + s))
        X = Xs.double().cpu().numpy()[:, 0]; Y = y.double().cpu().numpy()[:, 0]; Sm = smp.double().cpu().numpy()[:, 0]
        for q, v in enumerate(VOL):
            refs[(s, v)] = (X.sum(0) - X[v]) / (N - 1)
            outs["input (1 volume)"][(s, v)] = X[v]; outs["DDM2 stage I"][(s, v)] = Y[v]; outs["DDM2 (as published)"][(s, v)] = Sm[q]
        keep[s] = dict(tm=tm.cpu().tolist())
        print(f"slice {s}: t_m {tm.cpu().tolist()} ({time.time() - t0:.0f} s)", flush=True)
    # signal mask per slice: smoothed mean over the 150 volumes (in [0, 1]) above its median within the head
    masks = {}
    for s in SL:
        m = (Xn[s, :, 0].double().cpu().numpy().mean(0) + 1) / 2
        sm = gaussian_filter(m, 2); head = sm > 0.1 * sm.max()
        masks[s] = head & (sm > np.median(sm[head]))
    U = np.zeros_like(masks[SL[0]])
    for m in masks.values():
        U |= m
    hp = lambda im: im - gaussian_filter(im, 3.0)
    corr = lambda a, b, m: float(np.corrcoef(a[m], b[m])[0, 1])
    res = {}
    L = ["# DDM2 fidelity check on HARDI150 (pre-registered: Archive/DDM2HARDI/PREREGISTRATION.md)", "",
         f"Slices {SL}, volumes {VOL} (of the 150 b = 2000). Reference of (slice, volume) = mean of the other 149 volumes. "
         "Structure = image minus Gaussian(3) blur; correlations over the union signal mask. Chance top-1 = 1/9.", "",
         "| method | top-1 (structure) | own − best other | output–output corr between slices | same for the references |",
         "|---|---:|---:|---:|---:|"]
    for k, o in outs.items():
        gaps, hits = [], []
        for (s, v), z in o.items():
            cs = {s2: corr(hp(z), hp(refs[(s2, v)]), U) for s2 in SL}
            bo = max(c for s2, c in cs.items() if s2 != s)
            gaps.append(cs[s] - bo); hits.append(cs[s] > bo)
        oo = np.mean([corr(hp(o[(s, v)]), hp(o[(s2, v)]), U) for v in VOL for s in SL for s2 in SL if s2 > s])
        rr = np.mean([corr(hp(refs[(s, v)]), hp(refs[(s2, v)]), U) for v in VOL for s in SL for s2 in SL if s2 > s])
        res[k] = dict(top1=float(np.mean(hits)), gap=float(np.mean(gaps)), out_out=float(oo), ref_ref=float(rr))
        L.append(f"| {k} | {res[k]['top1']:.2f} | {res[k]['gap']:+.3f} | {oo:.3f} | {rr:.3f} |")
    rs, rc = [], []
    for (s, v), z in outs["DDM2 (as published)"].items():
        r = outs["input (1 volume)"][(s, v)] - z
        rs.append(float(r[masks[s]].std() / sig_n[v]))
        rc.append(corr(hp(r), hp(refs[(s, v)]), masks[s]))
    res["residual"] = dict(std_over_sigma=float(np.median(rs)), corr_structure=float(np.median(rc)))
    c1 = res["DDM2 (as published)"]["top1"] >= 0.9 and res["DDM2 (as published)"]["top1"] >= res["input (1 volume)"]["top1"] - 0.05
    c2 = 0.6 <= res["residual"]["std_over_sigma"] <= 1.3
    c3 = abs(res["residual"]["corr_structure"]) <= 0.1
    L += ["", f"Residual (input − DDM2 output), signal mask: sd / noise sd median {res['residual']['std_over_sigma']:.2f} "
          f"(noise sd = sd over the 10 b = 0 volumes, normalised per volume); correlation with the reference structure "
          f"median {res['residual']['corr_structure']:+.3f}.", "",
          f"- C1 identity (top-1 ≥ 0.90 and ≥ input − 0.05): {'PASS' if c1 else 'FAIL'}",
          f"- C2 noise removed, not more (residual sd / σ in 0.6–1.3): {'PASS' if c2 else 'FAIL'}",
          f"- C3 no structure removed (|corr| ≤ 0.10): {'PASS' if c3 else 'FAIL'}",
          f"- **Implementation confirmed on DDM2's own data: {'YES' if c1 and c2 and c3 else 'NO'}**"]
    os.makedirs(OUT_, exist_ok=True)
    json.dump(dict(results=res, criteria=dict(C1=c1, C2=c2, C3=c3), t_m=keep), open(os.path.join(OUT_, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT_, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    # figure: 3 slices x (input, stage I, DDM2, residual, reference)
    show = [SL[2], SL[4], SL[6]]; v = VOL[4]
    fig, axs = plt.subplots(len(show), 5, figsize=(13, 3.2 * len(show)))
    for r_, s in enumerate(show):
        ims = [("input volume %d" % v, outs["input (1 volume)"][(s, v)]), ("DDM2 stage I", outs["DDM2 stage I"][(s, v)]),
               ("DDM2 (as published)", outs["DDM2 (as published)"][(s, v)]),
               ("residual: input − DDM2", outs["input (1 volume)"][(s, v)] - outs["DDM2 (as published)"][(s, v)]),
               ("reference: mean of the other 149", refs[(s, v)])]
        lo, hi = np.percentile(refs[(s, v)], [1, 99.5])
        for c_, (t, im) in enumerate(ims):
            ax = axs[r_, c_]; ax.axis("off")
            if c_ == 3:
                q = float(np.percentile(np.abs(im), 99)); ax.imshow(im.T, cmap="gray", vmin=-q, vmax=q, origin="lower")
            else:
                ax.imshow(im.T, cmap="gray", vmin=lo, vmax=hi if c_ == 4 else max(hi, float(np.percentile(im, 99.5))), origin="lower")
            ax.set_title(f"{t}\nslice {s}", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_, "hardi_examples.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("check", "eval")); ap.add_argument("--official"); ap.add_argument("--run", default=RUN); ap.add_argument("--out", default=OUT)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    if a.smoke:
        F.S1["ITERS"] = F.S3["ITERS"] = a.smoke
    {"check": check, "eval": ev}[a.cmd](a)
