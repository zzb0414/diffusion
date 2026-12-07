# -*- coding: utf-8 -*-
"""PRO2 secondary metrics (Archive/PRO2/PREREGISTRATION.md, "Secondary metrics"; Amendment 2): noise-matched KID
(realism) and slice identity (fidelity), ground-truth free.

  configs   per method, fold and a: the selected configuration and dial r (seed 101) -> runs/pro2/secondary/configs.json
  outputs   one method at one a: decode the first fixed split of every pool slice with its fold's configuration, apply
            the dial, add noise of the reference's level and colour, compute Inception-v3 pool3 features (FID weights)
            and the slice-identity correlations. Per-scan checkpoints (parts/), resumable.
            --method REF: the references ybar_B; --method AVG: plain averaging (the input row).
  report    KID per method against REF (same slices), 90% bootstrap CI over exams; identity tables.
  configs --cap / report --cap   PRO2 Amendment 4: ours := capped ladder (OURS_CAP, runs/ladder/TCAP_CAP_s101) with its
            selection from runs/pro2/cap/selection.json -> configs_cap.json; `outputs --method OURS_CAP`; report into
            secondary/report_cap (every row of the first report plus OURS_CAP, which is computed last).

Seed 101 for every learned method (Amendment 2). DDM2: every third slice (its PRO1 scoring set) of all pool exams.
BM4D: the central slice of every scan, CPU (`--cpu`), nights only while the GPU is idle (user).
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "baselines"), os.path.join(REPO, "experiments")]
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import pro1                                                  # noqa: E402
import torch                                                 # noqa: E402
import base3                                                 # noqa: E402
import _common                                               # noqa: E402
from scipy.ndimage import gaussian_filter                    # noqa: E402
from _ratio_core import cmag                                 # noqa: E402

R1, R2 = os.path.join(REPO, "runs", "pro1"), os.path.join(REPO, "runs", "pro2")
SMOKE = os.environ.get("PRO2_SEC_SMOKE") == "1"
OUT = os.path.join(os.environ["TEMP"], "pro2_sec_smoke") if SMOKE else os.path.join(R2, "secondary")
N, SEED, A_SEC = 12, 101, (1, 6)
RUNDIR = {"OURS": f"{R1}/OURS_s101", "PER": f"{R1}/PER_s101", "CDL_SHUF": f"{R1}/CDL_SHUF_s101",
          "OURS_UNI": f"{R1}/OURS_UNI_s101", "OURS_PD": f"{R2}/OURS_PD_s101", "OURS_PR": f"{R2}/OURS_PR_s101",
          "OURS_NL": f"{R2}/OURS_NL_s101", "OURS_TK1": f"{R2}/OURS_TK1_s101",
          "OURS_ANC": f"{R1}/OURS_s101", "OURS_ODE": f"{R1}/OURS_s101",
          "DDM2F_1": f"{R1}/DDM2F_bs4_s101", "DDM2F_11": f"{R1}/DDM2F_nb_s101",
          "OURS_CAP": os.path.join(REPO, "runs", "ladder", "TCAP_CAP_s101")}
KIND = {"OURS": "slab", "PER": "slab", "CDL_SHUF": "cdl", "OURS_UNI": "slab", "OURS_PD": "slab", "OURS_PR": "slab",
        "OURS_NL": "slab", "OURS_TK1": "slab", "OURS_ANC": "slab", "OURS_ODE": "slab", "OURS_CAP": "slab"}


def configs(args):
    """selected (config, r) per method / fold / a for seed 101, from runs/pro2/selection.json (+ walk r via pro2.CV)."""
    import pro2
    if getattr(args, "cap", False):
        return configs_cap()
    f = os.path.join(OUT, "configs.json")
    assert not os.path.exists(f), "refusing to overwrite " + f
    fo = json.load(open(os.path.join(R2, "folds.json"), encoding="utf-8"))["folds"]
    s2 = json.load(open(os.path.join(R2, "selection.json"), encoding="utf-8"))
    D, _ = pro2.load_all()
    excl = {int(a): set(map(tuple, v)) for a, v in s2["_meta"]["excluded"].items()}
    cv = pro2.CV(D, {k: s2[k] for k in fo}, fo, excl)
    out = {}
    for m in list(KIND) + ["BM4D", "DDM2F"]:
        for a in (1, 6, 11):
            if not cv.has(m, a):
                continue
            for k in fo:
                ps, _ = cv.pick(m, "dial", a, k)
                s, c, r = [p for p in ps if p[0] in (SEED, 0)][0]
                out.setdefault(m, {}).setdefault(str(a), {})[k] = dict(config=c, r=r)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(folds=fo, configs=out), open(f, "w", encoding="utf-8"), indent=1)
    print("configs:", {m: sorted(v) for m, v in out.items()})


def configs_cap():
    """Amendment 4: OURS_CAP's selected (config, r) per fold / a (seed 101) from runs/pro2/cap/selection.json."""
    f = os.path.join(OUT, "configs_cap.json")
    assert not os.path.exists(f), "refusing to overwrite " + f
    fo = json.load(open(os.path.join(R2, "folds.json"), encoding="utf-8"))["folds"]
    sc = json.load(open(os.path.join(R2, "cap", "selection.json"), encoding="utf-8"))
    out = {"OURS_CAP": {str(a): {k: dict(config=sc[k]["OURS_CAP_s101"]["dial"][str(a)]["config"],
                                         r=sc[k]["OURS_CAP_s101"]["dial"][str(a)]["r"]) for k in fo} for a in (1, 6, 11)}}
    json.dump(dict(folds=fo, configs=out), open(f, "w", encoding="utf-8"), indent=1)
    print("configs_cap:", out)


def struct(z):
    m = cmag(z)
    return m - gaussian_filter(m, 3.0)


def matched_noise(ens, B, rng):
    """noise with the covariance of the reference ybar_B: Rademacher combination of the B deviations (own colour)."""
    nb = len(B)
    if nb == 1:   # a = N - 1 (PRO2 Amendment 3): B's deviation from the all-repetition mean, scaled to covariance Sigma
        n = ens.shape[0]
        return rng.choice([-1.0, 1.0]) * (ens[B[0]] - ens.mean(0)) * np.sqrt(n / (n - 1))
    dev = ens[B] - ens[B].mean(0)
    sgn = rng.choice([-1.0, 1.0], size=nb)
    return (sgn[:, None, None, None] * dev).sum(0) / nb * np.sqrt(nb / (nb - 1))


class Feats:
    def __init__(self, device):
        sys.path.insert(0, os.path.join(REPO, "..", "_pydeps"))
        from pytorch_fid.inception import InceptionV3
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True, normalize_input=True).to(device).eval()
        self.dev = device

    def __call__(self, imgs):                   # (n, H, W) in [0, 1]
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 32):
                t = torch.from_numpy(np.ascontiguousarray(imgs[i:i + 32])).float().to(self.dev)[:, None].repeat(1, 3, 1, 1)
                out.append(self.net(t)[0].squeeze(-1).squeeze(-1).cpu().numpy())
        return np.concatenate(out)


def decoder_for(m, a, cfg, device, slice_seed):
    """returns f(x_scan, nb, i, combo, sg) -> estimate (2, H, W) before the dial (float64)."""
    if m in ("REF", "AVG"):
        return None
    if m == "BM4D":
        dec = base3.classical_decoder("bm4d", float(cfg["config"]))
        def f(x, nb, i, cb, sg):
            vnb = np.stack([x[j][list(cb)].mean(0) for j in nb[i]])[:, None]
            return dec(vnb, sg / np.sqrt(a))[0]
        return f
    if m == "DDM2F":
        import ddm2_faithful as DF
        run = RUNDIR[f"DDM2F_{a}"]
        n1, _ = DF.load_stage1(run, device); n3, _ = DF.load_stage3(run, device)
        def f(x, nb, i, cb, sg, c=None):
            g = torch.Generator(device=device).manual_seed(slice_seed(i))
            est, _ = DF.estimates(n1, n3, torch.from_numpy(x[i]), c[i], [tuple(cb)], g, device)
            return est[0]
        f.needs_norm = True
        return f
    mdl, K = base3.load_model(KIND[m], os.path.join(RUNDIR[m], "foldall", "ckpt", "mse_%06d.pkl" % int(cfg["config"])), device)
    if m == "PER":
        dec = base3.model_decoder(mdl, device)
        def f(x, nb, i, cb, sg):
            nbs = np.stack([x[j] for j in nb[i]])                                  # (2K+1, N, 2, H, W)
            return dec(nbs[:, list(cb)], sg).mean(0)
        return f
    if m in ("OURS_ANC", "OURS_ODE"):
        import pro2
        eta = 1.0 if m == "OURS_ANC" else 0.0
        nn = None
        def f(x, nb, i, cb, sg):
            nonlocal nn
            if nn is None:
                nn = pro2.nested(nb)
            vnb = np.stack([x[j][list(cb)].mean(0) for j in nn[i]])[:, None]
            return pro2.walk_decoder(mdl, K, device, eta, pro2.STEPS, slice_seed(i))(vnb, sg / np.sqrt(a))[0]
        return f
    dec = base3.model_decoder(mdl, device)
    def f(x, nb, i, cb, sg):
        vnb = np.stack([x[j][list(cb)].mean(0) for j in nb[i]])[:, None]
        return dec(vnb, sg / np.sqrt(a))[0]
    return f


def outputs(args):
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    m, a = args.method, args.a
    cf = json.load(open(os.path.join(OUT, "configs_cap.json" if m == "OURS_CAP" else "configs.json"), encoding="utf-8"))
    fo = cf["folds"]
    fold_of = {e: k for k, v in fo.items() for e in v}
    out = os.path.join(OUT, f"{m}_a{a}")
    os.makedirs(os.path.join(out, "parts"), exist_ok=True)
    feats = Feats(device)
    cb = _common.splits(a, N, 12)[0]
    B = [j for j in range(N) if j not in cb]
    allscans = []
    for group in (("val",) if SMOKE else ("val", "test")):
        x, meta, sig = pro1.load(group, dirs="x" if SMOKE else "xyz", n_exams=1 if SMOKE else None)
        nb = base3.neighbours(meta, 2).numpy()
        scans = sorted({d for d, _ in meta})[:1 if SMOKE else None]
        if m == "DDM2F":
            import ddm2_faithful as DF
            cnorm = DF.D.norm_consts(torch.from_numpy(x), meta)
        allscans.extend(scans)
        for n_sc, scan in enumerate(scans):
            part = os.path.join(out, "parts", f"{scan}.npz")
            if os.path.exists(part) or n_sc % args.shards != args.shard:
                continue
            if args.until and args.until[0] <= time.localtime().tm_hour * 60 + time.localtime().tm_min < args.until[1]:
                print("outside the night window: stopping before", scan, flush=True); return
            idx = [i for i, (d, s) in enumerate(meta) if d == scan]
            ex = scan[1:4]
            cfg = cf["configs"][m][str(a)][fold_of[ex]] if m not in ("REF", "AVG") else None
            slice_seed = lambda i: 20261202 + 1000 * (3 * int(meta[i][0][1:4]) + "xyz".index(meta[i][0][4])) + meta[i][1]
            f = decoder_for(m, a, cfg, device, slice_seed)
            use = (idx if m not in ("DDM2F", "BM4D") else
                   [i for i in idx if meta[i][1] % 3 == 0] if m == "DDM2F" else pro1.selected([meta[i] for i in idx], 1))
            if m == "BM4D":
                use = [idx[j] for j in use]
            if SMOKE:
                use = use[:2]
            outs, refs, imgs, masks, keys = [], [], [], [], []
            for i in use:
                ens = x[i]
                van, ref = ens[list(cb)].mean(0), ens[B].mean(0)
                sm = gaussian_filter(cmag(ens.mean(0)), 3.0); mask = sm > np.median(sm)
                if m == "REF":
                    e, add = ref, False
                elif m == "AVG":
                    e, add = van, a != N - a
                else:
                    est = f(x, nb, i, cb, float(sig[i]), c=cnorm) if m == "DDM2F" else f(x, nb, i, cb, float(sig[i]))
                    e, add = est + cfg["r"] * (van - est), True
                rng = np.random.default_rng(slice_seed(i))
                img = cmag(e + matched_noise(ens, B, rng)) if add else cmag(e)
                scale = np.percentile(cmag(ref)[mask], 99)
                imgs.append(np.clip(img / scale, 0, 1)); outs.append(struct(e)); refs.append(struct(ref)); masks.append(mask)
                keys.append(int(meta[i][1]))
            # identity: output structure vs every slice's reference structure in this scan (all slices of the scan)
            allref = [struct(x[i][B].mean(0)) for i in idx]
            allmask = np.any([gaussian_filter(cmag(x[i].mean(0)), 3.0) > np.median(gaussian_filter(cmag(x[i].mean(0)), 3.0))
                              for i in idx], 0)
            def corr(u, v):
                u, v = u[allmask] - u[allmask].mean(), v[allmask] - v[allmask].mean()
                return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))
            C = np.array([[corr(o, rr) for rr in allref] for o in outs])               # (used, all slices)
            own = np.array([idx.index(i) for i in use])
            oo = np.array([[corr(p, q) for q in outs] for p in outs])
            rr_ = np.array([[corr(p, q) for q in allref] for p in allref])
            np.savez(part + ".tmp.npz", feats=feats(np.array(imgs)), slices=np.array(keys), C=C, own=own, oo=oo, rr=rr_)
            os.replace(part + ".tmp.npz", part)
            print(scan, len(use), flush=True)
    if all(os.path.exists(os.path.join(out, "parts", f"{sc}.npz")) for sc in allscans):
        open(os.path.join(out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M") + f" {len(allscans)} scans\n")


def smoke_configs():
    """fixed configuration (checkpoint 3000, r = 0; DDM2: config = a) for every fold -> OUT/configs.json (smoke only)."""
    fo = json.load(open(os.path.join(R2, "folds.json"), encoding="utf-8"))["folds"]
    cf = {m: {str(a): {k: dict(config=(a if m == "DDM2F" else 3000), r=0.0) for k in fo} for a in (1, 6, 11)}
          for m in list(KIND) + ["DDM2F"]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(folds=fo, configs=cf), open(os.path.join(OUT, "configs.json"), "w"), indent=1)


def kid(f1, f2, n_sub=100, size=1000, rng=None):
    """unbiased MMD^2 with the cubic polynomial kernel, mean over random subsets (all samples if fewer)."""
    rng = rng or np.random.default_rng(0)
    d = f1.shape[1]; m = min(size, len(f1), len(f2)); vals = []
    for _ in range(n_sub if m < min(len(f1), len(f2)) or m == size else 1):
        x = f1[rng.choice(len(f1), m, replace=False)]; y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


def load_dir(m, a):
    d = os.path.join(OUT, f"{m}_a{a}")
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    F, K, top1, marg, oo = [], [], [], [], []
    for f in sorted(os.listdir(os.path.join(d, "parts"))):
        z = np.load(os.path.join(d, "parts", f)); scan = f[:-4]
        F.append(z["feats"]); K += [(scan, int(s)) for s in z["slices"]]
        C, own = z["C"], z["own"]
        for i, o in enumerate(own):
            top1.append(float(C[i].argmax() == o)); marg.append(float(C[i, o] - np.delete(C[i], o).max()))
        if len(own) > 1:
            oo.append(float(z["oo"][~np.eye(len(own), dtype=bool)].mean()))
    return dict(feats=np.concatenate(F), keys=K, top1=np.array(top1), margin=np.array(marg), oo=np.array(oo))


HEAD2 = "## RUN — PRO2 secondary metrics: noise-matched KID (realism) and slice identity (fidelity)"
METHODS2 = ["AVG", "OURS", "PER", "CDL_SHUF", "BM4D", "DDM2F", "OURS_UNI", "OURS_PD", "OURS_PR", "OURS_NL", "OURS_TK1",
            "OURS_ANC", "OURS_ODE"]


DOC2 = os.path.join(REPO, "docs", "experiments", "28_PRO2_PROSTATE_CV_ABLATIONS.md")   # PRO3 overrides
HEAD2_CAP = "## RUN — PRO2 Amendment 4: secondary metrics with the capped ladder (OURS_CAP)"


def report2(args):
    cap = getattr(args, "cap", False)
    out = os.path.join(OUT, "report_cap" if cap else "report")
    assert not os.path.exists(os.path.join(out, "summary.json")), "refusing to overwrite " + out
    rng, rng_cap = np.random.default_rng(0), np.random.default_rng(1)
    L = [HEAD2_CAP if cap else HEAD2, "", "Pre-registered (`Archive/PRO2/PREREGISTRATION.md`, secondary metrics; Amendment 2). Seed 101, each "
         "exam with its fold's selected configuration and dial r; first fixed split per slice. KID ×10³ (cubic kernel, "
         "unbiased; 100 subsets of ≤ 1000) of the noise-matched outputs against the references ȳ_B on the same slices, "
         "90% bootstrap CI over exams (200 resamples, 10 subsets each). Identity: structure (|·| − Gaussian 3 px) "
         "correlation with every slice's reference in the scan; top-1 (chance ≈ 1/30), margin own − best other, mean "
         "correlation between outputs of different slices (references: same for ȳ_B). Generated by "
         "`prostate/pro2_secondary.py report`.", ""]
    summ = {}
    for a in (1, 6, 11):
        ref = load_dir("REF", a)
        if ref is None:
            continue
        rk = {k: i for i, k in enumerate(ref["keys"])}
        half = [i for i, k in enumerate(ref["keys"]) if int(k[0][1:4]) % 2 == 0]
        other = [i for i in range(len(ref["keys"])) if i not in set(half)]
        san = kid(ref["feats"][half], ref["feats"][other], rng=rng) * 1e3 if half and other else float("nan")
        L += [f"### a = {a}", "", f"Sanity: KID between references of even vs odd exams = {san:.2f} ×10³ (≈ 0 expected).",
              f"References: output–output correlation between different slices {ref['oo'].mean():.3f}.", "",
              "| method | slices | KID ×10³ (90% CI) | identity top-1 | margin | corr. between slices |", "|---|---:|---|---:|---:|---:|"]
        for m in METHODS2 + (["OURS_CAP"] if cap else []):
            v = load_dir(m, a)
            if v is None:
                continue
            if SMOKE:
                keep = [i for i, k in enumerate(v["keys"]) if k in rk]
                v = dict(v, feats=v["feats"][keep], keys=[v["keys"][i] for i in keep])
            assert all(k in rk for k in v["keys"]), (m, a, "slices without a reference")
            idx = [rk[k] for k in v["keys"]]
            g = rng_cap if m == "OURS_CAP" else rng       # own stream: the other rows reproduce the first report exactly
            k0 = kid(v["feats"], ref["feats"][idx], rng=g) * 1e3
            exams = sorted({k[0][1:4] for k in v["keys"]})
            byex = {e: [i for i, k in enumerate(v["keys"]) if k[0][1:4] == e] for e in exams}
            bs = []
            for _ in range(200):
                pick = np.concatenate([byex[e] for e in g.choice(exams, len(exams))])
                bs.append(kid(v["feats"][pick], ref["feats"][[idx[i] for i in pick]], n_sub=10, rng=g) * 1e3)
            lo, hi = np.percentile(bs, [5, 95])
            summ[f"{m}_a{a}"] = dict(n=len(idx), kid=k0, ci=[float(lo), float(hi)], top1=float(v["top1"].mean()),
                                     margin=float(v["margin"].mean()), oo=float(v["oo"].mean()) if len(v["oo"]) else None)
            s = summ[f"{m}_a{a}"]
            L.append(f"| {m} | {s['n']} | {k0:.2f} ({lo:.2f}–{hi:.2f}) | {s['top1']:.2f} | {s['margin']:+.3f} | "
                     + ("—" if s["oo"] is None else f"{s['oo']:.3f}") + " |")
        L.append("")
    text = "\n".join(L) + "\n"
    print(text)
    os.makedirs(out, exist_ok=True)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    if not SMOKE:
        doc = DOC2
        if not os.path.exists(doc) or (HEAD2_CAP if cap else HEAD2) not in open(doc, encoding="utf-8").read():
            with open(doc, "a", encoding="utf-8") as f:
                f.write("\n---\n\n" + text)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("configs").add_argument("--cap", action="store_true")
    o = sp.add_parser("outputs"); o.add_argument("--method", required=True); o.add_argument("--a", type=int, required=True)
    o.add_argument("--cpu", action="store_true")
    o.add_argument("--shard", type=int, default=0); o.add_argument("--shards", type=int, default=1)
    o.add_argument("--until", default=None, help="HH:MM-HH:MM: do not start a new scan inside this (day) interval")
    sp.add_parser("report").add_argument("--cap", action="store_true")
    args = ap.parse_args()
    if getattr(args, "until", None):
        h = [int(t[:2]) * 60 + int(t[3:]) for t in args.until.split("-")]
        args.until = h
    if SMOKE and args.cmd == "outputs" and not os.path.exists(os.path.join(OUT, "configs.json")):
        smoke_configs()
    {"configs": configs, "outputs": outputs, "report": report2}[args.cmd](args)


if __name__ == "__main__":
    main()
