# -*- coding: utf-8 -*-
"""PRO2 (Archive/PRO2/PREREGISTRATION.md): cross-validated prostate main table, ablations, learning curve.

  folds    write runs/pro2/folds.json: the 24 test-eligible exams (PRO1 validation + test) in 4 folds of 6 (seed 20261202)
  walk     AB-DEC scoring: ours' checkpoint decoded by a 20-step reverse walk instead of one-shot Tweedie
           (--eta 1: ancestral = one posterior sample; --eta 0: deterministic ODE walk), a in {1, 11}
  select   per fold: configuration (checkpoint / BM4D p) and dial r maximizing the mean log n_eff over the 18 other pool
           exams (PRO1 rule, `pro1_select` functions); writes runs/pro2/selection.json (refuses to overwrite)
  select --cap / report --cap   PRO2 Amendment 4: the same protocol with ours := the capped ladder (LADDER T-CAP runs,
           scores in runs/ladder/scores/); outputs in runs/pro2/cap/ (the original selection and report are untouched)
  smoke    tiny checks of the walk decoder (eta 0 with 0 steps reproduces the Tweedie scores exactly)

Scores: runs/pro2/scores/<group>/<RUN>_it<NNNN>/neff.csv (new), falling back to runs/pro1/scores/<group>/ (existing).
"""
import os, sys, json, math, time, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "baselines"), os.path.join(REPO, "experiments")]
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import pro1                                                  # noqa: E402  (loads torch, base3, data helpers)
import torch                                                 # noqa: E402
import base3                                                 # noqa: E402
from _data import prostate_ids, PROSTATE_DIR                 # noqa: E402

R1, R2 = os.path.join(REPO, "runs", "pro1"), os.path.join(REPO, "runs", "pro2")
RL, RC = os.path.join(REPO, "runs", "ladder"), os.path.join(REPO, "runs", "pro2", "cap")   # Amendment 4
CAP_SRC = {"OURS_CAP": "TCAP_CAP"}                           # method -> run-name prefix under runs/ladder/scores
N, WALK_A, STEPS = 12, (1, 11), 20
SEEDS, ITERS, LAST = (101, 102), (500, 1000, 1500, 2000, 2500, 3000), 3000


# ---------------------------------------------------------------- folds
def folds(_):
    f = os.path.join(R2, "folds.json")
    assert not os.path.exists(f), "refusing to overwrite " + f
    sp = json.load(open(os.path.join(PROSTATE_DIR, "split.json"), encoding="utf-8"))
    pool = sorted(sp["val"] + sp["test"])
    assert len(pool) == 24 and not set(pool) & set(sp["train"])
    perm = np.random.default_rng(20261202).permutation(len(pool))
    fo = {str(k): sorted(pool[i] for i in perm[6 * k:6 * k + 6]) for k in range(4)}
    os.makedirs(R2, exist_ok=True)
    json.dump(dict(seed=20261202, pool=pool, folds=fo, rule="24 test-eligible exams (PRO1 val + test), random 4 x 6; "
                   "per fold, selection on the other 18 pool exams"), open(f, "w", encoding="utf-8"), indent=1)
    print(json.dumps(fo))


# ---------------------------------------------------------------- AB-DEC: reverse-walk decoder
def walk_decoder(m, K, device, eta, steps, seed):
    """decode(vnb, s0) for base3.score where vnb holds, for each of the 2K+1 slab members, that member's own (2K+1)-slab
    ((2K+1)^2 slices, member-major). The centre member is walked from s0 to the ladder bottom with the VE DDIM update
    (eta 1: ancestral; 0: ODE); the other members follow the deterministic path at the same level,
    x_k(s) = x0_k + (s / s0) (y_k - x0_k), with x0_k their own Tweedie estimate at s0 (so every slice the network sees
    carries the noise level it is told). Final step: Tweedie at the floor (target r = 0; the dial acts afterwards)."""
    S = 2 * K + 1
    floor = float(m.dsm.sigmas[0])
    g = torch.Generator(device=device); g.manual_seed(seed)

    def x0(x, s):
        return m._x0(x, torch.full((x.shape[0],), s, dtype=x.dtype, device=device))

    def dec(vnb, s0):
        Kp, B, _, H, W = vnb.shape
        assert Kp == S * S, vnb.shape
        v = torch.from_numpy(np.ascontiguousarray(vnb)).float().to(device).view(S, S, B, 2, H, W)
        slab = lambda k: v[k].permute(1, 0, 2, 3, 4).reshape(B, 2 * S, H, W)     # member k's own slab
        y = v[:, K]                                                               # (S, B, 2, H, W) member centres
        with torch.no_grad():
            xc = torch.stack([x0(slab(k), s0) for k in range(S)])                 # Tweedie of every member at s0
            xcur = y[K].clone()
            s_stop = max(0.0, floor)
            if steps > 0 and s_stop < s0:
                grid = torch.exp(torch.linspace(math.log(s0), math.log(s_stop), steps + 1)).tolist()
                for s, s2 in zip(grid[:-1], grid[1:]):
                    ctx = [xc[k] + (s / s0) * (y[k] - xc[k]) if k != K else xcur for k in range(S)]
                    inp = torch.stack(ctx, 1).reshape(B, 2 * S, H, W)
                    e0 = x0(inp, s)
                    c = eta * s2 * math.sqrt(max(0.0, 1.0 - s2 ** 2 / s ** 2))
                    z = torch.randn(xcur.shape, device=device, generator=g) if c > 0 else 0.0
                    xcur = e0 + math.sqrt(max(0.0, s2 ** 2 - c ** 2)) * (xcur - e0) / s + c * z
                s_cur = grid[-1]
            else:
                s_cur = s0
            ctx = [xc[k] + (s_cur / s0) * (y[k] - xc[k]) if k != K else xcur for k in range(S)]
            out = x0(torch.stack(ctx, 1).reshape(B, 2 * S, H, W), s_cur)
        return out.double().cpu().numpy()
    return dec


def nested(nb):
    """(slices, (2K+1)^2): for each slice, its slab members' own slabs, member-major; the centre entry is the slice."""
    return np.stack([np.concatenate([nb[j] for j in nb[i]]) for i in range(len(nb))])


def walk(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    test_exams = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in cfg["datasets"] if str(d).startswith("P")} & test_exams, "evaluation exam in training"
    m, K = base3.load_model("slab", os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = pro1.load(args.group, n_exams=None)
    nb = base3.neighbours(meta, K).numpy()
    nn = nested(nb)
    assert all(nn[i][len(nn[i]) // 2] == i for i in range(len(nn)))
    combos = {a: c for a, c in base3.subset(N).items() if a in WALK_A}
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = pro1.selected(meta, args.central)[:args.limit or None]
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(pro1.part_path(args.out, i)):
            d, s = meta[i]
            seed = 20261202 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s
            dec = walk_decoder(m, K, device, args.eta, args.steps, seed)
            res = base3.score(dec, x[nn[i]], float(sig[i]), combos)
            pro1.save_part(args.out, i, pro1.rows_of(res, d, s, float(sig[i])))
        rows += json.load(open(pro1.part_path(args.out, i)))
        if n % 100 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    if args.limit:
        print("limit set: parts written, no neff.csv"); return
    pro1.write(args.out, rows, dict(run=args.run, iter=args.iter, group=args.group, eta=args.eta, steps=args.steps,
                                    a=list(WALK_A), decoder="pro2.walk_decoder", central=args.central))
    print("wrote", args.out, len(rows), "rows")


# ---------------------------------------------------------------- candidates, per-fold selection, report
LEARNED = ["OURS", "PER", "CDL_SHUF", "OURS_UNI", "OURS_PD", "OURS_PR", "OURS_NL", "OURS_TK1",
           "OURS_LC05", "OURS_LC10", "OURS_LC20"]
WALKS = ["OURS_ANC", "OURS_ODE"]
BM_P = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
BM_DIR = {0.5: "", 0.75: "", 1.0: "", 1.5: "", 2.0: "_p23", 3.0: "_p23", 4.0: "_p4"}
DDM2F = {1: "DDM2F_bs4_s101_a1", 11: "DDM2F_nb_s101_a11"}
col = lambda r: f"neff_r{r:.4f}"


def spath(group, name):
    for m, src in CAP_SRC.items():
        if name.startswith(m + "_s"):
            f = os.path.join(RL, "scores", group, src + name[len(m):], "neff.csv")
            return f if os.path.exists(f) else None
    for base in (R2, R1):
        f = os.path.join(base, "scores", group, name, "neff.csv")
        if os.path.exists(f):
            return f
    return None


def read(files):
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[d["region"] == "signal"].copy()
    d["exam"] = d["scan"].str[1:4]
    return d.set_index(["a", "scan", "slice"]).sort_index()


def load_all(groups=("val", "test"), walk=True, cap=False):
    """{(method, seed): {config: frame}} for every candidate with a score file in every group (missing -> skipped and
    listed). DDM2F: seed 101, config = the pre-registered a (frame holds that a only). BM4D: seed 0, config = p."""
    D, missing = {}, []
    for m in LEARNED + (list(CAP_SRC) if cap else []) + (WALKS if walk else []):
        for s in SEEDS:
            for it in ITERS:
                fs = [spath(g, f"{m}_s{s}_it{it:04d}") for g in groups]
                if all(fs):
                    D.setdefault((m, s), {})[it] = read(fs)
                elif m not in WALKS:
                    missing.append(f"{m}_s{s}_it{it:04d}")
    for a, nm in DDM2F.items():
        fs = [spath(g, nm) for g in groups]
        if all(fs):
            d = read(fs); D.setdefault(("DDM2F", 101), {})[a] = d.loc[[a]]
        else:
            missing.append(nm)
    for p in BM_P:
        fs = [os.path.join(R1, f"BM4D_c1_{g}{BM_DIR[p]}", f"eval_p{p}", "neff.csv") for g in groups]
        D.setdefault(("BM4D", 0), {})[p] = read(fs)
    return D, missing


def undefined_set(D, keys=None):
    """{a: set of (scan, slice)} with n_eff inf for any candidate and r (PRO1 Amendment 5, pooled)."""
    ex = {}
    for k, v in D.items():
        if keys is not None and k not in keys:
            continue
        for d in v.values():
            rc = [c for c in d.columns if c.startswith("neff_r")]
            bad = d[np.isinf(d[rc].astype(float)).any(axis=1)]
            for (a, sc, sl) in bad.index:
                ex.setdefault(int(a), set()).add((sc, int(sl)))
    return ex


def mean_log(d, exams, excl):
    """{a: Series over r of the mean log n_eff over the slices of `exams` not excluded at that a}."""
    rc = [c for c in d.columns if c.startswith("neff_r")]
    out = {}
    for a, g in d[d["exam"].isin(exams)].groupby(level="a"):
        keep = [k[1:] not in excl.get(int(a), set()) for k in g.index]
        v = g.loc[keep, rc].astype(float)
        assert np.isfinite(v.values).all() and (v.values > 0).all() and len(v)
        out[int(a)] = np.log(v).mean()
    return out


def best(cands):
    """{config: {a: Series}} -> {a: dict(config, r, mean_log)} maximizing the mean log n_eff over (config, r)."""
    out = {}
    for cfg, ml in cands.items():
        for a, s in ml.items():
            r = s.idxmax()
            if a not in out or s[r] > out[a]["mean_log"]:
                out[a] = dict(config=cfg, r=float(r[6:]), mean_log=float(s[r]))
    return out


def select_on(D, exams, excl, last_of=lambda m: LAST):
    """selection on `exams`: {method_sKEY: {"dial": {a: ...}, "published": {a: ...}}}."""
    sel = {}
    for (m, s), v in D.items():
        cands = {c: mean_log(d, exams, excl) for c, d in v.items()}
        if m == "DDM2F":           # pre-registered: no configuration choice (config = a), dial r selected
            dial = best(cands)
            pub = {a: dict(config=a, r=0.0) for a in cands}
        else:
            dial = best(cands)
            lc = 1.0 if m == "BM4D" else last_of(m)
            pub = {a: dict(config=lc, r=0.0) for a in cands.get(lc, {})}
        sel[f"{m}_s{s}"] = dict(dial={str(a): b for a, b in dial.items()}, published={str(a): b for a, b in pub.items()})
    return sel


def select(args):
    f = os.path.join(RC if args.cap else R2, "selection.json")
    assert not os.path.exists(f), "refusing to overwrite " + f
    fo = json.load(open(os.path.join(R2, "folds.json"), encoding="utf-8"))
    D, missing = load_all(walk=False, cap=args.cap)
    assert not missing, "missing score files: " + ", ".join(missing)
    excl = undefined_set(D)
    out = {"_meta": dict(written=time.strftime("%Y-%m-%d %H:%M"), rule="per fold: max mean log n_eff (signal) over the "
                         "18 other pool exams, per method/seed/a, over configuration x r",
                         excluded={str(a): sorted(map(list, k)) for a, k in sorted(excl.items())})}
    for k, test in fo["folds"].items():
        out[k] = select_on(D, [e for e in fo["pool"] if e not in test], excl)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(out, open(f, "w", encoding="utf-8"), indent=1)
    if args.cap:
        print("selection written:", f, "; excluded slices per a:", {a: len(v) for a, v in sorted(excl.items())})
        return
    need = sorted({(s, out[k][f"OURS_s{s}"]["dial"][str(a)]["config"]) for k in fo["folds"] for s in SEEDS for a in WALK_A})
    open(os.path.join(R2, "walk_plan.txt"), "w").write("\n".join(f"{s} {c}" for s, c in need) + "\n")
    print("selection written; walk plan (seed, checkpoint):", need)


class CV:
    """Cross-validated read-out: every pool exam is scored with the selection of the fold that holds it out."""

    def __init__(self, D, sel, folds, excl):
        self.D, self.sel, self.folds, self.excl = D, sel, folds, excl
        ref = D[("OURS", 101)][LAST]
        self.exam = ref["exam"].groupby(level=["scan", "slice"]).first()
        bm = D[("BM4D", 0)][1.0]
        self.bm = set(bm.reset_index()[["scan", "slice"]].drop_duplicates().itertuples(index=False, name=None))
        wk = [k for k in D if k[0] in WALKS]
        self.excl_w = {a: set(v) for a, v in excl.items()}
        for a, v in undefined_set(D, wk).items():
            self.excl_w.setdefault(a, set()).update(v)
        self.wsel = {}                               # walk: ours' fold checkpoint, r selected on the walk outputs
        for (m, s) in wk:
            for k, test in folds.items():
                tr = [e for e in self.exam.unique() if e not in test]
                for a in WALK_A:
                    c = sel[k][f"OURS_s{s}"]["dial"][str(a)]["config"]
                    if c in D[(m, s)]:
                        ml = mean_log(D[(m, s)][c], tr, self.excl_w)[a]
                        self.wsel[(m, s, k, a)] = dict(config=c, r=float(ml.idxmax()[6:]))

    def has(self, m, a):
        if m == "AVG":
            return True
        if not self.seeds(m) or m not in ("BM4D", "DDM2F") and not any((m, s) in self.D for s in SEEDS):
            return False
        if m in WALKS:
            return all((m, s, k, a) in self.wsel for s in self.seeds(m) for k in self.folds)
        return all(str(a) in self.sel[k].get(f"{m}_s{s}", {}).get("dial", {}) for s in self.seeds(m) for k in self.folds)

    def seeds(self, m):
        return {"BM4D": [0], "DDM2F": [101] if ("DDM2F", 101) in self.D else []}.get(m, [s for s in SEEDS if (m, s) in self.D])

    def pick(self, m, var, a, k):
        if m == "AVG":
            return [(101, LAST, 1.0)], "OURS"
        out = []
        for s in self.seeds(m):
            if m in WALKS:
                b = self.wsel[(m, s, k, a)]; out.append((s, b["config"], b["r"] if var == "dial" else 0.0))
            else:
                b = self.sel[k][f"{m}_s{s}"]["dial" if var == "dial" else "published"][str(a)]
                out.append((s, b["config"], b["r"] if var == "dial" else 0.0))
        return out, m

    def avail(self, m, var, a, k):
        """(scan, slice) scored at a by every frame m uses in fold k (DDM2F: every 3rd slice on the PRO1 validation exams)."""
        ps, src = self.pick(m, var, a, k)
        return set.intersection(*[set(self.D[(src, s)][c].loc[a].index) for s, c, _ in ps])

    def elog(self, m, var, a, which, walk=False, r=None, other=None):
        """per-exam mean log n_eff over all pool exams (each with its fold's selection), on the slices every frame of
        m (and of `other`, the comparison method, if given) has scored."""
        import pandas as pd
        ex = self.excl_w if walk else self.excl
        parts = []
        for k, test in self.folds.items():
            av = self.avail(m, var, a, k) & (self.avail(*other, a, k) if other else self.avail(m, var, a, k))
            sl = sorted(key for key in self.exam.index if self.exam[key] in test and key not in ex.get(a, set())
                        and (which != "bm" or key in self.bm) and key in av)
            ps, src = self.pick(m, var, a, k)
            v = np.mean([np.log(self.D[(src, s)][c].loc[a].loc[sl, col(r if r is not None else rr)].astype(float).values)
                         for s, c, rr in ps], 0)
            assert np.isfinite(v).all(), (m, var, a)
            parts.append(pd.Series(v, index=[self.exam[x] for x in sl]))
        return pd.concat(parts).groupby(level=0).mean()

    def ratio(self, x, y, a, which, rng, equiv=None):
        from scipy.stats import wilcoxon
        walk = x[0] in WALKS or y[0] in WALKS
        dl = (self.elog(*x, a, which, walk, other=y) - self.elog(*y, a, which, walk, other=x)).dropna().values
        b = rng.choice(dl, size=(10000, len(dl))).mean(1)
        out = dict(estimate=float(np.exp(dl.mean())), ci_lo=float(np.exp(np.percentile(b, 5))),
                   ci_hi=float(np.exp(np.percentile(b, 95))), wins=int((dl > 0).sum()), n=len(dl))
        if equiv:                                    # TOST on the exam log ratios, bounds log(equiv)
            lo, hi = np.log(equiv[0]), np.log(equiv[1])
            out["p"] = float(max(wilcoxon(dl - lo, alternative="greater").pvalue, wilcoxon(dl - hi, alternative="less").pvalue))
        else:
            out["p"] = 1.0 if np.allclose(dl, 0) else float(wilcoxon(dl).pvalue)
        return out

    def absn(self, m, var, a, which="all", r=None):
        return float(np.exp(self.elog(m, var, a, which, m in WALKS, r).mean()))


def holm(d):
    ks = sorted(d, key=lambda k: d[k]["p"])
    for j, k in enumerate(ks):
        d[k]["p_holm"] = min(1.0, max(d[q]["p"] * (len(ks) - i) for i, q in enumerate(ks[:j + 1])))


HEAD = "## RUN — PRO2 report: cross-validated prostate main table, ablations, learning curve (24 exams)"
DOC = os.path.join(REPO, "docs", "experiments", "28_PRO2_PROSTATE_CV_ABLATIONS.md")
NAMES = {"OURS": "Ours", "AVG": "Averaging", "BM4D": "BM4D", "CDL_SHUF": "Rep2Rep-Shuffle + CDLNet", "PER": "PER",
         "DDM2F": "DDM2 (a = 1: our single-image adaptation; a = 11: as published)", "OURS_PD": "direct regressor",
         "OURS_PR": "residual (no σ²)", "OURS_ANC": "ancestral sampling walk", "OURS_ODE": "ODE walk",
         "OURS_NL": "no noise ladder", "OURS_TK1": "target from 1 repetition", "OURS_UNI": "uniform m",
         "OURS_LC05": "5 training exams", "OURS_LC10": "10 training exams", "OURS_LC20": "20 training exams",
         "OURS_CAP": "ours (capped ladder)"}
HEAD_CAP = "## RUN — PRO2 Amendment 4: main table with ours := capped ladder (24 exams)"


# report parameters (PRO3 reuses this code with its own values; defaults = PRO2)
ABL = ("OURS_PD", "OURS_PR", "OURS_ANC", "OURS_NL")          # directional ablations, Holm with TK1's equivalence test
DESC = (("PER", (1, 11)), ("OURS_UNI", (1, 11)), ("OURS_ODE", (1, 11)))
PREREG, GEN, REPORT_OUT = "Archive/PRO2/PREREGISTRATION.md", "prostate/pro2.py report", None


def report(args):
    import pandas as pd
    if getattr(args, "cap", False):
        return report_cap(args)
    dry = args.dry
    fo = json.load(open(os.path.join(R2, "folds.json"), encoding="utf-8"))
    out = REPORT_OUT or os.path.join(R2, "report_val_dry" if dry else "report")
    if not dry:
        assert not os.path.exists(os.path.join(out, "summary.json")), "refusing to overwrite " + out
    if dry:      # PRO1 validation exams only, PRO1 candidates only, folds restricted to them; selection made here
        sp = json.load(open(os.path.join(PROSTATE_DIR, "split.json"), encoding="utf-8"))
        D, missing = load_all(groups=("val",), walk=False)
        folds = {k: [e for e in v if e in sp["val"]] for k, v in fo["folds"].items()}
        excl = undefined_set(D)
        sel = {k: select_on(D, [e for e in sp["val"] if e not in t], excl) for k, t in folds.items()}
        # check: selection on all 12 validation exams with PRO1's exclusion set reproduces runs/pro1/selection.json
        s1 = json.load(open(os.path.join(R1, "selection.json"), encoding="utf-8"))
        e1 = {int(a): set(map(tuple, v)) for a, v in s1["_meta"]["excluded_amendment5"].items()}
        keep = {k: v for k, v in D.items() if k[0] in ("OURS", "PER", "CDL_SHUF", "BM4D")}
        full = select_on(keep, sp["val"], e1)
        nchk = 0
        for name, v in full.items():
            for a, b in v["dial"].items():
                o = s1[name.replace("BM4D_s0", "BM4D")]["dial"][a]
                assert o["config"] == b["config"] and abs(o["r"] - b["r"]) < 1e-9, (name, a, o, b)
                nchk += 1
        print(f"check: PRO1 selection reproduced exactly ({nchk} method/seed/a entries)")
    else:
        D, missing = load_all()
        assert not missing, missing
        s2 = json.load(open(os.path.join(R2, "selection.json"), encoding="utf-8"))
        folds = fo["folds"]; sel = {k: s2[k] for k in folds}
        excl = {int(a): set(map(tuple, v)) for a, v in s2["_meta"]["excluded"].items()}
        assert undefined_set({k: v for k, v in D.items() if k[0] not in WALKS}) == excl, "exclusion set changed"
    cv = CV(D, sel, folds, excl)
    rng = np.random.default_rng(0)
    US = ("OURS", "dial")
    verdict = lambda v, ph: "WIN" if v["estimate"] > 1 and ph < 0.05 else ("LOSS" if ph < 0.05 else "tie")
    fmt = lambda k, v, ph=None: (f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in "
                                 f"{v['wins']}/{v['n']} exams), p = {v['p']:.2g}"
                                 + (f", Holm {ph:.2g}" if ph is not None else ""))
    prim = {}
    for b, which in (("BM4D", "bm"), ("CDL_SHUF", "all"), ("DDM2F", "all")):
        for a in (1, 11):
            if cv.has(b, a):
                prim[f"ours / {NAMES[b]} + dial, a = {a}" + (" (BM4D slices)" if which == "bm" else "")] = cv.ratio(US, (b, "dial"), a, which, rng)
    holm(prim)
    abl, equiv = {}, set()
    for m in ABL:
        for a in (1, 11):
            if cv.has(m, a):
                abl[f"ours / {NAMES[m]} + dial, a = {a}"] = cv.ratio(US, (m, "dial"), a, "all", rng)
    for a in (1, 11):
        if cv.has("OURS_TK1", a):
            k = f"ours / {NAMES['OURS_TK1']} + dial, a = {a} (equivalence, bounds 0.95–1.05)"
            abl[k] = cv.ratio(US, ("OURS_TK1", "dial"), a, "all", rng, equiv=(0.95, 1.05)); equiv.add(k)
    holm(abl)
    desc = {}
    for m, aa in DESC:
        for a in aa:
            if cv.has(m, a):
                desc[f"ours / {NAMES[m]} + dial, a = {a}"] = cv.ratio(US, (m, "dial"), a, "all", rng)
    L = [HEAD if not dry else "## PRO2 report — DRY RUN (PRO1 validation exams only; selection made on them)", "",
         f"Pre-registered (`{PREREG}`). Pool {'12 PRO1 validation exams (dry run)' if dry else '24 exams'}, "
         "4 folds; per fold, selection on the other pool exams (checkpoint / BM4D p and dial r, max mean log n_eff), applied "
         "to the held-out exams. Unit: exam; per exam the geometric mean n_eff over its slices (seeds averaged in log per "
         "slice); ratio = geometric mean over exams, Wilcoxon over exams (two-sided; TOST for the equivalence test), 90% "
         "bootstrap CI over exams. Undefined n_eff: slices excluded for every method at that a (pooled; walk comparisons "
         f"additionally exclude the walk's undefined slices). Generated by `{GEN}`.", "",
         "| a | excluded slices | of BM4D slices |", "|---:|---:|---:|"]
    for a in sorted(excl):
        L.append(f"| {a} | {len(excl[a])} of {len(cv.exam)} | {len(excl[a] & cv.bm)} |")
    L += ["", "**PRIMARY (Holm over 6):**", ""] + [fmt(k, v, v["p_holm"]) + f" → **{verdict(v, v['p_holm'])}**" for k, v in prim.items()]
    L += ["", f"**ABLATIONS (Holm over {len(abl)}):**", ""]
    for k, v in abl.items():
        vd = ("EQUIVALENT" if v["p_holm"] < 0.05 else "not shown equivalent") if k in equiv else verdict(v, v["p_holm"])
        L.append(fmt(k, v, v["p_holm"]) + f" → **{vd}**")
    L += ["", "**Descriptive:**", ""] + [fmt(k, v) for k, v in desc.items()]
    methods = [("OURS", "dial"), ("OURS", "pub"), ("AVG", None), ("CDL_SHUF", "dial"), ("CDL_SHUF", "pub"),
               ("DDM2F", "dial"), ("DDM2F", "pub"), ("PER", "dial"), ("OURS_UNI", "dial"), ("OURS_PD", "dial"),
               ("OURS_PR", "dial"), ("OURS_NL", "dial"), ("OURS_TK1", "dial"), ("OURS_ANC", "dial"), ("OURS_ODE", "dial"),
               ("OURS_LC05", "dial"), ("OURS_LC10", "dial"), ("OURS_LC20", "dial")]
    absd = {}
    L += ["", "Absolute n_eff, all slices (geometric mean over exams):", "",
          "| method | " + " | ".join(f"a = {a}" for a in (1, 2, 3, 6, 9, 11)) + " |", "|---|" + "---:|" * 6]
    for m, var in methods:
        row = []
        for a in (1, 2, 3, 6, 9, 11):
            v = cv.absn(m, var, a) if cv.has(m, a) else None
            absd[f"{m}_{var}_a{a}"] = v
            row.append("—" if v is None else f"{v:.2f}")
        if any(x != "—" for x in row):
            L.append(f"| {NAMES[m]}{' pub.' if var == 'pub' else (' + dial' if var == 'dial' and m != 'OURS' else '')} | " + " | ".join(row) + " |")
    L += ["", "Absolute n_eff, BM4D central slices:", "", "| method | " + " | ".join(f"a = {a}" for a in (1, 2, 3, 6, 9, 11)) + " |",
          "|---|" + "---:|" * 6]
    for m, var in (("OURS", "dial"), ("BM4D", "dial"), ("BM4D", "pub"), ("AVG", None)):
        L.append(f"| {NAMES[m]}{' pub.' if var == 'pub' else ''} | " + " | ".join(f"{cv.absn(m, var, a, 'bm'):.2f}" for a in (1, 2, 3, 6, 9, 11)) + " |")
    L += ["", "Selected configuration per fold (ours, seed 101): " + "; ".join(
        f"fold {k}: " + ", ".join(f"a={a} it{cv.sel[k]['OURS_s101']['dial'][str(a)]['config']} r={cv.sel[k]['OURS_s101']['dial'][str(a)]['r']:.2f}"
                                  for a in (1, 11)) for k in folds)]
    text = "\n".join(L) + "\n"
    print(text)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(primary=prim, ablations=abl, descriptive=desc, absolute=absd, missing=missing),
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    if not dry and (not os.path.exists(DOC) or HEAD not in open(DOC, encoding="utf-8").read()):
        with open(DOC, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + text)
        print("logged")


def report_cap(args):
    """Amendment 4: primary family (Holm over 6) with ours := OURS_CAP; capped / uncapped ladder (descriptive);
    absolute n_eff with both. Pooled exclusion over every candidate incl. OURS_CAP (from runs/pro2/cap/selection.json)."""
    fo = json.load(open(os.path.join(R2, "folds.json"), encoding="utf-8"))
    out = os.path.join(RC, "report")
    assert not os.path.exists(os.path.join(out, "summary.json")), "refusing to overwrite " + out
    D, missing = load_all(cap=True)
    assert not missing, missing
    s2 = json.load(open(os.path.join(RC, "selection.json"), encoding="utf-8"))
    folds = fo["folds"]; sel = {k: s2[k] for k in folds}
    excl = {int(a): set(map(tuple, v)) for a, v in s2["_meta"]["excluded"].items()}
    assert undefined_set({k: v for k, v in D.items() if k[0] not in WALKS}) == excl, "exclusion set changed"
    e0 = json.load(open(os.path.join(R2, "selection.json"), encoding="utf-8"))["_meta"]["excluded"]
    cv = CV(D, sel, folds, excl)
    rng = np.random.default_rng(0)
    US = ("OURS_CAP", "dial")
    verdict = lambda v, ph: "WIN" if v["estimate"] > 1 and ph < 0.05 else ("LOSS" if ph < 0.05 else "tie")
    fmt = lambda k, v, ph=None: (f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; first better in "
                                 f"{v['wins']}/{v['n']} exams), p = {v['p']:.2g}"
                                 + (f", Holm {ph:.2g}" if ph is not None else ""))
    prim = {}
    for b, which in (("BM4D", "bm"), ("CDL_SHUF", "all"), ("DDM2F", "all")):
        for a in (1, 11):
            prim[f"ours (capped) / {NAMES[b]} + dial, a = {a}" + (" (BM4D slices)" if which == "bm" else "")] = \
                cv.ratio(US, (b, "dial"), a, which, rng)
    holm(prim)
    desc = {}
    for a in (1, 11):
        desc[f"ours (capped) / ours (uncapped ladder) + dial, a = {a}"] = cv.ratio(US, ("OURS", "dial"), a, "all", rng)
    for a in (1, 11):
        desc[f"ours (uncapped) / {NAMES['CDL_SHUF']} + dial, a = {a} (first report's primary, this exclusion set)"] = \
            cv.ratio(("OURS", "dial"), ("CDL_SHUF", "dial"), a, "all", rng)
    L = [HEAD_CAP, "", "PRO2 Amendment 4 (`Archive/PRO2/PREREGISTRATION.md`): LADDER (doc 29) adopted the capped ladder, so "
         "the PRO2 main table is re-run with ours := the capped-ladder runs (LADDER T-CAP, seeds 101/102, same training "
         "set and flags otherwise). Same protocol as the first report: 4 folds, per-fold selection of checkpoint and dial "
         "r on the other pool exams, unit = exam, Wilcoxon, 90% bootstrap CI. Undefined n_eff pooled over every candidate "
         "including the capped runs. Ablations keep the uncapped ladder as their reference (first report). Generated by "
         "`prostate/pro2.py report --cap`.", "", "| a | excluded slices | in the first report |", "|---:|---:|---:|"]
    for a in sorted(set(excl) | {int(k) for k in e0}):
        L.append(f"| {a} | {len(excl.get(a, ()))} of {len(cv.exam)} | {len(e0.get(str(a), []))} |")
    L += ["", "**PRIMARY (Holm over 6):**", ""] + [fmt(k, v, v["p_holm"]) + f" → **{verdict(v, v['p_holm'])}**"
                                                  for k, v in prim.items()]
    L += ["", "**Descriptive:**", ""] + [fmt(k, v) for k, v in desc.items()]
    absd = {}
    L += ["", "Absolute n_eff, all slices (geometric mean over exams):", "",
          "| method | " + " | ".join(f"a = {a}" for a in (1, 2, 3, 6, 9, 11)) + " |", "|---|" + "---:|" * 6]
    for m, var in (("OURS_CAP", "dial"), ("OURS_CAP", "pub"), ("OURS", "dial"), ("AVG", None), ("CDL_SHUF", "dial"),
                   ("DDM2F", "dial"), ("OURS_NL", "dial")):
        row = []
        for a in (1, 2, 3, 6, 9, 11):
            v = cv.absn(m, var, a) if cv.has(m, a) else None
            absd[f"{m}_{var}_a{a}"] = v
            row.append("—" if v is None else f"{v:.2f}")
        nm = NAMES[m] if m != "OURS" else "ours (uncapped ladder)"
        suf = " pub." if var == "pub" else (" + dial" if var == "dial" and m not in ("OURS", "OURS_CAP") else "")
        L.append(f"| {nm}{suf} | " + " | ".join(row) + " |")
    L += ["", "Absolute n_eff, BM4D central slices:", "",
          "| method | " + " | ".join(f"a = {a}" for a in (1, 2, 3, 6, 9, 11)) + " |", "|---|" + "---:|" * 6]
    for m, var in (("OURS_CAP", "dial"), ("BM4D", "dial"), ("BM4D", "pub"), ("AVG", None)):
        L.append(f"| {NAMES[m]}{' pub.' if var == 'pub' else ''} | "
                 + " | ".join(f"{cv.absn(m, var, a, 'bm'):.2f}" for a in (1, 2, 3, 6, 9, 11)) + " |")
    L += ["", "Selected configuration per fold (capped, seed 101): " + "; ".join(
        f"fold {k}: " + ", ".join(f"a={a} it{cv.sel[k]['OURS_CAP_s101']['dial'][str(a)]['config']} "
                                  f"r={cv.sel[k]['OURS_CAP_s101']['dial'][str(a)]['r']:.2f}" for a in (1, 11))
        for k in folds)]
    text = "\n".join(L) + "\n"
    print(text)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(primary=prim, descriptive=desc, absolute=absd),
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    if HEAD_CAP not in open(DOC, encoding="utf-8").read():
        with open(DOC, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + text)
        print("logged")


def smoke(_):
    """walk decoder with 0 steps (eta 0) = one-shot Tweedie: must reproduce base3.model_decoder scores exactly."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, K = base3.load_model("slab", os.path.join(R1, "OURS_s101", "foldall", "ckpt", "mse_003000.pkl"), device)
    x, meta, sig = pro1.load("val", dirs="x", n_exams=1)
    nb = base3.neighbours(meta, K).numpy(); nn = nested(nb)
    combos = {a: c for a, c in base3.subset(N).items() if a in WALK_A}
    worst = 0.0
    for i in (0, 1, len(meta) // 2, len(meta) - 1):
        ref = base3.score(base3.model_decoder(m, device), x[nb[i]], float(sig[i]), combos)
        got = base3.score(walk_decoder(m, K, device, 0.0, 0, 1), x[nn[i]], float(sig[i]), combos)
        for k in ref:
            for r in ref[k]:
                worst = max(worst, abs(got[k][r] / ref[k][r] - 1))
    print(f"walk(steps 0) vs Tweedie decoder: worst relative difference {worst:.2e} (4 slices incl. both volume edges)")
    assert worst < 1e-5
    t0 = time.time()
    res = base3.score(walk_decoder(m, K, device, 1.0, STEPS, 1), x[nn[len(meta) // 2]], float(sig[len(meta) // 2]), combos)
    print(f"ancestral walk, one slice, a in {WALK_A}: {time.time() - t0:.1f} s; n_eff r=0 "
          + ", ".join(f"a={a}: {res[(a, 'signal')][0.0]:.2f}" for a in WALK_A))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("folds")
    sp.add_parser("smoke")
    w = sp.add_parser("walk")
    w.add_argument("--run", required=True); w.add_argument("--iter", type=int, required=True)
    w.add_argument("--group", required=True, choices=["val", "test"]); w.add_argument("--out", required=True)
    w.add_argument("--eta", type=float, required=True); w.add_argument("--steps", type=int, default=STEPS)
    w.add_argument("--central", type=int, default=0); w.add_argument("--limit", type=int, default=0)
    sp.add_parser("select").add_argument("--cap", action="store_true")
    rp = sp.add_parser("report"); rp.add_argument("--dry", action="store_true"); rp.add_argument("--cap", action="store_true")
    args = ap.parse_args()
    {"folds": folds, "walk": walk, "smoke": smoke, "select": select, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
