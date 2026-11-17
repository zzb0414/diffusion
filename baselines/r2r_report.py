# -*- coding: utf-8 -*-
"""R2R report (Archive/R2R/PREREGISTRATION.md): our recipe vs Rep2Rep / Rep2Rep-Shuffle on an unseen subject.

Selection and statistics as ``experiments/_subj_report.py``: per (arm, seed, dataset, a) and per slice fold k, the
checkpoint (and r, where allowed) minimizing mean 1/n_eff on the test subject's other folds; per slice the mean log
n_eff over seeds; ratio = geometric mean over slices, Wilcoxon over slices, 90% bootstrap CI. R2R arms "as published"
are restricted to r = 0; "+dial" lets them choose r like ours. ``--dry`` sets R2R-SHUF3D := PER (P1 = P2 = 1).
Appends its log section to docs/experiments/18_R2R_OURS_VS_REP2REP.md once unless --dry.

    python baselines/r2r_report.py [--dry]
"""
import os, csv, json, argparse
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ITERS, A, DS, SEEDS = (1000, 2000, 3000), (1, 2, 3, 5, 7, 9), (6, 8), (101, 102)
OURS = {"PER": "runs/subj/PER_s{s}", "SUB": "runs/subj/SUB_s{s}", "SUBM": "runs/coil/subj/SUBM_s{s}"}
R2R = ("FIX", "SHUF", "SHUFC", "SHUF3D")
HEAD = "## RUN 2026-11-12 — R2R: our recipe vs Rep2Rep / Rep2Rep-Shuffle on an unseen subject"
rng = np.random.default_rng(0)


def evals(arm, s, it, d):
    if arm in OURS:
        base = OURS[arm].format(s=s) if d == 6 else f"runs/r2r/ours/{arm}_s{s}"
        return os.path.join(REPO, base, f"eval_it{it}", "neff.csv")
    return os.path.join(REPO, "runs", "r2r", f"{arm}_s{s}", f"eval_it{it}", "neff.csv")


def read(arm, s):
    """{(it, d, a): {slice: (fold, {r: neff})}} (signal region)."""
    T = defaultdict(dict)
    for it in ITERS:
        for d in DS:
            for r in csv.DictReader(open(evals(arm, s, it, d), encoding="utf-8")):
                if r["region"] != "signal" or int(r["dataset"]) != d:
                    continue
                T[(it, d, int(r["a"]))][int(r["slice"])] = (
                    int(r["fold"]), {float(k[6:]): float(v) for k, v in r.items() if k.startswith("neff_r")})
    return T


def chosen(T, d, a, dial):
    rs = list(next(iter(T[(ITERS[0], d, a)].values()))[1]) if dial else [0.0]
    cands = [(it, r) for it in ITERS for r in rs]
    out = {}
    for k in range(5):
        def cost(c):
            return np.mean([1 / v[1][c[1]] for v in T[(c[0], d, a)].values() if v[0] != k])
        it, r = min(cands, key=cost)
        for s, (f, nv) in T[(it, d, a)].items():
            if f == k:
                out[s] = (float(np.log(nv[r])), r, it)
    return out


def design(TT, key, d, a):
    """key = (arm, dial)."""
    arm, dial = key
    per = [chosen(TT[(arm, s)], d, a, dial) for s in SEEDS]
    sl = sorted(per[0])
    return sl, np.array([np.mean([p[s][0] for p in per]) for s in sl]), [(p[sl[0]][1], p[sl[0]][2]) for p in per]


def ratio(TT, x, y, d, a):
    sx, lx, _ = design(TT, x, d, a); sy, ly, _ = design(TT, y, d, a)
    assert sx == sy
    dl = lx - ly
    b = rng.choice(dl, size=(10000, len(dl))).mean(1)
    p = 1.0 if np.allclose(dl, 0) else float(wilcoxon(dl).pvalue)
    return dict(estimate=float(np.exp(dl.mean())), ci_lo=float(np.exp(np.percentile(b, 5))),
                ci_hi=float(np.exp(np.percentile(b, 95))), p=p, wins=int((dl > 0).sum()), n=len(dl))


def fmt(q):
    return f"{q['estimate']:.3f} ({q['ci_lo']:.2f}–{q['ci_hi']:.2f}; {q['wins']}/{q['n']})"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    TT = {(arm, s): read(arm, s) for arm in list(OURS) + list(R2R) for s in SEEDS}
    if args.dry:
        for s in SEEDS:
            TT[("SHUF3D", s)] = TT[("PER", s)]
    PER, PUB = ("PER", True), ("SHUF3D", True if args.dry else False)
    prim = {f"P{j} PER / R2R-SHUF3D (as published), 1104c, a = {a}": ratio(TT, PER, PUB, 6, a)
            for j, a in ((1, 1), (2, 9))}
    ps = sorted(prim, key=lambda k: prim[k]["p"])
    for j, k in enumerate(ps):
        prim[k]["p_holm"] = min(1.0, max(prim[q]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert all(abs(v["estimate"] - 1) < 1e-12 for v in prim.values()), "dry run"
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/R2R/PREREGISTRATION.md`; code `baselines/rep2rep.py`). Trained on dataset 1 "
         "+ 1104a (subject A, coil1), tested on subject B: 1104c (id 6, coil1, primary) and 1110 (id 8, coil2, drifting; "
         "secondary). Same U-Net, budget and seeds (101, 102) for every arm. R2R arms: L2, direct output, σ-conditioned, "
         "no added noise, Pre-Avg+Ada inference; 'as published' = r 0, '+dial' = r cross-fitted like ours. Split-half "
         "n_eff (signal region, no ground truth); checkpoint (and r) cross-fitted over the test subject's slice folds.", "",
         "**PRIMARY (Holm over 2):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; PER better on {v['wins']}/{v['n']} "
                 f"slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g}")
    keys = [(a, True) for a in OURS] + [(a, False) for a in R2R] + [(a, True) for a in R2R]
    name = lambda k: k[0] + ("" if k[0] in OURS else (" +dial" if k[1] else ""))
    for d in DS:
        L += ["", f"Absolute n_eff, dataset {d} (geometric mean over slices; plain averaging = a):", "",
              "| a | " + " | ".join(name(k) for k in keys) + " |", "|---:|" + "---|" * len(keys)]
        for a in A:
            L.append(f"| {a} | " + " | ".join(f"{np.exp(design(TT, k, d, a)[1].mean()):.2f}" for k in keys) + " |")
        L += ["", f"Ratios, dataset {d} (90% CI; numerator better on n slices):", "",
              "| a | PER / SHUF3D | SUBM / SHUF3D | PER / SHUF3D+dial | SHUF / FIX | SHUFC / SHUF | SHUF3D / SHUF | "
              "SHUF3D+dial / SHUF3D |", "|---:|---|---|---|---|---|---|---|"]
        for a in A:
            pairs = [(PER, ("SHUF3D", False)), (("SUBM", True), ("SHUF3D", False)), (PER, ("SHUF3D", True)),
                     (("SHUF", False), ("FIX", False)), (("SHUFC", False), ("SHUF", False)),
                     (("SHUF3D", False), ("SHUF", False)), (("SHUF3D", True), ("SHUF3D", False))]
            L.append(f"| {a} | " + " | ".join(fmt(ratio(TT, x, y, d, a)) for x, y in pairs) + " |")
    L += ["", "Chosen (r, iteration) per seed, dataset 6, fold 0's choice:", "", "| a | " + " | ".join(name(k) for k in keys) + " |",
          "|---:|" + "---|" * len(keys)]
    for a in A:
        L.append(f"| {a} | " + " | ".join("; ".join(f"{r:.3g}@{it}" for r, it in design(TT, k, 6, a)[2]) for k in keys) + " |")
    print("\n".join(L))
    os.makedirs(os.path.join(REPO, "runs", "r2r", "report"), exist_ok=True)
    json.dump({"primary": prim}, open(os.path.join(REPO, "runs", "r2r", "report", "summary.json"), "w"), indent=2)
    log = os.path.join(REPO, "docs/experiments/18_R2R_OURS_VS_REP2REP.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
