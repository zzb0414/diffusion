# -*- coding: utf-8 -*-
"""BASE3 report (Archive/BASE3/PREREGISTRATION.md): ours vs the main-table baselines, one protocol.

Selection as r2r_report: per (method, seed, dataset, a) and slice fold k, the setting (checkpoint, or strength p for
BM3D / BM4D, or (arm, checkpoint) when a baseline has variants) and r minimizing mean 1/n_eff on the other folds; per
slice the mean log n_eff over seeds; ratio = geometric mean over slices, Wilcoxon, 90% bootstrap CI.

Variants per method:
  ours      AUG (LEVER), checkpoint and r cross-fitted
  BM4D/BM3D as published: p = 1 (true sigma), r = 0; tuned: p cross-fitted, r = 0; + dial: p and r cross-fitted
  DDM2      as published: last checkpoint, r = 0; + dial: checkpoint and r cross-fitted
  R2R-CDL   as published: CDL_SHUF last checkpoint, r = 0; + dial: checkpoint and r cross-fitted over CDL_SHUF and, if
            present, NMAP (the better of scalar / map per fold)
Primary (Holm over 6): ours / baseline (+ dial) on 1104c at a = 1 and a = 9, for BM4D, DDM2, R2R-CDL.

``--dry`` points every method at existing full-split R2R / LEVER evaluations (DDM2 := R2R-CDL := SHUF3D, so their
primaries are equal) to test the code. Appends its section to docs/experiments/25_BASE3_MAIN_TABLE_BASELINES.md once unless --dry.

    python baselines/base3_report.py [--dry]
"""
import os, csv, json, argparse
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
A, DS, SEEDS, ITERS = (1, 2, 3, 5, 7, 9), (6, 8), (101, 102), (1000, 2000, 3000)
P = (0.5, 0.75, 1.0, 1.5)
HEAD = "## RUN 2026-11-13 — BASE3: ours vs BM4D / BM3D, DDM2 and Rep2Rep-Shuffle + CDLNet, one protocol"
rng = np.random.default_rng(0)
B3 = os.path.join(REPO, "runs", "base3")


def paths(dry):
    """{method: {seed: {setting: csv}}}; classical methods have one pseudo-seed (0)."""
    if dry:
        sh = lambda s: {it: os.path.join(REPO, "runs", "r2r", f"SHUF3D_s{s}", f"eval_it{it}", "neff.csv") for it in ITERS}
        au = lambda s: {it: os.path.join(REPO, "runs", "lever", f"AUG_s{s}", f"eval_it{it}", "neff.csv") for it in ITERS}
        fake_p = {p: os.path.join(REPO, "runs", "r2r", "SHUF3D_s101", f"eval_it{ITERS[i % 3]}", "neff.csv")
                  for i, p in enumerate(P)}
        return {"ours": {s: au(s) for s in SEEDS}, "DDM2": {s: sh(s) for s in SEEDS}, "R2R-CDL": {s: sh(s) for s in SEEDS},
                "BM4D": {0: fake_p}, "BM3D": {0: fake_p}}
    m = lambda arm, s: {it: os.path.join(B3, f"{arm}_s{s}", f"eval_it{it}", "neff.csv") for it in ITERS}
    out = {"ours": {s: m("AUG", s) for s in SEEDS}, "DDM2": {s: m("DDM2", s) for s in SEEDS},
           "R2R-CDL": {s: {("CDL_SHUF", it): p for it, p in m("CDL_SHUF", s).items()} for s in SEEDS},
           "BM4D": {0: {p: os.path.join(B3, "BM4D", f"eval_p{p}", "neff.csv") for p in P}},
           "BM3D": {0: {p: os.path.join(B3, "BM3D", f"eval_p{p}", "neff.csv") for p in P}}}
    if os.path.exists(os.path.join(B3, "NMAP_s101", "eval_it3000", "neff.csv")):
        for s in SEEDS:
            out["R2R-CDL"][s].update({("NMAP", it): p for it, p in m("NMAP", s).items()})
    for x in ("SUBM3D", "SHUF3D_AUG"):
        out[x] = {s: m(x, s) for s in SEEDS}
    return out


def read(files):
    """{(setting, d, a): {slice: (fold, {r: neff})}} (signal region)."""
    T = defaultdict(dict)
    for st, f in files.items():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["region"] != "signal" or int(r["dataset"]) not in DS:
                continue
            T[(st, int(r["dataset"]), int(r["a"]))][int(r["slice"])] = (
                int(r["fold"]), {float(k[6:]): float(v) for k, v in r.items() if k.startswith("neff_r")})
    return T


def chosen(T, settings, d, a, rs):
    out = {}
    for k in range(5):
        cost = lambda c: np.mean([1 / v[1][c[1]] for v in T[(c[0], d, a)].values() if v[0] != k])
        st, r = min([(st, r) for st in settings for r in rs], key=cost)
        for sl, (f, nv) in T[(st, d, a)].items():
            if f == k:
                out[sl] = float(np.log(nv[r]))
    return out


def logs(TT, meth, var, d, a):
    """Per-slice mean log n_eff over seeds for (method, variant)."""
    per = []
    for s, T in TT[meth].items():
        sts = sorted({k[0] for k in T}, key=str)
        rs = sorted(next(iter(T[(sts[0], d, a)].values()))[1])
        if var == "dial":
            per.append(chosen(T, sts, d, a, rs))
        elif var == "tuned":
            per.append(chosen(T, sts, d, a, [0.0]))
        elif var == "pub":
            st = 1.0 if meth in ("BM3D", "BM4D") else max(sts, key=lambda x: x[1] if isinstance(x, tuple) else x)
            per.append({sl: float(np.log(nv[0.0])) for sl, (f, nv) in T[(st, d, a)].items()})
        elif var == "avg":
            per.append({sl: float(np.log(nv[1.0])) for sl, (f, nv) in T[(sts[0], d, a)].items()})
    sl = sorted(per[0])
    return sl, np.array([np.mean([p[x] for p in per]) for x in sl])


def ratio(TT, x, y, d, a):
    sx, lx = logs(TT, *x, d, a); sy, ly = logs(TT, *y, d, a)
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
    TT = {m: {s: read(f) for s, f in v.items()} for m, v in paths(args.dry).items()}
    US = ("ours", "dial")
    prim = {f"ours / {b} + dial, 1104c, a = {a}": ratio(TT, US, (b, "dial"), 6, a)
            for b in ("BM4D", "DDM2", "R2R-CDL") for a in (1, 9)}
    ps = sorted(prim, key=lambda k: prim[k]["p"])
    for j, k in enumerate(ps):
        prim[k]["p_holm"] = min(1.0, max(prim[q]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        for a in (1, 9):
            assert prim[f"ours / DDM2 + dial, 1104c, a = {a}"]["estimate"] == prim[f"ours / R2R-CDL + dial, 1104c, a = {a}"]["estimate"]
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/BASE3/PREREGISTRATION.md`; harness `baselines/base3.py`). Train ds1 + 1104a; "
         "test 1104c (primary) and 1110. Every method scored on the same fixed split subset (`_common.splits`) with the "
         "split-half n_eff, signal region; strength / checkpoint and r cross-fitted over slice folds; seeds 101–102 "
         "(classical: deterministic).", "", "**PRIMARY (Holm over 6; ours = SUBM3D + augmentation, selector + dial):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better on "
                 f"{v['wins']}/{v['n']} slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g} → "
                 f"**{'WIN' if v['estimate'] > 1 and v['p_holm'] < 0.05 else ('LOSS' if v['p_holm'] < 0.05 else 'tie')}**")
    cols = [("ours", "dial", "Ours"), ("averaging", None, "Averaging"), ("BM4D", "pub", "BM4D pub."), ("BM4D", "tuned", "BM4D tuned"),
            ("BM4D", "dial", "BM4D +dial"), ("BM3D", "pub", "BM3D pub."), ("BM3D", "dial", "BM3D +dial"),
            ("DDM2", "pub", "DDM2 pub."), ("DDM2", "dial", "DDM2 +dial"), ("R2R-CDL", "pub", "R2R-CDL pub."),
            ("R2R-CDL", "dial", "R2R-CDL +dial"), ("SUBM3D", "dial", "SUBM3D (ref.)"), ("SHUF3D_AUG", "dial", "SHUF3D_AUG (ref.)")]
    for d in DS:
        L += ["", f"Absolute n_eff, dataset {d} (geometric mean over slices):", "",
              "| a | " + " | ".join(c[2] for c in cols) + " |", "|---:|" + "---|" * len(cols)]
        for a in A:
            cells = []
            for m, var, _ in cols:
                key = ("ours", "avg") if m == "averaging" else (m, var)
                cells.append(f"{np.exp(logs(TT, *key, d, a)[1].mean()):.2f}")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L += ["", f"Ours / baseline, dataset {d} (90% CI; ours better on n slices):", "",
              "| a | BM4D +dial | BM3D +dial | DDM2 +dial | R2R-CDL +dial | DDM2 pub. | R2R-CDL pub. |", "|---:|---|---|---|---|---|---|"]
        for a in A:
            L.append(f"| {a} | " + " | ".join(fmt(ratio(TT, US, k, d, a)) for k in
                     [("BM4D", "dial"), ("BM3D", "dial"), ("DDM2", "dial"), ("R2R-CDL", "dial"), ("DDM2", "pub"),
                      ("R2R-CDL", "pub")]) + " |")
    print("\n".join(L))
    os.makedirs(os.path.join(B3, "report"), exist_ok=True)
    json.dump(prim, open(os.path.join(B3, "report", "summary.json"), "w"), indent=2)
    log = os.path.join(REPO, "docs/experiments/25_BASE3_MAIN_TABLE_BASELINES.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
