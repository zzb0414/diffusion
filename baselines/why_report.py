# -*- coding: utf-8 -*-
"""WHY report (Archive/WHY/PREREGISTRATION.md): gaps G1 (no dial), G3 (training-level coverage), G4 (fixed budget).

Reuses ``r2r_report`` (reading, cross-fitted selection) and ``slab_report.ratio`` (statistics). ``--dry`` sets
SHUFU := SHUF and F25 := SHUF (T1a = T1b = 1, T2 = 0). Appends its section to docs/experiments/21_WHY_REP2REP_SHUFFLE_DESIGN_GAPS.md once unless --dry.

    python baselines/why_report.py [--dry]
"""
import os, sys, json, argparse
from math import comb, log
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
import r2r_report as R                                       # noqa: E402
import slab_report as SR                                     # noqa: E402

WHY = ("SHUFU", "SHUF_F50", "SHUF_F25")
HEAD = "## RUN 2026-11-12 — WHY: what Rep2Rep-Shuffle misses by design, tested"
_evals = R.evals


def evals(arm, s, it, d):
    if arm in WHY:
        return os.path.join(R.REPO, "runs", "why", f"{arm}_s{s}", f"eval_it{it}", "neff.csv")
    return _evals(arm, s, it, d)


R.evals = evals
rng = np.random.default_rng(1)
N = 10
P = {"SHUF": {m: comb(N, m) for m in range(1, N)}, "SHUFC": {m: comb(N, m) * (2 ** (N - m) - 1) for m in range(1, N)},
     "SHUFU": {m: 1 for m in range(1, N)}}
P = {k: {m: v / sum(d.values()) for m, v in d.items()} for k, d in P.items()}


def gain(TT, arm, d, a):
    """per-slice log n_eff(+dial) - log n_eff(r = 0), both cross-fitted."""
    s1, l1 = SR.logs(TT, (arm, True), d, a); s0, l0 = SR.logs(TT, (arm, False), d, a)
    assert s1 == s0
    return l1 - l0


def mean_r(TT, arm, d, a):
    return float(np.mean([v[1] for s in R.SEEDS for v in R.chosen(TT[(arm, s)], d, a, True).values()]))


def last_ckpt(TT, arm, d, a):
    """log n_eff of the deployable model without a selector: last checkpoint, r = 0."""
    per = [{x: np.log(nv[0.0]) for x, (f, nv) in TT[(arm, s)][(R.ITERS[-1], d, a)].items()} for s in R.SEEDS]
    sl = sorted(per[0])
    return sl, np.array([np.mean([p[x] for p in per]) for x in sl])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    base = ("SHUF", "SHUFC", "SHUF3D")
    TT = {(arm, s): R.read(arm, s) for arm in base + ((), WHY)[not args.dry] for s in R.SEEDS}
    if args.dry:
        for arm in WHY:
            for s in R.SEEDS:
                TT[(arm, s)] = TT[("SHUF", s)]
    t1a = SR.ratio(TT, ("SHUFU", False), ("SHUF", False), 6, 1)
    t1b = SR.ratio(TT, ("SHUFU", False), ("SHUF", False), 6, 5)
    dg = gain(TT, "SHUF_F25", 6, 9) - gain(TT, "SHUF", 6, 9)
    t2 = dict(estimate=float(np.exp(dg.mean())), p=1.0 if np.allclose(dg, 0) else float(wilcoxon(dg).pvalue),
              wins=int((dg > 0).sum()), n=len(dg))
    prim = {"T1a SHUFU / SHUF, a = 1, 1104c (predicted > 1)": (t1a, 1),
            "T1b SHUFU / SHUF, a = 5, 1104c (predicted < 1)": (t1b, -1),
            "T2 dial gain F25 / F100, a = 9, 1104c (predicted > 1)": (t2, 1)}
    ps = sorted(prim, key=lambda k: prim[k][0]["p"])
    for j, k in enumerate(ps):
        prim[k][0]["p_holm"] = min(1.0, max(prim[q][0]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert abs(t1a["estimate"] - 1) < 1e-12 and abs(t1b["estimate"] - 1) < 1e-12 and abs(t2["estimate"] - 1) < 1e-12
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/WHY/PREREGISTRATION.md`; code `baselines/rep2rep_why.py`). 2D Rep2Rep-Shuffle "
         "variants under the R2R protocol: SHUFU = their objective with m ~ U{1..9}; SHUF_F50 / F25 = 50% / 25% of the "
         "training slices. Split-half n_eff, signal region; checkpoint (and r) cross-fitted.", "",
         "**PRIMARY (Holm over 3; pass = predicted direction and Holm p < 0.05):**", ""]
    for k, (v, sgn) in prim.items():
        ok = (np.log(v["estimate"]) * sgn > 0) and v["p_holm"] < 0.05
        ci = f"90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; " if "ci_lo" in v else ""
        L.append(f"- {k}: {v['estimate']:.3f}× ({ci}numerator larger on {v['wins']}/{v['n']} slices), p = {v['p']:.2g}, "
                 f"Holm {v['p_holm']:.2g} → **{'PASS' if ok else 'FAIL'}**")
        v["pass"] = bool(ok)
    for d in R.DS:
        L += ["", f"**G3 coverage, dataset {d}:** sign of log(P_X(a)/P_SHUF(a)) vs observed X / SHUF (as published, r = 0):", "",
              "| a | SHUFU pred. log P-ratio | SHUFU / SHUF | SHUFC pred. log P-ratio (retro.) | SHUFC / SHUF |", "|---:|---|---|---|---|"]
        for a in R.A:
            row = []
            for x in ("SHUFU", "SHUFC"):
                lp = log(P[x][a] / P["SHUF"][a])
                q = SR.ratio(TT, (x, False), ("SHUF", False), d, a)
                hit = "—" if abs(lp) < 0.1 else ("✓" if lp * np.log(q["estimate"]) > 0 else "✗")
                row += [f"{lp:+.2f}", f"{R.fmt(q)} {hit}"]
            L.append(f"| {a} | " + " | ".join(row) + " |")
        L += ["", f"**G1 dial, dataset {d}:** gain = n_eff(+dial) / n_eff(r = 0) (geometric mean over slices) and mean chosen r:", "",
              "| a | F25 gain | F50 gain | F100 (SHUF) gain | SHUFU gain | SHUF3D gain | r* F25 / F50 / F100 / SHUFU / SHUF3D |",
              "|---:|---|---|---|---|---|---|"]
        arms = ("SHUF_F25", "SHUF_F50", "SHUF", "SHUFU", "SHUF3D")
        for a in R.A:
            L.append(f"| {a} | " + " | ".join(f"{np.exp(gain(TT, x, d, a).mean()):.3f}" for x in arms) + " | "
                     + " / ".join(f"{mean_r(TT, x, d, a):.3f}" for x in arms) + " |")
        L += ["", f"**G4 selector, dataset {d}:** cross-fitted choice / last checkpoint at r = 0 (their deployable model):", "",
              "| a | " + " | ".join(f"{x} (r = 0)" for x in arms) + " | " + " | ".join(f"{x} (+dial)" for x in arms) + " |",
              "|---:|" + "---|" * (2 * len(arms))]
        for a in R.A:
            cells = []
            for dial in (False, True):
                for x in arms:
                    sl, lc = SR.logs(TT, (x, dial), d, a); s2, ll = last_ckpt(TT, x, d, a)
                    assert sl == s2
                    cells.append(f"{np.exp((lc - ll).mean()):.3f}")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
    print("\n".join(L))
    os.makedirs(os.path.join(R.REPO, "runs", "why", "report"), exist_ok=True)
    json.dump({k: v for k, (v, _) in prim.items()}, open(os.path.join(R.REPO, "runs", "why", "report", "summary.json"), "w"),
              indent=2)
    log_ = os.path.join(R.REPO, "docs/experiments/21_WHY_REP2REP_SHUFFLE_DESIGN_GAPS.md")
    if HEAD not in open(log_, encoding="utf-8").read():
        with open(log_, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
