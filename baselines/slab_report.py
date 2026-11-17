# -*- coding: utf-8 -*-
"""SLAB report (Archive/SLAB/PREREGISTRATION.md): our recipes with slab context vs Rep2Rep-Shuffle.

Reuses ``r2r_report`` (reading, cross-fitted selection, statistics); adds PER3D / SUBM3D (runs/slab) and HYB3D, the
cross-fitted choice among PER3D and SUBM3D (arm, checkpoint, r) per a and fold. ``--dry`` sets SHUF3D := PER3D and
SUBM3D := SHUF3D (P1 = P2 = 1). Appends its section to docs/experiments/19_SLAB_SLICE_CONTEXT_VS_REP2REP_SHUFFLE.md once unless --dry.

    python baselines/slab_report.py [--dry]
"""
import os, sys, json, argparse
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
import r2r_report as R                                       # noqa: E402

SLAB = ("PER3D", "SUBM3D")
HEAD = "## RUN 2026-11-12 — SLAB: our recipes with slab context vs Rep2Rep-Shuffle"
_evals = R.evals


def evals(arm, s, it, d):
    if arm in SLAB:
        return os.path.join(R.REPO, "runs", "slab", f"{arm}_s{s}", f"eval_it{it}", "neff.csv")
    return _evals(arm, s, it, d)


R.evals = evals
rng = np.random.default_rng(0)


def hyb(TT, d, a, s):
    """{slice: log n_eff} of the cross-fitted choice among SLAB arms, one seed."""
    cands = [(arm, it, r) for arm in SLAB for it in R.ITERS
             for r in next(iter(TT[(arm, s)][(it, d, a)].values()))[1]]
    out = {}
    for k in range(5):
        def cost(c):
            return np.mean([1 / v[1][c[2]] for v in TT[(c[0], s)][(c[1], d, a)].values() if v[0] != k])
        arm, it, r = min(cands, key=cost)
        for sl, (f, nv) in TT[(arm, s)][(it, d, a)].items():
            if f == k:
                out[sl] = np.log(nv[r])
    return out


def logs(TT, key, d, a):
    if key[0] == "HYB3D":
        per = [hyb(TT, d, a, s) for s in R.SEEDS]
        sl = sorted(per[0])
        return sl, np.array([np.mean([p[x] for p in per]) for x in sl])
    sl, l, _ = R.design(TT, key, d, a)
    return sl, l


def ratio(TT, x, y, d, a):
    sx, lx = logs(TT, x, d, a); sy, ly = logs(TT, y, d, a)
    assert sx == sy
    dl = lx - ly
    b = rng.choice(dl, size=(10000, len(dl))).mean(1)
    p = 1.0 if np.allclose(dl, 0) else float(wilcoxon(dl).pvalue)
    return dict(estimate=float(np.exp(dl.mean())), ci_lo=float(np.exp(np.percentile(b, 5))),
                ci_hi=float(np.exp(np.percentile(b, 95))), p=p, wins=int((dl > 0).sum()), n=len(dl))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    TT = {(arm, s): R.read(arm, s) for arm in ("PER", "SUBM", "SHUF3D") + SLAB for s in R.SEEDS}
    if args.dry:
        for s in R.SEEDS:
            TT[("SHUF3D", s)] = TT[("PER3D", s)]
            TT[("SUBM3D", s)] = TT[("PER3D", s)]
    PUB, PUBD = ("SHUF3D", True if args.dry else False), ("SHUF3D", True)
    prim = {"P1 PER3D / SHUF3D (as published), 1104c, a = 1": ratio(TT, ("PER3D", True), PUB, 6, 1),
            "P2 SUBM3D / SHUF3D + dial, 1104c, a = 9": ratio(TT, ("SUBM3D", True), PUBD, 6, 9)}
    ps = sorted(prim, key=lambda k: prim[k]["p"])
    for j, k in enumerate(ps):
        prim[k]["p_holm"] = min(1.0, max(prim[q]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert all(abs(v["estimate"] - 1) < 1e-12 for v in prim.values()), "dry run"
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/SLAB/PREREGISTRATION.md`; code `baselines/slab_ours.py`). Our PER and SUBM "
         "recipes with the 5-slice slab of R2R-SHUF3D, same data, net, budget, seeds and scorer as R2R. HYB3D = "
         "cross-fitted choice among PER3D and SUBM3D per a. Split-half n_eff, signal region.", "",
         "**PRIMARY (Holm over 2):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better on "
                 f"{v['wins']}/{v['n']} slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g}")
    keys = [("PER", True), ("SUBM", True), ("PER3D", True), ("SUBM3D", True), ("HYB3D", True),
            ("SHUF3D", False), ("SHUF3D", True)]
    name = lambda k: k[0] + (" +dial" if k[0] == "SHUF3D" and k[1] else "")
    claim = True
    for d in R.DS:
        L += ["", f"Absolute n_eff, dataset {d} (geometric mean over slices):", "",
              "| a | " + " | ".join(name(k) for k in keys) + " |", "|---:|" + "---|" * len(keys)]
        for a in R.A:
            L.append(f"| {a} | " + " | ".join(f"{np.exp(logs(TT, k, d, a)[1].mean()):.2f}" for k in keys) + " |")
        pairs = [(("PER3D", True), ("PER", True)), (("SUBM3D", True), ("SUBM", True)),
                 (("PER3D", True), ("SHUF3D", False)), (("SUBM3D", True), ("SHUF3D", False)),
                 (("HYB3D", True), ("SHUF3D", False)), (("HYB3D", True), ("SHUF3D", True))]
        L += ["", f"Ratios, dataset {d} (90% CI; numerator better on n slices):", "",
              "| a | " + " | ".join(f"{name(x)} / {name(y)}" for x, y in pairs) + " |", "|---:|" + "---|" * len(pairs)]
        for a in R.A:
            qs = [ratio(TT, x, y, d, a) for x, y in pairs]
            if d == 6:
                claim &= qs[4]["ci_lo"] >= 1
            L.append(f"| {a} | " + " | ".join(R.fmt(q) for q in qs) + " |")
    p1 = prim["P1 PER3D / SHUF3D (as published), 1104c, a = 1"]
    claim &= p1["estimate"] > 1 and p1["p_holm"] < 0.05
    L += ["", f"**Claim rule** (P1 > 1 after Holm and HYB3D / SHUF3D CI lower bound ≥ 1 at every a on 1104c): "
          f"{'MET' if claim else 'NOT MET'}."]
    print("\n".join(L))
    os.makedirs(os.path.join(R.REPO, "runs", "slab", "report"), exist_ok=True)
    json.dump({"primary": prim, "claim": bool(claim)},
              open(os.path.join(R.REPO, "runs", "slab", "report", "summary.json"), "w"), indent=2)
    log = os.path.join(R.REPO, "docs/experiments/19_SLAB_SLICE_CONTEXT_VS_REP2REP_SHUFFLE.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
