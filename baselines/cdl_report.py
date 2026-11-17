# -*- coding: utf-8 -*-
"""CDL2x2 report (Archive/CDL2x2/PREREGISTRATION.md): network (U-Net vs CDLNet) x training (SUBM vs Rep2Rep-Shuffle).

``--dry`` sets CDL_SUBM := SUBM3D and CDL_SHUF := SHUF3D (C2 = SHUF3D / SHUF3D = 1). Appends its section to
docs/experiments/23_CDL2x2_NETWORK_X_TRAINING.md once unless --dry.

    python baselines/cdl_report.py [--dry]
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import r2r_report as R                                       # noqa: E402
import slab_report as SR                                     # noqa: E402  (patches R.evals for SUBM3D)
import why_report as W                                       # noqa: E402  (last_ckpt)

CDL = ("CDL_SUBM", "CDL_SHUF")
HEAD = "## RUN 2026-11-13 — CDL2x2: network (U-Net vs CDLNet) × training (ours vs Rep2Rep-Shuffle's)"
_evals = R.evals


def evals(arm, s, it, d):
    if arm in CDL:
        return os.path.join(R.REPO, "runs", "cdl", f"{arm}_s{s}", f"eval_it{it}", "neff.csv")
    return _evals(arm, s, it, d)


R.evals = evals


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    TT = {(arm, s): R.read(arm, s) for arm in ("SUBM3D", "SHUF3D") + ((), CDL)[not args.dry] for s in R.SEEDS}
    if args.dry:
        for s in R.SEEDS:
            TT[("CDL_SUBM", s)], TT[("CDL_SHUF", s)] = TT[("SUBM3D", s)], TT[("SHUF3D", s)]
    c1 = SR.ratio(TT, ("CDL_SUBM", True), ("CDL_SHUF", True), 6, 1)
    c2 = SR.ratio(TT, ("CDL_SHUF", True), ("SHUF3D", True), 6, 9)
    prim = {"C1 CDL_SUBM / CDL_SHUF + dial, 1104c, a = 1 (predicted > 1)": (c1, 1),
            "C2 CDL_SHUF / SHUF3D + dial, 1104c, a = 9 (two-sided)": (c2, 0)}
    ps = sorted(prim, key=lambda k: prim[k][0]["p"])
    for j, k in enumerate(ps):
        prim[k][0]["p_holm"] = min(1.0, max(prim[q][0]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert abs(c2["estimate"] - 1) < 1e-12, "dry run"
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/CDL2x2/PREREGISTRATION.md`; code `baselines/cdlnet.py`). CDLNet (K = 30 "
         "unrolled ISTA, complex 5×5 stride-2 dictionary, M = 84, σ-affine thresholds, 1.29 M parameters; from the papers' "
         "description) trained with our SUBM recipe and with Rep2Rep-Shuffle's, slab K = 2, seeds 101–102; U-Net cells are "
         "SUBM3D (SLAB) and SHUF3D (R2R). Split-half n_eff, signal region; checkpoint and r cross-fitted.", "",
         "**PRIMARY (Holm over 2):**", ""]
    for k, (v, sgn) in prim.items():
        ok = v["p_holm"] < 0.05 and (sgn == 0 or np.log(v["estimate"]) * sgn > 0)
        v["pass"] = bool(ok)
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; numerator better on "
                 f"{v['wins']}/{v['n']} slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g} → "
                 f"**{'PASS' if ok else 'FAIL'}**" + (" (significant)" if sgn == 0 and ok else ""))
    claim = c1["estimate"] > 1 and c1["p_holm"] < 0.05
    cells = [("SUBM3D", "U-Net × ours"), ("SHUF3D", "U-Net × theirs"), ("CDL_SUBM", "CDLNet × ours"),
             ("CDL_SHUF", "CDLNet × theirs")]
    for d in R.DS:
        for dial in (True, False):
            L += ["", f"Absolute n_eff, dataset {d}, {'+dial' if dial else 'r = 0'} (geometric mean over slices; "
                  "checkpoint cross-fitted):", "", "| a | " + " | ".join(n for _, n in cells) + " |",
                  "|---:|" + "---|" * len(cells)]
            for a in R.A:
                L.append(f"| {a} | " + " | ".join(f"{np.exp(SR.logs(TT, (x, dial), d, a)[1].mean()):.2f}"
                                                  for x, _ in cells) + " |")
        L += ["", f"Effects, dataset {d}, +dial (90% CI; numerator better on n slices):", "",
              "| a | training in U-Net (SUBM3D / SHUF3D) | training in CDLNet (CDL_SUBM / CDL_SHUF) | network, our training "
              "(CDL_SUBM / SUBM3D) | network, their training (CDL_SHUF / SHUF3D) | interaction (×) |", "|---:|---|---|---|---|---|"]
        for a in R.A:
            tu = SR.ratio(TT, ("SUBM3D", True), ("SHUF3D", True), d, a)
            tc = SR.ratio(TT, ("CDL_SUBM", True), ("CDL_SHUF", True), d, a)
            no = SR.ratio(TT, ("CDL_SUBM", True), ("SUBM3D", True), d, a)
            nt = SR.ratio(TT, ("CDL_SHUF", True), ("SHUF3D", True), d, a)
            if d == 8 and a == 1:
                claim &= tc["estimate"] >= 1
            L.append(f"| {a} | {R.fmt(tu)} | {R.fmt(tc)} | {R.fmt(no)} | {R.fmt(nt)} | "
                     f"{tc['estimate'] / tu['estimate']:.3f} |")
        L += ["", f"Their deployable model (CDLNet × theirs, last checkpoint, r = 0) vs the best cell (+dial), dataset {d}:",
              "", "| a | CDL_SHUF last ckpt r = 0 | " + " | ".join(f"{n} +dial / that" for _, n in cells) + " |",
              "|---:|---|" + "---|" * len(cells)]
        for a in R.A:
            sl, ll = W.last_ckpt(TT, "CDL_SHUF", d, a)
            row = []
            for x, _ in cells:
                s2, lx = SR.logs(TT, (x, True), d, a)
                assert s2 == sl
                row.append(f"{np.exp((lx - ll).mean()):.3f}")
            L.append(f"| {a} | {np.exp(ll.mean()):.2f} | " + " | ".join(row) + " |")
    L += ["", "**Claim rule** (\"our training's low-SNR advantage is network-independent\": C1 after Holm and "
          "CDL_SUBM / CDL_SHUF ≥ 1 at a = 1 on 1110): " + ("MET" if claim else "not met") + "."]
    print("\n".join(L))
    os.makedirs(os.path.join(R.REPO, "runs", "cdl", "report"), exist_ok=True)
    json.dump({"primary": {k: v for k, (v, _) in prim.items()}, "claim": bool(claim)},
              open(os.path.join(R.REPO, "runs", "cdl", "report", "summary.json"), "w"), indent=2)
    log = os.path.join(R.REPO, "docs/experiments/23_CDL2x2_NETWORK_X_TRAINING.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
