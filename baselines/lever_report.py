# -*- coding: utf-8 -*-
"""LEVER report (Archive/LEVER/PREREGISTRATION.md): SUBM3D training changes vs Rep2Rep-Shuffle (SHUF3D + dial).

Reuses ``r2r_report`` / ``slab_report`` (reading, cross-fitted selection, statistics). ``--dry`` sets every lever arm
:= SHUF3D's evaluations (all primaries = 1; needs no lever run). Appends its section to docs/experiments/20_LEVER_TRAINING_LEVERS_VS_REP2REP_SHUFFLE.md once unless --dry.

    python baselines/lever_report.py [--dry]
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import r2r_report as R                                       # noqa: E402
import slab_report as SR                                     # noqa: E402  (patches R.evals for PER3D / SUBM3D)

LEVER = ("P10", "P08", "PW", "AUG")
HEAD = "## RUN 2026-11-12 — LEVER: SUBM3D training changes vs Rep2Rep-Shuffle's training"
_evals = R.evals


def evals(arm, s, it, d):
    if arm in LEVER:
        return os.path.join(R.REPO, "runs", "lever", f"{arm}_s{s}", f"eval_it{it}", "neff.csv")
    return _evals(arm, s, it, d)


R.evals = evals


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    TT = {(arm, s): R.read(arm, s) for arm in ("SUBM3D", "SHUF3D") + ((), LEVER)[not args.dry] for s in R.SEEDS}
    THEM = ("SHUF3D", True)
    if args.dry:
        for arm in LEVER:
            for s in R.SEEDS:
                TT[(arm, s)] = TT[("SHUF3D", s)]
    prim = {f"{x} / SHUF3D + dial, 1104c, a = 9": SR.ratio(TT, (x, True), THEM, 6, 9) for x in LEVER}
    ps = sorted(prim, key=lambda k: prim[k]["p"])
    for j, k in enumerate(ps):
        prim[k]["p_holm"] = min(1.0, max(prim[q]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert all(abs(v["estimate"] - 1) < 1e-12 for v in prim.values()), "dry run"
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/LEVER/PREREGISTRATION.md`; code `baselines/slab_ours.py`). SUBM3D with one "
         "training change each: P10 = no added noise (p_raw 1), P08 = p_raw 0.8, PW = precision-weighted targets, "
         "AUG = in-plane dihedral augmentation. Same data, net, budget, seeds, decoding (dial) and scorer as SLAB; "
         "compared with Rep2Rep-Shuffle's training at equal context and decoding (SHUF3D + dial).", "",
         "**PRIMARY (Holm over 4):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better on "
                 f"{v['wins']}/{v['n']} slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g}")
    keys = [("SUBM3D", True)] + [(x, True) for x in LEVER] + [THEM]
    name = lambda k: "SHUF3D +dial" if k == THEM else k[0]
    ok = {x: prim[f"{x} / SHUF3D + dial, 1104c, a = 9"]["estimate"] > 1
          and prim[f"{x} / SHUF3D + dial, 1104c, a = 9"]["p_holm"] < 0.05 for x in LEVER}
    for d in R.DS:
        L += ["", f"Absolute n_eff, dataset {d} (geometric mean over slices):", "",
              "| a | " + " | ".join(name(k) for k in keys) + " |", "|---:|" + "---|" * len(keys)]
        for a in R.A:
            L.append(f"| {a} | " + " | ".join(f"{np.exp(SR.logs(TT, k, d, a)[1].mean()):.2f}" for k in keys) + " |")
        for den in (("SUBM3D", True), THEM):
            L += ["", f"Ratios over {name(den)}, dataset {d} (90% CI; numerator better on n slices):", "",
                  "| a | " + " | ".join(LEVER) + " |", "|---:|" + "---|" * len(LEVER)]
            for a in R.A:
                qs = {x: SR.ratio(TT, (x, True), den, d, a) for x in LEVER}
                if den == THEM:
                    for x, q in qs.items():
                        if d == 6:
                            ok[x] &= q["ci_hi"] >= 1
                        if d == 8 and a == 9:
                            ok[x] &= q["estimate"] >= 1
                L.append(f"| {a} | " + " | ".join(R.fmt(qs[x]) for x in LEVER) + " |")
    L += ["", "**Claim rule** (primary win after Holm, no significant loss vs SHUF3D + dial at any a on 1104c, "
          "estimate ≥ 1 at a = 9 on 1110): " + ", ".join(f"{x} {'MET' if v else 'not met'}" for x, v in ok.items())
          + ". Provisional (best of four) until replicated on new subjects."]
    print("\n".join(L))
    os.makedirs(os.path.join(R.REPO, "runs", "lever", "report"), exist_ok=True)
    json.dump({"primary": prim, "claim": ok}, open(os.path.join(R.REPO, "runs", "lever", "report", "summary.json"), "w"),
              indent=2)
    log = os.path.join(R.REPO, "docs/experiments/20_LEVER_TRAINING_LEVERS_VS_REP2REP_SHUFFLE.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
