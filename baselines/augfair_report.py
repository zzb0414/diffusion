# -*- coding: utf-8 -*-
"""AUGFAIR report (Archive/AUGFAIR/PREREGISTRATION.md): LEVER AUG vs Rep2Rep-Shuffle trained with the same augmentation.

``--dry`` sets SHUF3D_AUG := LEVER AUG (both primaries = 1). Appends its section to docs/experiments/22_AUGFAIR_MATCHED_AUGMENTATION_CONTROL.md once unless --dry.

    python baselines/augfair_report.py [--dry]
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import r2r_report as R                                       # noqa: E402
import lever_report                                          # noqa: E402,F401  (patches R.evals for the LEVER arms)
import slab_report as SR                                     # noqa: E402

HEAD = "## RUN 2026-11-13 — AUGFAIR: our augmented training vs theirs, augmented the same way"
_evals = R.evals


def evals(arm, s, it, d):
    if arm == "SHUF3D_AUG":
        return os.path.join(R.REPO, "runs", "augfair", f"{arm}_s{s}", f"eval_it{it}", "neff.csv")
    return _evals(arm, s, it, d)


R.evals = evals


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    arms = ("AUG", "SUBM3D", "SHUF3D") + ((), ("SHUF3D_AUG",))[not args.dry]
    TT = {(arm, s): R.read(arm, s) for arm in arms for s in R.SEEDS}
    if args.dry:
        for s in R.SEEDS:
            TT[("SHUF3D_AUG", s)] = TT[("AUG", s)]
    US, THEM = ("AUG", True), ("SHUF3D_AUG", True)
    prim = {"F1 AUG / SHUF3D_AUG + dial, 1104c, a = 9 (predicted tie 0.97–1.02)": SR.ratio(TT, US, THEM, 6, 9),
            "F2 AUG / SHUF3D_AUG + dial, 1104c, a = 1 (predicted > 1)": SR.ratio(TT, US, THEM, 6, 1)}
    ps = sorted(prim, key=lambda k: prim[k]["p"])
    for j, k in enumerate(ps):
        prim[k]["p_holm"] = min(1.0, max(prim[q]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert all(abs(v["estimate"] - 1) < 1e-12 for v in prim.values()), "dry run"
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/AUGFAIR/PREREGISTRATION.md`; `baselines/rep2rep.py --aug`). SHUF3D trained "
         "with the LEVER AUG transform (one random in-plane dihedral per slab), seeds 101–102; compared with LEVER AUG at "
         "equal context, augmentation and decoding. Split-half n_eff, signal region; checkpoint and r cross-fitted.", "",
         "**PRIMARY (Holm over 2):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better on "
                 f"{v['wins']}/{v['n']} slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g}")
    f1, f2 = prim[list(prim)[0]], prim[list(prim)[1]]
    low = f2["estimate"] > 1 and f2["p_holm"] < 0.05
    full = f1["estimate"] > 1 and f1["p_holm"] < 0.05
    keys = [("SUBM3D", True), US, ("SHUF3D", True), THEM]
    for d in R.DS:
        L += ["", f"Absolute n_eff, dataset {d} (geometric mean over slices; all +dial):", "",
              "| a | " + " | ".join(k[0] for k in keys) + " |", "|---:|" + "---|" * len(keys)]
        for a in R.A:
            L.append(f"| {a} | " + " | ".join(f"{np.exp(SR.logs(TT, k, d, a)[1].mean()):.2f}" for k in keys) + " |")
        L += ["", f"Ratios, dataset {d} (90% CI; numerator better on n slices):", "",
              "| a | AUG / SHUF3D_AUG (equal aug.) | SHUF3D_AUG / SHUF3D (aug. for theirs) | AUG / SUBM3D (aug. for ours) |",
              "|---:|---|---|---|"]
        for a in R.A:
            q = SR.ratio(TT, US, THEM, d, a)
            if d == 6:
                full &= q["ci_hi"] >= 1
            if d == 8 and a == 9:
                full &= q["estimate"] >= 1
            if d == 8 and a == 1:
                low &= q["estimate"] >= 1
            L.append(f"| {a} | {R.fmt(q)} | {R.fmt(SR.ratio(TT, THEM, ('SHUF3D', True), d, a))} | "
                     f"{R.fmt(SR.ratio(TT, US, ('SUBM3D', True), d, a))} |")
    L += ["", "**Claim rules:** \"our training beats theirs at low SNR\" " + ("MET" if low else "not met")
          + "; \"our training beats theirs\" " + ("MET" if full else "not met") + "."]
    print("\n".join(L))
    os.makedirs(os.path.join(R.REPO, "runs", "augfair", "report"), exist_ok=True)
    json.dump({"primary": prim, "claim_low": bool(low), "claim_full": bool(full)},
              open(os.path.join(R.REPO, "runs", "augfair", "report", "summary.json"), "w"), indent=2)
    log = os.path.join(R.REPO, "docs/experiments/22_AUGFAIR_MATCHED_AUGMENTATION_CONTROL.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
