# -*- coding: utf-8 -*-
"""NMAP report (Archive/NMAP/PREREGISTRATION.md): voxel-wise map / scalar twin, each + dial, on the BASE3 split subset.

Selection and statistics: base3_report (checkpoint and r cross-fitted over slice folds, mean log n_eff over seeds,
geometric mean over slices, Wilcoxon, 90% bootstrap CI). ``--dry`` sets every map arm := its scalar twin (all
primaries = 1). Appends its section to docs/experiments/24_NMAP_NOISE_MAP_CONDITIONING.md once unless --dry.

    python baselines/nmap_report.py [--dry]
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import base3_report as BR                                    # noqa: E402

PAIRS = {"NMAP_OURS": "SUBM3D", "NMAP_UNET": "SHUF3D", "NMAP_CDL": "CDL_SHUF"}
HEAD = "## RUN 2026-11-16 — NMAP: voxel-wise noise-map conditioning vs scalar σ̂"


def files(arm):
    return {s: {it: os.path.join(BR.B3, f"{arm}_s{s}", f"eval_it{it}", "neff.csv") for it in BR.ITERS} for s in BR.SEEDS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    TT = {}
    for m, t in PAIRS.items():
        TT[t] = {s: BR.read(f) for s, f in files(t).items()}
        TT[m] = TT[t] if args.dry else {s: BR.read(f) for s, f in files(m).items()}
    prim = {f"{m} / {t} + dial, 1104c, a = {a}": BR.ratio(TT, (m, "dial"), (t, "dial"), 6, a)
            for m, t in PAIRS.items() for a in (1, 9)}
    ps = sorted(prim, key=lambda k: prim[k]["p"])
    for j, k in enumerate(ps):
        prim[k]["p_holm"] = min(1.0, max(prim[q]["p"] * (len(ps) - i) for i, q in enumerate(ps[:j + 1])))
    if args.dry:
        assert all(abs(v["estimate"] - 1) < 1e-12 for v in prim.values()), "dry run"
        print("DRY RUN OK"); return
    L = [HEAD, "", "Pre-registered (`Archive/NMAP/PREREGISTRATION.md`; code `baselines/nmap.py`). map = σ × shape(input "
         "centre slice: local finest-diagonal-band power, mean square 1); same σ, network, training and budget as the "
         "scalar twin. Scored on the BASE3 split subset; checkpoint and r cross-fitted; seeds 101–102.", "",
         "**PRIMARY (Holm over 6, two-sided):**", ""]
    for k, v in prim.items():
        sig = v["p_holm"] < 0.05
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; map better on {v['wins']}/"
                 f"{v['n']} slices), p = {v['p']:.2g}, Holm {v['p_holm']:.2g} → **"
                 + ("map helps" if sig and v["estimate"] > 1 else "map hurts" if sig else "no difference") + "**")
    for d in BR.DS:
        L += ["", f"Map / scalar twin, dataset {d}, + dial (90% CI; map better on n slices) and absolute n_eff (map | scalar):", "",
              "| a | " + " | ".join(f"{m} / {t}" for m, t in PAIRS.items()) + " | " + " | ".join(f"{m} abs." for m in PAIRS) + " |",
              "|---:|" + "---|" * (2 * len(PAIRS))]
        for a in BR.A:
            cells = [BR.fmt(BR.ratio(TT, (m, "dial"), (t, "dial"), d, a)) for m, t in PAIRS.items()]
            cells += [f"{np.exp(BR.logs(TT, m, 'dial', d, a)[1].mean()):.2f} | {np.exp(BR.logs(TT, t, 'dial', d, a)[1].mean()):.2f}"
                      .replace(" | ", " / ") for m, t in PAIRS.items()]
            L.append(f"| {a} | " + " | ".join(cells) + " |")
    print("\n".join(L))
    os.makedirs(os.path.join(BR.REPO, "runs", "nmap", "report"), exist_ok=True)
    json.dump(prim, open(os.path.join(BR.REPO, "runs", "nmap", "report", "summary.json"), "w"), indent=2)
    log = os.path.join(BR.REPO, "docs/experiments/24_NMAP_NOISE_MAP_CONDITIONING.md")
    if HEAD not in open(log, encoding="utf-8").read():
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + "\n".join(L) + "\n")
        print("logged")


if __name__ == "__main__":
    main()
