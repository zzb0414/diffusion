# -*- coding: utf-8 -*-
"""LADDER report (Archive/LADDER/PREREGISTRATION.md): ours (L) vs no ladder (NL) vs capped ladder (CAP).

Final checkpoint, dial r = 0, signal region, seeds averaged in log per slice. ASL unit = slice, prostate unit = exam.
Ratio = geometric mean over units, two-sided Wilcoxon, 90% bootstrap CI (2,000 resamples, seed 20261204). Undefined
n_eff (<= 0 / NaN) in any arm of a comparison: excluded from that comparison.

    python baselines/ladder_report.py --dry     # every arm := L (needs only L's files); all ratios must be exactly 1
    python baselines/ladder_report.py           # -> runs/ladder/report/, appends to docs/experiments/29_... once
"""
import os, sys, json, argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL, R1, R2 = (os.path.join(REPO, "runs", d) for d in ("ladder", "pro1", "pro2"))
DOC = os.path.join(REPO, "docs", "experiments", "29_LADDER_NOISE_LADDER.md")
HEAD = "## RUN — LADDER: added-noise ladder (L) vs none (NL) vs capped at σ̂ (CAP), ASL + prostate"
SEEDS, COL = (101, 102), "neff_r0.0000"
A_ASL, A_PRO = (1, 2, 3, 5, 7, 9), (1, 2, 3, 6, 9, 11)
ARMS = ("L", "NL", "CAP")
DRY_ASL = False


def asl(test, arm, it=3000):
    """log n_eff per (dataset, slice, a), seeds averaged in log."""
    fs = [os.path.join(RL, f"{test}_{arm}_s{s}", f"eval_it{it}", "neff.csv") for s in SEEDS]
    if DRY_ASL:                                                # dry run before T1 exists: SLAB's SUBM3D (ids 6, 8)
        fs = [os.path.join(REPO, "runs", "slab", f"SUBM3D_s{s}", "eval_it3000", "neff.csv") for s in SEEDS]
    ds = [pd.read_csv(f) for f in fs]
    ds = [d[d["region"] == "signal"].set_index(["dataset", "slice", "a"])[COL] for d in ds]
    return log_mean(ds)


def log_mean(ds):
    lg = [np.log(d.where((d > 0) & np.isfinite(d))) for d in ds]   # undefined: <= 0, NaN or inf (as PRO2)
    return sum(lg) / len(lg)                                   # NaN if any seed undefined


def pro_name(test, arm, it):
    if test == "TCAP" and arm == "L":
        return [os.path.join(R1, "scores", g, f"OURS_s{{s}}_it{it:04d}", "neff.csv") for g in ("val", "test")]
    if test == "TCAP" and arm == "NL":
        return [os.path.join(R2, "scores", g, f"OURS_NL_s{{s}}_it{it:04d}", "neff.csv") for g in ("val", "test")]
    return [os.path.join(RL, "scores", g, f"{test}_{arm}_s{{s}}_it{it:04d}", "neff.csv") for g in ("val", "test")]


def pro(test, arm, it=3000):
    ds = []
    for s in SEEDS:
        d = pd.concat([pd.read_csv(f.format(s=s)) for f in pro_name(test, arm, it)])
        ds.append(d[d["region"] == "signal"].set_index(["exam", "scan", "slice", "a"])[COL])
    return log_mean(ds)


def ratio(num, den, a, unit, sel=None, rng=None):
    """num / den at depth a. unit 'slice' (ASL) or 'exam' (prostate: per-exam mean log over common slices)."""
    x, y = num.xs(a, level="a"), den.xs(a, level="a")
    if sel is not None:
        x, y = x[x.index.get_level_values(0).isin(sel)], y[y.index.get_level_values(0).isin(sel)]
    df = pd.concat([x.rename("n"), y.rename("d")], axis=1)
    n_all = len(df); df = df.dropna()
    diff = df["n"] - df["d"]
    if unit == "exam":
        diff = diff.groupby(level="exam").mean()
    v = diff.to_numpy()
    rng = rng or np.random.default_rng(20261204)
    bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)])
    p = 1.0 if np.allclose(v, 0) else float(wilcoxon(v).pvalue)
    return dict(estimate=float(np.exp(v.mean())), ci_lo=float(np.exp(np.percentile(bs, 5))),
                ci_hi=float(np.exp(np.percentile(bs, 95))), wins=int((v > 0).sum()), n=int(len(v)), p=p,
                excluded=int(n_all - len(df)))


def holm(d):
    ks = sorted(d, key=lambda k: d[k]["p"])
    for j, k in enumerate(ks):
        d[k]["p_holm"] = min(1.0, max(d[q]["p"] * (len(ks) - i) for i, q in enumerate(ks[:j + 1])))


def fmt(q, unit):
    return (f"{q['estimate']:.3f} ({q['ci_lo']:.3f}–{q['ci_hi']:.3f}; {q['wins']}/{q['n']}"
            + (f", excl {q['excluded']}" if q["excluded"] else "") + ")")


def verdict(q):
    if q["p_holm"] < 0.05:
        return "**WIN**" if q["estimate"] > 1 else "**LOSS**"
    return "tie"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); args = ap.parse_args()
    global DRY_ASL
    DRY_ASL = args.dry
    get = (lambda f, test, arm, *k: f(test, "L", *k)) if args.dry else (lambda f, test, arm, *k: f(test, arm, *k))
    T1 = {arm: get(asl, "T1", arm) for arm in ARMS}
    TC = {arm: get(pro, "TCAP", arm) for arm in ARMS}
    prim = {"P1 NL / L, ASL T1, a = 1": ratio(T1["NL"], T1["L"], 1, "slice"),
            "P2 NL / L, ASL T1, a = 9": ratio(T1["NL"], T1["L"], 9, "slice"),
            "P3 CAP / L, ASL T1, a = 1": ratio(T1["CAP"], T1["L"], 1, "slice"),
            "P4 CAP / L, ASL T1, a = 9": ratio(T1["CAP"], T1["L"], 9, "slice"),
            "P5 CAP / L, prostate T-CAP, a = 1": ratio(TC["CAP"], TC["L"], 1, "exam"),
            "P6 CAP / L, prostate T-CAP, a = 11": ratio(TC["CAP"], TC["L"], 11, "exam")}
    holm(prim)
    if args.dry:
        assert all(abs(v["estimate"] - 1) < 1e-12 and v["n"] > 0 for v in prim.values()), prim
        print("DRY RUN OK:", {k: v["n"] for k, v in prim.items()}); return
    P = lambda k: prim[k]
    no_loss = lambda ks: not any(P(k)["p_holm"] < 0.05 and P(k)["estimate"] < 1 for k in ks)
    win = lambda ks: any(P(k)["p_holm"] < 0.05 and P(k)["estimate"] > 1 for k in ks)
    ks = list(prim)
    cap_ok = no_loss(ks[2:6]) and win(ks[2:4]) and win(ks[4:6])
    nl_ok = no_loss(ks[0:2])
    L = [HEAD, "", "Pre-registered (`Archive/LADDER/PREREGISTRATION.md`). Final checkpoint, r = 0, signal region, seeds "
         "101/102 averaged in log. ASL unit = slice (subject C), prostate unit = exam (24 pool exams). Ratio = geometric "
         "mean, Wilcoxon, 90% bootstrap CI. Generated by `baselines/ladder_report.py`.", "",
         "**PRIMARY (Holm over 6):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; numerator better in "
                 f"{v['wins']}/{v['n']}{', excluded ' + str(v['excluded']) if v['excluded'] else ''}), p = {v['p']:.2g}, "
                 f"Holm {v['p_holm']:.2g} → {verdict(v)}")
    L += ["", f"**Decision rule:** CAP {'MET' if cap_ok else 'not met'}; NL {'MET' if nl_ok else 'not met'}."]
    sec = {}

    def table(title, frames, A, unit, sel=None, extra=None):
        L.extend(["", title, "", "| a | NL / L | CAP / L |" + (" " + extra[0] + " |" if extra else ""),
                  "|---:|---|---|" + ("---|" if extra else "")])
        for a in A:
            q1, q2 = (ratio(frames[x], frames["L"], a, unit, sel) for x in ("NL", "CAP"))
            sec[f"{title} a={a}"] = dict(NL=q1, CAP=q2)
            L.append(f"| {a} | {fmt(q1, unit)} | {fmt(q2, unit)} |" + (f" {extra[1](a)} |" if extra else ""))

    absn = lambda fr, a, sel=None: np.exp(np.nanmean(fr.xs(a, level="a")[
        fr.xs(a, level="a").index.get_level_values(0).isin(sel)] if sel else fr.xs(a, level="a")))
    table("T1 ASL (train A, B, D both coils; test C, 68 slices): ratio (90% CI; numerator better in n slices)", T1, A_ASL,
          "slice", extra=("abs n_eff L / NL / CAP", lambda a: " / ".join(f"{absn(T1[x], a):.2f}" for x in ARMS)))
    table("T-CAP prostate (38 training exams; 24 pool exams): ratio (90% CI; numerator better in n exams)", TC, A_PRO,
          "exam", extra=("abs n_eff L / NL / CAP", lambda a: " / ".join(f"{absn(TC[x], a):.2f}" for x in ARMS)))
    T4 = {arm: asl("T4", arm) for arm in ARMS}
    for ds, nm in ((9, "C coil1, no shift"), (10, "C coil2, coil shift")):
        table(f"T4 ASL (train coil1 of A, B, D; test {nm}, id {ds})", T4, A_ASL, "slice", sel=[ds],
              extra=("abs n_eff L / NL / CAP", lambda a, ds=ds: " / ".join(f"{absn(T4[x], a, [ds]):.2f}" for x in ARMS)))
    T2 = {arm: pro("T2", arm) for arm in ARMS}
    table("T2 prostate, 2 training exams (P041, P043): ratio (numerator better in n exams)", T2, A_PRO, "exam",
          extra=("abs n_eff L / NL / CAP", lambda a: " / ".join(f"{absn(T2[x], a):.2f}" for x in ARMS)))
    L6 = pro("T3", "L", 6000)
    L.extend(["", "T3 prostate budget: L at 6,000 iterations", "", "| a | L6000 / L3000 | NL3000 / L6000 | share of the "
              "NL−L gap closed |", "|---:|---|---|---|"])
    for a in A_PRO:
        q1, q2 = ratio(L6, TC["L"], a, "exam"), ratio(TC["NL"], L6, a, "exam")
        gap = np.log(ratio(TC["NL"], TC["L"], a, "exam")["estimate"])
        sec[f"T3 a={a}"] = dict(L6_L3=q1, NL_L6=q2)
        L.append(f"| {a} | {fmt(q1, 'exam')} | {fmt(q2, 'exam')} | "
                 f"{(np.log(q1['estimate']) / gap if abs(gap) > 1e-9 else float('nan')):.2f} |")
    sg = {nm: pd.concat([pd.read_csv(os.path.join(RL, f"T4_L_s101", "eval_it3000", "neff.csv"))]) for nm in ["_"]}["_"]
    s9, s10 = (sg[(sg["dataset"] == d) & (sg["a"] == 1) & (sg["region"] == "signal")]["sigma_hat"] for d in (9, 10))
    L += ["", f"σ̂ (single repetition): C coil1 median {s9.median():.4f} (range {s9.min():.4f}–{s9.max():.4f}); "
          f"C coil2 median {s10.median():.4f} (range {s10.min():.4f}–{s10.max():.4f}); training ranges in each run's "
          "train.log (ladder bottom = min σ̂ / 3)."]
    text = "\n".join(L) + "\n"
    out = os.path.join(RL, "report"); os.makedirs(out, exist_ok=True)
    json.dump(dict(primary=prim, cap_ok=cap_ok, nl_ok=nl_ok, secondary=sec), open(os.path.join(out, "summary.json"), "w",
              encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    print(text)
    if not os.path.exists(DOC) or HEAD not in open(DOC, encoding="utf-8").read():
        with open(DOC, "a", encoding="utf-8") as f:
            f.write(("" if os.path.exists(DOC) else "# 29 LADDER — added-noise ladder\n\n") + text + "\n")
        print("logged")


if __name__ == "__main__":
    main()
