# -*- coding: utf-8 -*-
"""PRO3 (Archive/PRO3/PREREGISTRATION.md): the PRO2 protocol at the final recipe (capped ladder, 6,000 iterations).

The PRO2 code (`pro2.py`, `pro2_secondary.py`) is reused unchanged; this file only sets PRO3's paths, run names,
checkpoint grid and report parameters on those modules.

  select        per-fold selection over 1000..6000 x r -> runs/pro3/selection.json (+ walk_plan.txt)
  report        primary (Holm 6), ablations (Holm 12), descriptive, budget sensitivity -> runs/pro3/report, doc 30
  sec-configs   secondary metrics: selected configuration per method / fold / a -> runs/pro3/secondary/configs.json
  sec-reuse     copy REF / AVG (always) and BM4D / DDM2F (only if their configuration equals PRO2's) from PRO2
  sec-outputs   one method at one a (as pro2_secondary outputs)
  sec-report    KID / identity report -> runs/pro3/secondary/report, doc 30
  dry           report on PRO2 data with every PRO3 name mapped to its PRO2 counterpart (outputs in %TEMP%)

Scores: runs/pro3/scores/<group>/<RUN>_s<seed>_it<NNNN>/neff.csv only (no fallback to PRO1/PRO2 scores, so a
missing PRO3 file can never be replaced by a 3,000-iteration one); DDM2F scores are PRO1's.
"""
import os, sys, json, shutil, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro2                                                  # noqa: E402  (chdir to the repo)
import numpy as np                                           # noqa: E402

REPO = pro2.REPO
R3 = os.path.join(REPO, "runs", "pro3")
P2 = os.path.join(REPO, "runs", "pro2")
DOC3 = os.path.join(REPO, "docs", "experiments", "30_PRO3_PROSTATE_FINAL_RECIPE.md")
ITERS3 = (1000, 2000, 3000, 4000, 5000, 6000)
LEARNED3 = ["OURS", "PER", "CDL_SHUF", "OURS_UNI", "OURS_PD", "OURS_PR", "OURS_NL", "OURS_TK1", "OURS_FULL", "OURS_LC05"]
# secondary metrics: run directory (seed 101) per method
RUNDIR3 = {"OURS": f"{R3}/OURS_s101", "PER": f"{R3}/PER_s101", "CDL_SHUF": f"{R3}/CDL_SHUF_s101",
           "OURS_UNI": f"{R3}/OURS_UNI_s101", "OURS_PD": f"{R3}/OURS_PD_s101", "OURS_PR": f"{R3}/OURS_PR_s101",
           "OURS_NL": f"{R3}/OURS_NL_s101", "OURS_TK1": f"{R3}/OURS_TK1_s101",
           "OURS_FULL": os.path.join(REPO, "runs", "ladder", "T3_L_s101"),
           "OURS_ANC": f"{R3}/OURS_s101", "OURS_ODE": f"{R3}/OURS_s101"}


def spath3(group, name):
    if name.startswith("DDM2F"):                             # reused: DDM2 as published / a = 1 adaptation (PRO1)
        for base in (P2, pro2.R1):
            f = os.path.join(base, "scores", group, name, "neff.csv")
            if os.path.exists(f):
                return f
        return None
    f = os.path.join(R3, "scores", group, name, "neff.csv")
    return f if os.path.exists(f) else None


def configure(spath=spath3, r2=R3, iters=ITERS3, doc=DOC3, report_out=None):
    pro2.ITERS, pro2.LAST, pro2.R2 = iters, iters[-1], r2
    pro2.CAP_SRC = {}
    pro2.LEARNED = list(LEARNED3)
    pro2.spath = spath
    pro2.DOC = doc
    pro2.HEAD = "## RUN — PRO3 report: prostate at the final recipe (capped ladder, 6,000 iterations; 24 exams)"
    pro2.NAMES.update({"OURS": "Ours", "OURS_FULL": "full (uncapped) ladder", "OURS_LC05": "5 training exams"})
    pro2.ABL = ("OURS_PD", "OURS_PR", "OURS_ANC", "OURS_NL", "OURS_FULL")
    pro2.DESC = (("PER", (1, 11)), ("OURS_UNI", (1, 11)), ("OURS_ODE", (1, 11)), ("OURS_LC05", (1, 3, 11)))
    pro2.PREREG, pro2.GEN, pro2.REPORT_OUT = "Archive/PRO3/PREREGISTRATION.md", "prostate/pro3.py report", report_out


def folds_file():
    f = os.path.join(R3, "folds.json")
    if not os.path.exists(f):                                # the PRO2 folds, unchanged (pre-registered)
        os.makedirs(R3, exist_ok=True)
        shutil.copyfile(os.path.join(P2, "folds.json"), f)
    assert open(f, "rb").read() == open(os.path.join(P2, "folds.json"), "rb").read()


def budget(out, doc):
    """budget sensitivity: PRO3 selected n_eff vs PRO2 (3,000 iterations), and each run's it5000 -> it6000 change."""
    s3 = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))["absolute"]
    s2 = json.load(open(os.path.join(P2, "report", "summary.json"), encoding="utf-8"))["absolute"]
    s2c = json.load(open(os.path.join(P2, "cap", "report", "summary.json"), encoding="utf-8"))["absolute"]
    pure = {"OURS": ("OURS_CAP", s2c), "CDL_SHUF": ("CDL_SHUF", s2), "OURS_NL": ("OURS_NL", s2)}
    L = ["", "**Budget sensitivity (descriptive).** Selected n_eff (dial), PRO3 (6,000 iterations) / PRO2 (3,000); "
         "only rows whose recipe is otherwise identical (ours capped in both, CDLNet, no ladder):", "",
         "| method | a = 1 | a = 11 |", "|---|---:|---:|"]
    res = {}
    for m, (m2, src) in pure.items():
        row = []
        for a in (1, 11):
            v3, v2 = s3.get(f"{m}_dial_a{a}"), src.get(f"{m2}_dial_a{a}")
            v = None if v3 is None or v2 is None else v3 / v2
            res[f"{m}_a{a}"] = v
            row.append("—" if v is None else f"{v:.3f}")
        L.append(f"| {pro2.NAMES[m]} | " + " | ".join(row) + " |")
    L += ["", "Per run, mean log n_eff (r = 0, all pool slices with defined n_eff) at it6000 / it5000:", "",
          "| run | a = 1 | a = 11 |", "|---|---:|---:|"]
    D, _ = pro2.load_all(walk=False)
    conv = {}
    for (m, s), v in sorted(D.items()):
        if m in ("BM4D", "DDM2F") or 5000 not in v:
            continue
        row = []
        for a in (1, 11):
            x6, x5 = [v[it].loc[a]["neff_r0.0000"].astype(float) for it in (6000, 5000)]
            ok = np.isfinite(x6) & (x6 > 0) & np.isfinite(x5) & (x5 > 0)
            r = float(np.exp((np.log(x6[ok]) - np.log(x5[ok])).mean()))
            conv[f"{m}_s{s}_a{a}"] = r
            row.append(f"{r:.3f}" + (" (not converged)" if r > 1.03 else ""))
        L.append(f"| {m}_s{s} | " + " | ".join(row) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    json.dump(dict(pro3_over_pro2=res, it6000_over_it5000=conv), open(os.path.join(out, "budget.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "a", encoding="utf-8") as f:
        f.write(text)
    with open(doc, "a", encoding="utf-8") as f:
        f.write(text)


def secondary(cmd, args):
    import pro2_secondary as S
    S.OUT, S.R2 = os.path.join(R3, "secondary"), R3
    S.RUNDIR.update(RUNDIR3)
    S.KIND["OURS_FULL"] = "slab"
    S.METHODS2 = [m for m in S.METHODS2 if m != "OURS_CAP"] + ["OURS_FULL"]
    S.DOC2 = DOC3
    S.HEAD2 = "## RUN — PRO3 secondary metrics: noise-matched KID (realism) and slice identity (fidelity)"
    if cmd == "sec-configs":
        S.configs(argparse.Namespace(cap=False))
    elif cmd == "sec-outputs":
        S.outputs(args)
    elif cmd == "sec-report":
        S.report2(argparse.Namespace(cap=False))
    elif cmd == "sec-reuse":
        c3 = json.load(open(os.path.join(S.OUT, "configs.json"), encoding="utf-8"))["configs"]
        c2 = json.load(open(os.path.join(P2, "secondary", "configs.json"), encoding="utf-8"))["configs"]
        for m, aa in (("REF", (1, 6, 11)), ("AVG", (1, 6, 11)), ("BM4D", (1, 6)), ("DDM2F", (1, 11))):
            for a in aa:
                src, dst = os.path.join(P2, "secondary", f"{m}_a{a}"), os.path.join(S.OUT, f"{m}_a{a}")
                same = m in ("REF", "AVG") or c3.get(m, {}).get(str(a)) == c2.get(m, {}).get(str(a))
                if not os.path.exists(os.path.join(src, "DONE")):
                    print(f"{m}_a{a}: no PRO2 output"); continue
                if same and not os.path.exists(dst):
                    shutil.copytree(src, dst)
                print(f"{m}_a{a}: " + ("reused from PRO2" if same else "configuration changed: RECOMPUTE"))


def dry(_):
    """PRO3 report code on PRO2 data: OURS := PRO2's capped runs, OURS_FULL := PRO2's ours (uncapped), every other name
    := its PRO2 run, PRO2's checkpoint grid. Checks: primary estimates = PRO2 Amendment 4's; FULL / ours = 1 / (capped /
    uncapped) of Amendment 4, exactly."""
    T = os.path.join(os.environ["TEMP"], "pro3_dry")
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
    shutil.copyfile(os.path.join(P2, "folds.json"), os.path.join(T, "folds.json"))
    def look(group, name):                                   # PRO2's lookup with its real directories
        if name.startswith("OURS_CAP_s"):
            f = os.path.join(REPO, "runs", "ladder", "scores", group, "TCAP_CAP" + name[len("OURS_CAP"):], "neff.csv")
            return f if os.path.exists(f) else None
        for base in (P2, pro2.R1):
            f = os.path.join(base, "scores", group, name, "neff.csv")
            if os.path.exists(f):
                return f
        return None

    def spath_dry(group, name):
        m, rest = name.split("_s1", 1) if "_s1" in name else (name, "")
        if m == "OURS":
            return look(group, "OURS_CAP_s1" + rest)
        if m == "OURS_FULL":
            return look(group, "OURS_s1" + rest)
        return look(group, name)
    configure(spath=spath_dry, r2=T, iters=pro2.ITERS, doc=os.path.join(T, "doc.md"), report_out=os.path.join(T, "report"))
    pro2.select(argparse.Namespace(cap=False))
    pro2.report(argparse.Namespace(cap=False, dry=False))
    S = json.load(open(os.path.join(T, "report", "summary.json"), encoding="utf-8"))
    A4 = json.load(open(os.path.join(P2, "cap", "report", "summary.json"), encoding="utf-8"))
    for k, v in S["primary"].items():
        k4 = k.replace("ours / ", "ours (capped) / ")
        assert v["estimate"] == A4["primary"][k4]["estimate"], (k, v["estimate"], A4["primary"][k4]["estimate"])
    for a in (1, 11):
        f = S["ablations"][f"ours / full (uncapped) ladder + dial, a = {a}"]["estimate"]
        c = A4["descriptive"][f"ours (capped) / ours (uncapped ladder) + dial, a = {a}"]["estimate"]
        assert abs(f - c) < 1e-12, (a, f, c)
    print(f"DRY OK: {len(S['primary'])} primary estimates equal PRO2 Amendment 4's; ours / full ladder = capped / "
          f"uncapped of Amendment 4; ablation family size {len(S['ablations'])}")


def lc_report(_):
    """Amendment 1: learning curve 5 / 10 / 20 vs 38 training exams. Selection and report in runs/pro3/lc/ (PRO3's own
    selection.json and report are untouched; the other rows are recomputed with the same rule as a consistency check),
    convergence of the new runs, and a figure (runs/pro3/figs/learning_curve.png, not committed)."""
    lc = os.path.join(R3, "lc")
    configure(r2=lc, report_out=os.path.join(lc, "report"))
    pro2.LEARNED += ["OURS_LC10", "OURS_LC20"]
    pro2.DESC = tuple((m, (1, 3, 11)) for m in ("OURS_LC05", "OURS_LC10", "OURS_LC20"))
    pro2.PREREG, pro2.GEN = "Archive/PRO3/PREREGISTRATION.md, Amendment 1", "prostate/pro3.py lc-report"
    pro2.HEAD = "## RUN — PRO3 Amendment 1: learning curve (5, 10, 20 vs 38 training exams)"
    os.makedirs(lc, exist_ok=True)
    if not os.path.exists(os.path.join(lc, "folds.json")):
        shutil.copyfile(os.path.join(R3, "folds.json"), os.path.join(lc, "folds.json"))
    if not os.path.exists(os.path.join(lc, "selection.json")):
        pro2.select(argparse.Namespace(cap=False))
    pro2.report(argparse.Namespace(cap=False, dry=False))
    out = os.path.join(lc, "report")
    S = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    # "enough data": smallest n with ours / LC_n <= 1.02 at a = 1, 3 and 11
    rat = {n: {a: S["descriptive"][f"ours / {n} training exams + dial, a = {a}"] for a in (1, 3, 11)} for n in (5, 10, 20)}
    enough = next((n for n in (5, 10, 20) if all(v["estimate"] <= 1.02 for v in rat[n].values())), None)
    L = ["", "**Learning curve:** ours / LC_n (38 / n training exams), geometric mean over exams (90% CI):", "",
         "| n | a = 1 | a = 3 | a = 11 |", "|---:|---|---|---|"]
    for n in (5, 10, 20):
        L.append(f"| {n} | " + " | ".join(f"{v['estimate']:.3f} ({v['ci_lo']:.3f}–{v['ci_hi']:.3f})" for v in rat[n].values()) + " |")
    L += ["", "**Enough-data statement (pre-registered: smallest n with ours / LC_n ≤ 1.02 at a = 1, 3 and 11):** " +
          (f"n = {enough} training exams." if enough else "none of 5, 10, 20: the curve has not flattened by 20 exams."),
          "", "Per run, mean log n_eff (r = 0) at it6000 / it5000 (> 1.03: not converged):", "", "| run | a = 1 | a = 11 |", "|---|---:|---:|"]
    D, _ = pro2.load_all(walk=False)
    conv = {}
    for m in ("OURS_LC10", "OURS_LC20"):
        for s in pro2.SEEDS:
            row = []
            for a in (1, 11):
                x6, x5 = [D[(m, s)][it].loc[a]["neff_r0.0000"].astype(float) for it in (6000, 5000)]
                ok = np.isfinite(x6) & (x6 > 0) & np.isfinite(x5) & (x5 > 0)
                r = float(np.exp((np.log(x6[ok]) - np.log(x5[ok])).mean())); conv[f"{m}_s{s}_a{a}"] = r
                row.append(f"{r:.3f}" + (" (not converged)" if r > 1.03 else ""))
            L.append(f"| {m}_s{s} | " + " | ".join(row) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    json.dump(dict(ratios=rat, enough=enough, it6000_over_it5000=conv), open(os.path.join(out, "learning_curve.json"), "w"), indent=1)
    for f in (os.path.join(out, "report.md"), DOC3):
        with open(f, "a", encoding="utf-8") as h:
            h.write(text)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ns = [5, 10, 20, 38]
    for a, col, mk in ((1, "#0072B2", "o"), (3, "#E69F00", "s"), (11, "#009E73", "^")):
        y = [1 / rat[n][a]["estimate"] for n in ns[:3]] + [1.0]
        lo = [1 / rat[n][a]["ci_hi"] for n in ns[:3]] + [1.0]; hi = [1 / rat[n][a]["ci_lo"] for n in ns[:3]] + [1.0]
        ax.fill_between(ns, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(ns, y, color=col, marker=mk, lw=2, ms=6)
        ax.annotate(f"a = {a}", (5, y[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", color="#222222", fontsize=8)
    ax.axhline(0.98, color="#777777", lw=0.8, ls="--"); ax.text(38, 0.981, "−2%", ha="right", va="bottom", color="#777777", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.set_xlim(3.5, 42)
    ax.set_xlabel("training exams (nested; 38 = all)"); ax.set_ylabel("n_eff relative to 38 exams")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_title("PRO3 learning curve (capped ladder, 6,000 iterations; 90% CI)", fontsize=9)
    os.makedirs(os.path.join(R3, "figs"), exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(R3, "figs", "learning_curve.png"), dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("select", "report", "sec-configs", "sec-reuse", "sec-report", "dry", "lc-report"):
        sp.add_parser(c)
    o = sp.add_parser("sec-outputs"); o.add_argument("--method", required=True); o.add_argument("--a", type=int, required=True)
    o.add_argument("--cpu", action="store_true")
    o.add_argument("--shard", type=int, default=0); o.add_argument("--shards", type=int, default=1)
    o.add_argument("--until", default=None)
    args = ap.parse_args()
    if args.cmd == "dry":
        return dry(args)
    if args.cmd == "lc-report":
        return lc_report(args)
    configure(); folds_file()
    if args.cmd == "select":
        pro2.select(argparse.Namespace(cap=False))
    elif args.cmd == "report":
        pro2.report(argparse.Namespace(cap=False, dry=False))
        budget(os.path.join(R3, "report"), DOC3)
    else:
        if getattr(args, "until", None):
            args.until = [int(t[:2]) * 60 + int(t[3:]) for t in args.until.split("-")]
        secondary(args.cmd, args)


if __name__ == "__main__":
    main()
