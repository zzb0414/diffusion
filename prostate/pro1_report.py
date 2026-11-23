# -*- coding: utf-8 -*-
"""PRO1 report (Archive/PRO1/PREREGISTRATION.md: "Primary tests", "Secondary", amendments 2 and 5).

Applies the frozen validation selection (runs/pro1/selection.json) to one group of exams:
  - per method, seed and a: the selected (checkpoint or p, r) ("+ dial") and the as-published version (r = 0, last
    checkpoint, BM4D p = 1); per slice the mean log n_eff over seeds (signal region);
  - Amendment 5: per a, slices with undefined n_eff (inf) for any scored candidate of this group are excluded for
    every method (counts per a and per exam are reported);
  - statistical unit = the exam: per exam the mean log n_eff over its slices (geometric mean); ratio ours / baseline =
    geometric mean over the 12 exams, Wilcoxon signed-rank over exams (two-sided), 90% bootstrap CI resampling exams;
  - primary (Holm over 6): ours / BM4D (+ dial, on the BM4D central slices), DDM2 and Rep2Rep-Shuffle + CDLNet
    (+ dial, all slices) at a = 1 and 11; secondary: ours / PER (+ dial, all slices) at a = 1 and 11;
  - descriptive: absolute n_eff for every method and a; the dial showcase (n_eff(r) at a = 1, 3, 11; r*(a)).

    python prostate/pro1_report.py --group val    # dry run: checks against selection.json, writes runs/pro1/report_val_dry/
    python prostate/pro1_report.py --group test   # writes runs/pro1/report/ (refuses to overwrite), appends to doc 27 once
"""
import os, json, argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
R = os.path.join(REPO, "runs", "pro1")
A, SEEDS, LAST = (1, 2, 3, 6, 9, 11), (101, 102), 3000
LEARNED = {"OURS": "Ours", "PER": "PER", "CDL_SHUF": "Rep2Rep-Shuffle + CDLNet", "DDM2": "DDM2"}
BM_P = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
BM_DIR = {0.5: "", 0.75: "", 1.0: "", 1.5: "", 2.0: "_p23", 3.0: "_p23", 4.0: "_p4"}
HEAD = "## RUN 2026-11-23 — PRO1 report: ours vs the main-table baselines on prostate DWI (test exams)"
DOC = os.path.join(REPO, "docs", "experiments", "27_PRO1_PROSTATE_MAIN_TABLE.md")
DISCLOSE = ("Undefined n_eff (Amendment 5): per slice n_eff = sigma^2 / (MSE - sigma^2/(N - a)); when the reference (mean "
            "of the other N - a repetitions) carries most of the measured error, the subtracted reference noise can exceed "
            "the MSE by chance and n_eff is undefined. This is estimator noise, not a method failure, and is expected near "
            "the corners of the a range (large a: reference of few repetitions, output close to the truth). Such slices "
            "are excluded for every method at that a; counts below.")
col = lambda r: f"neff_r{r:.4f}"


def read(f):
    d = pd.read_csv(f)
    d = d[d["region"] == "signal"]
    return d.set_index(["a", "scan", "slice"]).sort_index()


def load(group, sel):
    """{(method, seed): {config: frame}} for every candidate scored on this group (selected configs + last; BM4D all p)."""
    D = {}
    for m in LEARNED:
        for s in SEEDS:
            v = sel[f"{m}_s{s}"]
            cfgs = sorted({b["config"] for b in v["dial"].values()} | {LAST})
            D[(m, s)] = {c: read(os.path.join(R, "scores", group, f"{m}_s{s}_it{c:04d}", "neff.csv")) for c in cfgs}
    D[("BM4D", 0)] = {p: read(os.path.join(R, f"BM4D_c1_{group}{BM_DIR[p]}", f"eval_p{p}", "neff.csv")) for p in BM_P}
    return D


def undefined(D):
    """{a: set of (scan, slice)} with n_eff inf for any candidate and r."""
    ex = {a: set() for a in A}
    for v in D.values():
        for d in v.values():
            rc = [c for c in d.columns if c.startswith("neff_r")]
            bad = d[np.isinf(d[rc].astype(float)).any(axis=1)]
            for (a, sc, sl) in bad.index:
                ex[int(a)].add((sc, int(sl)))
    return ex


class Rep:
    def __init__(self, group):
        self.sel = json.load(open(os.path.join(R, "selection.json"), encoding="utf-8"))
        self.D = load(group, self.sel)
        self.ex = undefined(self.D)
        ref = self.D[("OURS", 101)][LAST]
        self.exam = ref["exam"].groupby(level=["scan", "slice"]).first()          # (scan, slice) -> exam
        self.all = set(self.exam.index)
        bm = self.D[("BM4D", 0)][1.0]
        self.bm = set(map(tuple, bm.reset_index()[["scan", "slice"]].drop_duplicates().itertuples(index=False)))
        for v in self.D.values():
            for c, d in v.items():
                assert set(d.loc[1].index) == (self.bm if v is self.D[("BM4D", 0)] else self.all), c

    def slices(self, which, a):
        return sorted((self.bm if which == "bm" else self.all) - self.ex[a])

    def pick(self, m, var, a):
        """[(seed, config, r)] for (method, variant, a)."""
        if m == "AVG":
            return [(101, LAST, 1.0)], "OURS"
        keys = [(0, "BM4D")] if m == "BM4D" else [(s, f"{m}_s{s}") for s in SEEDS]
        out = []
        for s, k in keys:
            b = self.sel[k]["dial" if var == "dial" else "published"][str(a)]
            out.append((s, b["config"], b["r"] if var == "dial" else 0.0))
        return out, m

    def slog(self, m, var, a, sl, r=None):
        """Per-slice log n_eff (mean over seeds) on the slice list sl; r overrides the selected r."""
        ps, src = self.pick(m, var, a)
        v = [np.log(self.D[(src, s)][c].loc[a].loc[sl, col(r if r is not None else rr)].astype(float).values) for s, c, rr in ps]
        v = np.mean(v, 0)
        assert np.isfinite(v).all(), (m, var, a)
        return v

    def elog(self, m, var, a, which, r=None):
        """Per-exam mean log n_eff (Series indexed by exam)."""
        sl = self.slices(which, a)
        return pd.Series(self.slog(m, var, a, sl, r), index=self.exam.loc[sl].values).groupby(level=0).mean()

    def ratio(self, x, y, a, which, rng):
        dl = (self.elog(*x, a, which) - self.elog(*y, a, which)).values
        b = rng.choice(dl, size=(10000, len(dl))).mean(1)
        p = 1.0 if np.allclose(dl, 0) else float(wilcoxon(dl).pvalue)
        return dict(estimate=float(np.exp(dl.mean())), ci_lo=float(np.exp(np.percentile(b, 5))),
                    ci_hi=float(np.exp(np.percentile(b, 95))), p=p, wins=int((dl > 0).sum()), n=len(dl))

    def absn(self, m, var, a, which, r=None):
        return float(np.exp(self.elog(m, var, a, which, r).mean()))


def holm(d):
    ks = sorted(d, key=lambda k: d[k]["p"])
    for j, k in enumerate(ks):
        d[k]["p_holm"] = min(1.0, max(d[q]["p"] * (len(ks) - i) for i, q in enumerate(ks[:j + 1])))


def checks(rp):
    """Dry run (validation): reproduce selection.json and basic identities."""
    sel_ex = {int(a): set(map(tuple, v)) for a, v in rp.sel["_meta"]["excluded_amendment5"].items()}
    for a in A:
        assert rp.ex[a] <= sel_ex.get(a, set()), a                            # reduced candidate set: subset
    saved = rp.ex
    rp.ex = {a: sel_ex.get(a, set()) for a in A}                              # selection's exclusion
    n = 0
    for k, v in rp.sel.items():
        if k.startswith("_"):
            continue
        m, s = ("BM4D", 0) if k == "BM4D" else (k.rsplit("_s", 1)[0], int(k.rsplit("_s", 1)[1]))
        for a in A:
            b = v["dial"][str(a)]
            sl = rp.slices("bm" if m == "BM4D" else "all", a)
            got = np.log(rp.D[(m, s)][b["config"]].loc[a].loc[sl, col(b["r"])].astype(float).values).mean()
            assert abs(got - b["mean_log"]) < 1e-9, (k, a, got, b["mean_log"]); n += 1
    rp.ex = saved
    for a in A:
        sl = rp.slices("all", a)
        for m in ("OURS", "PER", "CDL_SHUF", "DDM2"):
            assert np.allclose(rp.slog(m, "dial", a, sl, r=1.0), rp.slog("AVG", None, a, sl)), (m, a)
    assert len(set(rp.exam.values)) == 12 and len(rp.bm) == 36
    assert all(n == 3 for n in pd.Series([rp.exam.loc[k] for k in rp.bm]).value_counts().values)
    print(f"CHECKS OK: {n} selected values reproduce selection.json (mean log, < 1e-9); r = 1 identical across "
          f"methods; 12 exams, 36 BM4D slices (3 per exam); reduced-candidate exclusion is a subset of selection's")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=("val", "test"), required=True)
    args = ap.parse_args()
    os.chdir(REPO)
    out = os.path.join(R, "report" if args.group == "test" else "report_val_dry")
    if args.group == "test":
        assert not os.path.exists(os.path.join(out, "summary.json")), "refusing to overwrite " + out
    rp = Rep(args.group)
    if args.group == "val":
        checks(rp)
    rng = np.random.default_rng(0)
    US = ("OURS", "dial")
    prim = {}
    for b, nm, which in (("BM4D", "BM4D", "bm"), ("DDM2", "DDM2", "all"), ("CDL_SHUF", "Rep2Rep-Shuffle + CDLNet", "all")):
        for a in (1, 11):
            prim[f"ours / {nm} + dial, a = {a}" + (" (BM4D slices)" if which == "bm" else "")] = rp.ratio(US, (b, "dial"), a, which, rng)
    holm(prim)
    sec = {f"ours / PER + dial, a = {a}": rp.ratio(US, ("PER", "dial"), a, "all", rng) for a in (1, 11)}
    verdict = lambda v, ph: "WIN" if v["estimate"] > 1 and ph < 0.05 else ("LOSS" if ph < 0.05 else "tie")
    gname = "test" if args.group == "test" else "VALIDATION (dry run; selection was made on these exams)"
    L = [HEAD if args.group == "test" else "## PRO1 report — dry run on validation", "",
         f"Group: {gname}. Pre-registered (`Archive/PRO1/PREREGISTRATION.md`, amendments 1–5); selection frozen in "
         "`runs/pro1/selection.json` (validation). Unit: exam (12); per exam the geometric mean n_eff over its slices; "
         "ratio = geometric mean over exams, Wilcoxon over exams, 90% bootstrap CI over exams. Seeds 101 and 102 "
         "averaged in log per slice. Generated by `prostate/pro1_report.py`.", "", DISCLOSE, "",
         "| a | excluded slices (all) | of the 36 BM4D slices | per exam |", "|---:|---:|---:|---|"]
    for a in A:
        pe = pd.Series([rp.exam.loc[k] for k in rp.ex[a]], dtype=int).value_counts().sort_index()
        L.append(f"| {a} | {len(rp.ex[a])} of {len(rp.all)} | {len(rp.ex[a] & rp.bm)} | "
                 + (", ".join(f"{e:03d}: {c}" for e, c in pe.items()) or "—") + " |")
    L += ["", "**PRIMARY (Holm over 6; ours = SUBM + slab + augmentation, selected checkpoint + dial):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in {v['wins']}/{v['n']} "
                 f"exams), p = {v['p']:.2g}, Holm {v['p_holm']:.2g} → **{verdict(v, v['p_holm'])}**")
    L += ["", "**Secondary (not in the Holm family):**", ""]
    for k, v in sec.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in {v['wins']}/{v['n']} "
                 f"exams), p = {v['p']:.2g} → {verdict(v, v['p'])}")
    cols = [("OURS", "dial", "Ours"), ("OURS", "pub", "Ours pub."), ("AVG", None, "Averaging"), ("PER", "dial", "PER +dial"),
            ("PER", "pub", "PER pub."), ("CDL_SHUF", "dial", "R2R-CDL +dial"), ("CDL_SHUF", "pub", "R2R-CDL pub."),
            ("DDM2", "dial", "DDM2 +dial"), ("DDM2", "pub", "DDM2 pub.")]
    absd = {}
    for which, extra, title in (("all", [], "all slices"), ("bm", [("BM4D", "dial", "BM4D +dial"), ("BM4D", "pub", "BM4D pub.")],
                                                            "the BM4D central slices")):
        cc = cols + extra
        L += ["", f"Absolute n_eff on {title} (geometric mean over exams of the per-exam geometric means):", "",
              "| a | " + " | ".join(c[2] for c in cc) + " |", "|---:|" + "---:|" * len(cc)]
        for a in A:
            vals = [rp.absn(m, v, a, which) for m, v, _ in cc]
            absd[f"{which}_a{a}"] = {c[2]: x for c, x in zip(cc, vals)}
            L.append(f"| {a} | " + " | ".join(f"{x:.2f}" for x in vals) + " |")
    rat = {}
    L += ["", "Ours / baseline (+ dial) per a (90% CI; ours better in n of 12 exams):", "",
          "| a | BM4D (BM4D slices) | DDM2 | R2R-CDL | PER |", "|---:|---|---|---|---|"]
    fmt = lambda q: f"{q['estimate']:.3f} ({q['ci_lo']:.2f}–{q['ci_hi']:.2f}; {q['wins']}/{q['n']})"
    for a in A:
        row = [rp.ratio(US, ("BM4D", "dial"), a, "bm", rng)] + [rp.ratio(US, (b, "dial"), a, "all", rng) for b in ("DDM2", "CDL_SHUF", "PER")]
        rat[str(a)] = row
        L.append(f"| {a} | " + " | ".join(map(fmt, row)) + " |")
    # dial showcase (amendment 2)
    rs = [float(c[6:]) for c in rp.D[("OURS", 101)][LAST].columns if c.startswith("neff_r")]
    show = {}
    L += ["", "Dial showcase (amendment 2): n_eff(r) at the selected checkpoint / p (BM4D on its slices, others on all slices):", "",
          "| method | a | " + " | ".join(f"r={r:.3g}" for r in rs) + " |", "|---|---:|" + "---:|" * len(rs)]
    for m in ("OURS", "PER", "CDL_SHUF", "DDM2", "BM4D"):
        for a in (1, 3, 11):
            w = "bm" if m == "BM4D" else "all"
            v = [rp.absn(m, "dial", a, w, r=r) for r in rs]
            show[f"{m}_a{a}"] = v
            L.append(f"| {m} | {a} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    L += ["", "Selected r*(a) on validation (per seed) and n_eff at r = 0 / r* (same configuration, this group):", "",
          "| method | " + " | ".join(f"a={a}" for a in A) + " |", "|---|" + "---|" * len(A)]
    for m in ("OURS", "PER", "CDL_SHUF", "DDM2", "BM4D"):
        cells = []
        for a in A:
            ps, _ = rp.pick(m, "dial", a)
            w = "bm" if m == "BM4D" else "all"
            cells.append("/".join(f"{r:.2g}" for _, _, r in ps) + f": {rp.absn(m, 'dial', a, w, r=0.0):.2f} → {rp.absn(m, 'dial', a, w):.2f}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(group=args.group, primary=prim, secondary=sec, absolute=absd, ratios=rat, dial_curves=show,
                   r_grid=rs, excluded={str(a): sorted(map(list, rp.ex[a])) for a in A}),
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    if args.group == "test" and HEAD not in open(DOC, encoding="utf-8").read():
        with open(DOC, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + text)
        print("logged to", DOC)


if __name__ == "__main__":
    main()
