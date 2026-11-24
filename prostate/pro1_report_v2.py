# -*- coding: utf-8 -*-
"""PRO1 report v2 (Archive/PRO1/PREREGISTRATION.md, amendments 6 and 7): as prostate/pro1_report.py, with the aligned
DDM2 (DDM2OFF, runs/pro1/selection_ddm2off.json) in the Holm family in place of the simplified variant (DDM2, kept as a
descriptive row). Amendment 7: a selected DDM2OFF (checkpoint, r = 1) is read from checkpoint 3000 at r = 1
(identical by construction). Amendment 5 exclusion over every scored candidate of the group, DDM2OFF included.

    python prostate/pro1_report_v2.py --group val    # dry run on the every-3rd validation slices (DDM2OFF's
                                                     # selection set); checks; writes runs/pro1/report_v2_val_dry/
    python prostate/pro1_report_v2.py --group test   # writes runs/pro1/report_v2/ (refuses to overwrite), appends to doc 27 once
"""
import os, sys, json, argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro1_report as P                                       # noqa: E402
from pro1_report import A, SEEDS, LAST, BM_P, BM_DIR, R, REPO, DOC, DISCLOSE, col, holm   # noqa: E402

LEARNED = {"OURS": "Ours", "PER": "PER", "CDL_SHUF": "Rep2Rep-Shuffle + CDLNet", "DDM2OFF": "DDM2",
           "DDM2": "DDM2 (simplified variant)"}
HEAD = "## RUN 2026-11-25 — PRO1 report v2 (amendments 6–7): aligned DDM2 in the primary family (test exams)"


def selection():
    sel = json.load(open(os.path.join(R, "selection.json"), encoding="utf-8"))
    off = json.load(open(os.path.join(R, "selection_ddm2off.json"), encoding="utf-8"))
    remap = []
    for k, v in off.items():
        if k.startswith("_"):
            continue
        for a, b in v["dial"].items():
            if b["r"] == 1.0 and b["config"] != LAST:                       # Amendment 7
                remap.append(f"{k} a={a}: checkpoint {b['config']} -> {LAST} (r = 1)")
                b["config_selected"], b["config"] = b["config"], LAST
        sel[k] = v
    return sel, off, remap


def load(group, sel, every):
    keep = (lambda d: d[d.index.get_level_values("slice") % every == 0]) if every > 1 else (lambda d: d)
    D = {}
    for m in LEARNED:
        for s in SEEDS:
            v = sel[f"{m}_s{s}"]
            cfgs = sorted({b["config"] for b in v["dial"].values()} | {LAST})
            D[(m, s)] = {c: keep(P.read(os.path.join(R, "scores", group, f"{m}_s{s}_it{c:04d}", "neff.csv"))) for c in cfgs}
    D[("BM4D", 0)] = {p: keep(P.read(os.path.join(R, f"BM4D_c1_{group}{BM_DIR[p]}", f"eval_p{p}", "neff.csv"))) for p in BM_P}
    return D


class Rep(P.Rep):
    def __init__(self, group, every):
        self.sel, self.off, self.remap = selection()
        self.D = load(group, self.sel, every)
        self.ex = P.undefined(self.D)
        ref = self.D[("OURS", 101)][LAST]
        self.exam = ref["exam"].groupby(level=["scan", "slice"]).first()
        self.all = set(self.exam.index)
        bm = self.D[("BM4D", 0)][1.0]
        self.bm = set(map(tuple, bm.reset_index()[["scan", "slice"]].drop_duplicates().itertuples(index=False)))
        for v in self.D.values():
            for c, d in v.items():
                assert set(d.loc[1].index) == (self.bm if v is self.D[("BM4D", 0)] else self.all), c


def checks(rp):
    """Dry run (validation, every 3rd slice): reproduce selection_ddm2off.json; r = 1 identities."""
    ex_off = {int(a): set(map(tuple, v)) for a, v in rp.off["_meta"]["excluded_amendment5"].items()}
    saved, n = rp.ex, 0
    rp.ex = {a: ex_off.get(a, set()) for a in A}
    for s in SEEDS:
        for a in A:
            b = rp.off[f"DDM2OFF_s{s}"]["dial"][str(a)]
            c = b.get("config_selected", b["config"])
            got = np.log(rp.D[("DDM2OFF", s)][c].loc[a].loc[rp.slices("all", a), col(b["r"])].astype(float).values).mean() \
                if c in rp.D[("DDM2OFF", s)] else None
            if got is None:     # selected checkpoint not loaded (remapped): use the remapped one, identical at r = 1
                got = np.log(rp.D[("DDM2OFF", s)][b["config"]].loc[a].loc[rp.slices("all", a), col(b["r"])].astype(float).values).mean()
            assert abs(got - b["mean_log"]) < 1e-9, (s, a, got, b["mean_log"]); n += 1
    rp.ex = saved
    for a in A:
        assert ex_off.get(a, set()) <= rp.ex[a] | ex_off.get(a, set())
        sl = rp.slices("all", a)
        for m in LEARNED:
            if m != "OURS":
                assert np.allclose(rp.slog(m, "dial", a, sl, r=1.0), rp.slog("AVG", None, a, sl)), (m, a)
    print(f"CHECKS OK: {n} DDM2OFF selections reproduce selection_ddm2off.json (mean log, < 1e-9, incl. Amendment 7 "
          f"remaps); r = 1 identical across methods. Remapped: {rp.remap}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=("val", "test"), required=True)
    args = ap.parse_args()
    os.chdir(REPO)
    out = os.path.join(R, "report_v2" if args.group == "test" else "report_v2_val_dry")
    if args.group == "test":
        assert not os.path.exists(os.path.join(out, "summary.json")), "refusing to overwrite " + out
    rp = Rep(args.group, 3 if args.group == "val" else 1)
    if args.group == "val":
        checks(rp)
    rng = np.random.default_rng(0)
    US = ("OURS", "dial")
    prim = {}
    for b, nm, which in (("BM4D", "BM4D", "bm"), ("DDM2OFF", "DDM2", "all"), ("CDL_SHUF", "Rep2Rep-Shuffle + CDLNet", "all")):
        for a in (1, 11):
            prim[f"ours / {nm} + dial, a = {a}" + (" (BM4D slices)" if which == "bm" else "")] = rp.ratio(US, (b, "dial"), a, which, rng)
    holm(prim)
    sec = {f"ours / PER + dial, a = {a}": rp.ratio(US, ("PER", "dial"), a, "all", rng) for a in (1, 11)}
    desc = {f"ours / DDM2 simplified variant + dial, a = {a}": rp.ratio(US, ("DDM2", "dial"), a, "all", rng) for a in (1, 11)}
    verdict = lambda v, ph: "WIN" if v["estimate"] > 1 and ph < 0.05 else ("LOSS" if ph < 0.05 else "tie")
    gname = "test" if args.group == "test" else "VALIDATION, every 3rd slice (dry run; selection was made on these slices)"
    L = [HEAD if args.group == "test" else "## PRO1 report v2 — dry run on validation", "",
         f"Group: {gname}. Pre-registered (`Archive/PRO1/PREREGISTRATION.md`, amendments 1–7). DDM2 = the aligned "
         "implementation (`baselines/ddm2_off.py`, Amendment 6; selection `runs/pro1/selection_ddm2off.json`; "
         "Amendment 7 remaps: " + ("; ".join(rp.remap) or "none") + "). The earlier DDM2 numbers are the simplified "
         "variant (descriptive). Unit: exam (12); geometric means; Wilcoxon over exams; 90% bootstrap CI. Generated by "
         "`prostate/pro1_report_v2.py`.", "", DISCLOSE, "",
         "| a | excluded slices (all) | of the BM4D slices | per exam |", "|---:|---:|---:|---|"]
    for a in A:
        pe = pd.Series([rp.exam.loc[k] for k in rp.ex[a]], dtype=int).value_counts().sort_index()
        L.append(f"| {a} | {len(rp.ex[a])} of {len(rp.all)} | {len(rp.ex[a] & rp.bm)} | "
                 + (", ".join(f"{e:03d}: {c}" for e, c in pe.items()) or "—") + " |")
    L += ["", "**PRIMARY (Holm over 6; DDM2 = aligned implementation):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in {v['wins']}/{v['n']} "
                 f"exams), p = {v['p']:.2g}, Holm {v['p_holm']:.2g} → **{verdict(v, v['p_holm'])}**")
    L += ["", "**Secondary / descriptive (not in the Holm family):**", ""]
    for k, v in {**sec, **desc}.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in {v['wins']}/{v['n']} "
                 f"exams), p = {v['p']:.2g} → {verdict(v, v['p'])}")
    cols = [("OURS", "dial", "Ours"), ("OURS", "pub", "Ours pub."), ("AVG", None, "Averaging"), ("PER", "dial", "PER +dial"),
            ("PER", "pub", "PER pub."), ("CDL_SHUF", "dial", "R2R-CDL +dial"), ("CDL_SHUF", "pub", "R2R-CDL pub."),
            ("DDM2OFF", "dial", "DDM2 +dial"), ("DDM2OFF", "pub", "DDM2 pub."), ("DDM2", "dial", "DDM2 simpl. +dial"),
            ("DDM2", "pub", "DDM2 simpl. pub.")]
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
    fmt = lambda q: f"{q['estimate']:.3f} ({q['ci_lo']:.2f}–{q['ci_hi']:.2f}; {q['wins']}/{q['n']})"
    L += ["", "Ours / baseline (+ dial) per a (90% CI; ours better in n of 12 exams):", "",
          "| a | BM4D (BM4D slices) | DDM2 | DDM2 simpl. | R2R-CDL | PER |", "|---:|---|---|---|---|---|"]
    for a in A:
        row = [rp.ratio(US, ("BM4D", "dial"), a, "bm", rng)] + [rp.ratio(US, (b, "dial"), a, "all", rng)
                                                                 for b in ("DDM2OFF", "DDM2", "CDL_SHUF", "PER")]
        rat[str(a)] = row
        L.append(f"| {a} | " + " | ".join(map(fmt, row)) + " |")
    rs = [float(c[6:]) for c in rp.D[("OURS", 101)][LAST].columns if c.startswith("neff_r")]
    L += ["", "Selected r*(a) on validation (per seed) and n_eff at r = 0 / r* (same configuration, this group):", "",
          "| method | " + " | ".join(f"a={a}" for a in A) + " |", "|---|" + "---|" * len(A)]
    for m in ("OURS", "PER", "CDL_SHUF", "DDM2OFF", "DDM2", "BM4D"):
        cells = []
        for a in A:
            ps, _ = rp.pick(m, "dial", a)
            w = "bm" if m == "BM4D" else "all"
            cells.append("/".join(f"{r:.2g}" for _, _, r in ps) + f": {rp.absn(m, 'dial', a, w, r=0.0):.2f} → {rp.absn(m, 'dial', a, w):.2f}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(group=args.group, primary=prim, secondary=sec, descriptive=desc, absolute=absd, ratios=rat, r_grid=rs,
                   remap=rp.remap, excluded={str(a): sorted(map(list, rp.ex[a])) for a in A}),
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    if args.group == "test" and HEAD not in open(DOC, encoding="utf-8").read():
        with open(DOC, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + text)
        print("logged to", DOC)


if __name__ == "__main__":
    main()
