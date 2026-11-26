# -*- coding: utf-8 -*-
"""PRO1 report v3 (Archive/PRO1/PREREGISTRATION.md, Amendment 9): DDM2 as published (`baselines/ddm2_faithful.py`,
variant nb, scored at a = 11 only) and our single-image adaptation (variant bs, a = 1 only) are the DDM2 rows of the
Holm family. Final checkpoints; the dial r is selected on the every-3rd validation slices with the rule of
pro1_select.py (Amendment 5 exclusions: selection.json's plus slices undefined for DDM2F). The aligned DDM2 of
Amendments 6–7 (DDM2OFF) and the simplified variant (DDM2) are descriptive ("DDM2 with a non-official stage I").
Everything else as prostate/pro1_report_v2.py.

    python prostate/pro1_report_v3.py --select        # validation selection -> runs/pro1/selection_ddm2f.json (no overwrite)
    python prostate/pro1_report_v3.py --group test    # writes runs/pro1/report_v3/ (no overwrite), appends to doc 27 once
    python prostate/pro1_report_v3.py --dry           # code test: DDM2F := DDM2OFF s101 checkpoint 3000, selection in memory
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro1_report as P                                       # noqa: E402
import pro1_report_v2 as V2                                   # noqa: E402
from pro1_report import A, R, DOC, DISCLOSE, col, holm       # noqa: E402
from pro1_select import signal, undefined, mean_log, best    # noqa: E402

HEAD = "## RUN 2026-11-25 — PRO1 report v3 (Amendment 9): DDM2 as published (a = 11) and our single-image adaptation (a = 1)"
FA = {1: "bs4", 11: "nb"}                               # Amendment 10: bs with R = 4
LAB = {1: "DDM2, our single-image adaptation", 11: "DDM2 as published"}


def raw(group, dry):
    """DDM2F rows (all regions): a = 1 from the bs file, a = 11 from the nb file."""
    parts = []
    for a, v in FA.items():
        f = (os.path.join(R, "scores", group, "DDM2OFF_s101_it3000", "neff.csv") if dry
             else os.path.join(R, "scores", group, f"DDM2F_{v}_s101_a{a}", "neff.csv"))
        d = pd.read_csv(f)
        d = d[d["a"] == a]
        assert len(d), (f, a)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def select(dry):
    js = os.path.join(R, "selection_ddm2f.json")
    if not dry:
        assert not os.path.exists(js), "refusing to overwrite " + js
    sel0 = json.load(open(os.path.join(R, "selection.json"), encoding="utf-8"))
    d = signal(raw("val", dry))
    assert d["scan"].nunique() == 36 and (d["slice"] % 3 == 0).all()
    keys = set(d["key"])
    excl = {int(a): set(map(tuple, v)) & keys for a, v in sel0["_meta"]["excluded_amendment5"].items()}
    for a, k in undefined(d).items():
        excl.setdefault(a, set()).update(k)
    ml = mean_log(d, excl)
    out = {"DDM2F_s101": dict(dial=best({"final": ml}),
                              published={a: dict(config="final", r=0.0, neff=float(np.exp(v["neff_r0.0000"]))) for a, v in ml.items()}),
           "_meta": dict(written=time.strftime("%Y-%m-%d %H:%M"), dry=dry, slices=len(keys), every=3, variants=FA,
                         excluded_count={str(a): len(k) for a, k in sorted(excl.items())})}
    for a, b in sorted(out["DDM2F_s101"]["dial"].items()):
        print(f"DDM2F a={a} ({FA[a]}): r* = {b['r']:.3g}, val n_eff {b['neff']:.2f} (r = 0: {b['neff_r0_same_config']:.2f}); "
              f"excluded {len(excl.get(a, ()))} of {len(keys)}")
    if not dry:
        json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
        print("wrote", js)
    return json.loads(json.dumps(out))                      # str keys for a, as when read from the file


class Rep(V2.Rep):
    def __init__(self, group, sel_f, dry):
        super().__init__(group, 1)
        f = raw(group, dry)
        d = f[f["region"] == "signal"].set_index(["a", "scan", "slice"]).sort_index()      # as P.read
        self.D[("DDM2F", 101)] = {"final": d}
        for a in FA:
            assert set(d.loc[a].index) == self.all, a
        for a, k in P.undefined({0: {0: d}}).items():
            self.ex[a] |= k
        self.sel["DDM2F_s101"] = sel_f["DDM2F_s101"]

    def pick(self, m, var, a):
        if m != "DDM2F":
            return super().pick(m, var, a)
        assert a in FA, a
        b = self.sel["DDM2F_s101"]["dial" if var == "dial" else "published"][str(a)]
        return [(101, "final", b["r"] if var == "dial" else 0.0)], m


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true"); g.add_argument("--group", choices=("test",)); g.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    os.chdir(P.REPO)
    if args.select:
        select(False); return
    out = os.path.join(R, "report_v3")
    if args.dry:
        sel_f = select(True)
    else:
        assert not os.path.exists(os.path.join(out, "summary.json")), "refusing to overwrite " + out
        sel_f = json.load(open(os.path.join(R, "selection_ddm2f.json"), encoding="utf-8"))
        assert not sel_f["_meta"]["dry"]
    rp = Rep("test", sel_f, args.dry)
    rng = np.random.default_rng(0)
    US = ("OURS", "dial")
    prim = {}
    for b, nm, which in (("BM4D", "BM4D", "bm"), ("DDM2F", None, "all"), ("CDL_SHUF", "Rep2Rep-Shuffle + CDLNet", "all")):
        for a in (1, 11):
            prim[f"ours / {nm or LAB[a]} + dial, a = {a}" + (" (BM4D slices)" if which == "bm" else "")] = rp.ratio(US, (b, "dial"), a, which, rng)
    holm(prim)
    if args.dry:
        old = json.load(open(os.path.join(R, "report_v2", "summary.json"), encoding="utf-8"))["primary"]
        for k, v in prim.items():
            if "DDM2" not in k:
                assert abs(old[k]["estimate"] - v["estimate"]) < 1e-12 and old[k]["wins"] == v["wins"], k
        for a in FA:
            sl = rp.slices("all", a)
            ref = np.log(rp.D[("DDM2OFF", 101)][3000].loc[a].loc[sl, col(0.0)].astype(float).values)
            assert np.allclose(rp.slog("DDM2F", "pub", a, sl), ref, rtol=0, atol=1e-12), a
            assert np.allclose(rp.slog("DDM2F", "dial", a, sl, r=1.0), rp.slog("AVG", None, a, sl)), a
        print("DRY RUN OK: BM4D / R2R-CDL primaries equal report v2 (< 1e-12); DDM2F reads the right a from the right "
              "file (pub. = DDM2OFF s101 it3000, r = 0); r = 1 equals averaging. Primaries (dry):")
        for k, v in prim.items():
            print(f"  {k}: {v['estimate']:.3f} ({v['ci_lo']:.2f}–{v['ci_hi']:.2f}; {v['wins']}/{v['n']}), Holm {v['p_holm']:.2g}")
        return
    sec = {f"ours / PER + dial, a = {a}": rp.ratio(US, ("PER", "dial"), a, "all", rng) for a in (1, 11)}
    desc = {}
    for a in (1, 11):
        desc[f"ours / DDM2 with a non-official stage I (Amendments 6–7) + dial, a = {a}"] = rp.ratio(US, ("DDM2OFF", "dial"), a, "all", rng)
        desc[f"ours / DDM2 simplified variant + dial, a = {a}"] = rp.ratio(US, ("DDM2", "dial"), a, "all", rng)
        desc[f"ours / {LAB[a]}, as published (r = 0), a = {a}"] = rp.ratio(US, ("DDM2F", "pub"), a, "all", rng)
    verdict = lambda v, ph: "WIN" if v["estimate"] > 1 and ph < 0.05 else ("LOSS" if ph < 0.05 else "tie")
    L = [HEAD, "", "Pre-registered (`Archive/PRO1/PREREGISTRATION.md`, amendments 1–9). DDM2 = `baselines/ddm2_faithful.py`, "
         "seed 101, final checkpoints, dial r selected on the every-3rd validation slices (`runs/pro1/selection_ddm2f.json`): "
         "at a = 11 DDM2 as published (stage I from the neighbouring repetitions), at a = 1 our single-image adaptation "
         "(blind-spot stage I). The earlier DDM2 numbers used a non-official stage I and are descriptive only. Unit: exam (12); "
         "geometric means; Wilcoxon over exams; 90% bootstrap CI. Generated by `prostate/pro1_report_v3.py`.", "", DISCLOSE, "",
         "| a | excluded slices (all) | of the BM4D slices |", "|---:|---:|---:|"]
    for a in A:
        L.append(f"| {a} | {len(rp.ex[a])} of {len(rp.all)} | {len(rp.ex[a] & rp.bm)} |")
    L += ["", "**PRIMARY (Holm over 6):**", ""]
    for k, v in prim.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in {v['wins']}/{v['n']} "
                 f"exams), p = {v['p']:.2g}, Holm {v['p_holm']:.2g} → **{verdict(v, v['p_holm'])}**")
    L += ["", "**Secondary / descriptive (not in the Holm family):**", ""]
    for k, v in {**sec, **desc}.items():
        L.append(f"- {k}: {v['estimate']:.3f}× (90% CI {v['ci_lo']:.3f}–{v['ci_hi']:.3f}; ours better in {v['wins']}/{v['n']} "
                 f"exams), p = {v['p']:.2g} → {verdict(v, v['p'])}")
    cols = [("OURS", "dial", "Ours"), ("AVG", None, "Averaging"), ("PER", "dial", "PER +dial"), ("CDL_SHUF", "dial", "R2R-CDL +dial"),
            ("CDL_SHUF", "pub", "R2R-CDL pub."), ("DDM2F", "dial", "DDM2 +dial"), ("DDM2F", "pub", "DDM2 pub."),
            ("DDM2OFF", "dial", "DDM2 non-off. I +dial")]
    absd = {}
    for which, extra, title in (("all", [], "all slices"), ("bm", [("BM4D", "dial", "BM4D +dial")], "the BM4D central slices")):
        cc = cols + extra
        L += ["", f"Absolute n_eff on {title} (geometric mean over exams; DDM2 at a = 1: our single-image adaptation, "
              "a = 11: as published, other a not scored):", "", "| a | " + " | ".join(c[2] for c in cc) + " |", "|---:|" + "---:|" * len(cc)]
        for a in A:
            vals = [None if (m == "DDM2F" and a not in FA) else rp.absn(m, v, a, which) for m, v, _ in cc]
            absd[f"{which}_a{a}"] = {c[2]: x for c, x in zip(cc, vals)}
            L.append(f"| {a} | " + " | ".join("—" if x is None else f"{x:.2f}" for x in vals) + " |")
    L += ["", "Selected r* on validation (DDM2F) and test n_eff at r = 0 → r*:", ""]
    for a in FA:
        r = sel_f["DDM2F_s101"]["dial"][str(a)]["r"]
        L.append(f"- a = {a} ({FA[a]}): r* = {r:.2g}: {rp.absn('DDM2F', 'dial', a, 'all', r=0.0):.2f} → {rp.absn('DDM2F', 'dial', a, 'all'):.2f}")
    text = "\n".join(L) + "\n"
    print(text)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(primary=prim, secondary=sec, descriptive=desc, absolute=absd, selection=sel_f,
                   excluded={str(a): sorted(map(list, rp.ex[a])) for a in A}),
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(text)
    if HEAD not in open(DOC, encoding="utf-8").read():
        with open(DOC, "a", encoding="utf-8") as f:
            f.write("\n---\n\n" + text)
        print("logged to", DOC)


if __name__ == "__main__":
    main()
