# -*- coding: utf-8 -*-
"""PRO1 selection on the validation exams (Archive/PRO1/PREREGISTRATION.md, "Scoring"; amendments 1, 2 and 4).

Per method, per seed (kept separate) and per a: the configuration (checkpoint for learned methods, p for BM4D) and the
dial r maximizing the mean log n_eff over the validation slices (signal region); frozen and applied to test.
"As published": r = 0 and the last checkpoint (3000), BM4D p = 1, without selection.
Learned methods: every validation slice. BM4D: its validation central slices (--central 1), all seven p.
Amendment 5: per a, slices whose n_eff is undefined (inf) for any candidate (any method, seed, checkpoint or p, r)
are excluded for every method; counts are written out. Reads validation results only. Writes runs/pro1/selection.json and selection.txt (refuses to overwrite).

    python prostate/pro1_select.py
"""
import os, sys, json, glob, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
R = os.path.join(REPO, "runs", "pro1")
METHODS = {"OURS": "slab", "CDL_SHUF": "cdl", "DDM2": "ddm2", "PER": "per"}
SEEDS, ITERS, LAST = (101, 102), (500, 1000, 1500, 2000, 2500, 3000), 3000


def signal(d):
    d = d[d["region"] == "signal"].copy()
    d["key"] = list(zip(d["scan"], d["slice"]))
    return d


def undefined(d):
    """{a: set of (scan, slice)} with n_eff undefined (inf) at any r."""
    rc = [c for c in d.columns if c.startswith("neff_r")]
    bad = d[np.isinf(d[rc].astype(float)).any(axis=1)]
    return {int(a): set(g["key"]) for a, g in bad.groupby("a")}


def mean_log(d, excl):
    """{a: Series over r columns of the mean log n_eff over the slices not excluded at that a} (signal region)."""
    rc = [c for c in d.columns if c.startswith("neff_r")]
    out = {}
    for a, g in d.groupby("a"):
        g = g[~g["key"].isin(excl.get(int(a), set()))]
        v = g[rc].astype(float)
        assert np.isfinite(v.values).all() and (v.values > 0).all()
        out[int(a)] = np.log(v).mean()
    return out


def best(cands):
    """cands {config: (mean_log by a)} -> {a: dict(config, r, neff, ...)} maximizing mean log n_eff over (config, r)."""
    out = {}
    for cfg, ml in cands.items():
        for a, s in ml.items():
            r = s.idxmax()
            if a not in out or s[r] > out[a]["mean_log"]:
                out[a] = dict(config=cfg, r=float(r[6:]), mean_log=float(s[r]), neff=float(np.exp(s[r])),
                              neff_r0_same_config=float(np.exp(s["neff_r0.0000"])))
    return out


def main():
    os.chdir(REPO)
    js, tx = os.path.join(R, "selection.json"), os.path.join(R, "selection.txt")
    assert not os.path.exists(js), "refusing to overwrite " + js
    sel, D, B = {}, {}, {}
    for m in METHODS:
        for s in SEEDS:
            for it in ITERS:
                f = os.path.join(R, "scores", "val", f"{m}_s{s}_it{it:04d}", "neff.csv")
                d = pd.read_csv(f)
                assert d["scan"].nunique() == 36 and len(d) == 13212, (f, d["scan"].nunique(), len(d))
                D[(m, s, it)] = signal(d)
    for f in glob.glob(os.path.join(R, "BM4D_c1_val*", "eval_p*", "neff.csv")):
        p = float(os.path.basename(os.path.dirname(f))[6:])
        d = pd.read_csv(f)
        assert d["scan"].nunique() == 36 and d[["scan", "slice"]].drop_duplicates().shape[0] == 36, f
        B[p] = signal(d)
    assert sorted(B) == [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], sorted(B)
    excl = {}
    for d in list(D.values()) + list(B.values()):
        for a, k in undefined(d).items():
            excl.setdefault(a, set()).update(k)
    bm_keys = set(B[1.0]["key"])
    for m in METHODS:
        for s in SEEDS:
            cands = {it: mean_log(D[(m, s, it)], excl) for it in ITERS}
            sel[f"{m}_s{s}"] = dict(dial=best(cands),
                                    published={a: dict(config=LAST, r=0.0, neff=float(np.exp(v["neff_r0.0000"])))
                                               for a, v in cands[LAST].items()})
    cands = {p: mean_log(d, excl) for p, d in B.items()}
    sel["BM4D"] = dict(dial=best(cands), published={a: dict(config=1.0, r=0.0, neff=float(np.exp(v["neff_r0.0000"])))
                                                    for a, v in cands[1.0].items()})
    sel["_meta"] = dict(written=time.strftime("%Y-%m-%d %H:%M"), rule="max mean log n_eff (signal) over validation "
                        "slices, per method/seed/a, over configuration x r", group="val",
                        excluded_amendment5={str(a): sorted(map(list, k)) for a, k in sorted(excl.items())},
                        excluded_count={str(a): len(k) for a, k in sorted(excl.items())},
                        excluded_count_bm4d_slices={str(a): len(k & bm_keys) for a, k in sorted(excl.items())})
    json.dump(sel, open(js, "w", encoding="utf-8"), indent=1)
    L = ["PRO1 selection on validation (geometric-mean n_eff over validation slices, signal region)",
         "Amendment 5: excluded slices with undefined n_eff (all methods), per a: "
         + (", ".join(f"a={a}: {len(k)} of 1101 ({len(k & bm_keys)} of BM4D's 36)" for a, k in sorted(excl.items())) or "none"), "",
         "| method | a | selected config | r* | n_eff (selected) | n_eff same config r=0 | as published (r=0, last) |",
         "|---|---:|---|---:|---:|---:|---:|"]
    for k, v in sel.items():
        if k.startswith("_"):
            continue
        for a in sorted(v["dial"]):
            b, p = v["dial"][a], v["published"][a]
            cfg = (f"p {b['config']:g}" if k == "BM4D" else f"it {b['config']}")
            L.append(f"| {k} | {a} | {cfg} | {b['r']:.3f} | {b['neff']:.2f} | {b['neff_r0_same_config']:.2f} | {p['neff']:.2f} |")
    need = sorted({(k, v["dial"][a]["config"]) for k, v in sel.items() if not k.startswith("_") and k != "BM4D"
                   for a in v["dial"]} | {(k, LAST) for k in sel if not k.startswith("_") and k != "BM4D"})
    L += ["", "Test scoring needed (selected checkpoints + as published): " + ", ".join(f"{k} it{c}" for k, c in need)]
    open(tx, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
