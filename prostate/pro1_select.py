# -*- coding: utf-8 -*-
"""PRO1 selection on the validation exams (Archive/PRO1/PREREGISTRATION.md, "Scoring"; amendments 1, 2 and 4).

Per method, per seed (kept separate) and per a: the configuration (checkpoint for learned methods, p for BM4D) and the
dial r maximizing the mean log n_eff over the validation slices (signal region); frozen and applied to test.
"As published": r = 0 and the last checkpoint (3000), BM4D p = 1, without selection.
Learned methods: every validation slice. BM4D: its validation central slices (--central 1), all seven p.
Reads validation results only. Writes runs/pro1/selection.json and selection.txt (refuses to overwrite).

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


def mean_log(d):
    """{a: Series over r columns of the mean log n_eff over slices} (signal region)."""
    d = d[d["region"] == "signal"]
    rc = [c for c in d.columns if c.startswith("neff_r")]
    return {int(a): np.log(g[rc].astype(float).clip(lower=1e-6)).mean() for a, g in d.groupby("a")}, rc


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
    sel, n_rows = {}, {}
    for m in METHODS:
        for s in SEEDS:
            cands = {}
            for it in ITERS:
                f = os.path.join(R, "scores", "val", f"{m}_s{s}_it{it:04d}", "neff.csv")
                d = pd.read_csv(f)
                assert d["scan"].nunique() == 36 and len(d) == 13212, (f, d["scan"].nunique(), len(d))
                cands[it], _ = mean_log(d)
            sel[f"{m}_s{s}"] = dict(dial=best(cands),
                                    published={a: dict(config=LAST, r=0.0, neff=float(np.exp(v["neff_r0.0000"])))
                                               for a, v in cands[LAST].items()})
    cands = {}
    for f in glob.glob(os.path.join(R, "BM4D_c1_val*", "eval_p*", "neff.csv")):
        p = float(os.path.basename(os.path.dirname(f))[6:])
        d = pd.read_csv(f)
        assert d["scan"].nunique() == 36 and d[["scan", "slice"]].drop_duplicates().shape[0] == 36, f
        cands[p], _ = mean_log(d)
    assert sorted(cands) == [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], sorted(cands)
    sel["BM4D"] = dict(dial=best(cands), published={a: dict(config=1.0, r=0.0, neff=float(np.exp(v["neff_r0.0000"])))
                                                    for a, v in cands[1.0].items()})
    sel["_meta"] = dict(written=time.strftime("%Y-%m-%d %H:%M"), rule="max mean log n_eff (signal) over validation "
                        "slices, per method/seed/a, over configuration x r", group="val")
    json.dump(sel, open(js, "w", encoding="utf-8"), indent=1)
    L = ["PRO1 selection on validation (geometric-mean n_eff over validation slices, signal region)", "",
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
