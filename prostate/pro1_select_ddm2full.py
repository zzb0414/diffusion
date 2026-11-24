# -*- coding: utf-8 -*-
"""PRO1 Amendment 8 (exploratory): validation selection for DDM2 with the official stage-III budget
(baselines/ddm2_off_full.py, seed 101), rule of pro1_select_ddm2off.py: per a, the checkpoint (20k, 50k, 100k) and
dial r maximizing the mean log n_eff over the scored validation slices (every 3rd slice). Exclusions as Amendment 5
(selection.json's set plus any new undefined slice). Test checkpoints: selected with r < 1, plus 100k (Amendment 7
rule). Writes runs/pro1/selection_ddm2full.json and ddm2full_test_iters_s101.txt; refuses to overwrite.

    python prostate/pro1_select_ddm2full.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pro1_select import R, signal, undefined, mean_log, best   # noqa: E402

SEEDS, ITERS, LAST = (101,), (20000, 50000, 100000), 100000


def main():
    js = os.path.join(R, "selection_ddm2full.json")
    assert not os.path.exists(js), "refusing to overwrite " + js
    sel0 = json.load(open(os.path.join(R, "selection.json"), encoding="utf-8"))
    D = {}
    for s in SEEDS:
        for it in ITERS:
            d = pd.read_csv(os.path.join(R, "scores", "val", f"DDM2FULL_s{s}_it{it:06d}", "neff.csv"))
            assert d["scan"].nunique() == 36 and (d["slice"] % 3 == 0).all(), (s, it)
            D[(s, it)] = signal(d)
    keys = set(D[(SEEDS[0], LAST)]["key"])
    assert all(set(d["key"]) == keys for d in D.values())
    excl = {int(a): set(map(tuple, v)) & keys for a, v in sel0["_meta"]["excluded_amendment5"].items()}
    for d in D.values():
        for a, k in undefined(d).items():
            excl.setdefault(a, set()).update(k)
    out = {}
    for s in SEEDS:
        cands = {it: mean_log(D[(s, it)], excl) for it in ITERS}
        out[f"DDM2FULL_s{s}"] = dict(dial=best(cands), published={a: dict(config=LAST, r=0.0, neff=float(np.exp(v["neff_r0.0000"])))
                                                                  for a, v in cands[LAST].items()},
                                     published_all={str(it): {a: float(np.exp(v["neff_r0.0000"])) for a, v in cands[it].items()}
                                                    for it in ITERS})
        its = sorted({b["config"] for b in out[f"DDM2FULL_s{s}"]["dial"].values() if b["r"] < 1} | {LAST})
        open(os.path.join(R, f"ddm2full_test_iters_s{s}.txt"), "w").write(" ".join(map(str, its)) + "\n")
    out["_meta"] = dict(written=time.strftime("%Y-%m-%d %H:%M"), slices=len(keys), every=3,
                        excluded_count={str(a): len(k) for a, k in sorted(excl.items())},
                        excluded_amendment5={str(a): sorted(map(list, k)) for a, k in sorted(excl.items())})
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    for k, v in out.items():
        if not k.startswith("_"):
            print(k, " | ".join(f"a={a}: it{b['config']} r{b['r']:.3g} n_eff {b['neff']:.2f} (pub. {v['published'][a]['neff']:.2f})"
                                for a, b in sorted(v["dial"].items())))
    print("validation slices:", len(keys), "excluded per a:", out["_meta"]["excluded_count"])


if __name__ == "__main__":
    main()
