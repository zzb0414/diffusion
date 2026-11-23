# -*- coding: utf-8 -*-
"""PRO1 Amendment 6: validation selection for the aligned DDM2 (baselines/ddm2_off.py), rule of pro1_select.py.

Per seed and a: the checkpoint (500..3000) and dial r maximizing the mean log n_eff over the scored validation slices
(every 3rd slice of each scan; signal region). Amendment 5: slices with undefined n_eff for any DDM2OFF candidate,
or in selection.json's exclusion, are excluded at that a. Writes runs/pro1/selection_ddm2off.json and
runs/pro1/ddm2off_test_iters_s<seed>.txt (checkpoints to score on test: selected + 3000). Refuses to overwrite.

    python prostate/pro1_select_ddm2off.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pro1_select import R, SEEDS, ITERS, LAST, signal, undefined, mean_log, best   # noqa: E402


def main():
    js = os.path.join(R, "selection_ddm2off.json")
    assert not os.path.exists(js), "refusing to overwrite " + js
    sel0 = json.load(open(os.path.join(R, "selection.json"), encoding="utf-8"))
    D = {}
    for s in SEEDS:
        for it in ITERS:
            d = pd.read_csv(os.path.join(R, "scores", "val", f"DDM2OFF_s{s}_it{it:04d}", "neff.csv"))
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
        out[f"DDM2OFF_s{s}"] = dict(dial=best(cands), published={a: dict(config=LAST, r=0.0, neff=float(np.exp(v["neff_r0.0000"])))
                                                                 for a, v in cands[LAST].items()})
        its = sorted({b["config"] for b in out[f"DDM2OFF_s{s}"]["dial"].values()} | {LAST})
        open(os.path.join(R, f"ddm2off_test_iters_s{s}.txt"), "w").write(" ".join(map(str, its)) + "\n")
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
