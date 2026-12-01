# -*- coding: utf-8 -*-
"""Stage I alone (mean of the stage-I outputs over the input half) on the slices of ddm2f_visual.py: n_eff, |out|-on-|ref| slope, error-power bands. Writes runs/pro1/ddm2f_visual/stage1_check.txt."""
import os, sys, numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R); sys.path[:0] = ["baselines", "experiments", "prostate"]
import ddm2_faithful as F, ddm2_off as D, base3 as B3, pro1
from ddm2_review_figs import masks_s2, mag
from _data import load_datasets
sys.argv = ["x"]; import ddm2f_visual as V
dev = "cuda"
def run(xs, c, combos, a, run):
    n1, _ = F.load_stage1(run, dev)
    ens = xs.double().numpy() if torch.is_tensor(xs) else xs
    Xn = (torch.as_tensor(xs).float() / c.view(-1, 1, 1, 1)).to(dev)
    est = np.stack([(F.stage1_apply(n1, Xn, sorted(cb)) * c[sorted(cb)].view(-1, 1, 1, 1).to(dev)).double().cpu().numpy().mean(0) for cb in combos])
    van, ref, _ = V.halves(ens, combos, a); mask, s2 = masks_s2(ens)
    dg = V.diagnostics({"averaging": van, "stage I (mean over input half)": est}, ens, ref, a, mask, s2)
    return {k: (round(v["neff"], 2), round(v["slope"], 3), [round(b, 2) for b in V.bands(v["psd"], 0)]) for k, v in dg.items()}
x, meta, sig = pro1.load("val"); xt = torch.from_numpy(x); c = D.norm_consts(xt, meta)
idx = {m: i for i, m in enumerate(meta)}
for key in [("P005x", 15), ("P007x", 18)]:
    i = idx[key]
    for a, v in ((11, "nb"), (1, "bs4")):
        print(key, a, run(xt[i], c[i], B3.subset(pro1.N)[a], a, f"runs/pro1/DDM2F_{v}_s101"))
xa, ma, sa = load_datasets([6]); ca = D.norm_consts(xa, ma); ia = {m: i for i, m in enumerate(ma)}
for s in (15, 19):
    i = ia[(6, s)]
    for a, v in ((9, "nb"), (1, "bs4")):
        print("ASL", s, a, run(xa[i], ca[i], B3.subset()[a], a, f"runs/base3/DDM2F_{v}_s101"))
