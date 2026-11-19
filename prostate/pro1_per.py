# -*- coding: utf-8 -*-
"""PRO1 amendment 2 (Archive/PRO1/PREREGISTRATION.md): scoring PER models (slab_ours --mode per) on prostate DWI.

PER = denoise each repetition's slab at sigma_hat, average the A-half outputs, dial e = x0a + r (A-mean - x0a);
the decoding of rep2rep.score_slice(infer="post"), the arithmetic of ddm2_cur.score_post (= base3.score's splits,
masks, references, r grid). A separate driver so prostate/pro1.py (read by running queues) stays untouched.

  model  python prostate/pro1_per.py model --run runs/pro1/PER_s101 --iter 3000 --group val --out ...
  smoke  python prostate/pro1_per.py smoke [--run <a slab checkpoint .pkl>]   (r = 1 gives n_eff = a over all splits)
"""
import os, sys, json, time, argparse, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro1                                                  # noqa: E402  (paths, chdir to the repo, helpers)
import torch                                                 # noqa: E402
import base3                                                 # noqa: E402
from ddm2_cur import score_post                              # noqa: E402
from _data import prostate_ids                               # noqa: E402

N = pro1.N


def per_outputs(m, nbs, sg, device):
    """nbs (2K+1, N, 2, H, W) -> per-repetition Tweedie estimates (N, 2, H, W), each at sigma_hat."""
    return base3.model_decoder(m, device)(nbs, sg)


def model(args):
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    assert cfg["ckpt_cfg"]["mode"] == "per", cfg["ckpt_cfg"].get("mode")
    held = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in cfg["datasets"] if str(d).startswith("P")} & held, "evaluation exam in training"
    m, K = base3.load_model("slab", os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = pro1.load(args.group)
    nb, combos = base3.neighbours(meta, K).numpy(), base3.subset(N)
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = pro1.selected(meta, args.central)
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(pro1.part_path(args.out, i)):
            nbs = x[nb[i]]
            res = score_post(per_outputs(m, nbs, float(sig[i]), device), nbs[K], combos)
            pro1.save_part(args.out, i, pro1.rows_of(res, meta[i][0], meta[i][1], float(sig[i])))
        rows += json.load(open(pro1.part_path(args.out, i)))
        if n % 100 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    pro1.write(args.out, rows, dict(run=args.run, kind="per", iter=args.iter, group=args.group, central=args.central,
                                    n_splits=12, a=list(combos), decoding="per repetition at sigma_hat, then average"))
    print("wrote", args.out, len(rows), "rows")


def smoke(args):
    t0 = time.time()
    x, meta, sig = pro1.load("val", dirs="x")
    nb = base3.neighbours(meta, base3.K_SLAB).numpy()
    i = 15
    nbs = x[nb[i]]; ens = nbs[base3.K_SLAB]
    allc = {a: list(itertools.combinations(range(N), a)) for a in (1, 11)}
    r = score_post(ens.copy(), ens, allc)                    # identity "denoiser": every r gives plain averaging
    for a in allc:
        for rg in ("signal", "all"):
            assert np.isclose(r[(a, rg)][1.0], a, rtol=1e-6) and np.isclose(r[(a, rg)][0.0], a, rtol=1e-6), (a, rg)
    print(f"[scorer] identity per-repetition outputs, all splits: a=1 {r[(1, 'signal')][1.0]:.3f}, "
          f"a=11 {r[(11, 'signal')][1.0]:.3f} (expect 1, 11 at every r)")
    if args.run:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m, K = base3.load_model("slab", args.run, dev)
        t1 = time.time()
        res = score_post(per_outputs(m, x[base3.neighbours(meta, K).numpy()[i]], float(sig[i]), dev), ens,
                         base3.subset(N))
        print(f"[model] one slice decoded per repetition + scored in {time.time() - t1:.1f} s; "
              f"a=1 r=0 n_eff {res[(1, 'signal')][0.0]:.2f}, a=11 best {max(res[(11, 'signal')].values()):.2f}")
    print(f"SMOKE OK ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("model")
    m.add_argument("--run", required=True); m.add_argument("--iter", type=int, required=True)
    m.add_argument("--group", required=True, choices=["val", "test"]); m.add_argument("--central", type=int, default=0)
    m.add_argument("--out", required=True); m.add_argument("--cpu", action="store_true")
    s = sp.add_parser("smoke")
    s.add_argument("--run", default=None, help="a slab checkpoint .pkl (plumbing only; any mode)")
    args = ap.parse_args()
    {"model": model, "smoke": smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
