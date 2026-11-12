# -*- coding: utf-8 -*-
"""WHY arms (Archive/WHY/PREREGISTRATION.md): Rep2Rep-Shuffle variants, as a wrapper around ``rep2rep.py``.

  --pairing shufu   their objective with the subset size m ~ U{1..N-1} (then a uniformly random subset of that size)
  --frac F          train on a nested random fraction F of the (dataset, slice) units (fixed permutation, seed
                    20261112; F = 0.25 is a subset of F = 0.5). 2D only (--slab 0), so no slab needs a dropped slice.

Everything else is ``rep2rep.train`` / ``rep2rep.evaluate`` unchanged; the arm settings are recorded in
``<outdir>/foldall/why.json``.

    python baselines/rep2rep_why.py train --pairing shufu --seed 101 --outdir runs/why/SHUFU_s101
    python baselines/rep2rep_why.py train --pairing shuf --frac 0.25 --seed 101 --outdir runs/why/SHUF_F25_s101
    python baselines/rep2rep_why.py eval --run runs/why/SHUFU_s101 --iter 3000 --datasets 6 8 --out runs/why/SHUFU_s101/eval_it3000
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rep2rep as RR                                         # noqa: E402

_draw, _load = RR.draw, RR.load_datasets


def draw(pairing, N, rng):
    if pairing == "shufu":
        m = int(rng.integers(1, N))
        perm = rng.permutation(N)
        return [int(i) for i in perm[:m]], [int(i) for i in perm[m:]]
    return _draw(pairing, N, rng)


def frac_loader(frac):
    def load(ids):
        x, meta, sig = _load(ids)
        perm = np.random.default_rng(20261112).permutation(len(meta))
        keep = sorted(int(i) for i in perm[:int(round(frac * len(meta)))])
        return x[keep], [meta[i] for i in keep], sig[keep]
    return load


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--pairing", required=True, choices=["shuf", "shufc", "fix", "shufu"])
    t.add_argument("--frac", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=101)
    t.add_argument("--outdir", required=True)
    t.add_argument("--iters", type=int, default=RR.CFG["ITERS"])
    e = sp.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--iter", type=int, required=True)
    e.add_argument("--datasets", type=int, nargs="+", required=True)
    e.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "eval":
        RR.evaluate(argparse.Namespace(run=args.run, iter=args.iter, datasets=args.datasets, infer="pre", out=args.out,
                                       check=None))
        return
    RR.draw = draw
    if args.frac < 1.0:
        RR.load_datasets = frac_loader(args.frac)
    RR.train(argparse.Namespace(pairing=args.pairing, slab=0, seed=args.seed, outdir=args.outdir, iters=args.iters))
    json.dump(dict(pairing=args.pairing, frac=args.frac, slab=0, seed=args.seed),
              open(os.path.join(args.outdir, "foldall", "why.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
