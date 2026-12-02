# -*- coding: utf-8 -*-
"""PRO2 (Archive/PRO2/PREREGISTRATION.md): cross-validated prostate main table, ablations, learning curve.

  folds    write runs/pro2/folds.json: the 24 test-eligible exams (PRO1 validation + test) in 4 folds of 6 (seed 20261202)
  walk     AB-DEC scoring: ours' checkpoint decoded by a 20-step reverse walk instead of one-shot Tweedie
           (--eta 1: ancestral = one posterior sample; --eta 0: deterministic ODE walk), a in {1, 11}
  select   per fold: configuration (checkpoint / BM4D p) and dial r maximizing the mean log n_eff over the 18 other pool
           exams (PRO1 rule, `pro1_select` functions); writes runs/pro2/selection.json (refuses to overwrite)
  smoke    tiny checks of the walk decoder (eta 0 with 0 steps reproduces the Tweedie scores exactly)

Scores: runs/pro2/scores/<group>/<RUN>_it<NNNN>/neff.csv (new), falling back to runs/pro1/scores/<group>/ (existing).
"""
import os, sys, json, math, time, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "baselines"), os.path.join(REPO, "experiments")]
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import pro1                                                  # noqa: E402  (loads torch, base3, data helpers)
import torch                                                 # noqa: E402
import base3                                                 # noqa: E402
from _data import prostate_ids, PROSTATE_DIR                 # noqa: E402

R1, R2 = os.path.join(REPO, "runs", "pro1"), os.path.join(REPO, "runs", "pro2")
N, WALK_A, STEPS = 12, (1, 11), 20
SEEDS, ITERS, LAST = (101, 102), (500, 1000, 1500, 2000, 2500, 3000), 3000


# ---------------------------------------------------------------- folds
def folds(_):
    f = os.path.join(R2, "folds.json")
    assert not os.path.exists(f), "refusing to overwrite " + f
    sp = json.load(open(os.path.join(PROSTATE_DIR, "split.json"), encoding="utf-8"))
    pool = sorted(sp["val"] + sp["test"])
    assert len(pool) == 24 and not set(pool) & set(sp["train"])
    perm = np.random.default_rng(20261202).permutation(len(pool))
    fo = {str(k): sorted(pool[i] for i in perm[6 * k:6 * k + 6]) for k in range(4)}
    os.makedirs(R2, exist_ok=True)
    json.dump(dict(seed=20261202, pool=pool, folds=fo, rule="24 test-eligible exams (PRO1 val + test), random 4 x 6; "
                   "per fold, selection on the other 18 pool exams"), open(f, "w", encoding="utf-8"), indent=1)
    print(json.dumps(fo))


# ---------------------------------------------------------------- AB-DEC: reverse-walk decoder
def walk_decoder(m, K, device, eta, steps, seed):
    """decode(vnb, s0) for base3.score where vnb holds, for each of the 2K+1 slab members, that member's own (2K+1)-slab
    ((2K+1)^2 slices, member-major). The centre member is walked from s0 to the ladder bottom with the VE DDIM update
    (eta 1: ancestral; 0: ODE); the other members follow the deterministic path at the same level,
    x_k(s) = x0_k + (s / s0) (y_k - x0_k), with x0_k their own Tweedie estimate at s0 (so every slice the network sees
    carries the noise level it is told). Final step: Tweedie at the floor (target r = 0; the dial acts afterwards)."""
    S = 2 * K + 1
    floor = float(m.dsm.sigmas[0])
    g = torch.Generator(device=device); g.manual_seed(seed)

    def x0(x, s):
        return m._x0(x, torch.full((x.shape[0],), s, dtype=x.dtype, device=device))

    def dec(vnb, s0):
        Kp, B, _, H, W = vnb.shape
        assert Kp == S * S, vnb.shape
        v = torch.from_numpy(np.ascontiguousarray(vnb)).float().to(device).view(S, S, B, 2, H, W)
        slab = lambda k: v[k].permute(1, 0, 2, 3, 4).reshape(B, 2 * S, H, W)     # member k's own slab
        y = v[:, K]                                                               # (S, B, 2, H, W) member centres
        with torch.no_grad():
            xc = torch.stack([x0(slab(k), s0) for k in range(S)])                 # Tweedie of every member at s0
            xcur = y[K].clone()
            s_stop = max(0.0, floor)
            if steps > 0 and s_stop < s0:
                grid = torch.exp(torch.linspace(math.log(s0), math.log(s_stop), steps + 1)).tolist()
                for s, s2 in zip(grid[:-1], grid[1:]):
                    ctx = [xc[k] + (s / s0) * (y[k] - xc[k]) if k != K else xcur for k in range(S)]
                    inp = torch.stack(ctx, 1).reshape(B, 2 * S, H, W)
                    e0 = x0(inp, s)
                    c = eta * s2 * math.sqrt(max(0.0, 1.0 - s2 ** 2 / s ** 2))
                    z = torch.randn(xcur.shape, device=device, generator=g) if c > 0 else 0.0
                    xcur = e0 + math.sqrt(max(0.0, s2 ** 2 - c ** 2)) * (xcur - e0) / s + c * z
                s_cur = grid[-1]
            else:
                s_cur = s0
            ctx = [xc[k] + (s_cur / s0) * (y[k] - xc[k]) if k != K else xcur for k in range(S)]
            out = x0(torch.stack(ctx, 1).reshape(B, 2 * S, H, W), s_cur)
        return out.double().cpu().numpy()
    return dec


def nested(nb):
    """(slices, (2K+1)^2): for each slice, its slab members' own slabs, member-major; the centre entry is the slice."""
    return np.stack([np.concatenate([nb[j] for j in nb[i]]) for i in range(len(nb))])


def walk(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    test_exams = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in cfg["datasets"] if str(d).startswith("P")} & test_exams, "evaluation exam in training"
    m, K = base3.load_model("slab", os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = pro1.load(args.group, n_exams=None)
    nb = base3.neighbours(meta, K).numpy()
    nn = nested(nb)
    assert all(nn[i][len(nn[i]) // 2] == i for i in range(len(nn)))
    combos = {a: c for a, c in base3.subset(N).items() if a in WALK_A}
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = pro1.selected(meta, args.central)[:args.limit or None]
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(pro1.part_path(args.out, i)):
            d, s = meta[i]
            seed = 20261202 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s
            dec = walk_decoder(m, K, device, args.eta, args.steps, seed)
            res = base3.score(dec, x[nn[i]], float(sig[i]), combos)
            pro1.save_part(args.out, i, pro1.rows_of(res, d, s, float(sig[i])))
        rows += json.load(open(pro1.part_path(args.out, i)))
        if n % 100 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    if args.limit:
        print("limit set: parts written, no neff.csv"); return
    pro1.write(args.out, rows, dict(run=args.run, iter=args.iter, group=args.group, eta=args.eta, steps=args.steps,
                                    a=list(WALK_A), decoder="pro2.walk_decoder", central=args.central))
    print("wrote", args.out, len(rows), "rows")


# ---------------------------------------------------------------- per-fold selection
def smoke(_):
    """walk decoder with 0 steps (eta 0) = one-shot Tweedie: must reproduce base3.model_decoder scores exactly."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, K = base3.load_model("slab", os.path.join(R1, "OURS_s101", "foldall", "ckpt", "mse_003000.pkl"), device)
    x, meta, sig = pro1.load("val", dirs="x", n_exams=1)
    nb = base3.neighbours(meta, K).numpy(); nn = nested(nb)
    combos = {a: c for a, c in base3.subset(N).items() if a in WALK_A}
    worst = 0.0
    for i in (0, 1, len(meta) // 2, len(meta) - 1):
        ref = base3.score(base3.model_decoder(m, device), x[nb[i]], float(sig[i]), combos)
        got = base3.score(walk_decoder(m, K, device, 0.0, 0, 1), x[nn[i]], float(sig[i]), combos)
        for k in ref:
            for r in ref[k]:
                worst = max(worst, abs(got[k][r] / ref[k][r] - 1))
    print(f"walk(steps 0) vs Tweedie decoder: worst relative difference {worst:.2e} (4 slices incl. both volume edges)")
    assert worst < 1e-5
    t0 = time.time()
    res = base3.score(walk_decoder(m, K, device, 1.0, STEPS, 1), x[nn[len(meta) // 2]], float(sig[len(meta) // 2]), combos)
    print(f"ancestral walk, one slice, a in {WALK_A}: {time.time() - t0:.1f} s; n_eff r=0 "
          + ", ".join(f"a={a}: {res[(a, 'signal')][0.0]:.2f}" for a in WALK_A))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("folds")
    sp.add_parser("smoke")
    w = sp.add_parser("walk")
    w.add_argument("--run", required=True); w.add_argument("--iter", type=int, required=True)
    w.add_argument("--group", required=True, choices=["val", "test"]); w.add_argument("--out", required=True)
    w.add_argument("--eta", type=float, required=True); w.add_argument("--steps", type=int, default=STEPS)
    w.add_argument("--central", type=int, default=0); w.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"folds": folds, "walk": walk, "smoke": smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
