# -*- coding: utf-8 -*-
"""BASE3 (Archive/BASE3/PREREGISTRATION.md): the main-table baselines under the current protocol, one harness.

Every method is scored on the same fixed subset of A/B splits per a (``_common.splits``: all splits when there are
<= 10, else 10 drawn with seed 20261029 + a), with the split-half n_eff estimator of ``rep2rep.score_slice``
(identical masks, noise power, references, r grid and correction), restricted to that subset. Methods see only the
A half; image methods act on the A-half mean (noise sigma_hat / sqrt(a)).

  classical  --method bm3d   BM3D (bm3d 4.0.3) on the centre slice of the A-mean, Re and Im separately,
                             sigma_psd = p * sigma_hat / sqrt(a)
             --method bm4d   BM4D (bm4d 4.2.5) on the 5-slice slab of the A-mean (z-2..z+2, clamped as
                             rep2rep.neighbours), Re and Im separately, centre slice kept; same sigma
             one neff.csv per strength p in GRID, written to <out>/eval_p<p>/neff.csv; CPU, --workers processes
  model      a trained network (slab_ours / rep2rep / cdlnet checkpoint), decoded at sigma_hat / sqrt(a)
  check      with ALL splits, the subset scorer reproduces rep2rep.score_slice for one model and slice

    python baselines/base3.py classical --method bm3d --datasets 6 8 --workers 14 --out runs/base3/BM3D
    python baselines/base3.py model --run runs/lever/AUG_s101 --kind slab --iter 2000 --datasets 6 8 --out runs/base3/AUG_s101/eval_it2000
    python baselines/base3.py check
"""
import os, sys, csv, json, argparse, itertools, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common                                               # noqa: E402  (paths, _pydeps, splits)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch                                                 # noqa: E402
from scipy.ndimage import gaussian_filter                    # noqa: E402
from _ratio_core import RATIOS, A_SIZES, REGIONS, cmag       # noqa: E402

GRID = {"bm3d": (0.5, 0.75, 1.0, 1.5), "bm4d": (0.5, 0.75, 1.0, 1.5)}
K_SLAB = 2


def neighbours(meta, K):
    from rep2rep import neighbours as nb
    return nb(meta, K)


def score(decode, nbs, sg, combos_by_a):
    """nbs (2K+1, N, 2, H, W) float64 numpy, centre at K; decode(vnb (2K+1, B, 2, H, W), s) -> (B, 2, H, W).
    Returns {(a, region): {r: n_eff}}; the arithmetic of rep2rep.score_slice (infer pre) on the given splits."""
    K = (nbs.shape[0] - 1) // 2
    ens = nbs[K]
    N, _, H, W = ens.shape
    mean10 = ens.mean(0)
    vpix = ((((ens - mean10) ** 2).sum(0)) / (N - 1)).mean(0)
    smooth = gaussian_filter(cmag(mean10), 3.0)
    masks = {"signal": smooth > np.median(smooth), "all": np.ones((H, W), bool)}
    s2 = {r: float(vpix[v].mean()) for r, v in masks.items()}
    res = {}
    for a in combos_by_a:                       # ASL: A_SIZES (same order); PRO1: PRO1_A
        combos = combos_by_a[a]
        WA = np.zeros((len(combos), N)); WB = np.zeros((len(combos), N))
        for i, c in enumerate(combos):
            WA[i, list(c)] = 1.0 / a
            WB[i, [j for j in range(N) if j not in c]] = 1.0 / (N - a)
        ref = (WB @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
        van = (WA @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
        vnb = np.stack([(WA @ nbs[k].reshape(N, -1)).reshape(-1, 2, H, W) for k in range(2 * K + 1)])
        x0a = decode(vnb, sg / np.sqrt(a))
        for rg in masks:
            res[(a, rg)] = {}
        for r in RATIOS:
            e = x0a + r * (van - x0a)
            d2 = ((e - ref) ** 2).mean(1)
            for rg, v in masks.items():
                mse = float((d2[:, v].mean(1) - s2[rg] / (N - a)).mean())
                res[(a, rg)][r] = s2[rg] / mse if mse > 0 else float("inf")
        if len(combos) == len(list(itertools.combinations(range(N), a))):   # exact only over all splits
            for rg in REGIONS:
                assert np.isclose(res[(a, rg)][1.0], a, rtol=1e-6), ("r=1 must equal a", a, rg)
    return res


PRO1_A = (1, 2, 3, 6, 9, 11)                   # fastMRI prostate, N = 12 (Archive/PRO1)


def subset(N=_common.N_REP):
    """fixed split subset per a: ASL (N = 10) as BASE3; N = 12 (PRO1): a in PRO1_A, 12 splits each."""
    if N == _common.N_REP:
        return {a: _common.splits(a) for a in A_SIZES}
    assert N == 12, N
    return {a: _common.splits(a, N, 12) for a in PRO1_A}


def classical_decoder(method, p):
    def dec(vnb, s):
        warnings.filterwarnings("ignore")
        K = (vnb.shape[0] - 1) // 2
        out = np.empty(vnb.shape[1:])
        for b in range(vnb.shape[1]):
            for ch in range(2):
                if method == "bm3d":
                    import bm3d
                    out[b, ch] = np.asarray(bm3d.bm3d(vnb[K, b, ch], sigma_psd=p * s))
                else:
                    import bm4d
                    vol = np.moveaxis(vnb[:, b, ch], 0, -1)                       # (H, W, 2K+1)
                    # num_threads = 1: the library default (0 = all cores) ignores OMP_NUM_THREADS and, with
                    # several worker processes, thrashes (2026-11-17: ~20 threads per call, 85% kernel time,
                    # ~100 CPU-s per call vs ~5 s single-threaded). Single-threaded is also the deterministic mode.
                    pr = bm4d.BM4DProfile(); pr.num_threads = 1
                    out[b, ch] = np.asarray(bm4d.bm4d(vol, sigma_psd=p * s, profile=pr))[:, :, K]
        return out
    return dec


def rows_of(res, d, s, fold, sg):
    return [dict(dataset=d, slice=s, fold=fold, sigma_hat=sg, a=a, region=rg, **{f"neff_r{r:.4f}": v[r] for r in RATIOS})
            for (a, rg), v in res.items()]


_G = {}


def _init(datasets):
    from _data import load_datasets, cv_folds
    torch.set_num_threads(1)
    x, meta, sig = load_datasets(datasets)
    _G.update(x=x.double().numpy(), meta=meta, sig=sig.numpy(), nb=neighbours(meta, K_SLAB).numpy(), folds=cv_folds(),
              combos=subset())


def _classical_task(task):
    method, i = task
    x, meta, sig, nb = _G["x"], _G["meta"], _G["sig"], _G["nb"]
    d, s = meta[i]
    out = {}
    for p in GRID[method]:
        res = score(classical_decoder(method, p), x[nb[i]], float(sig[i]), _G["combos"])
        out[p] = rows_of(res, d, s, _G["folds"][s], float(sig[i]))
    return i, out


def write(out_dir, rows, cfg):
    assert not os.path.exists(os.path.join(out_dir, "neff.csv")), "refusing to overwrite " + out_dir
    os.makedirs(out_dir, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["dataset"], r["slice"], r["a"], r["region"]))
    with open(os.path.join(out_dir, "neff.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(cfg, open(os.path.join(out_dir, "eval_config.json"), "w"), indent=2)


def classical(args):
    for p in GRID[args.method]:
        assert not os.path.exists(os.path.join(args.out, f"eval_p{p}", "neff.csv")), "refusing to overwrite"
    from _data import load_datasets
    _, meta, _ = load_datasets(args.datasets)
    idx = list(range(len(meta)))[:args.slices or None]
    # Checkpoint: each finished slice is saved to <out>/parts/slice_<i>.json (plain text, written atomically);
    # a rerun skips the slices already there, so an interrupted run resumes instead of restarting.
    parts = os.path.join(args.out, "parts")
    os.makedirs(parts, exist_ok=True)
    part = lambda i: os.path.join(parts, f"slice_{i:03d}.json")
    todo = [i for i in idx if not os.path.exists(part(i))]
    print(f"{args.method}: {len(idx) - len(todo)}/{len(idx)} slices already done (resuming)", flush=True)
    if todo:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.datasets,)) as ex:
            for n, (i, out) in enumerate(ex.map(_classical_task, [(args.method, i) for i in todo]), 1):
                json.dump({str(p): rows for p, rows in out.items()}, open(part(i) + ".tmp", "w"))
                os.replace(part(i) + ".tmp", part(i))
                print(f"{args.method}: slice {len(idx) - len(todo) + n}/{len(idx)} done", flush=True)
    acc = {p: [] for p in GRID[args.method]}
    for i in idx:
        out = json.load(open(part(i)))
        for p in GRID[args.method]:
            acc[p] += out[str(p)]
    for p, rows in acc.items():
        write(os.path.join(args.out, f"eval_p{p}"), rows, dict(method=args.method, p=p, datasets=args.datasets,
                                                              splits="_common.splits", slab=K_SLAB))
    print("wrote", args.out)


def load_model(kind, path, device):
    if kind == "slab":
        from slab_ours import load
    elif kind == "r2r":
        from rep2rep import load
    else:
        from cdlnet import load
    m, k = load(path, device)
    return m, (k if isinstance(k, int) else k["slab"])


def model_decoder(m, device):
    def dec(vnb, s):
        Kp, B, _, H, W = vnb.shape
        y = torch.from_numpy(np.ascontiguousarray(np.moveaxis(vnb, 0, 1).reshape(B, -1, H, W))).float()
        out = []
        with torch.no_grad():
            for i in range(0, B, 64):
                yt = y[i:i + 64].to(device)
                out.append(m._x0(yt, torch.full((yt.shape[0],), s, dtype=yt.dtype, device=device)).double().cpu().numpy())
        return np.concatenate(out)
    return dec


def model(args):
    from _data import load_datasets, cv_folds
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    assert not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    m, K = load_model(args.kind, os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = load_datasets(args.datasets)
    nb, folds, combos = neighbours(meta, K), cv_folds(), subset()
    rows = []
    for i, (d, s) in enumerate(meta):
        res = score(model_decoder(m, device), x[nb[i]].double().numpy(), float(sig[i]), combos)
        rows += rows_of(res, d, s, folds[s], float(sig[i]))
    write(args.out, rows, dict(run=args.run, kind=args.kind, iter=args.iter, datasets=args.datasets, splits="_common.splits"))
    print("wrote", args.out)


def check(args):
    """All splits: base3.score == rep2rep.score_slice (pre) for a SLAB model on one slice (CPU)."""
    from _data import load_datasets
    from rep2rep import score_slice
    m, K = load_model("slab", os.path.join(_common.REPO, "runs", "slab", "SUBM3D_s101", "foldall", "ckpt", "mse_002000.pkl"), "cpu")
    x, meta, sig = load_datasets([6])
    nb = neighbours(meta, K)
    i = 17
    allc = {a: list(itertools.combinations(range(x.shape[1]), a)) for a in A_SIZES}
    r1 = score(model_decoder(m, "cpu"), x[nb[i]].double().numpy(), float(sig[i]), allc)
    r2 = score_slice(m, x[nb[i]], float(sig[i]), "cpu", "pre")
    worst = max(abs(r1[k][r] / r2[k][r] - 1) for k in r2 for r in r2[k])
    print(f"all-splits check vs rep2rep.score_slice: worst relative difference {worst:.2e}")
    assert worst < 1e-5
    dec = classical_decoder("bm3d", 1.0)
    rb = score(dec, x[nb[i]].double().numpy(), float(sig[i]), subset())
    print("bm3d subset smoke: a=9 signal n_eff at r=0:", round(rb[(9, "signal")][0.0], 2))
    print("CHECK OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("classical")
    c.add_argument("--method", required=True, choices=list(GRID))
    c.add_argument("--datasets", type=int, nargs="+", required=True)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--slices", type=int, default=0, help="smoke tests only")
    c.add_argument("--out", required=True)
    m = sp.add_parser("model")
    m.add_argument("--run", required=True)
    m.add_argument("--kind", required=True, choices=["slab", "r2r", "cdl"])
    m.add_argument("--iter", type=int, required=True)
    m.add_argument("--datasets", type=int, nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--cpu", action="store_true")
    sp.add_parser("check")
    args = ap.parse_args()
    {"classical": classical, "model": model, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
