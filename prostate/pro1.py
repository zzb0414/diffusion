# -*- coding: utf-8 -*-
"""PRO1 (Archive/PRO1/PREREGISTRATION.md): scoring on fastMRI prostate DWI with the BASE3 harness.

Scans are exam x b1000 direction ("P014x", experiments/_data.py), N = 12 averages, split groups train / val / test
(dataset/split.json). Scoring = baselines/base3.score (split-half n_eff, signal region) on the fixed PRO1 split
subset (a in 1, 2, 3, 6, 9, 11; 12 splits each). Every finished slice is checkpointed in <out>/parts/ (resumable).

  model      a trained network:   pro1.py model --run runs/pro1/OURS_s101 --kind slab --iter 3000 --group val --out ...
  classical  BM4D / BM3D, all p:  pro1.py classical --method bm4d --group test --central 5 --out ...
             --window 20:00-07:00 submits new slices only inside the window (overnight runs); --workers processes
  smoke      tiny end-to-end checks (data, split subset, one model slice, one BM4D slice timing)
"""
import os, sys, csv, json, time, argparse
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (os.path.join(REPO, "baselines"), os.path.join(REPO, "experiments")):
    sys.path.insert(0, p)
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import _common                                              # noqa: E402,F401  (_pydeps on the path)
import torch                                                # noqa: E402
import base3                                                # noqa: E402
from _data import load_datasets, prostate_ids              # noqa: E402
from _ratio_core import RATIOS                              # noqa: E402

N = 12


def load(group, dirs="xyz", n_exams=None):
    ids = prostate_ids(group, dirs, n_exams)
    x, meta, sig = load_datasets(ids)
    assert x.shape[1] == N, x.shape
    return x.double().numpy(), meta, sig.double().numpy()


def rows_of(res, scan, s, sg):
    return [dict(scan=scan, exam=scan[1:4], dir=scan[4], slice=s, sigma_hat=sg, a=a, region=rg,
                 **{f"neff_r{r:.4f}": v[r] for r in RATIOS}) for (a, rg), v in res.items()]


def write(out, rows, cfg):
    assert not os.path.exists(os.path.join(out, "neff.csv")), "refusing to overwrite " + out
    os.makedirs(out, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["scan"], r["slice"], r["a"], r["region"]))
    with open(os.path.join(out, "neff.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(cfg, open(os.path.join(out, "eval_config.json"), "w"), indent=2)


def part_path(out, i):
    return os.path.join(out, "parts", f"slice_{i:05d}.json")


def save_part(out, i, obj):
    p = part_path(out, i)
    json.dump(obj, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)


def selected(meta, central):
    """global indices of the `central` middle slices of every scan (scans have 28-35 slices); None/0 = all."""
    if not central:
        return list(range(len(meta)))
    ns = {}
    for d, s in meta:
        ns[d] = max(ns.get(d, 0), s + 1)
    keep = lambda d, s: (ns[d] - central) // 2 <= s < (ns[d] - central) // 2 + central
    return [i for i, (d, s) in enumerate(meta) if keep(d, s)]


# ---------------------------------------------------------------- trained models
def model(args):
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    test_exams = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in cfg["datasets"] if str(d).startswith("P")} & test_exams, "evaluation exam in training"
    m, K = base3.load_model(args.kind, os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = load(args.group, n_exams=args.n_exams)
    nb, combos = base3.neighbours(meta, K).numpy(), base3.subset(N)
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = selected(meta, args.central)
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(part_path(args.out, i)):
            res = base3.score(base3.model_decoder(m, device), x[nb[i]], float(sig[i]), combos)
            save_part(args.out, i, rows_of(res, meta[i][0], meta[i][1], float(sig[i])))
        rows += json.load(open(part_path(args.out, i)))
        if n % 100 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    write(args.out, rows, dict(run=args.run, kind=args.kind, iter=args.iter, group=args.group, central=args.central,
                               n_splits=12, a=list(combos)))
    print("wrote", args.out, len(rows), "rows")


# ---------------------------------------------------------------- DDM2 (ddm2_cur: stage I -> II -> III per repetition)
def ddm2_eval(args):
    import ddm2, ddm2_cur
    from unet import UNet
    from n2n import N2N_DSM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage1_iter:
        ddm2_cur.CFG["STAGE1_ITER"] = args.stage1_iter
    cfg = json.load(open(os.path.join(args.run, "stage3", "config.json"), encoding="utf-8"))
    test_exams = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in cfg["datasets"] if str(d).startswith("P")} & test_exams, "evaluation exam in training"
    m1 = ddm2_cur.load_stage1(args.run, dev)
    blob = torch.load(os.path.join(args.run, "stage3", "ckpt", f"ddm2_{args.iter:06d}.pkl"), map_location=dev, weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    mdl = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net)
    net.load_state_dict(blob["state_dict"]); net.eval()
    x, meta, sig = load(args.group)
    combos = base3.subset(N)
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = selected(meta, args.central)[:args.limit or None]
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(part_path(args.out, i)):
            d, s = meta[i]
            yt = torch.from_numpy(x[i]).float()
            seed = 20261116 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s   # deterministic per scan and slice
            with torch.no_grad():
                phi, sig_m = ddm2.stage12(m1, yt, dev, float(sig[i]))
                g = torch.Generator(device=dev).manual_seed(seed)
                x0 = torch.cat([mdl.walk_to(yt[j], float(sig_m[j]), 0.0, steps=ddm2.CFG["WALK_STEPS"], eta=1.0,
                                            sigma_floor=ddm2.CFG["SIG_LO"], generator=g, device=dev).cpu()
                                for j in range(yt.shape[0])]).double().numpy()
            res = ddm2_cur.score_post(x0, x[i], combos)
            save_part(args.out, i, rows_of(res, d, s, float(sig[i])))
        rows += json.load(open(part_path(args.out, i)))
        if n % 100 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    write(args.out, rows, dict(run=args.run, iter=args.iter, group=args.group, central=args.central, n_splits=12,
                               inference="per repetition, walk_to 20 steps eta 1"))
    print("wrote", args.out, len(rows), "rows")


# ---------------------------------------------------------------- classical (BM4D / BM3D), overnight window
_G = {}


def _init(group, n_exams):
    torch.set_num_threads(1)
    x, meta, sig = load(group, n_exams=n_exams)
    _G.update(x=x, meta=meta, sig=sig, nb=base3.neighbours(meta, base3.K_SLAB).numpy(), combos=base3.subset(N))


def _task(task):
    method, i, grid = task          # grid travels with the task: spawned workers re-import base3 and would see the
                                    # default GRID, not the main process's --p override (bug found 2026-11-20)
    x, meta, sig, nb = _G["x"], _G["meta"], _G["sig"], _G["nb"]
    t0 = time.time()
    out = {str(p): rows_of(base3.score(base3.classical_decoder(method, p), x[nb[i]], float(sig[i]), _G["combos"]),
                           meta[i][0], meta[i][1], float(sig[i])) for p in grid}
    return i, out, time.time() - t0


def in_window(win, need_min=0):
    """now inside HH:MM-HH:MM, with at least need_min minutes left before the window closes."""
    if not win:
        return True
    a, b = [int(h) * 60 + int(m) for h, m in (t.split(":") for t in win.split("-"))]
    now = time.localtime(); t = now.tm_hour * 60 + now.tm_min
    if not ((a <= t < b) if a < b else (t >= a or t < b)):
        return False
    return (b - t) % 1440 >= need_min


def _can_submit(args, est):
    """window (with room for one more slice) and no GPU job running (--wait-file, the GPU queue's busy marker)."""
    return in_window(args.window, est if args.fit else 0) and not (args.wait_file and os.path.exists(args.wait_file))


def classical(args):
    if args.p:                                                  # PRO1 amendment: extra strengths (own --out)
        base3.GRID[args.method] = tuple(args.p)
    for p in base3.GRID[args.method]:
        assert not os.path.exists(os.path.join(args.out, f"eval_p{p}", "neff.csv")), "refusing to overwrite"
    _, meta, _ = load(args.group, n_exams=args.n_exams)
    idx = selected(meta, args.central)[:args.limit or None]
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    todo = [i for i in idx if not os.path.exists(part_path(args.out, i))]
    log = lambda m: print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)
    log(f"{args.method} {args.group} p {base3.GRID[args.method]}: {len(idx) - len(todo)}/{len(idx)} slices done; "
        f"window {args.window or 'none'}{' (fit)' if args.fit else ''}; wait-file {args.wait_file}")
    est = args.est_min                                          # minutes per slice, updated to the slowest seen
    busy = lambda on: (open(args.busy_file, "w").close() if on else
                       os.path.exists(args.busy_file) and os.remove(args.busy_file)) if args.busy_file else None
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.group, args.n_exams)) as ex:
        running = set()
        try:
            while todo or running:
                while todo and len(running) < args.workers and _can_submit(args, est):
                    busy(True)
                    running.add(ex.submit(_task, (args.method, todo.pop(0), tuple(base3.GRID[args.method]))))
                if not running:                                 # outside the window / GPU busy: idle
                    busy(False); time.sleep(60); continue
                done, running = wait(running, timeout=60, return_when=FIRST_COMPLETED)
                for fu in done:
                    i, out, sec = fu.result()
                    save_part(args.out, i, out)
                    est = max(est, sec / 60)
                    n_done = sum(os.path.exists(part_path(args.out, j)) for j in idx)
                    log(f"slice {meta[i]} done in {sec / 60:.1f} min ({n_done}/{len(idx)})")
                if not running:
                    busy(False)
        finally:
            busy(False)
    acc = {str(p): [] for p in base3.GRID[args.method]}
    for i in idx:
        out = json.load(open(part_path(args.out, i)))
        for p in acc:
            acc[p] += out[p]
    for p, rows in acc.items():
        write(os.path.join(args.out, f"eval_p{p}"), rows, dict(method=args.method, p=float(p), group=args.group,
                                                              central=args.central, n_splits=12))
    log("ALL_DONE " + args.out)


# ---------------------------------------------------------------- smoke tests
def smoke(args):
    import itertools
    t0 = time.time()
    x, meta, sig = load("val", dirs="x", n_exams=None)
    print(f"[data] val x: {x.shape}, {len(meta)} slices, sigma_hat median {np.median(sig):.4f}, finite {np.isfinite(x).all()}")
    sp = json.load(open(os.path.join(r"E:\data\python\diffusion\prostate\dataset", "split.json")))
    assert not set(sp["train"]) & set(sp["val"]) and not set(sp["train"]) & set(sp["test"]) and not set(sp["val"]) & set(sp["test"])
    assert len(sp["val"]) == len(sp["test"]) == 12 and len(sp["train"]) == 38
    print("[split] disjoint, 38 / 12 / 12")
    combos = base3.subset(N)
    print("[splits] per a:", {a: len(c) for a, c in combos.items()})
    nb = base3.neighbours(meta, 2).numpy()
    i = 15                                                         # exam 1, slice 15
    allc = {a: list(itertools.combinations(range(N), a)) for a in (1, 11)}
    ident = lambda vnb, s: vnb[(vnb.shape[0] - 1) // 2]            # plain averaging as the "decoder"
    r = base3.score(ident, x[nb[i]], float(sig[i]), allc)          # asserts r = 1 gives n_eff = a exactly
    print(f"[scorer] all splits, identity decoder at r=0: a=1 {r[(1, 'signal')][0.0]:.3f}, a=11 {r[(11, 'signal')][0.0]:.3f} (expect 1, 11)")
    if args.run:
        m, K = base3.load_model("slab", args.run, "cuda" if torch.cuda.is_available() else "cpu")
        t1 = time.time()
        r = base3.score(base3.model_decoder(m, "cuda" if torch.cuda.is_available() else "cpu"), x[nb[i]], float(sig[i]), combos)
        print(f"[model] one slice scored in {time.time() - t1:.1f} s; a=1 signal best-r n_eff {max(r[(1, 'signal')].values()):.2f}, "
              f"a=11 {max(r[(11, 'signal')].values()):.2f}")
    if args.bm4d:
        t1 = time.time()
        r = base3.score(base3.classical_decoder("bm4d", 1.0), x[nb[i]], float(sig[i]), combos)
        dt = time.time() - t1
        print(f"[bm4d] one slice, one p: {dt / 60:.1f} min -> all 4 p: ~{4 * dt / 60:.0f} min per slice; "
              f"a=1 r=0 n_eff {r[(1, 'signal')][0.0]:.2f}")
    print(f"SMOKE OK ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("model")
    m.add_argument("--run", required=True); m.add_argument("--kind", required=True, choices=["slab", "r2r", "cdl"])
    m.add_argument("--iter", type=int, required=True); m.add_argument("--group", required=True, choices=["val", "test"])
    m.add_argument("--central", type=int, default=0, help="score only the n middle slices per scan (0 = all)"); m.add_argument("--n-exams", type=int, default=None)
    m.add_argument("--out", required=True); m.add_argument("--cpu", action="store_true")
    c = sp.add_parser("classical")
    c.add_argument("--method", required=True, choices=list(base3.GRID)); c.add_argument("--group", required=True, choices=["val", "test"])
    c.add_argument("--central", type=int, required=True, help="n middle slices per scan"); c.add_argument("--workers", type=int, default=8)
    c.add_argument("--window", default=None, help="HH:MM-HH:MM, e.g. 20:00-07:00"); c.add_argument("--limit", type=int, default=0)
    c.add_argument("--n-exams", type=int, default=None); c.add_argument("--out", required=True)
    c.add_argument("--p", type=float, nargs="+", default=None, help="strengths instead of base3.GRID (use a new --out)")
    c.add_argument("--wait-file", default=None, help="submit nothing while this file exists (GPU job running)")
    c.add_argument("--busy-file", default=None, help="exists while slices are running (the GPU queue waits on it)")
    c.add_argument("--fit", action="store_true", help="submit only if a slice (--est-min) fits before the window closes")
    c.add_argument("--est-min", type=float, default=0.0, help="initial minutes per slice for --fit")
    d = sp.add_parser("ddm2")
    d.add_argument("--run", required=True); d.add_argument("--iter", type=int, required=True)
    d.add_argument("--group", required=True, choices=["val", "test"]); d.add_argument("--central", type=int, default=0)
    d.add_argument("--limit", type=int, default=0, help="smoke tests only"); d.add_argument("--out", required=True)
    d.add_argument("--stage1-iter", type=int, default=0, help="smoke tests only")
    s = sp.add_parser("smoke")
    s.add_argument("--run", default=None, help="a slab checkpoint .pkl"); s.add_argument("--bm4d", action="store_true")
    args = ap.parse_args()
    {"model": model, "classical": classical, "ddm2": ddm2_eval, "smoke": smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
