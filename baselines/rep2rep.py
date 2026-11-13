# -*- coding: utf-8 -*-
"""Rep2Rep / Rep2Rep-Shuffle baselines (Archive/R2R/PREREGISTRATION.md), re-implemented in our framework.

Janjusevic et al., MRM 2026 (doi:10.1002/mrm.70155) and Luo et al., MRM 2026 (doi:10.1002/mrm.70600; full text read
2026-11-12; code github.com/RapidMRI-NYU/Rep2Rep-Shuffle): N2N between disjoint repetition groups, input = mean of one
group, target = mean of the other, MSE, noise-adaptive (the net sees the input noise level sigma / sqrt(group size)),
direct x0 output; inference averages the repetitions, then denoises at sigma / sqrt(a) ("Pre-Avg+Ada").

  --pairing fix     Rep2Rep-Fix: a fixed split, first 3/5 of the repetitions -> input, the rest -> target (paper: 3 + 2
                    of 5; here 6 + 4 of 10)
  --pairing shuf    Rep2Rep-Shuffle as in the paper (Sec. 2.2): per sample, a proper non-empty subset drawn uniformly over
                    all such subsets (the paper counts 30 for 5 repetitions) -> input, the complement -> target
  --pairing shufc   Rep2Rep-Shuffle as in the released code (pairing.make_pair): each repetition labelled input / target /
                    unused uniformly at random, redrawn until both groups are non-empty
  --slab K          2.5D stand-in for their 3D CDLNet (5x5x5 kernels): input = slices z-K..z+K of the same repetition
                    group(s) (clamped at the volume edge) as channels, output = slice z. K = 0: 2D.

Matched to our ASL-SUBJ recipe for a like-for-like comparison: the same U-Net (32/32), Adam 1e-3, batch 8, grad clip
1, 3000 iterations, MSE, per-slice sigma_hat from the spread of the repetitions (they estimate it per input image by wavelet MAD, which
under-reads coloured noise), training
on every slice of datasets 1 + 5, checkpoints every 500 iterations. The level coordinate uses our ladder (L 40,
global min sigma_hat / 3 .. 0.4), so sigma_hat / sqrt(9) is inside its range; nothing is added to the data (no noise
ladder): the only levels seen in training are sigma_hat / sqrt(input group size).

``eval`` scores a run on held-out datasets with the split-half n_eff estimator of ``experiments/_gr_eval.py``
(identical splits, masks, ratio grid and correction): --infer pre ("Pre-Avg+Ada", their method: decode the A-half mean
at sigma_hat / sqrt(a)) or post (denoise each repetition, then average). For K = 0 the checkpoints load with
``_r3_eval.load`` and ``_gr_eval.py --mode sub`` reproduces --infer pre (checked by ``--check``). Refuses to overwrite.

    python baselines/rep2rep.py train --pairing shuf --slab 2 --seed 101 --outdir runs/r2r/SHUF3D_s101
    python baselines/rep2rep.py eval --run runs/r2r/SHUF3D_s101 --iter 3000 --datasets 6 --out runs/r2r/SHUF3D_s101/eval_it3000
"""
import sys, os, time, json, argparse, csv, itertools
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

DIFF = r"C:\Users\zhibo.zhu\OneDrive - UIH Group\Documents\Jupyter\diffusion"
sys.path.insert(0, DIFF); os.chdir(DIFF)
sys.path.insert(0, os.path.join(DIFF, "experiments"))
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets                              # noqa: E402
from _ratio_core import RATIOS, A_SIZES, REGIONS, cmag       # noqa: E402

CFG = dict(L=40, SIGMA_MAX=0.4, LADDER_DIV=3.0, ITERS=3000, BATCH=8, LR=1e-3, GRAD_CLIP=1.0, NET_BASE=32, NET_EMB=32,
           CKPT_EVERY=500, TRAIN_DATASETS=[1, 5])
CHUNK = 64


def neighbours(meta, K):
    """(S, 2K+1) global slice indices of z-K..z+K within the same dataset, clamped at the volume edge."""
    pos = {(d, s): i for i, (d, s) in enumerate(meta)}
    nsl = {}
    for d, s in meta:
        nsl[d] = max(nsl.get(d, 0), s + 1)
    return torch.tensor([[pos[(d, min(max(s + o, 0), nsl[d] - 1))] for o in range(-K, K + 1)] for d, s in meta])


def build(sigma_min, K, device):
    net = UNet(in_ch=2 * (2 * K + 1), out_ch=2, base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"]).to(device)
    return N2N_DSM(L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], backbone=net, param="direct")


def draw(pairing, N, rng):
    """(input repetitions, target repetitions) for one sample."""
    if pairing == "fix":
        k = (3 * N) // 5
        return list(range(k)), list(range(k, N))
    while True:
        lab = rng.integers(2 if pairing == "shuf" else 3, size=N)
        A, B = [int(i) for i in np.flatnonzero(lab == 0)], [int(i) for i in np.flatnonzero(lab == 1)]
        if A and B and (pairing == "shufc" or len(A) + len(B) == N):
            return A, B


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RUN = os.path.join(args.outdir, "foldall")
    assert not os.path.exists(os.path.join(RUN, "train.csv")), "refusing to overwrite " + RUN
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        open(os.path.join(RUN, "train.log"), "a", encoding="utf-8").write(line + "\n")

    CFG["ITERS"] = args.iters
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    aug = getattr(args, "aug", False)
    rng_aug = np.random.default_rng(args.seed)      # separate stream: the default path draws exactly as before
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    S, N = x.shape[:2]
    nb = neighbours(meta, args.slab)
    sigma_min = float(sig.min()) / CFG["LADDER_DIV"]
    model = build(sigma_min, args.slab, device)
    opt = torch.optim.Adam(model.net.parameters(), lr=CFG["LR"])
    xd, sd = x.to(device), sig.to(device)
    ckpt_cfg = dict(net_type="N2N_DSM", noise_label="total", objective="rep2rep", pairing=args.pairing, slab=args.slab,
                    ch=2, in_ch=2 * (2 * args.slab + 1), N=N, L=CFG["L"], sigma_min=sigma_min,
                    sigma_max=CFG["SIGMA_MAX"], base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"], loss="mse",
                    param="direct", blind=False, seed=args.seed, datasets=CFG["TRAIN_DATASETS"], fold=-1, held_out=[])
    if aug:
        ckpt_cfg["aug"] = True
    json.dump(dict(cfg=CFG, ckpt_cfg=ckpt_cfg, held_out=[], train_slices=sorted({s for _, s in meta}),
                   datasets=CFG["TRAIN_DATASETS"], iters=CFG["ITERS"], train_units=[list(m) for m in meta]),
              open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log(f"R2R pairing={args.pairing} slab={args.slab} seed={args.seed} datasets={CFG['TRAIN_DATASETS']} "
        f"slices={S} N={N} ladder {sigma_min:.4f}..{CFG['SIGMA_MAX']} device={device}")
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "train_loss_avg50", "sec"])
    recent, t0 = [], time.time()
    for it in range(1, CFG["ITERS"] + 1):
        idx = rng.integers(S, size=CFG["BATCH"])
        inp, tgt, sg = [], [], []
        for i in idx:
            A, B = draw(args.pairing, N, rng)
            if aug:                                   # AUGFAIR: the LEVER AUG transform (one dihedral per slab)
                v = xd[nb[i]]
                v = torch.rot90(v, int(rng_aug.integers(4)), dims=(-2, -1))
                v = torch.flip(v, dims=(-1,)) if bool(rng_aug.integers(2)) else v
                inp.append(v[:, A].mean(1).reshape(-1, *x.shape[-2:]))
                tgt.append(v[args.slab, B].mean(0))
            else:
                inp.append(xd[nb[i]][:, A].mean(1).reshape(-1, *x.shape[-2:]))   # (2(2K+1), H, W)
                tgt.append(xd[i, B].mean(0))
            sg.append(sd[i] / np.sqrt(len(A)))
        inp, tgt, sg = torch.stack(inp), torch.stack(tgt), torch.stack(sg)
        opt.zero_grad()
        loss = ((model._x0(inp, sg) - tgt) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), CFG["GRAD_CLIP"])
        opt.step()
        recent = (recent + [loss.item()])[-50:]
        if it % 50 == 0:
            with open(os.path.join(RUN, "train.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, float(np.mean(recent)), time.time() - t0])
        if it % CFG["CKPT_EVERY"] == 0 or it == CFG["ITERS"]:
            log(f"iter {it:>5} train={np.mean(recent):.6f}")
            torch.save({"state_dict": model.net.state_dict(), "cfg": ckpt_cfg, "train_iters": it},
                       os.path.join(RUN, "ckpt", f"mse_{it:06d}.pkl"))
    log(f"DONE: {CFG['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


def load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    c = blob["cfg"]
    m = build(c["sigma_min"], c["slab"], device)
    m.net.load_state_dict(blob["state_dict"]); m.net.eval()
    return m, c


def score_slice(model, ens_nb, sg, device, infer):
    """{(a, region): {r: n_eff}}; ens_nb (2K+1, N, 2, H, W), centre slice at K. Estimator of _gr_eval.score_slice."""
    K = (ens_nb.shape[0] - 1) // 2
    nbs = ens_nb.double().cpu().numpy()
    ens = nbs[K]
    N, _, H, W = ens.shape
    mean10 = ens.mean(0)
    vpix = ((((ens - mean10) ** 2).sum(0)) / (N - 1)).mean(0)
    smooth = gaussian_filter(cmag(mean10), 3.0)
    masks = {"signal": smooth > np.median(smooth), "all": np.ones((H, W), bool)}
    s2 = {r: float(vpix[v].mean()) for r, v in masks.items()}

    def dec(ynb, s):                              # ynb (2K+1, B, 2, H, W) -> (B, 2, H, W)
        B = ynb.shape[1]
        y = torch.from_numpy(np.ascontiguousarray(np.moveaxis(ynb, 0, 1).reshape(B, -1, H, W))).to(ens_nb.dtype)
        out = []
        with torch.no_grad():
            for i in range(0, B, CHUNK):
                yt = y[i:i + CHUNK].to(device)
                out.append(model._x0(yt, torch.full((yt.shape[0],), s, dtype=yt.dtype, device=device)).double().cpu().numpy())
        return np.concatenate(out)

    x0_rep = dec(nbs, sg) if infer == "post" else None
    res = {}
    for a in A_SIZES:
        combos = list(itertools.combinations(range(N), a))
        WA = np.zeros((len(combos), N)); WB = np.zeros((len(combos), N))
        for i, c in enumerate(combos):
            WA[i, list(c)] = 1.0 / a
            WB[i, [j for j in range(N) if j not in c]] = 1.0 / (N - a)
        ref = (WB @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
        van = (WA @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
        if infer == "post":
            x0a = (WA @ x0_rep.reshape(N, -1)).reshape(-1, 2, H, W)
        else:
            vnb = np.stack([(WA @ nbs[k].reshape(N, -1)).reshape(-1, 2, H, W) for k in range(2 * K + 1)])
            x0a = dec(vnb, sg / np.sqrt(a))
        for rg in masks:
            res[(a, rg)] = {}
        for r in RATIOS:
            e = x0a + r * (van - x0a)
            d2 = ((e - ref) ** 2).mean(1)
            for rg, v in masks.items():
                mse = float((d2[:, v].mean(1) - s2[rg] / (N - a)).mean())
                res[(a, rg)][r] = s2[rg] / mse if mse > 0 else float("inf")
        for rg in REGIONS:
            assert np.isclose(res[(a, rg)][1.0], a, rtol=1e-6), ("r=1 must equal a", a, rg)
    return res


def evaluate(args):
    from _data import cv_folds
    assert not os.path.exists(os.path.join(args.out, "neff.csv")), "refusing to overwrite " + args.out
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    assert not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    model, c = load(os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = load_datasets(args.datasets)
    nb = neighbours(meta, c["slab"])
    folds = cv_folds()
    rows = []
    for i, (d, s) in enumerate(meta):
        res = score_slice(model, x[nb[i]].to(device), float(sig[i]), device, args.infer)
        for (a, rg), v in res.items():
            rows.append(dict(dataset=d, slice=s, fold=folds[s], sigma_hat=float(sig[i]), a=a, region=rg,
                             **{f"neff_r{r:.4f}": v[r] for r in RATIOS}))
    if args.check:                                # same-model rows from _gr_eval.py --mode sub (K = 0 only)
        ref = {(int(r["dataset"]), int(r["slice"]), int(r["a"]), r["region"]): r
               for r in csv.DictReader(open(args.check, encoding="utf-8"))}
        worst = max(abs(r[k] / float(ref[(r["dataset"], r["slice"], r["a"], r["region"])][k]) - 1)
                    for r in rows for k in r if k.startswith("neff_r"))
        print(f"check vs {args.check}: worst relative difference {worst:.2e}")
        assert worst < 1e-6, "does not reproduce _gr_eval.py"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "neff.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(run=args.run, iter=args.iter, infer=args.infer, datasets=args.datasets),
              open(os.path.join(args.out, "eval_config.json"), "w"), indent=2)
    print("wrote", args.out, len(rows), "rows")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--pairing", required=True, choices=["fix", "shuf", "shufc"])
    t.add_argument("--slab", type=int, default=0)
    t.add_argument("--seed", type=int, default=101)
    t.add_argument("--outdir", required=True)
    t.add_argument("--iters", type=int, default=CFG["ITERS"], help="smoke tests only")
    t.add_argument("--aug", action="store_true", help="AUGFAIR: random in-plane dihedral transform, as LEVER AUG")
    e = sp.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--iter", type=int, required=True)
    e.add_argument("--datasets", type=int, nargs="+", required=True)
    e.add_argument("--infer", default="pre", choices=["pre", "post"])
    e.add_argument("--out", required=True)
    e.add_argument("--check", default=None)
    args = ap.parse_args()
    (train if args.cmd == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
