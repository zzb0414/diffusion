# -*- coding: utf-8 -*-
"""DDM2 as published (Xiang et al., ICLR 2023), faithful version: official stage I, II, III, sampler, networks and
budgets. Written from the paper and by reading github.com/StanfordMIMI/DDM2 (no licence: read only, nothing copied);
`verify` checks it numerically against the official modules of a local clone. The networks are SR3's U-Net
(third_party/sr3, Apache-2.0), which DDM2's own network equals in the configuration DDM2 uses (version v1).

Why (review 2026-11-25, docs/HANDOFF_AUTONOMOUS_2026-11-24_to_12-01.md): ddm2_off.py kept a blind single-image stage I
that keeps ~26% of the repetition's own noise; the official stage III, which regresses onto the noisy repetition,
then learns to copy that noise back (n_eff falls with training). The official stage I predicts a volume from its
neighbours and carries none of its own noise.

Two stage-I variants, everything else identical:
  nb  official: repetition j predicted from its two neighbours j - 1, j + 1 (cyclic), as official
      data/mri_dataset.py (padding 3 -> padding // 2 = 1 neighbour each side; X = held-out volume, condition = the
      neighbours). Training: neighbours over all N repetitions of a training slice. Evaluation: neighbours taken
      cyclically within the input half only (never the reference half); runs at a >= 3, scored at the full depth
      (PRO1 a = 11, ASL a = 9).
  bs  [our adaptation, scored at a = 1 only]: single-image blind-spot stage I with the property the official stage I
      has by construction (output independent of the image's own noise). The noise is spatially correlated
      (lag-1 correlation 0.09-0.18), so a 5 x 5 block around each predicted pixel is replaced by the mean of the
      ring at distance 3 around the block centre (zero-padded); grid spacing 6; loss on block centres only; inference
      assembles 36 phases. Stage III uses the stage-I output precomputed on the unflipped image and flipped with it
      (on-the-fly blind-spot inference would cost 36 forward passes per step).

Settings (official config/hardi_150.json, model_stage1.py, diffusion.py), [ours] where adapted:
  data        per-repetition complex image / c, c = max |X| of that repetition over the scan ([ours]: complex, scale
              only; official: magnitude min-max to [-1, 1]); random vertical and horizontal flips, p = 0.5 each, the
              same for X and its condition
  networks    SR3 U-Net, inner 32, channel mults 1 2 4 8 8, 2 res blocks, GroupNorm 32, dropout 0; attention at 1/8
              of the image size (official: 16 at 128; [ours] 12 at 96, 10 at 80) and in the middle block.
              Stage I: no noise-level embedding, in = 2 neighbours x 2 (re, im) = 4 (nb) or 2 (bs), out 2.
              Stage III: noise-level embedding, in 2, out 2 (official: 1 / 1, magnitude)
  stage I     10,000 iterations, batch 32, Adam 1e-4, CosineAnnealingLR(T_max = 100,000, eta_min = 1e-6) stepped per
              iteration (official: T_max is the stage-III n_iter, so the rate barely decays), MSE
  stage II    ddm2_off.match (verified equal to match_state.py), on the unflipped stage-I output
  stage III   100,000 iterations, batch 32, Adam 1e-4, no clipping, no EMA; ddm2_off.train_input (verified equal to
              the official p_losses); nb: stage I applied on the fly to the (flipped) condition, as official
  sampling    ddm2_off.sample (verified equal to p_sample_loop) from the matched state, final checkpoints
  estimate    input half A of size a: per repetition j in A one sample; the A-half estimate is their mean, as for
              every DDM2 result; dial and scoring as base3.score

    python -I baselines/ddm2_faithful.py verify --official %TEMP%/ddm2_official
    python baselines/ddm2_faithful.py stage1 --variant nb --datasets <ids> --outdir runs/pro1/DDM2F_nb_s101
    python baselines/ddm2_faithful.py stage3 --variant nb --datasets <ids> --outdir runs/pro1/DDM2F_nb_s101
    python baselines/ddm2_faithful.py pro1 --run runs/pro1/DDM2F_nb_s101 --a 11 --group val --every 3 --out runs/pro1/scores/val/DDM2F_nb_s101_a11
    python baselines/ddm2_faithful.py asl  --run runs/base3/DDM2F_nb_s101 --a 9 --datasets 6 8 --out runs/base3/DDM2F_nb_s101/eval_a9
    python baselines/ddm2_faithful.py leak --run runs/pro1/DDM2F_nb_s101 --a 11
"""
import os, sys, time, json, argparse, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "experiments"))
sys.path.insert(0, os.path.join(REPO, "third_party"))
import torch                                                 # noqa: E402
import torch.nn as nn                                        # noqa: E402
import torch.nn.functional as F                              # noqa: E402
from scipy.ndimage import gaussian_filter                    # noqa: E402
from sr3.unet import UNet as SR3UNet                         # noqa: E402
import ddm2_off as D                                         # noqa: E402

NET = dict(inner_channel=32, norm_groups=32, channel_mults=(1, 2, 4, 8, 8), res_blocks=2, dropout=0.0)
S1 = dict(ITERS=10000, BATCH=32, LR=1e-4, COS_TMAX=100000, ETA_MIN=1e-6, CKPT_EVERY=2000)
S3 = dict(ITERS=100000, BATCH=32, LR=1e-4, CKPT_EVERY=10000)
BS = dict(R=2, SP=6)
DATA = dict(CH=2, SIZE=0)   # channels (2 = complex re/im) and nominal network size (0 = image height); HARDI150 sets
                            # CH = 1 (magnitude) and SIZE = 128 (official image_size: attention at 16 -> 4th level)
DATA_DEFAULT = dict(DATA)
HARDI = os.environ.get("DDM2_HARDI", os.path.join(os.environ.get("TEMP", "."), "ddm2_data", "stanford_hardi", "HARDI150.nii.gz"))
MICRO = 2                      # gradient accumulation (equal halves; GroupNorm is per sample: same gradient)


# ---------------------------------------------------------------- networks
def sr3(in_ch, out_ch, size, emb):
    return SR3UNet(in_channel=in_ch, out_channel=out_ch, attn_res=(size // 8,), with_noise_level_emb=emb,
                   image_size=size, **NET)


class Stage3Net(nn.Module):
    """x0 network of stage III; levels passed as (b, 1), as the official diffusion.py does."""
    def __init__(self, size):
        super().__init__()
        self.u = sr3(DATA["CH"], DATA["CH"], size, True)

    def forward(self, x, lev):
        return self.u(x, lev.reshape(-1, 1))


class Stage1Net(nn.Module):
    def __init__(self, variant, size):
        super().__init__()
        self.variant = variant
        self.u = sr3(2 * DATA["CH"] if variant == "nb" else DATA["CH"], DATA["CH"], size, False)

    def forward(self, x):
        return self.u(x, None)


# ---------------------------------------------------------------- stage-I inputs
def nb_cond(Xs, order):
    """Xs (N, 2, H, W); order: the repetitions of the input set (sorted). Condition of each j in order: its cyclic
    neighbours within `order`, (previous, next) -> (len(order), 4, H, W)."""
    o = torch.as_tensor(order)
    k = len(o)
    prev, nxt = o[(torch.arange(k) - 1) % k], o[(torch.arange(k) + 1) % k]
    return torch.cat([Xs[prev], Xs[nxt]], 1)


def bs_input(X, py, px):
    """X (B, 2, H, W); py, px (B,) grid phases. Returns the masked input and the centre mask (B, 1, H, W)."""
    R, SP = BS["R"], BS["SP"]
    B, _, H, W = X.shape
    yy = torch.arange(H, device=X.device).view(1, H, 1); xx = torch.arange(W, device=X.device).view(1, 1, W)
    cen = (((yy - py.view(-1, 1, 1)) % SP == 0) & ((xx - px.view(-1, 1, 1)) % SP == 0)).unsqueeze(1).float()
    k1, k2 = 2 * R + 1, 2 * R + 3
    rk = torch.ones(1, 1, k2, k2, device=X.device); rk[..., 1:-1, 1:-1] = 0         # ring kernel (no cancellation)
    tot = F.conv2d(F.pad(X, (R + 1,) * 4).reshape(-1, 1, H + k2 - 1, W + k2 - 1), rk).reshape(B, 2, H, W)
    cnt = F.conv2d(F.pad(torch.ones_like(X[:1, :1]), (R + 1,) * 4), rk)
    ring = tot / cnt.clamp_min(1)                                  # mean of the ring at distance R + 1 (valid pixels)
    box = torch.ones(1, 1, k1, k1, device=X.device)
    spread = F.conv2d((ring * cen).reshape(-1, 1, H, W), box, padding=R).reshape(B, 2, H, W)
    block = F.conv2d(cen, box, padding=R) > 0
    return torch.where(block, spread, X), cen


@torch.no_grad()
def stage1_apply(n1, Xs, order):
    """Stage-I outputs of the repetitions in `order` (nb: from their neighbours within `order`; bs: each alone)."""
    if n1.variant == "nb":
        cond = nb_cond(Xs, order)
        return torch.cat([n1(cond[k:k + 16]) for k in range(0, cond.shape[0], 16)])   # chunked (per-sample network)
    X = Xs[list(order)]
    out = torch.zeros_like(X)
    B = X.shape[0]
    for py in range(BS["SP"]):
        for px in range(BS["SP"]):
            inp, cen = bs_input(X, torch.full((B,), py, device=X.device), torch.full((B,), px, device=X.device))
            out = out + n1(inp) * cen
    return out


# ---------------------------------------------------------------- data
def load_hardi():
    """Stanford HARDI150 as the official data/mri_dataset.py: each of the 160 volumes / its max over the volume,
    volumes 10..159 (b = 2000), x 2 - 1; images (81, 106) per axial slice. Returns (S, N, 1, H, W)."""
    import nibabel as nib
    raw = np.asarray(nib.load(HARDI).dataobj).astype(np.float32)
    raw = raw / np.max(raw, axis=(0, 1, 2), keepdims=True)
    raw = raw[..., 10:160] * 2 - 1
    Xn = torch.from_numpy(np.ascontiguousarray(raw.transpose(2, 3, 0, 1)))[:, :, None]
    meta = [("hardi150", s) for s in range(Xn.shape[0])]
    return Xn, torch.ones(Xn.shape[:2]), meta, torch.ones(Xn.shape[0])


def load(datasets, dev):
    if [str(d) for d in datasets] == ["hardi150"]:
        DATA.update(CH=1, SIZE=128)
        return load_hardi()
    DATA.clear(); DATA.update(DATA_DEFAULT)
    from _data import load_datasets
    x, meta, sig = load_datasets(datasets)
    c = D.norm_consts(x, meta)
    Xn = x.float() / c.view(*c.shape, 1, 1, 1)
    return Xn, c, meta, sig


def flips(rng, B):
    return torch.from_numpy(rng.random(B) < 0.5), torch.from_numpy(rng.random(B) < 0.5)


def apply_flips(Z, vf, hf):
    Z = torch.where(vf.view(-1, 1, 1, 1).to(Z.device), Z.flip(-2), Z)
    return torch.where(hf.view(-1, 1, 1, 1).to(Z.device), Z.flip(-1), Z)


def logger(RUN):
    def log(m):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
        print(line, flush=True)
        open(os.path.join(RUN, "train.log"), "a", encoding="utf-8").write(line + "\n")
    return log


# ---------------------------------------------------------------- stage I
def stage1(args):
    dev = "cuda"
    RUN = os.path.join(args.outdir, "stage1")
    final = os.path.join(RUN, "ckpt", f"s1_{S1['ITERS']:06d}.pkl")
    assert not os.path.exists(final), "done already: " + final
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    Xn, c, meta, sig = load(args.datasets, dev)
    S_, N, _, H, W = Xn.shape
    net = Stage1Net(args.variant, DATA["SIZE"] or H).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=S1["LR"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, S1["COS_TMAX"], eta_min=S1["ETA_MIN"])
    cfg = dict(variant=args.variant, size=DATA["SIZE"] or H, N=N, datasets=[str(d) for d in args.datasets], seed=args.seed, S1=S1,
               NET=NET, BS=BS, DATA=dict(DATA))
    json.dump(cfg, open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log = logger(RUN)
    log(f"stage I {args.variant}: data {tuple(Xn.shape)}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    recent, t0 = [], time.time()
    for it in range(1, S1["ITERS"] + 1):
        s = torch.from_numpy(rng.integers(0, S_, S1["BATCH"])); j = torch.from_numpy(rng.integers(0, N, S1["BATCH"]))
        vf, hf = flips(rng, S1["BATCH"])
        X = apply_flips(Xn[s, j].to(dev), vf, hf)
        if args.variant == "nb":
            inp = apply_flips(torch.cat([Xn[s, (j - 1) % N], Xn[s, (j + 1) % N]], 1).to(dev), vf, hf)
            cen = None
        else:
            inp, cen = bs_input(X, torch.from_numpy(rng.integers(0, BS["SP"], S1["BATCH"])).to(dev),
                                torch.from_numpy(rng.integers(0, BS["SP"], S1["BATCH"])).to(dev))
        opt.zero_grad(); tot = 0.0
        for k in range(MICRO):
            sl = slice(k * S1["BATCH"] // MICRO, (k + 1) * S1["BATCH"] // MICRO)
            out = net(inp[sl])
            if cen is None:
                l = F.mse_loss(out, X[sl])
            else:
                l = (((out - X[sl]) ** 2) * cen[sl]).sum() / (cen[sl].sum() * 2)
            (l / MICRO).backward(); tot += l.item() / MICRO
        opt.step(); sch.step()
        recent = (recent + [tot])[-200:]
        if it % 500 == 0:
            log(f"stage1 iter {it} loss={np.mean(recent):.6g} lr={sch.get_last_lr()[0]:.3g} ({(time.time() - t0) / 60:.1f} min)")
        if it % S1["CKPT_EVERY"] == 0 or it == S1["ITERS"]:
            torch.save({"state_dict": net.state_dict(), "cfg": cfg, "iters": it}, os.path.join(RUN, "ckpt", f"s1_{it:06d}.pkl"))
    log(f"DONE stage1: {S1['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


def load_stage1(run, dev):
    blob = torch.load(os.path.join(run, "stage1", "ckpt", f"s1_{S1['ITERS']:06d}.pkl"), map_location=dev, weights_only=False)
    DATA.clear(); DATA.update(blob["cfg"].get("DATA", DATA_DEFAULT))   # channels / size of this run
    n1 = Stage1Net(blob["cfg"]["variant"], blob["cfg"]["size"]).to(dev)
    n1.load_state_dict(blob["state_dict"]); n1.eval()
    BS.update(blob["cfg"].get("BS", {}))                           # blind-spot geometry of this run (Amendment 10)
    return n1, blob["cfg"]


# ---------------------------------------------------------------- stage II + III
def stage3(args):
    dev = "cuda"
    RUN = os.path.join(args.outdir, "stage3")
    final = os.path.join(RUN, "ckpt", f"s3_{S3['ITERS']:06d}.pkl")
    assert not os.path.exists(final), "done already: " + final
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    n1, c1 = load_stage1(args.outdir, dev)
    assert c1["variant"] == args.variant and c1["datasets"] == [str(d) for d in args.datasets], "stage I mismatch"
    Xn, c, meta, sig = load(args.datasets, dev)
    S_, N, _, H, W = Xn.shape
    log = logger(RUN)
    # stage I on every training image (unflipped) and stage II
    yn = torch.empty_like(Xn); tms = torch.empty(S_, N, dtype=torch.long)
    allr = list(range(N))
    for i in range(S_):
        Xi = Xn[i].to(dev)
        yn[i] = stage1_apply(n1, Xi, allr).cpu()
        tms[i] = D.match(Xn[i], yn[i])
    n0 = int((tms == 0).sum()); tms.clamp_(min=1)
    q = np.percentile(tms.numpy(), [0, 5, 50, 95, 100]).tolist()
    net = Stage3Net(DATA["SIZE"] or H).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=S3["LR"])
    cfg = dict(variant=args.variant, size=DATA["SIZE"] or H, N=N, DATA=dict(DATA), datasets=[str(d) for d in args.datasets], seed=args.seed, S3=S3, NET=NET,
               stage1=c1, matched_state_quantiles=q, matched_state_zero_clamped=n0)
    json.dump(cfg, open(os.path.join(RUN, "config.json"), "w"), indent=2)
    start = 0
    ck = sorted(f for f in os.listdir(os.path.join(RUN, "ckpt")) if f.startswith("s3_"))
    if ck:                                                          # resume after an interruption (logged)
        blob = torch.load(os.path.join(RUN, "ckpt", ck[-1]), map_location=dev, weights_only=False)
        net.load_state_dict(blob["state_dict"]); opt.load_state_dict(blob["opt"]); start = blob["iters"]
        rng = np.random.default_rng(args.seed + start); torch.manual_seed(args.seed + start)
        log(f"RESUME from {ck[-1]}")
    log(f"stage III {args.variant}: data {tuple(Xn.shape)}; matched t quantiles 0/5/50/95/100 % = {q}; t = 0 clamped: {n0}; "
        f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    recent, t0 = [], time.time()
    for it in range(start + 1, S3["ITERS"] + 1):
        s = torch.from_numpy(rng.integers(0, S_, S3["BATCH"])); j = torch.from_numpy(rng.integers(0, N, S3["BATCH"]))
        vf, hf = flips(rng, S3["BATCH"])
        X = apply_flips(Xn[s, j].to(dev), vf, hf)
        if args.variant == "nb":                                    # official: stage I on the fly on the condition
            with torch.no_grad():
                yb = n1(apply_flips(torch.cat([Xn[s, (j - 1) % N], Xn[s, (j + 1) % N]], 1).to(dev), vf, hf))
        else:
            yb = apply_flips(yn[s, j].to(dev), vf, hf)
        tm = tms[s, j]
        t = int(rng.integers(1, D.T + 1))
        u = torch.from_numpy(rng.uniform(D.S["sap"][t], D.S["sap"][t - 1], size=S3["BATCH"])).float().to(dev)
        perm = torch.randperm(H * W, device=dev)
        xi = D.train_input(X, yb, tm, u, perm)
        opt.zero_grad(); tot = 0.0
        for k in range(MICRO):
            sl = slice(k * S3["BATCH"] // MICRO, (k + 1) * S3["BATCH"] // MICRO)
            l = F.mse_loss(net(xi[sl], u[sl]), X[sl])
            (l / MICRO).backward(); tot += l.item() / MICRO
        opt.step()
        recent = (recent + [tot])[-200:]
        if it % 1000 == 0:
            log(f"stage3 iter {it} loss={np.mean(recent):.6g} ({(time.time() - t0) / 60:.1f} min)")
        if it % S3["CKPT_EVERY"] == 0 or it == S3["ITERS"]:
            torch.save({"state_dict": net.state_dict(), "opt": opt.state_dict(), "cfg": cfg, "iters": it},
                       os.path.join(RUN, "ckpt", f"s3_{it:06d}.pkl"))
    log(f"DONE stage3: {S3['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


def load_stage3(run, dev, it=None):
    it = it or S3["ITERS"]
    blob = torch.load(os.path.join(run, "stage3", "ckpt", f"s3_{it:06d}.pkl"), map_location=dev, weights_only=False)
    DATA.clear(); DATA.update(blob["cfg"].get("DATA", DATA_DEFAULT))
    net = Stage3Net(blob["cfg"]["size"]).to(dev)
    net.load_state_dict(blob["state_dict"]); net.eval()
    return net, blob["cfg"]


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def estimates(n1, n3, xs, c, combos, g, dev):
    """xs (N, 2, H, W) raw slice, c (N,) normalisers, combos: input halves. Returns the A-half estimates
    (len(combos), 2, H, W) float64 and the per-image matched states. One sample per (repetition, matched state),
    shared by every input half in which that repetition has that state."""
    Xn = (xs.float() / c.view(-1, 1, 1, 1)).to(dev)
    tm_of, want = [], {}
    for cb in combos:
        cb = sorted(cb)
        yb = stage1_apply(n1, Xn, cb)
        tm = D.match(Xn[cb], yb).clamp_min(1).cpu().tolist()
        tm_of.append(list(zip(cb, tm)))
        for p in tm_of[-1]:
            want.setdefault(p, None)
    keys = sorted(want)
    js = [k[0] for k in keys]
    out = D.sample(n3, Xn[js].clone(), torch.tensor([k[1] for k in keys], device=dev), generator=g)
    out = (out * c[js].view(-1, 1, 1, 1).to(dev)).double().cpu().numpy()
    idx = {k: n for n, k in enumerate(keys)}
    est = np.stack([np.mean([out[idx[p]] for p in pairs], 0) for pairs in tm_of])
    return est, [t for pairs in tm_of for _, t in pairs]


def score(est, ens, combos, a):
    """{(a, region): {r: n_eff}}, base3.score arithmetic with the A-half estimates given."""
    from _ratio_core import RATIOS, cmag
    N, _, H, W = ens.shape
    m = ens.mean(0)
    vpix = ((((ens - m) ** 2).sum(0)) / (N - 1)).mean(0)
    sm = gaussian_filter(cmag(m), 3.0)
    masks = {"signal": sm > np.median(sm), "all": np.ones((H, W), bool)}
    s2 = {r: float(vpix[v].mean()) for r, v in masks.items()}
    WA = np.zeros((len(combos), N)); WB = np.zeros((len(combos), N))
    for i, cb in enumerate(combos):
        WA[i, list(cb)] = 1.0 / a
        WB[i, [j for j in range(N) if j not in cb]] = 1.0 / (N - a)
    ref = (WB @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
    van = (WA @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
    res = {(a, rg): {} for rg in masks}
    for r in RATIOS:
        e = est + r * (van - est)
        d2 = ((e - ref) ** 2).mean(1)
        for rg, v in masks.items():
            mse = float((d2[:, v].mean(1) - s2[rg] / (N - a)).mean())
            res[(a, rg)][r] = s2[rg] / mse if mse > 0 else float("inf")
    return res


def check_a(variant, a):
    assert (variant == "nb" and a >= 3) or (variant == "bs" and a == 1), (variant, a)


def pro1_eval(args):
    sys.path.insert(0, os.path.join(REPO, "prostate"))
    import pro1, base3
    from _data import prostate_ids
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n1, c1 = load_stage1(args.run, dev); n3, c3 = load_stage3(args.run, dev)
    check_a(c1["variant"], args.a)
    test_exams = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in c3["datasets"]} & test_exams, "evaluation exam in training"
    x, meta, sig = pro1.load(args.group)
    xt = torch.from_numpy(x)
    c = D.norm_consts(xt, meta)
    combos = base3.subset(pro1.N)[args.a]
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = pro1.selected(meta, 0)
    if args.every > 1:
        idx = [i for i in idx if meta[i][1] % args.every == 0]
    idx = idx[:args.limit or None]
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(pro1.part_path(args.out, i)):
            d, s = meta[i]
            g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s)
            est, _ = estimates(n1, n3, xt[i], c[i], combos, g, dev)
            pro1.save_part(args.out, i, pro1.rows_of(score(est, x[i], combos, args.a), d, s, float(sig[i])))
        rows += json.load(open(pro1.part_path(args.out, i)))
        if n % 50 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    pro1.write(args.out, rows, dict(run=args.run, a=args.a, group=args.group, every=args.every, variant=c1["variant"],
                                    inference="ddm2_faithful: official stage I/II/III and sampler, final checkpoints"))
    print("wrote", args.out, len(rows), "rows")


def asl_eval(args):
    import base3 as B3
    from _data import load_datasets, cv_folds
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n1, c1 = load_stage1(args.run, dev); n3, c3 = load_stage3(args.run, dev)
    check_a(c1["variant"], args.a)
    assert not {str(d) for d in args.datasets} & set(c3["datasets"]), "test data used in training"
    assert not os.path.exists(os.path.join(args.out, "neff.csv")), "refusing to overwrite " + args.out
    x, meta, sig = load_datasets(args.datasets)
    c = D.norm_consts(x, meta)
    folds, combos = cv_folds(), B3.subset()[args.a]
    rows = []
    for i, (d, s) in enumerate(meta[:args.limit or None]):
        g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * d + s)
        est, _ = estimates(n1, n3, x[i], c[i], combos, g, dev)
        rows += B3.rows_of(score(est, x[i].double().numpy(), combos, args.a), d, s, folds[s], float(sig[i]))
    B3.write(args.out, rows, dict(run=args.run, a=args.a, datasets=args.datasets, variant=c1["variant"],
                                  inference="ddm2_faithful: official stage I/II/III and sampler, final checkpoints"))
    print("wrote", args.out)


# ---------------------------------------------------------------- noise-leak check (validation)
def leak(args):
    """Share k of a repetition's own noise kept in the stage-I output and in the final per-repetition sample
    (slope of (out_j - ref_j) on (X_j - ref_j), ref_j = mean of the other N - 1; see ddm2_leak_check.py).
    Official stage I: k = 0 by construction. Acceptance for bs: |k| <= 0.05 on stage I."""
    sys.path.insert(0, os.path.join(REPO, "prostate"))
    import base3
    from _data import load_datasets, prostate_ids
    from ddm2_review_figs import masks_s2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n1, c1 = load_stage1(args.run, dev)
    n3 = None if args.stage1_only else load_stage3(args.run, dev, args.iter)[0]
    check_a(c1["variant"], args.a)
    ids = prostate_ids("val", "x", 2) if str(c1["datasets"][0]).startswith("P") else [1]   # ASL: a training dataset (no validation set; test untouched)
    x, meta, sig = load_datasets(ids)
    c = D.norm_consts(x, meta)
    N = x.shape[1]
    K = {"stage I": []} if n3 is None else {"stage I": [], "sample": []}
    for i in range(0, len(meta), max(1, len(meta) // args.slices)):
        ens = x[i].double().numpy(); mask, _ = masks_s2(ens)
        ref = (ens.sum(0)[None] - ens) / (N - 1)
        Xn = (x[i].float() / c[i].view(-1, 1, 1, 1)).to(dev)
        for j in range(N):                                         # input half: j and its a - 1 cyclic successors
            cb = sorted((j + q) % N for q in range(args.a))
            yb = stage1_apply(n1, Xn, cb)[cb.index(j)]
            outs = [("stage I", yb)]
            if n3 is not None:
                tm = D.match(Xn[j:j + 1], yb[None]).clamp_min(1)
                outs.append(("sample", D.sample(n3, Xn[j:j + 1].clone(), tm, generator=torch.Generator(device=dev).manual_seed(j))[0]))
            for k, o in outs:
                o = o.double().cpu().numpy() * float(c[i][j])
                aa, bb = (ens[j] - ref[j])[:, mask].ravel(), (o - ref[j])[:, mask].ravel()
                K[k].append(float((aa * bb).sum() / (aa * aa).sum()) * N / (N - 1) - 1.0 / (N - 1))
    out = {k: dict(median=float(np.median(v)), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)), n=len(v)) for k, v in K.items()}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(args.run, f"leak_a{args.a}" + ("_stage1" if n3 is None else "") + ".json"), "w"), indent=1)


# ---------------------------------------------------------------- verification against the official code
def verify(args):
    sys.path.insert(0, args.official)
    torch.set_default_dtype(torch.float32)
    from model.mri_modules.unet import UNet as OffUNet
    from model.mri_modules.diffusion import GaussianDiffusion
    import types
    cur = types.ModuleType("curses"); cur.raw = None                # the official file imports curses.raw (unused;
    sys.modules.setdefault("curses", cur)                            # _curses does not exist on Windows)
    from data.mri_dataset import MRIDataset
    ok = []
    # 1. network: vendored SR3 (+ 2 marked changes) == DDM2's UNet (version v1), both stages, weights copied by order
    for name, size, inc, emb in (("stage I nb", 96, 4, False), ("stage I bs", 80, 2, False), ("stage III", 96, 2, True)):
        torch.manual_seed(0)
        mine = sr3(inc, 2, size, emb)
        off = OffUNet(in_channel=inc, out_channel=2, norm_groups=32, inner_channel=32, channel_mults=(1, 2, 4, 8, 8),
                      attn_res=(size // 8,), res_blocks=2, dropout=0.0, image_size=size, version="v1", with_noise_level_emb=emb)
        sm, so = mine.state_dict(), off.state_dict()
        assert len(sm) == len(so) and all(sm[a].shape == so[b].shape for a, b in zip(sm, so)), name
        off.load_state_dict({b: sm[a] for a, b in zip(sm, so)})
        mine.eval(); off.eval()
        xx = torch.randn(3, inc, size, size); lev = torch.rand(3, 1)
        with torch.no_grad():
            d = float((mine(xx, lev if emb else None) - off(xx, lev if emb else None)).abs().max())
        assert d < 1e-5, (name, d)
        nat = sum(type(m).__name__ == "SelfAttention" for m in mine.modules())
        ok.append(f"{name}: vendored SR3 == official DDM2 UNet v1 (max |diff| {d:.1e}; {sum(p.numel() for p in mine.parameters()) / 1e6:.2f} M "
                  f"parameters; attention blocks {nat})")
    # 2. stage-I condition: official MRIDataset slicing (padding 3, phase test, no flips) vs nb_cond
    N, H = 7, 8
    raw = np.random.default_rng(1).random((H, H, 3, N)).astype(np.float32)
    ds = MRIDataset.__new__(MRIDataset)
    ds.padding, ds.in_channel, ds.phase, ds.matched_state = 3 // 2, 1, "test", None
    ds.data_size_before_padding = raw.shape
    ds.raw_data = np.pad(raw, ((0, 0), (0, 0), (0, 0), (ds.padding, ds.padding)), mode="wrap")
    ds.transforms = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
    Xs = torch.from_numpy(raw[:, :, 1, :].transpose(2, 0, 1)).unsqueeze(1).repeat(1, 2, 1, 1)   # (N, 2, H, W), re = im
    cond = nb_cond(Xs, list(range(N)))
    for v in range(N):
        item = ds[v * 3 + 1]                                          # volume v, slice 1
        assert torch.equal(item["X"][0], Xs[v, 0]), v
        assert torch.equal(item["condition"][0], cond[v, 0]) and torch.equal(item["condition"][1], cond[v, 2]), v
    ok.append(f"stage-I condition = official MRIDataset (padding 3 -> neighbours j - 1, j + 1, cyclic) for all {N} volumes")
    # 3. stage-III training step, nb: official p_losses (stage I = our net on the condition) vs ours
    gd = GaussianDiffusion(denoisor=None, image_size=16, channels=2, loss_type="l2x", schedule_opt=None)
    gd.set_new_noise_schedule(dict(schedule="rev_warmup70", n_timestep=D.T, linear_start=D.BETA0, linear_end=D.BETA1), torch.device("cpu"))
    gd.set_loss(torch.device("cpu"))
    torch.manual_seed(3)
    n1 = Stage1Net("nb", 16).eval(); n3 = Stage3Net(16).eval()
    b = 4
    X = torch.rand(b, 2, 16, 16) * 0.5; condn = X.repeat(1, 2, 1, 1) + 0.05 * torch.randn(b, 4, 16, 16)
    tm = torch.tensor([3, 40, 120, 300])
    gd.denoise_fn = lambda cnd: n1(cnd)
    gd.denoisor = lambda xn, lev: n3(xn, lev)
    np.random.seed(7); torch.manual_seed(7)
    with torch.no_grad():
        lo = gd.p_losses(dict(X=X, condition=condn, matched_state=tm.view(-1, 1).float()))["total_loss"]
    np.random.seed(7); torch.manual_seed(7)
    with torch.no_grad():
        yb = n1(condn)
        t = np.random.randint(1, D.T + 1)
        u = torch.FloatTensor(np.random.uniform(D.S["sap"][t - 1], D.S["sap"][t], size=b))
        perm = torch.randperm(16 * 16)
        lm = F.mse_loss(n3(D.train_input(X, yb, tm, u, perm), u), X)
    assert torch.allclose(lo, lm, rtol=1e-5), (float(lo), float(lm))
    ok.append(f"stage-III step (stage I on the fly, SR3 networks): official loss {float(lo):.8f} = ours {float(lm):.8f}")
    # 4. blind spot: the output at a pixel does not depend on the input within Chebyshev distance R (R = 2 and 4)
    keep = dict(BS)
    for R_ in (2, 4):
        BS.update(R=R_, SP=2 * R_ + 2)
        torch.manual_seed(5)
        nb_ = Stage1Net("bs", 32).eval()
        Xs = torch.randn(3, 2, 32, 32)
        with torch.no_grad():
            base = stage1_apply(nb_, Xs, [0, 1, 2])
            worst = 0.0
            for (qy, qx) in ((0, 0), (5, 7), (16, 16), (31, 30), (12, 1)):
                Z = Xs.clone(); Z[1, :, qy, qx] += 10.0
                o = stage1_apply(nb_, Z, [0, 1, 2])
                ys, xs_ = slice(max(qy - R_, 0), qy + R_ + 1), slice(max(qx - R_, 0), qx + R_ + 1)
                worst = max(worst, float((o[1, :, ys, xs_] - base[1, :, ys, xs_]).abs().max()))
                assert float((o[1] - base[1]).abs().max()) > 0, "perturbation had no effect at all"
        assert worst == 0.0, (R_, worst)
        ok.append(f"blind spot R = {R_} (SP {BS['SP']}): output within distance {R_} of a perturbed pixel unchanged "
                  "(exactly 0, 5 positions incl. edges)")
    BS.clear(); BS.update(keep)
    # 5. stage-I schedule as official model_stage1.py: CosineAnnealingLR(T_max = stage-III n_iter), eta_min = lr / 100
    assert S1["COS_TMAX"] == 100000 and abs(S1["ETA_MIN"] - S1["LR"] * 0.01) < 1e-15
    ok.append("stage-I optimiser: Adam 1e-4, CosineAnnealingLR(T_max 100000, eta_min 1e-6), 10k iterations, batch 32")
    print("VERIFY OK:\n  " + "\n  ".join(ok))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("verify"); v.add_argument("--official", required=True)
    for nm in ("stage1", "stage3"):
        t = sp.add_parser(nm)
        t.add_argument("--variant", choices=("nb", "bs"), required=True); t.add_argument("--seed", type=int, default=101)
        t.add_argument("--outdir", required=True); t.add_argument("--datasets", nargs="+", required=True)
        t.add_argument("--smoke", type=int, default=0)
        t.add_argument("--bs-r", type=int, default=2, help="blind-spot radius (stage1 bs only; grid spacing 2R + 2)")
    p = sp.add_parser("pro1")
    for k in ("--run", "--group", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--a", type=int, required=True); p.add_argument("--every", type=int, default=1)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--smoke", type=int, default=0)
    a = sp.add_parser("asl")
    a.add_argument("--run", required=True); a.add_argument("--a", type=int, required=True)
    a.add_argument("--datasets", type=int, nargs="+", required=True); a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int, default=0); a.add_argument("--smoke", type=int, default=0)
    lk = sp.add_parser("leak")
    lk.add_argument("--run", required=True); lk.add_argument("--a", type=int, required=True)
    lk.add_argument("--iter", type=int, default=0); lk.add_argument("--slices", type=int, default=4); lk.add_argument("--smoke", type=int, default=0)
    lk.add_argument("--stage1-only", action="store_true", help="gate on stage I before stage III (Amendment 10)")
    args = ap.parse_args()
    if args.cmd == "stage1" and args.bs_r != 2:
        assert args.variant == "bs"
        BS.update(R=args.bs_r, SP=2 * args.bs_r + 2)
    if args.cmd in ("stage1", "stage3"):
        from _data import parse_id
        args.datasets = args.datasets if args.datasets == ["hardi150"] else [parse_id(d) for d in args.datasets]
    if getattr(args, "smoke", 0):
        S1["ITERS"] = S1["CKPT_EVERY"] = S3["ITERS"] = S3["CKPT_EVERY"] = args.smoke
    {"verify": verify, "stage1": stage1, "stage3": stage3, "pro1": pro1_eval, "asl": asl_eval, "leak": leak}[args.cmd](args)


if __name__ == "__main__":
    main()
