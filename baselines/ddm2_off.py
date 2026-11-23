# -*- coding: utf-8 -*-
"""DDM2 aligned with the official implementation (stage II, stage III objective and sampler). Written from the
paper (Xiang et al., ICLR 2023, arXiv 2302.03018) and by reading github.com/StanfordMIMI/DDM2 (no licence: read
only, nothing copied); `verify` checks this code numerically against the official modules of a local clone.

Audit 2026-11-23 (docs/experiments/27): ddm2_cur.py trained stage III on the stage-I output as target with Gaussian
noise; the official stage III regresses onto the noisy observation, with the shuffled stage-I residual as noise.
ddm2_cur.py stays unchanged (earlier results reproducible); this file is the aligned version.

Per repetition image X (complex, 2 channels), as official except where marked [ours]:
  normalise   X / c, c = max |X| of that repetition over the scan's slices (official: per-volume max, then 2t - 1 on
              magnitudes; [ours] complex data, so scale only, no shift)
  stage I     ybar = Phi_I(X) / c, Phi_I the blind per-repetition N2N of ddm2_cur.py ([ours], documented deviation:
              the official stage I predicts a slice from neighbouring volumes; at a = 1 there are none)
  stage II    t_m = argmin_t | sqrt(1 - a_t^2) - std(X - a_t ybar - mean) |, a_t = sqrt(alpha_bar_{t-1}) (t = 0..T)
  stage III   VP schedule rev_warmup70, T = 1000, beta 5e-5..1e-2; per batch one t ~ U{1..T}, a ~ U(a_{t-1}, a_t)
              per sample; n = (X - a_m ybar) / sqrt(1 - a_m^2), centred per sample (mean added back to ybar as
              ybar + mu sqrt(1 - a_m^2) / a_m); pixels shuffled (one permutation per batch); input
              a ybar + sqrt(1 - a^2) shuffle(n), level a; output x0 directly; loss MSE to X (the noisy observation)
  sampling    X is the state at t_m; for i = t_m - 1 .. 0: x0 = mean over 4 flips of F(flip(x), a_{i+1}), clipped to
              [-1, 1]; x = posterior mean q(x_{i} | x_{i+1}, x0) + noise (none at i = 0); output x * c
Budget [ours, protocol]: 3000 iterations, checkpoints every 500, Adam 1e-3, 8 slices x all repetitions per batch,
grad clip 1, the U-Net 32/32 of every method (official: 100k iterations, lr 1e-4, batch 32, SR3 U-Net).

    python -I baselines/ddm2_off.py verify --official %TEMP%/ddm2_official
    python baselines/ddm2_off.py train --stage1-run runs/pro1/DDM2_s101 --seed 101 --data-on-cpu --outdir runs/pro1/DDM2OFF_s101 --datasets <ids>
    python baselines/ddm2_off.py pro1 --run runs/pro1/DDM2OFF_s101 --iter 3000 --group val --out runs/pro1/scores/val/DDM2OFF_s101_it3000
    python baselines/ddm2_off.py asl  --run runs/base3/DDM2OFF_s101 --iter 3000 --datasets 6 8 --out runs/base3/DDM2OFF_s101/eval_it3000
"""
import os, sys, time, json, argparse, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
import _common                                               # noqa: E402  (paths)
import torch                                                 # noqa: E402
import torch.nn.functional as F                              # noqa: E402
from unet import UNet                                        # noqa: E402

T, BETA0, BETA1, WARM = 1000, 5e-5, 1e-2, 0.7
CFG = dict(ITERS=3000, BATCH=8, LR=1e-3, GRAD_CLIP=1.0, NET_BASE=32, NET_EMB=32, CKPT_EVERY=500, STAGE1_ITER=2000,
           T=T, BETA0=BETA0, BETA1=BETA1, SCHEDULE="rev_warmup70", FLIPS=4,
           MICRO=2)   # gradient accumulation over 2 equal micro-batches: batch 96 does not fit the 8 GB GPU
FLIPS = [(False, False), (True, False), (False, True), (True, True)]


def _schedule():
    betas = BETA0 * np.ones(T, dtype=np.float64)
    w = int(T * WARM)
    betas[T - w:] = np.linspace(BETA0, BETA1, w, dtype=np.float64)
    ac = np.cumprod(1.0 - betas)
    acp = np.append(1.0, ac[:-1])
    pv = betas * (1.0 - acp) / (1.0 - ac)
    f = lambda v: torch.tensor(v, dtype=torch.float32)
    return dict(sap=np.sqrt(np.append(1.0, ac)),                       # sqrt(alpha_bar_{t-1}), t = 0..T (float64)
                c1=f(betas * np.sqrt(acp) / (1.0 - ac)), c2=f((1.0 - acp) * np.sqrt(1.0 - betas) / (1.0 - ac)),
                logvar=f(np.log(np.maximum(pv, 1e-20))), betas=betas)


S = _schedule()


# ---------------------------------------------------------------- shared pieces
def norm_consts(x, meta):
    """c[i, j] = max |x| of repetition j over the slices of slice i's scan. x: (S, N, 2, H, W) tensor."""
    mag = x.float().square().sum(2).sqrt().flatten(2).amax(2)          # (S, N)
    c = torch.empty_like(mag)
    scans = {}
    for i, (d, s) in enumerate(meta):
        scans.setdefault(d, []).append(i)
    for idx in scans.values():
        c[idx] = mag[idx].amax(0, keepdim=True)
    return c


def match(Xn, yn):
    """Stage II: matched state per image (M, 2, H, W) -> (M,) long in 0..T (closest-t rule of the official
    match_state.py, vectorised over t: std(X - a yb) from variances and the covariance, ddof 0)."""
    X = Xn.double().flatten(1); Y = yn.double().flatten(1)
    X = X - X.mean(1, keepdim=True); Y = Y - Y.mean(1, keepdim=True)
    vx, vy, cxy = X.square().mean(1), Y.square().mean(1), (X * Y).mean(1)
    a = torch.from_numpy(S["sap"]).to(X)                               # (T + 1,)
    std = (vx[:, None] - 2 * a[None] * cxy[:, None] + a[None] ** 2 * vy[:, None]).clamp_min(0).sqrt()
    return ((1 - a[None] ** 2).sqrt() - std).abs().argmin(1)


def train_input(X, yb, tm, u, perm):
    """Stage-III training input (official p_losses). X, yb: (b, 2, H, W); tm: (b,) matched states (>= 1); u: (b,)
    continuous sqrt(alpha_bar) of this batch; perm: pixel permutation. Returns the network input; target is X."""
    fa = torch.from_numpy(S["sap"][tm.cpu().numpy()]).float().to(X.device).view(-1, 1, 1, 1)
    noise = (X - fa * yb) / (1 - fa ** 2).sqrt()
    mu = noise.mean(dim=(1, 2, 3), keepdim=True)
    noise = noise - mu
    yb = yb + mu * (1 - fa ** 2).sqrt() / fa
    b, c, h, w = noise.shape
    noise = noise.view(b, c, -1)[:, :, perm].view(b, c, h, w)
    a = u.view(-1, 1, 1, 1)
    return a * yb + (1 - a ** 2).sqrt() * noise


def flip_avg(net, x, lev):
    """mean over the 4 flips of net(flip(x)) flipped back (official flip_denoise)."""
    b = x.shape[0]
    fl = lambda z, f: torch.flip(z, [d for d, on in zip((2, 3), f) if on]) if any(f) else z
    out = net(torch.cat([fl(x, f) for f in FLIPS], 0), lev.repeat(len(FLIPS)))
    return torch.mean(torch.stack([fl(o, f) for o, f in zip(torch.split(out, b, 0), FLIPS)], 1), 1)


@torch.no_grad()
def sample(net, Xn, tm, generator=None):
    """Official p_sample_loop from the matched state, batched over images with their own t_m (an image is updated
    only for i < t_m). Xn: (B, 2, H, W) normalised; tm: (B,) long."""
    x = Xn.clone()
    dev = x.device
    tm = tm.to(dev)
    for i in reversed(range(int(tm.max()))):
        lev = torch.full((x.shape[0],), float(torch.tensor(S["sap"][i + 1], dtype=torch.float32)), device=dev)
        x0 = flip_avg(net, x, lev).clamp_(-1.0, 1.0)
        mean = S["c1"][i].to(dev) * x0 + S["c2"][i].to(dev) * x
        if i > 0:
            z = torch.randn(x.shape, device=dev, generator=generator) if generator is not None else torch.randn_like(x)
            mean = mean + z * (0.5 * S["logvar"][i].to(dev)).exp()
        x = torch.where((tm > i).view(-1, 1, 1, 1), mean, x)
    return x


def load_net(run, it, dev):
    blob = torch.load(os.path.join(run, "stage3", "ckpt", f"ddm2off_{it:06d}.pkl"), map_location=dev, weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    net.load_state_dict(blob["state_dict"]); net.eval()
    return net, c


@torch.no_grad()
def denoise_slice(m1, net, xi, sig, ci, dev, generator):
    """One slice, every repetition: (N, 2, H, W) float tensor -> per-repetition outputs (N, 2, H, W) float64 numpy,
    plus the matched states."""
    import ddm2
    phi, _ = ddm2.stage12(m1, xi, dev, float(sig))
    cc = ci.to(dev).view(-1, 1, 1, 1)
    Xn, yn = xi.to(dev) / cc, phi / cc
    tm = match(Xn, yn).clamp_min(1)
    return (sample(net, Xn, tm, generator) * cc).cpu().double().numpy(), tm.cpu().numpy()


# ---------------------------------------------------------------- training
def train(args):
    import ddm2, ddm2_cur
    from _data import load_datasets
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    RUN = os.path.join(args.outdir, "stage3")
    assert not os.path.exists(os.path.join(RUN, "train.csv")), "refusing to overwrite " + RUN
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    x, meta, sig = load_datasets(args.datasets)
    c = norm_consts(x, meta)
    ddm2_cur.CFG["STAGE1_ITER"] = CFG["STAGE1_ITER"]
    m1 = ddm2_cur.load_stage1(args.stage1_run, dev)
    Xn = x.float(); del x
    yn = torch.empty_like(Xn)
    tms = torch.empty(Xn.shape[:2], dtype=torch.long)
    for i in range(len(meta)):
        with torch.no_grad():
            phi, _ = ddm2.stage12(m1, Xn[i], dev, float(sig[i]))
        cc = c[i].view(-1, 1, 1, 1)
        Xn[i] = Xn[i] / cc
        yn[i] = phi.cpu() / cc
        tms[i] = match(Xn[i], yn[i])
    del m1
    n0 = int((tms == 0).sum()); tms.clamp_(min=1)
    if not args.data_on_cpu:
        Xn, yn = Xn.to(dev), yn.to(dev)
    S_, N = Xn.shape[:2]
    net = UNet(in_ch=2, out_ch=2, base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=CFG["LR"])
    q = np.percentile(tms.numpy(), [0, 5, 50, 95, 100]).tolist()
    cfg = dict(net_type="UNet_direct_x0", objective="ddm2_official_stage3", N=N, base_out=CFG["NET_BASE"],
               emb_dim=CFG["NET_EMB"], seed=args.seed, datasets=list(args.datasets), stage1_run=args.stage1_run,
               stage1_iter=CFG["STAGE1_ITER"], schedule=CFG["SCHEDULE"], T=T)
    json.dump(dict(cfg=CFG, ckpt_cfg=cfg, datasets=list(args.datasets), matched_state_quantiles_0_5_50_95_100=q,
                   matched_state_zero_clamped=n0), open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log = lambda m: (print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True),
                     open(os.path.join(RUN, "train.log"), "a", encoding="utf-8").write(f"[{time.strftime('%H:%M:%S')}] {m}\n"))
    log(f"data {tuple(Xn.shape)}; matched t quantiles 0/5/50/95/100 % = {q}; t = 0 clamped to 1: {n0}")
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "loss_avg50", "sec"])
    H, W = Xn.shape[-2:]
    recent, t0 = [], time.time()
    for it in range(1, CFG["ITERS"] + 1):
        pick = torch.from_numpy(rng.integers(0, S_, CFG["BATCH"]))
        X = Xn[pick.to(Xn.device)].reshape(-1, 2, H, W).to(dev)
        yb = yn[pick.to(yn.device)].reshape(-1, 2, H, W).to(dev)
        tm = tms[pick].reshape(-1)
        t = int(rng.integers(1, T + 1))
        u = torch.from_numpy(rng.uniform(S["sap"][t], S["sap"][t - 1], size=X.shape[0])).float().to(dev)   # U(a_t, a_{t-1})
        perm = torch.randperm(H * W, device=dev)
        xi, n = train_input(X, yb, tm, u, perm), X.shape[0]
        opt.zero_grad(); loss = 0.0
        for k in range(CFG["MICRO"]):              # equal halves; GroupNorm is per sample, so = the full-batch gradient
            sl = slice(k * n // CFG["MICRO"], (k + 1) * n // CFG["MICRO"])
            lk = F.mse_loss(net(xi[sl], u[sl]), X[sl]) / CFG["MICRO"]
            lk.backward(); loss += lk.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["GRAD_CLIP"]); opt.step()
        recent = (recent + [loss])[-50:]
        if it % 50 == 0:
            with open(os.path.join(RUN, "train.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, float(np.mean(recent)), time.time() - t0])
        if it % CFG["CKPT_EVERY"] == 0 or it == CFG["ITERS"]:
            log(f"stage3 iter {it} loss={np.mean(recent):.6g}")
            torch.save({"state_dict": net.state_dict(), "cfg": cfg, "train_iters": it},
                       os.path.join(RUN, "ckpt", f"ddm2off_{it:06d}.pkl"))
    log(f"DONE stage3: {CFG['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- scoring drivers
def _stage1(run, dev):
    import ddm2_cur
    cfg = json.load(open(os.path.join(run, "stage3", "config.json"), encoding="utf-8"))
    ddm2_cur.CFG["STAGE1_ITER"] = cfg["ckpt_cfg"]["stage1_iter"]
    return ddm2_cur.load_stage1(cfg["ckpt_cfg"]["stage1_run"], dev), cfg


def pro1_eval(args):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "prostate"))
    import pro1, base3, ddm2_cur
    from _data import prostate_ids
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m1, cfg = _stage1(args.run, dev)
    test_exams = {s[1:4] for s in prostate_ids(args.group)}
    assert not {str(d)[1:4] for d in cfg["datasets"]} & test_exams, "evaluation exam in training"
    net, _ = load_net(args.run, args.iter, dev)
    x, meta, sig = pro1.load(args.group)
    c = norm_consts(torch.from_numpy(x), meta)
    combos = base3.subset(pro1.N)
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    idx = pro1.selected(meta, args.central)
    if args.every > 1:                       # PRO1 Amendment 6: validation selection on every 3rd slice of each scan
        idx = [i for i in idx if meta[i][1] % args.every == 0]
    idx = idx[:args.limit or None]
    torch.backends.cudnn.benchmark = True
    rows, t0 = [], time.time()
    for n, i in enumerate(idx, 1):
        if not os.path.exists(pro1.part_path(args.out, i)):
            d, s = meta[i]
            seed = 20261116 + 1000 * (3 * int(d[1:4]) + "xyz".index(d[4])) + s     # as pro1.ddm2_eval
            g = torch.Generator(device=dev).manual_seed(seed)
            x0, tm = denoise_slice(m1, net, torch.from_numpy(x[i]).float(), sig[i], c[i], dev, g)
            res = ddm2_cur.score_post(x0, x[i], combos)
            pro1.save_part(args.out, i, pro1.rows_of(res, d, s, float(sig[i])))
        rows += json.load(open(pro1.part_path(args.out, i)))
        if n % 100 == 0:
            print(f"{n}/{len(idx)} slices, {time.time() - t0:.0f} s", flush=True)
    pro1.write(args.out, rows, dict(run=args.run, iter=args.iter, group=args.group, central=args.central, every=args.every, n_splits=12,
                                    inference="ddm2_off: official sampler from the matched state, 4 flips"))
    print("wrote", args.out, len(rows), "rows")


def asl_eval(args):
    import base3 as B3, ddm2_cur
    from _data import load_datasets, cv_folds
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m1, cfg = _stage1(args.run, dev)
    assert not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    assert not os.path.exists(os.path.join(args.out, "neff.csv")), "refusing to overwrite " + args.out
    net, _ = load_net(args.run, args.iter, dev)
    x, meta, sig = load_datasets(args.datasets)
    c = norm_consts(x, meta)
    folds, combos = cv_folds(), B3.subset()
    rows = []
    for i, (d, s) in enumerate(meta[:args.smoke or None]):
        g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * d + s)          # as ddm2_cur.evaluate
        x0, tm = denoise_slice(m1, net, x[i].float(), sig[i], c[i], dev, g)
        res = ddm2_cur.score_post(x0, x[i].double().numpy(), combos)
        rows += B3.rows_of(res, d, s, folds[s], float(sig[i]))
    B3.write(args.out, rows, dict(run=args.run, iter=args.iter, datasets=args.datasets, splits="_common.splits",
                                  inference="ddm2_off: official sampler from the matched state, 4 flips"))
    print("wrote", args.out)


# ---------------------------------------------------------------- verification against the official code
def verify(args):
    """Numerical comparison with the official modules (a local clone; imported, not copied)."""
    sys.path.insert(0, args.official)
    from model.mri_modules.diffusion import GaussianDiffusion, make_beta_schedule
    torch.set_default_dtype(torch.float32)
    ok = []
    # 1. schedule
    gd = GaussianDiffusion(denoisor=None, image_size=16, channels=2, loss_type="l2x", schedule_opt=None)
    gd.set_new_noise_schedule(dict(schedule="rev_warmup70", n_timestep=T, linear_start=BETA0, linear_end=BETA1), torch.device("cpu"))
    gd.set_loss(torch.device("cpu"))
    assert np.array_equal(make_beta_schedule("rev_warmup70", T, BETA0, BETA1), S["betas"])
    assert np.array_equal(gd.sqrt_alphas_cumprod_prev, S["sap"])
    for k, b in (("c1", "posterior_mean_coef1"), ("c2", "posterior_mean_coef2"), ("logvar", "posterior_log_variance_clipped")):
        assert torch.equal(getattr(gd, b), S[k]), k
    ok.append("schedule and posterior coefficients identical")
    # 2. stage-III training input and target
    torch.manual_seed(0)
    b, H, W = 6, 16, 16
    X = torch.randn(b, 2, H, W) * 0.1 + 0.3
    yb = X + torch.randn(b, 2, H, W) * 0.05
    tm = torch.tensor([3, 40, 120, 300, 500, 700])
    cap = {}
    def stub(xn, lev):
        cap["x"], cap["lev"] = xn.clone(), lev.clone()
        return torch.tanh(xn) * 0.9 + 0.01 * lev.view(-1, 1, 1, 1)
    gd.denoisor, gd.denoise_fn = stub, (lambda cond: cond)
    np.random.seed(7); torch.manual_seed(7)
    out = gd.p_losses(dict(X=X, condition=yb, matched_state=tm.view(-1, 1).float()))
    np.random.seed(7); torch.manual_seed(7)
    t = np.random.randint(1, T + 1)
    u = torch.FloatTensor(np.random.uniform(S["sap"][t - 1], S["sap"][t], size=b))
    perm = torch.randperm(H * W)
    mine = train_input(X, yb, tm, u, perm)
    assert torch.equal(u.view(b, -1), cap["lev"]), "levels"
    d_in = float((mine - cap["x"]).abs().max())
    assert d_in < 1e-6, d_in
    assert torch.allclose(F.mse_loss(stub(mine, u), X), out["total_loss"], rtol=1e-6), "loss / target"
    ok.append(f"training input (max |diff| {d_in:.1e}), noise level and loss target (the noisy X) match")
    # 3. sampler from the matched state (one image; same global RNG stream)
    for m in (1, 2, 37, 260):
        x1 = torch.rand(1, 2, H, W) * 2 - 1
        torch.manual_seed(11)
        ref = gd.p_sample_loop(dict(X=x1.clone()), matched_state=m)
        torch.manual_seed(11)
        got = sample(stub, x1.clone(), torch.tensor([m]))[0]
        d = float((ref - got).abs().max())
        assert d < 1e-5, (m, d)
    ok.append("sampler (4-flip average, clipping, posterior step, noise) matches for t_m = 1, 2, 37, 260")
    # 4. batched sampler: an image with a smaller t_m is untouched until its turn
    xb = torch.rand(2, 2, H, W) * 2 - 1
    g = torch.Generator().manual_seed(3)
    got = sample(stub, xb, torch.tensor([5, 0]), generator=g)
    assert torch.equal(got[1], xb[1])
    ok.append("batched sampler leaves t_m = 0 images unchanged")
    # 5. stage II: vectorised rule = the literal loop of match_state.py (scipy norm.fit std, ddof 0)
    from scipy.stats import norm
    for k in range(5):
        Xn = torch.randn(2, H, W) * 0.05 + torch.rand(2, H, W) * 0.5
        yv = Xn + torch.randn(2, H, W) * (0.01 + 0.04 * k)
        best, bt = 999, -1
        for tt in range(T + 1):
            nz = (Xn - float(S["sap"][tt]) * yv).double()
            nz = nz - nz.mean()
            diff = abs(np.sqrt(1 - S["sap"][tt] ** 2) - norm.fit(nz.numpy())[1])
            if diff < best:
                best, bt = diff, tt
        assert int(match(Xn[None], yv[None])[0]) == bt, (k, int(match(Xn[None], yv[None])[0]), bt)
    ok.append("stage II matched state equals the literal match_state.py rule (5 cases)")
    print("VERIFY OK:\n  " + "\n  ".join(ok))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("verify"); v.add_argument("--official", required=True)
    t = sp.add_parser("train")
    t.add_argument("--stage1-run", required=True); t.add_argument("--seed", type=int, default=101)
    t.add_argument("--outdir", required=True); t.add_argument("--data-on-cpu", action="store_true")
    t.add_argument("--datasets", nargs="+", required=True); t.add_argument("--smoke", type=int, default=0)
    p = sp.add_parser("pro1")
    for k in ("--run", "--group", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--iter", type=int, required=True); p.add_argument("--central", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--every", type=int, default=1)
    a = sp.add_parser("asl")
    a.add_argument("--run", required=True); a.add_argument("--iter", type=int, required=True)
    a.add_argument("--datasets", type=int, nargs="+", required=True); a.add_argument("--out", required=True)
    a.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "train":
        from _data import parse_id
        args.datasets = [parse_id(d) for d in args.datasets]
        if args.smoke:
            CFG["ITERS"] = CFG["CKPT_EVERY"] = args.smoke
    {"verify": verify, "train": train, "pro1": pro1_eval, "asl": asl_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
