# -*- coding: utf-8 -*-
"""SLAB (Archive/SLAB/PREREGISTRATION.md): our recipes with the 2.5D slab context of R2R-SHUF3D.

Our objectives, unchanged except that the net reads slices z-K..z+K (same repetition group, clamped at the volume
edge, as ``rep2rep.neighbours``) and outputs slice z:

  --mode subm  SUBM: subset mean of m ~ p(m) proportional to m (1..N-1) -> input, complementary mean -> target; Tweedie /
               score parametrization on the centre slice, noise ladder (p_raw 0.5), MSE, ladder bottom min sigma_hat / 3.
               Inference: denoise the a-mean at sigma_hat / sqrt(a), dial r.
  --mode per   PER: each repetition's slab -> input, leave-one-out mean of the other N-1 centre slices -> target; same
               parametrization, ladder bottom min sigma_hat. Inference: denoise each repetition, average, dial r.

Every slice of the batch yields N samples (B x N per step), the same as ``N2N_DSM.loss_subset`` / ``loss_multireal``.
Same U-Net (32/32), Adam 1e-3, batch 8, grad clip 1, 3000 iterations, datasets 1 + 5, checkpoints every 500.
With --slab 0 the loss is bit-identical to ``loss_subset(m_dist="linear")`` / ``loss_multireal`` (``verify``).

``eval`` scores with ``rep2rep.score_slice`` (the ``_gr_eval`` estimator; --infer pre for subm, post for per).

    python baselines/slab_ours.py train --mode subm --slab 2 --seed 101 --outdir runs/slab/SUBM3D_s101
    python baselines/slab_ours.py eval --run runs/slab/SUBM3D_s101 --iter 3000 --datasets 6 8 --out runs/slab/SUBM3D_s101/eval_it3000
    python baselines/slab_ours.py verify
"""
import sys, os, time, json, argparse, csv
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn.functional as F

DIFF = r"C:\Users\zhibo.zhu\OneDrive - UIH Group\Documents\Jupyter\diffusion"
sys.path.insert(0, DIFF); os.chdir(DIFF)
sys.path.insert(0, os.path.join(DIFF, "experiments")); sys.path.insert(0, os.path.join(DIFF, "baselines"))
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets, cv_folds, parse_id          # noqa: E402
from _ratio_core import RATIOS                               # noqa: E402
from rep2rep import neighbours, score_slice                  # noqa: E402

CFG = dict(L=40, SIGMA_MAX=0.4, P_RAW=0.5, ITERS=3000, BATCH=8, LR=1e-3, GRAD_CLIP=1.0, NET_BASE=32, NET_EMB=32,
           CKPT_EVERY=500, TRAIN_DATASETS=[1, 5], LADDER_DIV={"subm": 3.0, "per": 1.0})


class SlabDSM(N2N_DSM):
    """Score parametrization on the centre slice: x0_hat = x_centre + sigma^2 net(slab, sigma). K = 0: N2N_DSM."""

    def __init__(self, K, **kw):
        super().__init__(**kw)
        self.K = K

    def _x0(self, x, sigma):
        out = self.net(x, self.level_coord(sigma))
        if self.param == "direct":              # PRO2 AB-PARAM-D: plain regressor
            return out
        if self.param == "residual":            # PRO2 AB-PARAM-R: residual without sigma^2
            return x[:, 2 * self.K:2 * self.K + 2] + out
        return x[:, 2 * self.K:2 * self.K + 2] + sigma.square().view(-1, 1, 1, 1) * out

    def _tweedie_total(self, X, sy, rng, p_raw, cap=None):
        """LADDER CAP: as ``N2N_DSM._tweedie_total`` but the ladder top is the per-sample ``cap`` (the slice's
        single-repetition sigma_hat) instead of sigma_max; same random draws. cap None: the parent (unchanged)."""
        if cap is None:
            return super()._tweedie_total(X, sy, rng, p_raw)
        K = X.shape[0]
        u = torch.rand(K, device=X.device, generator=rng)
        u = torch.where(torch.rand(K, device=X.device, generator=rng) < p_raw, torch.zeros_like(u), u)
        sigma = torch.exp(torch.log(sy) + u * torch.log(cap / sy))              # TOTAL noise in [sy, cap]
        add = (sigma.square() - sy.square()).clamp_min(0.0).sqrt()
        eps = torch.randn(X.shape, dtype=X.dtype, device=X.device, generator=rng)
        return self._x0(X + add.view(-1, 1, 1, 1) * eps, sigma), sigma


def build(sigma_min, K, device, param="score"):
    net = UNet(in_ch=2 * (2 * K + 1), out_ch=2, base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"]).to(device)
    return SlabDSM(K, L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], backbone=net, param=param)


def loss_subm(model, xs, sy, p_raw, m_weight=None, target_k=None, ladder_cap=False):
    """xs (B, 2K+1, N, 2, H, W), sy (B,). Op order of ``loss_subset(m_dist="linear", m_weight=...)``.
    target_k (PRO2 AB-TARGET): target = mean of min(k, N - m) random complement repetitions (the next ranks of the
    same random permutation, so no extra random numbers are drawn); None = the whole complement (default)."""
    B, S5, N, _, H, W = xs.shape
    dev = xs.device
    enss = xs.repeat_interleave(N, dim=0)                                       # (BN, S5, N, 2, H, W)
    Kn = B * N
    pm = torch.arange(1, N, dtype=torch.float64, device=dev)
    m = torch.multinomial(pm / pm.sum(), Kn, replacement=True) + 1
    rank = torch.rand(Kn, N, device=dev).argsort(1).argsort(1)
    inA = rank < m[:, None]
    wA = inA.to(enss.dtype) / m[:, None]
    if target_k is None:
        wB = (~inA).to(enss.dtype) / (N - m)[:, None]
    else:
        kk = torch.clamp(N - m, max=int(target_k))
        inB = (rank >= m[:, None]) & (rank < (m + kk)[:, None])
        wB = inB.to(enss.dtype) / kk[:, None]
    X = (wA[:, None, :, None, None, None] * enss).sum(2).reshape(Kn, 2 * S5, H, W)
    T = (wB[:, :, None, None, None] * enss[:, model.K]).sum(1)
    s = sy.to(X.dtype).repeat_interleave(N) / m.to(X.dtype).sqrt()
    if ladder_cap:                              # LADDER CAP: added noise only up to the single-repetition level
        x0, _ = model._tweedie_total(X, s, None, p_raw, cap=sy.to(X.dtype).repeat_interleave(N))
    else:
        x0, _ = model._tweedie_total(X, s, None, p_raw)
    if m_weight == "precision":                 # LEVER PW: weight = target precision (N - m) / (N / 2)
        wp = (N - m).to(X.dtype) / (N / 2.0)
        return (wp * (x0 - T).square().mean(dim=(1, 2, 3))).mean()
    assert m_weight is None, m_weight
    return F.mse_loss(x0, T)


def loss_per(model, xs, sy, p_raw, m_weight=None, target_k=None):
    assert m_weight is None and target_k is None, "m_weight / target_k apply to subm"
    """xs (B, 2K+1, N, 2, H, W), sy (B,). Op order of ``loss_multireal`` (LOO target)."""
    B, S5, N, _, H, W = xs.shape
    X = xs.permute(0, 2, 1, 3, 4, 5).reshape(B * N, 2 * S5, H, W)
    c = xs[:, model.K]                                                          # (B, N, 2, H, W)
    T = ((c.sum(1, keepdim=True) - c) / (N - 1)).reshape(B * N, 2, H, W)
    x0, _ = model._tweedie_total(X, sy.to(X.dtype).repeat_interleave(N), None, p_raw)
    return F.mse_loss(x0, T)


LOSS = {"subm": loss_subm, "per": loss_per}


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
    if args.datasets:                             # PRO1: training scans (ints = ASL ids, "P..." = prostate)
        CFG["TRAIN_DATASETS"] = args.datasets
    if args.p_raw is not None:                    # LEVER: probability of no added noise (default 0.5)
        CFG["P_RAW"] = args.p_raw
    torch.manual_seed(args.seed)
    rng_aug = np.random.default_rng(args.seed)
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    S, N = x.shape[:2]
    nb = neighbours(meta, args.slab).to(device)
    nb_cpu = nb.cpu()
    sigma_min = float(sig.min()) / CFG["LADDER_DIV"][args.mode]
    model = build(sigma_min, args.slab, device, args.param)
    opt = torch.optim.Adam(model.net.parameters(), lr=CFG["LR"])
    # PRO1: the prostate training set (3.3 GB) does not fit next to the model on an 8 GB GPU -> keep it in CPU memory
    # and move each batch (--data-on-cpu). Default unchanged: whole data on the device.
    xd, sd = (x if args.data_on_cpu else x.to(device)), sig.to(device)
    ckpt_cfg = dict(net_type="N2N_DSM", noise_label="total", objective="slab_" + args.mode, mode=args.mode,
                    slab=args.slab, in_ch=2 * (2 * args.slab + 1), N=N, L=CFG["L"], sigma_min=sigma_min,
                    sigma_max=CFG["SIGMA_MAX"], base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"], loss="mse",
                    p_raw=CFG["P_RAW"], param=args.param, m_dist="linear" if args.mode == "subm" else None,
                    seed=args.seed, datasets=CFG["TRAIN_DATASETS"], fold=-1, held_out=[],
                    m_weight=args.m_weight, aug=args.aug, target_k=args.target_k, ladder_cap=args.ladder_cap)
    json.dump(dict(cfg=CFG, ckpt_cfg=ckpt_cfg, held_out=[], train_slices=sorted({s for _, s in meta}),
                   datasets=CFG["TRAIN_DATASETS"], iters=CFG["ITERS"], train_units=[list(m) for m in meta]),
              open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log(f"SLAB mode={args.mode} slab={args.slab} seed={args.seed} datasets={CFG['TRAIN_DATASETS']} slices={S} N={N} "
        f"ladder {sigma_min:.4f}..{CFG['SIGMA_MAX']} device={device}")
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "train_loss_avg50", "sec"])
    assert not args.ladder_cap or args.mode == "subm",         "--ladder-cap applies to subm (per: inputs are at sigma_hat, so the cap means no added noise: use --p-raw 1)"
    recent, t0 = [], time.time()
    for it in range(1, CFG["ITERS"] + 1):
        poss = torch.randint(0, S, (CFG["BATCH"],), device=device)
        opt.zero_grad()
        xs = xd[nb_cpu[poss.cpu()]].to(device) if args.data_on_cpu else xd[nb[poss]]
        if args.aug:                              # LEVER AUG: one random dihedral transform per slab (in-plane)
            xs = torch.stack([dihedral(v, int(rng_aug.integers(4)), bool(rng_aug.integers(2))) for v in xs])
        if args.ladder_cap:                      # LOSS["subm"]: slab_ours_mdist may replace it (uniform m)
            loss = LOSS["subm"](model, xs, sd[poss], CFG["P_RAW"], args.m_weight, args.target_k, ladder_cap=True)
        else:
            loss = (LOSS[args.mode](model, xs, sd[poss], CFG["P_RAW"], args.m_weight) if args.target_k is None else
                    LOSS[args.mode](model, xs, sd[poss], CFG["P_RAW"], args.m_weight, args.target_k))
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


def dihedral(v, k, flip):
    v = torch.rot90(v, k, dims=(-2, -1))
    return torch.flip(v, dims=(-1,)) if flip else v


def load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    c = blob["cfg"]
    K = c.get("slab", 0)
    assert c["noise_label"] == "total"
    m = build(c["sigma_min"], K, device, c.get("param", "score"))
    m.net.load_state_dict(blob["state_dict"]); m.net.eval()
    return m, K


def evaluate(args):
    assert not os.path.exists(os.path.join(args.out, "neff.csv")), "refusing to overwrite " + args.out
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    assert cfg["held_out"] == [] and not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    infer = args.infer or {"subm": "pre", "per": "post", "sub": "pre"}[cfg["ckpt_cfg"]["mode"]]
    model, K = load(os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = load_datasets(args.datasets)
    nb = neighbours(meta, K)
    folds = cv_folds()
    rows = []
    for i, (d, s) in enumerate(meta):
        res = score_slice(model, x[nb[i]].to(device), float(sig[i]), device, infer)
        for (a, rg), v in res.items():
            rows.append(dict(dataset=d, slice=s, fold=folds[s], sigma_hat=float(sig[i]), a=a, region=rg,
                             **{f"neff_r{r:.4f}": v[r] for r in RATIOS}))
    if args.check:
        ref = {(int(r["dataset"]), int(r["slice"]), int(r["a"]), r["region"]): r
               for r in csv.DictReader(open(args.check, encoding="utf-8"))}
        worst = max(abs(r[k] / float(ref[(r["dataset"], r["slice"], r["a"], r["region"])][k]) - 1)
                    for r in rows for k in r if k.startswith("neff_r"))
        print(f"check vs {args.check}: worst relative difference {worst:.2e}")
        assert worst < 1e-6, "does not reproduce _gr_eval.py"
        return                                    # a check writes nothing
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "neff.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(run=args.run, iter=args.iter, infer=infer, datasets=args.datasets),
              open(os.path.join(args.out, "eval_config.json"), "w"), indent=2)
    print("wrote", args.out, len(rows), "rows")


def verify(_):
    """--slab 0 losses equal N2N_DSM.loss_subset(m_dist="linear") / loss_multireal on the same weights and RNG state."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    nb = neighbours(meta, 0).to(device)
    xd, sd = x.to(device), sig.to(device)
    for mode in ("subm", "per"):
        sm = float(sig.min()) / CFG["LADDER_DIV"][mode]
        torch.manual_seed(0)
        a = build(sm, 0, device)
        b = N2N_DSM(L=CFG["L"], sigma_min=sm, sigma_max=CFG["SIGMA_MAX"], backbone=a.net)
        poss = torch.tensor([0, 17, 40, 63, 5, 22, 51, 33], device=device)
        torch.manual_seed(1); la = LOSS[mode](a, xd[nb[poss]], sd[poss], CFG["P_RAW"]).item()
        packed = xd[poss].reshape(len(poss), -1, *x.shape[-2:])
        torch.manual_seed(1)
        if mode == "subm":
            lb = b.loss_subset(packed, sd[poss], loss="mse", p_raw=CFG["P_RAW"], m_dist="linear").item()
            torch.manual_seed(1); lw = LOSS[mode](a, xd[nb[poss]], sd[poss], CFG["P_RAW"], "precision").item()
            torch.manual_seed(1)
            lr = b.loss_subset(packed, sd[poss], loss="mse", p_raw=CFG["P_RAW"], m_dist="linear",
                               m_weight="precision").item()
            print(f"subm precision: slab-0 loss {lw:.10g}  reference {lr:.10g}  rel diff {abs(lw / lr - 1):.2e}")
            assert abs(lw / lr - 1) < 1e-6
        else:
            lb = b.loss_multireal(packed, loss="mse", sigma_y=sd[poss], p_raw=CFG["P_RAW"]).item()
        print(f"{mode}: slab-0 loss {la:.10g}  reference {lb:.10g}  rel diff {abs(la / lb - 1):.2e}")
        assert abs(la / lb - 1) < 1e-6, mode


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--mode", required=True, choices=["subm", "per"])
    t.add_argument("--slab", type=int, default=2)
    t.add_argument("--seed", type=int, default=101)
    t.add_argument("--outdir", required=True)
    t.add_argument("--iters", type=int, default=CFG["ITERS"], help="smoke tests only")
    t.add_argument("--p-raw", type=float, default=None, help="LEVER: probability of no added noise (default 0.5)")
    t.add_argument("--m-weight", default=None, choices=["precision"], help="LEVER PW (subm only)")
    t.add_argument("--aug", action="store_true", help="LEVER AUG: random in-plane dihedral transform")
    t.add_argument("--param", default="score", choices=["score", "direct", "residual"], help="PRO2 AB-PARAM")
    t.add_argument("--target-k", type=int, default=None, help="PRO2 AB-TARGET (subm): complement target of k repetitions")
    t.add_argument("--ladder-cap", action="store_true",
                   help="LADDER CAP (subm): ladder top = the slice's sigma_hat instead of sigma_max")
    t.add_argument("--data-on-cpu", action="store_true", help="PRO1: keep the training data in CPU memory")
    t.add_argument("--datasets", type=parse_id, nargs="+", default=None, help="PRO1: training scans (default: 1 5)")
    e = sp.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--iter", type=int, required=True)
    e.add_argument("--datasets", type=int, nargs="+", required=True)
    e.add_argument("--infer", default=None, choices=["pre", "post"])
    e.add_argument("--out", required=True)
    e.add_argument("--check", default=None, help="reproduce a _gr_eval CSV (slab-0 models); writes nothing")
    sp.add_parser("verify")
    args = ap.parse_args()
    {"train": train, "eval": evaluate, "verify": verify}[args.cmd](args)


if __name__ == "__main__":
    main()
