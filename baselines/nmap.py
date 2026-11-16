# -*- coding: utf-8 -*-
"""NMAP (Archive/NMAP/PREREGISTRATION.md): voxel-wise noise conditioning vs the scalar sigma_hat, same everything else.

The map is sigma (the arm's scalar total level, as before) times a spatial SHAPE estimated from the network's own input
slice (centre slice of the slab), so the global level is unchanged and only the voxel-wise variation is added:

    d     = finest diagonal Haar band (HH) of Re and Im of the input centre slice, at half resolution
    v     = gaussian_smooth(d_re^2 + d_im^2, SMOOTH px), upsampled x2 (nearest)  -> local noise power
    shape = sqrt(v / mean(v))                                                     (mean-square 1 over the image)
    map   = sigma * shape

Leakage-free by construction (input only, any a, including a = 1), and it follows the published method, which conditions
CDLNet on a wavelet noise map of the input. With the noise ladder (our training) the map is taken from the perturbed
input, so it includes the added white noise.

Arms (slab K = 2, 3000 iterations, seeds 101 / 102, datasets 1 + 5):
  NMAP_CDL   CDLNet, Rep2Rep-Shuffle training; thresholds tau = relu(tau0 + map * tau1) per code pixel (map avg-pooled to the
             code grid). Scalar twin: CDL_SHUF (CDL2x2). Adam 1e-4, clip 0.5 (CDL2x2 amendment 2).
  NMAP_UNET  our U-Net, Rep2Rep-Shuffle training, direct output; the map is an extra input channel, the level embedding
             stays the scalar sigma. Scalar twin: SHUF3D (R2R). Adam 1e-3, clip 1.
  NMAP_OURS  our U-Net, our SUBM recipe (ladder, score parametrization); the map is an extra input channel. Scalar twin:
             SUBM3D (SLAB). Adam 1e-3, clip 1.
Eval: base3.score on the shared split subset (decode the a-mean slab at sigma_hat / sqrt(a); the map comes from that
input).

    python baselines/nmap.py train --arm NMAP_CDL --seed 101 --outdir runs/nmap/NMAP_CDL_s101
    python baselines/nmap.py eval --run runs/nmap/NMAP_CDL_s101 --iter 3000 --datasets 6 8 --out runs/base3/NMAP_CDL_s101/eval_it3000
    python baselines/nmap.py verify [--cpu]
"""
import sys, os, time, json, argparse, csv
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cdlnet as C                                           # noqa: E402  (sets paths, chdir to the repo)
import slab_ours as SO                                       # noqa: E402
import base3 as B3                                           # noqa: E402
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets, cv_folds                    # noqa: E402
from rep2rep import neighbours                               # noqa: E402

SMOOTH = 2.0                                                 # px at half resolution (4 px at full resolution)
ARMS = {"NMAP_CDL": dict(net="cdl", train="shuf", lr=1e-4, clip=0.5),
        "NMAP_UNET": dict(net="unet", train="shuf", lr=1e-3, clip=1.0),
        "NMAP_OURS": dict(net="unet", train="subm", lr=1e-3, clip=1.0)}
CFG = dict(L=40, SIGMA_MAX=0.4, P_RAW=0.5, ITERS=3000, BATCH=8, CKPT_EVERY=500, TRAIN_DATASETS=[1, 5], LADDER_DIV=3.0,
           NET_BASE=32, NET_EMB=32)


def _gauss(sig):
    r = int(np.ceil(3 * sig))
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float64) ** 2 / (2 * sig ** 2))
    return g / g.sum()


def shape_map(x, K):
    """x (B, 2(2K+1), H, W) -> (B, 1, H, W) spatial noise shape of the centre slice, mean square 1."""
    c = x[:, 2 * K:2 * K + 2]
    d = (c[..., 0::2, 0::2] - c[..., 0::2, 1::2] - c[..., 1::2, 0::2] + c[..., 1::2, 1::2]) / 2
    v = d.square().sum(1, keepdim=True)                                     # (B, 1, H/2, W/2)
    g = _gauss(SMOOTH).to(v)
    r = (len(g) - 1) // 2
    v = F.conv2d(F.pad(v, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    v = F.conv2d(F.pad(v, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
    v = F.interpolate(v, scale_factor=2, mode="nearest")
    return (v / v.mean(dim=(2, 3), keepdim=True).clamp_min(1e-20)).sqrt()


class CDLNetMap(C.CDLNet):
    def _st(self, re, im, k, sigma):
        t0, t1 = self.tau0[k][None, :, None, None], self.tau1[k][None, :, None, None]
        s = sigma if sigma.dim() == 4 else sigma[:, None, None, None]
        if s.shape[-1] != re.shape[-1]:
            s = F.avg_pool2d(s, self.s)
        t = F.relu(t0 + s * t1)
        mag = (re.square() + im.square() + 1e-12).sqrt()
        g = F.relu(mag - t) / mag
        return re * g, im * g

    def _step(self, zr, zi, yr, yi, sigma, k):
        br, bi = self.B[k - 1](zr, zi)
        ar, ai = self.A[k](br - yr, bi - yi)
        return self._st(zr - ar, zi - ai, k, sigma)


class MapDSM(N2N_DSM):
    """Centre-slice estimator conditioned on map = sigma * shape(input). kind: cdl (direct), unet_direct, unet_score."""

    def __init__(self, K, kind, **kw):
        super().__init__(**kw)
        self.K, self.kind = K, kind

    def _x0(self, x, sigma):
        sigma = sigma.to(x.dtype)
        m = sigma.view(-1, 1, 1, 1) * shape_map(x, self.K)
        if self.kind == "cdl":
            return self.net(x, m, self.K)
        out = self.net(torch.cat([x, m], 1), self.level_coord(sigma))
        if self.kind == "unet_direct":
            return out
        return x[:, 2 * self.K:2 * self.K + 2] + sigma.square().view(-1, 1, 1, 1) * out


def build(arm, sigma_min, K, device):
    a = ARMS[arm]
    if a["net"] == "cdl":
        net, kind = CDLNetMap(C=2 * K + 1), "cdl"
    else:
        net = UNet(in_ch=2 * (2 * K + 1) + 1, out_ch=2, base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"])
        kind = "unet_direct" if a["train"] == "shuf" else "unet_score"
    return MapDSM(K, kind, L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], backbone=net.to(device),
                  param="direct")


def train(args):
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    a = ARMS[args.arm]
    RUN = os.path.join(args.outdir, "foldall")
    assert not os.path.exists(os.path.join(RUN, "train.csv")), "refusing to overwrite " + RUN
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        open(os.path.join(RUN, "train.log"), "a", encoding="utf-8").write(line + "\n")

    CFG["ITERS"] = args.iters
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    S, N = x.shape[:2]
    K = 2
    nb = neighbours(meta, K).to(device)
    sigma_min = float(sig.min()) / CFG["LADDER_DIV"]
    model = build(args.arm, sigma_min, K, device)
    opt = torch.optim.Adam(model.net.parameters(), lr=a["lr"])
    xd, sd = x.to(device), sig.to(device)
    npar = sum(p.numel() for p in model.net.parameters())
    ckpt_cfg = dict(net_type="NMAP", arm=args.arm, slab=K, N=N, L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"],
                    loss="mse", smooth=SMOOTH, params=npar, seed=args.seed, datasets=CFG["TRAIN_DATASETS"], fold=-1,
                    held_out=[], **a)
    json.dump(dict(cfg=CFG, ckpt_cfg=ckpt_cfg, held_out=[], datasets=CFG["TRAIN_DATASETS"], iters=CFG["ITERS"],
                   train_units=[list(m) for m in meta]), open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log(f"NMAP arm={args.arm} seed={args.seed} params={npar} slices={S} N={N} device={device}")
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "train_loss_avg50", "sec"])
    recent, t0 = [], time.time()
    model.net.train()
    for it in range(1, CFG["ITERS"] + 1):
        opt.zero_grad()
        if a["train"] == "subm":
            poss = torch.randint(0, S, (CFG["BATCH"],), device=device)
            loss = SO.loss_subm(model, xd[nb[poss]], sd[poss], CFG["P_RAW"])
        else:
            loss = C.loss_shuf(model, xd, nb, sd, rng.integers(S, size=CFG["BATCH"]), rng, N)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at iteration {it}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), a["clip"])
        opt.step()
        if a["net"] == "cdl":
            model.net.project()
        recent = (recent + [loss.item()])[-50:]
        if it % 50 == 0 or it == CFG["ITERS"]:
            with open(os.path.join(RUN, "train.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, float(np.mean(recent)), time.time() - t0])
        if it % CFG["CKPT_EVERY"] == 0 or it == CFG["ITERS"]:
            log(f"iter {it:>5} train={np.mean(recent):.6f} ({(time.time() - t0) / it:.2f} s/it)")
            torch.save({"state_dict": model.net.state_dict(), "cfg": ckpt_cfg, "train_iters": it},
                       os.path.join(RUN, "ckpt", f"mse_{it:06d}.pkl"))
    log(f"DONE: {CFG['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


def load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    c = blob["cfg"]
    m = build(c["arm"], c["sigma_min"], c["slab"], device)
    m.net.load_state_dict(blob["state_dict"]); m.net.eval()
    return m, c["slab"]


def evaluate(args):
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    assert not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    m, K = load(os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = load_datasets(args.datasets)
    nb, folds, combos = neighbours(meta, K), cv_folds(), B3.subset()
    rows = []
    for i, (d, s) in enumerate(meta):
        res = B3.score(B3.model_decoder(m, device), x[nb[i]].double().numpy(), float(sig[i]), combos)
        rows += B3.rows_of(res, d, s, folds[s], float(sig[i]))
    B3.write(args.out, rows, dict(run=args.run, iter=args.iter, datasets=args.datasets, splits="_common.splits"))
    print("wrote", args.out)


def verify(args):
    """Shape: white noise gives a flat map (rms 1); a noise step gives the step; map scales with sigma only (shape is
    scale-free); the map CDLNet with a constant map equals the scalar CDLNet; every arm's loss backpropagates."""
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    torch.manual_seed(0)
    x = torch.randn(4, 10, 80, 80, dtype=torch.float64)
    sh = shape_map(x, 2)
    print(f"white: shape mean-square {float(sh.square().mean()):.4f}, spatial CV {float(sh.std() / sh.mean()):.3f}")
    assert abs(float(sh.square().mean()) - 1) < 1e-9 and float(sh.std() / sh.mean()) < 0.15
    y = x.clone(); y[..., 40:] *= 3.0
    s2 = shape_map(y, 2)
    q = float(s2[..., 10:70, 50:70].mean() / s2[..., 10:70, 10:30].mean())
    print(f"step x3: right/left shape ratio {q:.2f}")
    assert 2.5 < q < 3.5
    assert torch.allclose(shape_map(5 * x, 2), sh)
    cm = build("NMAP_CDL", 0.01, 2, "cpu"); cs = C.build(0.01, 2, "cpu")
    cs.net.load_state_dict(cm.net.state_dict()); cm.net.eval(); cs.net.eval()
    xf, s = x.float(), torch.tensor([0.02, 0.05, 0.1, 0.2])
    with torch.no_grad():
        a1 = cm.net(xf, s.view(-1, 1, 1, 1).expand(-1, 1, 80, 80).contiguous(), 2)
        a2 = cs.net(xf, s, 2)
    print(f"constant map == scalar CDLNet: max |diff| {float((a1 - a2).abs().max()):.2e}")
    assert float((a1 - a2).abs().max()) < 1e-5
    xs, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    nb = neighbours(meta, 2).to(device); xd, sd = xs.to(device), sig.to(device)
    for arm, a in ARMS.items():
        m = build(arm, float(sig.min()) / 3, 2, device); m.net.train()
        if a["train"] == "subm":
            loss = SO.loss_subm(m, xd[nb[torch.tensor([0, 17], device=device)]], sd[torch.tensor([0, 17], device=device)], 0.5)
        else:
            loss = C.loss_shuf(m, xd, nb, sd, [0, 17], np.random.default_rng(0), xs.shape[1])
        loss.backward()
        g = sum(float(p.grad.abs().sum()) for p in m.net.parameters() if p.grad is not None)
        print(f"{arm}: loss {loss.item():.4g}, |grad| {g:.3g}, params {sum(p.numel() for p in m.net.parameters())}")
        assert np.isfinite(g) and g > 0
    print("VERIFY OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--arm", required=True, choices=list(ARMS))
    t.add_argument("--seed", type=int, default=101)
    t.add_argument("--outdir", required=True)
    t.add_argument("--iters", type=int, default=CFG["ITERS"])
    t.add_argument("--cpu", action="store_true")
    e = sp.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--iter", type=int, required=True)
    e.add_argument("--datasets", type=int, nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--cpu", action="store_true")
    v = sp.add_parser("verify")
    v.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    {"train": train, "eval": evaluate, "verify": verify}[args.cmd](args)


if __name__ == "__main__":
    main()
