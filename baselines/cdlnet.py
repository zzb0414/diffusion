# -*- coding: utf-8 -*-
"""CDL2x2 (Archive/CDL2x2/PREREGISTRATION.md): network (our U-Net vs CDLNet) x training (ours vs Rep2Rep-Shuffle's).

CDLNet is written from the papers' description (Janjusevic et al.; Luo et al., MRM 2026), not from their code (PolyForm
Noncommercial): unrolled ISTA on a complex convolutional dictionary,

    z(0) = ST(A(0) y, tau(0)),  z(k) = ST(z(k-1) - A(k) (B(k) z(k-1) - y), tau(k)),  x = D z(K),
    tau(k) = relu(tau0(k) + sigma * tau1(k))  (per subband),  ST(z, t) = z * relu(|z| - t) / |z|  (complex),

K = 30, 5x5 kernels, stride 2, untied A(k) / B(k), image mean removed and added back. The 2.5D slab (slices z-K..z+K
of the same repetition group) enters as 2K + 1 complex channels, as for our U-Net and R2R-SHUF3D; D synthesizes the
centre slice. M = 84 subbands gives 1.27 M parameters (their 3D CDLNet: 1.28 M). Filters are projected to norm <= 1
after every step, as in CDLNet. The net is a direct (x0) estimator for both trainings.

  --train subm   our SUBM recipe: slab_ours.loss_subm (m ~ m, complementary target, noise ladder p_raw 0.5,
                 ladder bottom min sigma_hat / 3); B x N samples per step, as SUBM3D
  --train shuf   Rep2Rep-Shuffle: rep2rep.draw("shuf"), input = A-mean of the slab, target = B-mean of the centre slice,
                 sigma_hat / sqrt(|A|), no added noise; B samples per step, as SHUF3D

Same data, batch 8, 3000 iterations, checkpoints every 500. Adam 1e-4, grad clip 0.5 (amendment: 1e-3 / clip 1 diverged). Eval: rep2rep.score_slice,
--infer pre (decode the a-mean at sigma_hat / sqrt(a), dial r).

    python baselines/cdlnet.py train --train subm --seed 101 --outdir runs/cdl/CDL_SUBM_s101
    python baselines/cdlnet.py eval --run runs/cdl/CDL_SUBM_s101 --iter 3000 --datasets 6 8 --out runs/cdl/CDL_SUBM_s101/eval_it3000
    python baselines/cdlnet.py verify [--cpu]
"""
import sys, os, time, json, argparse, csv
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DIFF = r"C:\Users\zhibo.zhu\OneDrive - UIH Group\Documents\Jupyter\diffusion"
sys.path.insert(0, DIFF); os.chdir(DIFF)
sys.path.insert(0, os.path.join(DIFF, "experiments")); sys.path.insert(0, os.path.join(DIFF, "baselines"))
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets, cv_folds, parse_id          # noqa: E402
from _ratio_core import RATIOS                               # noqa: E402
from rep2rep import neighbours, score_slice, draw            # noqa: E402
from slab_ours import loss_subm                              # noqa: E402

CFG = dict(L=40, SIGMA_MAX=0.4, P_RAW=0.5, ITERS=3000, BATCH=8, LR=1e-4, GRAD_CLIP=0.5, CKPT_EVERY=500,
           TRAIN_DATASETS=[1, 5], LADDER_DIV={"subm": 3.0, "shuf": 3.0}, M=84, ITS=30, P=5, STRIDE=2)


class CConv(nn.Module):
    """Complex conv (cin -> cout) or its transpose, as two real weights; tensors are (re, im) pairs."""

    def __init__(self, cin, cout, p, s, transpose, w=None):
        super().__init__()
        shape = (cin, cout, p, p) if transpose else (cout, cin, p, p)
        self.wr = nn.Parameter(w[0].clone() if w is not None else torch.randn(shape) / p)
        self.wi = nn.Parameter(w[1].clone() if w is not None else torch.randn(shape) / p)
        self.s, self.t, self.pad = s, transpose, (p - 1) // 2

    def forward(self, re, im):
        if self.t:
            f = lambda x, w: F.conv_transpose2d(x, w, stride=self.s, padding=self.pad, output_padding=self.s - 1)
        else:
            f = lambda x, w: F.conv2d(x, w, stride=self.s, padding=self.pad)
        return f(re, self.wr) - f(im, self.wi), f(re, self.wi) + f(im, self.wr)

    @torch.no_grad()
    def project(self):                            # each filter (one subband, all channels, re + im) to norm <= 1
        n = (self.wr.square().sum((1, 2, 3), keepdim=True)          # dim 0 is the subband in both layouts
             + self.wi.square().sum((1, 2, 3), keepdim=True)).sqrt().clamp_min(1.0)
        self.wr.div_(n); self.wi.div_(n)


class CDLNet(nn.Module):
    def __init__(self, C, C_out=1, M=CFG["M"], K=CFG["ITS"], p=CFG["P"], s=CFG["STRIDE"]):
        super().__init__()
        self.C, self.s, self.K = C, s, K
        g = torch.Generator().manual_seed(0)
        w = (torch.randn(M, C, p, p, generator=g), torch.randn(M, C, p, p, generator=g))   # (M, C): conv and its adjoint
        n = (w[0].square().sum((1, 2, 3), keepdim=True) + w[1].square().sum((1, 2, 3), keepdim=True)).sqrt()
        w = (w[0] / n, w[1] / n)
        L = self._lipschitz(w, p, s)              # step 1 / L folded into A, as in CDLNet's initialization
        wa = (w[0] / L, -w[1] / L)                # A = B^H / L: conjugate weights (complex adjoint)
        self.A = nn.ModuleList([CConv(C, M, p, s, False, wa) for _ in range(K + 1)])
        self.B = nn.ModuleList([CConv(M, C, p, s, True, w) for _ in range(K)])
        self.D = CConv(M, C_out, p, s, True, (w[0][:, :C_out].clone(), w[1][:, :C_out].clone()))
        self.tau0 = nn.Parameter(torch.zeros(K + 1, M))
        self.tau1 = nn.Parameter(torch.full((K + 1, M), 0.5 / L))

    @staticmethod
    @torch.no_grad()
    def _lipschitz(w, p, s, H=32, its=50):
        M, C = w[0].shape[:2]
        b, a = CConv(M, C, p, s, True, w), CConv(C, M, p, s, False, (w[0], -w[1]))
        re, im = torch.randn(1, M, H // s, H // s), torch.randn(1, M, H // s, H // s)
        for _ in range(its):
            r2, i2 = a(*b(re, im))
            n = (r2.square().sum() + i2.square().sum()).sqrt()
            re, im = r2 / n, i2 / n
        return float(n)

    def _st(self, re, im, k, sigma):
        t = F.relu(self.tau0[k] + sigma[:, None] * self.tau1[k])[:, :, None, None]
        mag = (re.square() + im.square() + 1e-12).sqrt()
        g = F.relu(mag - t) / mag
        return re * g, im * g

    def _step(self, zr, zi, yr, yi, sigma, k):
        br, bi = self.B[k - 1](zr, zi)
        ar, ai = self.A[k](br - yr, bi - yi)
        return self._st(zr - ar, zi - ai, k, sigma)

    def forward(self, x, sigma, centre):
        """x (B, 2C, H, W) as [Re0, Im0, Re1, Im1, ...]; sigma (B,); returns the centre slice (B, 2, H, W)."""
        B, _, H, W = x.shape
        ph, pw = (-H) % self.s, (-W) % self.s
        v = x.view(B, self.C, 2, H, W)
        mu = v.mean(dim=(1, 3, 4), keepdim=True)
        v = F.pad(v - mu, (0, pw, 0, ph))
        yr, yi = v[:, :, 0], v[:, :, 1]
        zr, zi = self._st(*self.A[0](yr, yi), 0, sigma)
        for k in range(1, self.K + 1):
            if self.training and torch.is_grad_enabled():
                zr, zi = checkpoint(self._step, zr, zi, yr, yi, sigma, k, use_reentrant=False)
            else:
                zr, zi = self._step(zr, zi, yr, yi, sigma, k)
        xr, xi = self.D(zr, zi)
        out = torch.stack([xr[:, 0], xi[:, 0]], 1)[..., :H, :W]
        return out + mu[:, 0]

    @torch.no_grad()
    def project(self):
        for m in list(self.A) + list(self.B) + [self.D]:
            m.project()
        self.tau0.clamp_(min=0.0); self.tau1.clamp_(min=0.0)


class CDLDSM(N2N_DSM):
    """N2N_DSM shell (noise ladder, _tweedie_total) around a direct CDLNet estimator of the centre slice."""

    def __init__(self, K, **kw):
        super().__init__(**kw)
        self.K = K

    def _x0(self, x, sigma):
        return self.net(x, sigma.to(x.dtype), self.K)


def build(sigma_min, K, device):
    net = CDLNet(C=2 * K + 1).to(device)
    return CDLDSM(K, L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], backbone=net, param="direct")


def loss_shuf(model, xd, nb, sd, idx, rng, N):
    """Rep2Rep-Shuffle samples exactly as rep2rep.train (one per slice index)."""
    inp, tgt, sg = [], [], []
    for i in idx:
        A, B = draw("shuf", N, rng)
        inp.append(xd[nb[i]][:, A].mean(1).reshape(-1, *xd.shape[-2:]))
        tgt.append(xd[i, B].mean(0))
        sg.append(sd[i] / np.sqrt(len(A)))
    inp, tgt, sg = torch.stack(inp).to(sd.device), torch.stack(tgt).to(sd.device), torch.stack(sg)   # PRO1: data may be on CPU
    return ((model._x0(inp, sg) - tgt) ** 2).mean()


def train(args):
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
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
    if args.lr is not None:
        CFG["LR"] = args.lr
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    if args.slices:
        x, meta, sig = x[:args.slices], meta[:args.slices], sig[:args.slices]
    S, N = x.shape[:2]
    nb = neighbours(meta, args.slab).to(device)
    sigma_min = float(sig.min()) / CFG["LADDER_DIV"][args.train]
    model = build(sigma_min, args.slab, device)
    opt = torch.optim.Adam(model.net.parameters(), lr=CFG["LR"])
    xd, sd = (x if args.data_on_cpu else x.to(device)), sig.to(device)   # PRO1 --data-on-cpu: 8 GB GPU
    nbx = nb.cpu() if args.data_on_cpu else nb
    npar = sum(p.numel() for p in model.net.parameters())
    ckpt_cfg = dict(net_type="CDLNet", noise_label="total", objective="cdl_" + args.train, train=args.train,
                    slab=args.slab, N=N, L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], loss="mse",
                    p_raw=CFG["P_RAW"] if args.train == "subm" else None, param="direct", M=CFG["M"], its=CFG["ITS"],
                    params=npar, seed=args.seed, datasets=CFG["TRAIN_DATASETS"], fold=-1, held_out=[])
    json.dump(dict(cfg=CFG, ckpt_cfg=ckpt_cfg, held_out=[], train_slices=sorted({s for _, s in meta}),
                   datasets=CFG["TRAIN_DATASETS"], iters=CFG["ITERS"], train_units=[list(m) for m in meta]),
              open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log(f"CDL train={args.train} slab={args.slab} seed={args.seed} params={npar} slices={S} N={N} "
        f"ladder {sigma_min:.4f}..{CFG['SIGMA_MAX']} device={device}")
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "train_loss_avg50", "sec"])
    recent, t0 = [], time.time()
    model.net.train()
    for it in range(1, CFG["ITERS"] + 1):
        opt.zero_grad()
        if args.train == "subm":
            poss = torch.randint(0, S, (CFG["BATCH"],), device=device)
            loss = loss_subm(model, xd[nbx[poss.to(nbx.device)]].to(device), sd[poss], CFG["P_RAW"])
        else:
            loss = loss_shuf(model, xd, nbx, sd, rng.integers(S, size=CFG["BATCH"]), rng, N)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at iteration {it}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), CFG["GRAD_CLIP"])
        opt.step()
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
    assert c["net_type"] == "CDLNet"
    m = build(c["sigma_min"], c["slab"], device)
    m.net.load_state_dict(blob["state_dict"]); m.net.eval()
    return m, c["slab"]


def evaluate(args):
    assert not os.path.exists(os.path.join(args.out, "neff.csv")), "refusing to overwrite " + args.out
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cfg = json.load(open(os.path.join(args.run, "foldall", "config.json"), encoding="utf-8"))
    assert cfg["held_out"] == [] and not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    model, K = load(os.path.join(args.run, "foldall", "ckpt", "mse_%06d.pkl" % args.iter), device)
    x, meta, sig = load_datasets(args.datasets)
    nb = neighbours(meta, K)
    folds = cv_folds()
    rows = []
    for i, (d, s) in enumerate(meta):
        res = score_slice(model, x[nb[i]].to(device), float(sig[i]), device, "pre")
        for (a, rg), v in res.items():
            rows.append(dict(dataset=d, slice=s, fold=folds[s], sigma_hat=float(sig[i]), a=a, region=rg,
                             **{f"neff_r{r:.4f}": v[r] for r in RATIOS}))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "neff.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(run=args.run, iter=args.iter, infer="pre", datasets=args.datasets),
              open(os.path.join(args.out, "eval_config.json"), "w"), indent=2)
    print("wrote", args.out, len(rows), "rows")


def verify(args):
    """Parameter count; shapes; mean equivariance; the threshold rises with sigma; filters projected; both losses run."""
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    torch.manual_seed(0)
    m = build(0.01, 2, device)
    net = m.net
    npar = sum(p.numel() for p in net.parameters())
    print(f"params {npar} (their 3D CDLNet 1.28 M)")
    assert 1.2e6 < npar < 1.35e6
    x = torch.randn(3, 10, 80, 80, device=device) * 0.05
    s = torch.tensor([0.02, 0.05, 0.1], device=device)
    net.eval()
    with torch.no_grad():
        o = m._x0(x, s)
        assert o.shape == (3, 2, 80, 80)
        c = torch.tensor([0.3, -0.2], device=device).view(1, 2, 1, 1)
        o2 = m._x0(x + c.repeat(1, 5, 1, 1), s)
        print(f"constant-offset equivariance: max |diff| {float((o2 - o - c).abs().max()):.2e}")
        assert float((o2 - o - c).abs().max()) < 1e-4
        hi = m._x0(x, s * 50)                     # very high sigma: everything thresholded -> the image mean
        mu = x.view(3, 5, 2, 80, 80).mean(dim=(1, 3, 4))
        print(f"sigma -> large gives the mean: max |diff| {float((hi - mu[:, :, None, None]).abs().max()):.2e}")
        assert float((hi - mu[:, :, None, None]).abs().max()) < 1e-5
    net.train()
    xs, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    nb = neighbours(meta, 2).to(device)
    xd, sd = xs.to(device), sig.to(device)
    poss = torch.tensor([0, 17], device=device)
    l1 = loss_subm(m, xd[nb[poss]], sd[poss], CFG["P_RAW"]); l1.backward()
    l2 = loss_shuf(m, xd, nb, sd, [0, 17], np.random.default_rng(0), xs.shape[1]); l2.backward()
    g = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    print(f"losses subm {l1.item():.4g}, shuf {l2.item():.4g}; |grad| {g:.3g}")
    assert np.isfinite(g) and g > 0
    with torch.no_grad():
        for p in net.A[3].parameters():
            p.mul_(10)
    net.project()
    wr, wi = net.A[3].wr, net.A[3].wi
    nrm = (wr.square().sum((1, 2, 3)) + wi.square().sum((1, 2, 3))).sqrt()
    assert float(nrm.max()) <= 1 + 1e-5
    print("VERIFY OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--train", required=True, choices=["subm", "shuf"])
    t.add_argument("--slab", type=int, default=2)
    t.add_argument("--seed", type=int, default=101)
    t.add_argument("--outdir", required=True)
    t.add_argument("--iters", type=int, default=CFG["ITERS"], help="smoke tests only")
    t.add_argument("--slices", type=int, default=0, help="smoke tests only: first n training slices")
    t.add_argument("--cpu", action="store_true")
    t.add_argument("--lr", type=float, default=None, help="stability checks only")
    t.add_argument("--datasets", type=parse_id, nargs="+", default=None, help="PRO1: training scans (default: 1 5)")
    t.add_argument("--data-on-cpu", action="store_true", help="PRO1: keep the training data in CPU memory")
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
