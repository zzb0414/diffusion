# -*- coding: utf-8 -*-
"""DDM2 on the current protocol (Archive/BASE3/PREREGISTRATION.md): BASE-DDM2 retrained on datasets 1 + 5, scored on
the BASE3 split subset.

  stage1  classic Noise2Noise per repetition, blind (no sigma input): N2N_DSM(blind) with loss_multireal (leave-one-out
          target, MSE, p_raw 1 = no added noise), the DEC "blind" recipe; U-Net 32/32, Adam 1e-3, batch 8, clip 1,
          3000 iterations. Stage I is used at 2000 iterations, as in BASE-DDM2 (fixed in advance, not selected).
  stage3  ddm2.py's stage III unchanged except the data: a score network trained by denoising score matching on the
          stage-I outputs of every repetition of every training slice (levels 0.005..0.4, weight (sigma_ref/sigma)^2),
          3000 iterations, checkpoints every 500.
  eval    per test slice: stage I -> II (sigma_m = std of y - Phi_I(y), per repetition) -> III (walk_to, 20 steps,
          eta = 1, floor 0.005: a posterior sample) for each repetition, as published (DDM2 denoises each volume);
          the A-half estimate is the mean of its repetitions' outputs; dial e = x0a + r (A-mean - x0a). Same masks,
          noise power, references and r grid as base3.score.

    python baselines/ddm2_cur.py stage1 --seed 101 --outdir runs/ddm2cur/s101
    python baselines/ddm2_cur.py stage3 --seed 101 --outdir runs/ddm2cur/s101
    python baselines/ddm2_cur.py eval --run runs/ddm2cur/s101 --iter 3000 --datasets 6 8 --out runs/base3/DDM2_s101/eval_it3000
"""
import os, sys, time, json, math, argparse, csv
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common                                               # noqa: E402  (paths)
import torch                                                 # noqa: E402
from scipy.ndimage import gaussian_filter                    # noqa: E402
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets, cv_folds, parse_id          # noqa: E402
from _ratio_core import RATIOS, A_SIZES, cmag                # noqa: E402
import ddm2                                                  # noqa: E402  (stage III settings)
import base3 as B3                                           # noqa: E402

CFG = dict(L=40, SIGMA_MAX=0.4, ITERS=3000, BATCH=8, LR=1e-3, GRAD_CLIP=1.0, NET_BASE=32, NET_EMB=32, CKPT_EVERY=500,
           TRAIN_DATASETS=[1, 5], STAGE1_ITER=2000)


def _log(RUN, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    open(os.path.join(RUN, "train.log"), "a", encoding="utf-8").write(line + "\n")


def stage1(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    RUN = os.path.join(args.outdir, "stage1")
    assert not os.path.exists(os.path.join(RUN, "train.csv")), "refusing to overwrite " + RUN
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)
    torch.manual_seed(args.seed)
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    S, N = x.shape[:2]
    net = UNet(in_ch=2, out_ch=2, base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"]).to(dev)
    sigma_min = float(sig.min())
    m = N2N_DSM(L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], backbone=net, blind=True)
    opt = torch.optim.Adam(net.parameters(), lr=CFG["LR"])
    xd, sd = (x if args.data_on_cpu else x.to(dev)), sig.to(dev)       # PRO1 --data-on-cpu: 8 GB GPU
    cfg = dict(net_type="N2N_DSM", noise_label="total", objective="multireal", blind=True, p_raw=1.0, loss="mse", N=N,
               L=CFG["L"], sigma_min=sigma_min, sigma_max=CFG["SIGMA_MAX"], base_out=CFG["NET_BASE"], emb_dim=CFG["NET_EMB"],
               seed=args.seed, datasets=CFG["TRAIN_DATASETS"], fold=-1, held_out=[])
    json.dump(dict(cfg=CFG, ckpt_cfg=cfg, datasets=CFG["TRAIN_DATASETS"], held_out=[]),
              open(os.path.join(RUN, "config.json"), "w"), indent=2)
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "loss_avg50", "sec"])
    recent, t0 = [], time.time()
    for it in range(1, CFG["ITERS"] + 1):
        poss = torch.randint(0, S, (CFG["BATCH"],), device=dev)
        packed = xd[poss.to(xd.device)].reshape(len(poss), -1, *x.shape[-2:]).to(dev)
        loss = m.loss_multireal(packed, loss="mse", sigma_y=sd[poss], p_raw=1.0)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["GRAD_CLIP"]); opt.step()
        recent = (recent + [loss.item()])[-50:]
        if it % 50 == 0:
            with open(os.path.join(RUN, "train.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, float(np.mean(recent)), time.time() - t0])
        if it % CFG["CKPT_EVERY"] == 0 or it == CFG["ITERS"]:
            _log(RUN, f"stage1 iter {it} loss={np.mean(recent):.6f}")
            torch.save({"state_dict": net.state_dict(), "cfg": cfg, "train_iters": it},
                       os.path.join(RUN, "ckpt", f"mse_{it:06d}.pkl"))
    _log(RUN, f"DONE stage1: {CFG['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


def load_stage1(run, dev):
    blob = torch.load(os.path.join(run, "stage1", "ckpt", f"mse_{CFG['STAGE1_ITER']:06d}.pkl"), map_location=dev,
                      weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    m = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net, blind=True)
    net.load_state_dict(blob["state_dict"]); net.eval()
    return m


def stage3(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    RUN = os.path.join(args.outdir, "stage3")
    assert not os.path.exists(os.path.join(RUN, "train.csv")), "refusing to overwrite " + RUN
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)
    torch.manual_seed(args.seed)
    x, meta, sig = load_datasets(CFG["TRAIN_DATASETS"])
    m1 = load_stage1(args.outdir, dev)
    pseudo = torch.stack([ddm2.stage12(m1, x[i], dev, float(sig[i]))[0].cpu() if args.data_on_cpu else ddm2.stage12(m1, x[i], dev, float(sig[i]))[0]
                          for i in range(len(meta))])    # (S, N, 2, H, W); PRO1 --data-on-cpu keeps it in CPU memory
    del m1
    D = ddm2.CFG
    net = UNet(in_ch=2, out_ch=2, base_out=D["NET_BASE"], emb_dim=D["NET_EMB"]).to(dev)
    m = N2N_DSM(L=D["L"], sigma_min=D["SIG_LO"], sigma_max=D["SIGMA_MAX"], backbone=net)
    opt = torch.optim.Adam(net.parameters(), lr=D["LR"])
    sigma_ref = float(torch.exp(torch.log(sig).mean()))
    cfg = dict(net_type="N2N_DSM", noise_label="total", objective="ddm2_stage3", N=x.shape[1], L=D["L"],
               sigma_min=D["SIG_LO"], sigma_max=D["SIGMA_MAX"], base_out=D["NET_BASE"], emb_dim=D["NET_EMB"], loss="ddm2",
               seed=args.seed, datasets=CFG["TRAIN_DATASETS"], fold=-1, held_out=[], stage1_iter=CFG["STAGE1_ITER"])
    json.dump(dict(cfg=CFG, ddm2_cfg=D, ckpt_cfg=cfg, datasets=CFG["TRAIN_DATASETS"], held_out=[]),
              open(os.path.join(RUN, "config.json"), "w"), indent=2)
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "loss_avg50", "sec"])
    lo, hi = math.log(D["SIG_LO"]), math.log(D["SIGMA_MAX"])
    recent, t0 = [], time.time()
    for it in range(1, CFG["ITERS"] + 1):
        pick = torch.randint(0, len(meta), (D["BATCH"],), device=dev)
        xc = pseudo[pick.to(pseudo.device)].reshape(-1, 2, *x.shape[-2:]).to(dev)
        s = torch.exp(lo + torch.rand(xc.shape[0], device=dev) * (hi - lo))
        xn = xc + s.view(-1, 1, 1, 1) * torch.randn_like(xc)
        w = (sigma_ref / s) ** 2
        loss = (w * ((m._x0(xn, s) - xc) ** 2).mean(dim=(1, 2, 3))).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), D["GRAD_CLIP"]); opt.step()
        recent = (recent + [loss.item()])[-50:]
        if it % 50 == 0:
            with open(os.path.join(RUN, "train.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, float(np.mean(recent)), time.time() - t0])
        if it % CFG["CKPT_EVERY"] == 0 or it == CFG["ITERS"]:
            _log(RUN, f"stage3 iter {it} loss={np.mean(recent):.6f}")
            torch.save({"state_dict": net.state_dict(), "cfg": cfg, "train_iters": it},
                       os.path.join(RUN, "ckpt", f"ddm2_{it:06d}.pkl"))
    _log(RUN, f"DONE stage3: {CFG['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


def score_post(x0_rep, ens, combos_by_a):
    """Per-repetition estimates x0_rep (N, 2, H, W) -> {(a, region): {r: n_eff}} on the split subset; the arithmetic of
    base3.score with x0a = mean of the A-half outputs."""
    N, _, H, W = ens.shape
    mean10 = ens.mean(0)
    vpix = ((((ens - mean10) ** 2).sum(0)) / (N - 1)).mean(0)
    smooth = gaussian_filter(cmag(mean10), 3.0)
    masks = {"signal": smooth > np.median(smooth), "all": np.ones((H, W), bool)}
    s2 = {r: float(vpix[v].mean()) for r, v in masks.items()}
    res = {}
    for a in combos_by_a:                       # ASL: A_SIZES (same order); PRO1: base3.PRO1_A
        combos = combos_by_a[a]
        WA = np.zeros((len(combos), N)); WB = np.zeros((len(combos), N))
        for i, c in enumerate(combos):
            WA[i, list(c)] = 1.0 / a
            WB[i, [j for j in range(N) if j not in c]] = 1.0 / (N - a)
        ref = (WB @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
        van = (WA @ ens.reshape(N, -1)).reshape(-1, 2, H, W)
        x0a = (WA @ x0_rep.reshape(N, -1)).reshape(-1, 2, H, W)
        for rg in masks:
            res[(a, rg)] = {}
        for r in RATIOS:
            e = x0a + r * (van - x0a)
            d2 = ((e - ref) ** 2).mean(1)
            for rg, v in masks.items():
                mse = float((d2[:, v].mean(1) - s2[rg] / (N - a)).mean())
                res[(a, rg)][r] = s2[rg] / mse if mse > 0 else float("inf")
    return res


def evaluate(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(os.path.join(args.run, "stage3", "config.json"), encoding="utf-8"))
    assert not set(cfg["datasets"]) & set(args.datasets), "test data used in training"
    m1 = load_stage1(args.run, dev)
    blob = torch.load(os.path.join(args.run, "stage3", "ckpt", f"ddm2_{args.iter:06d}.pkl"), map_location=dev,
                      weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    model = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net)
    net.load_state_dict(blob["state_dict"]); net.eval()
    x, meta, sig = load_datasets(args.datasets)
    folds, combos = cv_folds(), B3.subset()
    rows = []
    for i, (d, s) in enumerate(meta[:args.smoke or None]):
        yt = x[i].float()
        with torch.no_grad():
            phi, sig_m = ddm2.stage12(m1, yt, dev, float(sig[i]))
            g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * d + s)
            x0 = torch.cat([model.walk_to(yt[j], float(sig_m[j]), 0.0, steps=ddm2.CFG["WALK_STEPS"], eta=1.0,
                                          sigma_floor=ddm2.CFG["SIG_LO"], generator=g, device=dev).cpu()
                            for j in range(yt.shape[0])]).double().numpy()
        res = score_post(x0, x[i].double().numpy(), combos)
        rows += B3.rows_of(res, d, s, folds[s], float(sig[i]))
    B3.write(args.out, rows, dict(run=args.run, iter=args.iter, datasets=args.datasets, splits="_common.splits",
                                  inference="per repetition, walk_to 20 steps eta 1"))
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stage1", "stage3"):
        t = sp.add_parser(name)
        t.add_argument("--seed", type=int, default=101)
        t.add_argument("--outdir", required=True)
        t.add_argument("--smoke", type=int, default=0, help="smoke tests only: iterations (stage I then used at that iteration)")
        t.add_argument("--datasets", type=parse_id, nargs="+", default=None, help="PRO1: training scans (default: 1 5)")
        t.add_argument("--data-on-cpu", action="store_true", help="PRO1: keep the training data in CPU memory")
    e = sp.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--iter", type=int, required=True)
    e.add_argument("--datasets", type=int, nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--smoke", type=int, default=0, help="smoke tests only: stage-I iteration and number of slices")
    args = ap.parse_args()
    if getattr(args, "datasets", None) and args.cmd != "eval":
        CFG["TRAIN_DATASETS"] = args.datasets
    if args.smoke:
        CFG["ITERS"] = CFG["CKPT_EVERY"] = CFG["STAGE1_ITER"] = args.smoke
    {"stage1": stage1, "stage3": stage3, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
