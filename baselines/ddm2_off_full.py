# -*- coding: utf-8 -*-
"""DDM2 (aligned, baselines/ddm2_off.py) with the official stage-III training budget: PRO1 Amendment 8 (exploratory
sensitivity run, one seed). Everything as ddm2_off.py except the stage-III optimisation, set to the official config
(config/hardi_150.json of github.com/StanfordMIMI/DDM2): 100 000 iterations, batch 32 images, Adam lr 1e-4, no
gradient clipping, no EMA; checkpoints every 10 000. A batch is 32 random (slice, repetition) images (official: 32
slices). Same network (U-Net 32/32) and the same stage I as DDM2OFF_s<seed>. Checkpoints are written as
<outdir>/stage3/ckpt/ddm2off_<it>.pkl, so `ddm2_off.py pro1` scores them unchanged.

    python baselines/ddm2_off_full.py --stage1-run runs/pro1/DDM2_s101 --seed 101 --outdir runs/pro1/DDM2FULL_s101 --datasets <ids>
"""
import os, sys, time, json, argparse, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
import ddm2_off as D                                         # noqa: E402
import torch                                                 # noqa: E402
import torch.nn.functional as F                              # noqa: E402
from unet import UNet                                        # noqa: E402

FULL = dict(ITERS=100000, BATCH_IMAGES=32, LR=1e-4, GRAD_CLIP=None, CKPT_EVERY=10000, EMA=None,
            NET_BASE=D.CFG["NET_BASE"], NET_EMB=D.CFG["NET_EMB"], STAGE1_ITER=D.CFG["STAGE1_ITER"],
            T=D.T, SCHEDULE=D.CFG["SCHEDULE"], FLIPS=D.CFG["FLIPS"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-run", required=True); ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--outdir", required=True); ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    import ddm2, ddm2_cur
    from _data import load_datasets, parse_id
    if args.smoke:
        FULL["ITERS"] = FULL["CKPT_EVERY"] = args.smoke
    args.datasets = [parse_id(d) for d in args.datasets]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    RUN = os.path.join(args.outdir, "stage3")
    assert not os.path.exists(os.path.join(RUN, "train.csv")), "refusing to overwrite " + RUN
    os.makedirs(os.path.join(RUN, "ckpt"), exist_ok=True)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    x, meta, sig = load_datasets(args.datasets)
    c = D.norm_consts(x, meta)
    ddm2_cur.CFG["STAGE1_ITER"] = FULL["STAGE1_ITER"]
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
        tms[i] = D.match(Xn[i], yn[i])
    del m1
    n0 = int((tms == 0).sum()); tms.clamp_(min=1)
    S_, N, _, H, W = Xn.shape
    Xf, yf, tf = Xn.reshape(-1, 2, H, W), yn.reshape(-1, 2, H, W), tms.reshape(-1)      # images (slice, repetition)
    net = UNet(in_ch=2, out_ch=2, base_out=FULL["NET_BASE"], emb_dim=FULL["NET_EMB"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=FULL["LR"])
    q = np.percentile(tms.numpy(), [0, 5, 50, 95, 100]).tolist()
    cfg = dict(net_type="UNet_direct_x0", objective="ddm2_official_stage3", N=N, base_out=FULL["NET_BASE"],
               emb_dim=FULL["NET_EMB"], seed=args.seed, datasets=list(args.datasets), stage1_run=args.stage1_run,
               stage1_iter=FULL["STAGE1_ITER"], schedule=FULL["SCHEDULE"], T=D.T, budget="official (Amendment 8)")
    json.dump(dict(cfg=FULL, ckpt_cfg=cfg, datasets=list(args.datasets), matched_state_quantiles_0_5_50_95_100=q,
                   matched_state_zero_clamped=n0), open(os.path.join(RUN, "config.json"), "w"), indent=2)
    log = lambda m: (print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True),
                     open(os.path.join(RUN, "train.log"), "a", encoding="utf-8").write(f"[{time.strftime('%H:%M:%S')}] {m}\n"))
    log(f"data {tuple(Xn.shape)}; matched t quantiles 0/5/50/95/100 % = {q}; t = 0 clamped to 1: {n0}")
    with open(os.path.join(RUN, "train.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["iter", "loss_avg50", "sec"])
    recent, t0 = [], time.time()
    for it in range(1, FULL["ITERS"] + 1):
        pick = torch.from_numpy(rng.integers(0, Xf.shape[0], FULL["BATCH_IMAGES"]))
        X, yb, tm = Xf[pick].to(dev), yf[pick].to(dev), tf[pick]
        t = int(rng.integers(1, D.T + 1))
        u = torch.from_numpy(rng.uniform(D.S["sap"][t], D.S["sap"][t - 1], size=X.shape[0])).float().to(dev)
        perm = torch.randperm(H * W, device=dev)
        xi = D.train_input(X, yb, tm, u, perm)
        opt.zero_grad()
        loss = F.mse_loss(net(xi, u), X)
        loss.backward(); opt.step()
        recent = (recent + [loss.item()])[-50:]
        if it % 50 == 0:
            with open(os.path.join(RUN, "train.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, float(np.mean(recent)), time.time() - t0])
        if it % 1000 == 0 and it % FULL["CKPT_EVERY"]:
            print(f"[{time.strftime('%H:%M:%S')}] iter {it} loss={np.mean(recent):.6g}", flush=True)
        if it % FULL["CKPT_EVERY"] == 0 or it == FULL["ITERS"]:
            log(f"stage3 iter {it} loss={np.mean(recent):.6g}")
            torch.save({"state_dict": net.state_dict(), "cfg": cfg, "train_iters": it},
                       os.path.join(RUN, "ckpt", f"ddm2off_{it:06d}.pkl"))
    log(f"DONE stage3: {FULL['ITERS']} iterations in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
