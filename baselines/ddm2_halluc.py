# -*- coding: utf-8 -*-
"""DDM2 hallucination check (user 2026-11-19; descriptive supplement, not pre-registered).

DDM2 returns a posterior SAMPLE per repetition. Re-running it with different random seeds on the same input shows
which detail is drawn from the prior and not determined by the data: an estimator (ours, BM4D, CDLNet) is deterministic
and has zero spread. Theory: E|sample - x|^2 = E|post. mean - x|^2 + posterior variance, so averaging K independent
samples gives err_K = err_inf + v / K; v / err_1 is the share of a single sample's error that is sampling (made-up
detail), and err_inf the error DDM2 would have as an estimator.

  run  (GPU) BASE3 test scans 6 + 8, every slice, the fixed DDM2 (runs/ddm2cur/s101, it 3000), seeds k = 0..K-1
       (k = 0 reproduces baselines/ddm2_cur.py eval exactly). Scores, with ddm2_cur.score_post on the BASE3 split
       subset: each single seed (single_k<k>) and the average of the first 2, 4, 8 seeds (avg<K>). Per slice, the
       seed variance of the per-repetition samples in the signal region / sigma_hat^2 -> spread.jsonl. The central
       slice's samples -> central_ds<d>.npz (for the figure).
  fig  (CPU) per scan, central slice, a = 1: input | 3 single samples | mean of 8 | ours | reference (other 9);
       second row: seed spread map, sample - sample, and errors vs the independent reference. Summary -> summary.txt.

    python baselines/ddm2_halluc.py run --out runs/base3/DDM2_halluc
    CUDA_VISIBLE_DEVICES=-1 python baselines/ddm2_halluc.py fig --out runs/base3/DDM2_halluc --figdir E:/.../asl_figures/ddm2_halluc
"""
import os, sys, json, time, argparse, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _common                                               # noqa: E402,F401  (paths)
import torch                                                 # noqa: E402
from scipy.ndimage import gaussian_filter                    # noqa: E402
from unet import UNet                                        # noqa: E402
from n2n import N2N_DSM                                      # noqa: E402
from _data import load_datasets, cv_folds                    # noqa: E402
from _ratio_core import cmag                                 # noqa: E402
import ddm2, ddm2_cur                                        # noqa: E402
import base3 as B3                                           # noqa: E402

RUN, ITER, DATASETS, K = "runs/ddm2cur/s101", 3000, (6, 8), 8


def signal_mask(ens):
    sm = gaussian_filter(cmag(ens.mean(0)), 3.0)
    return sm > np.median(sm)


def run(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert not glob.glob(os.path.join(args.out, "*", "neff.csv")), "refusing to overwrite " + args.out
    os.makedirs(args.out, exist_ok=True)
    m1 = ddm2_cur.load_stage1(RUN, dev)
    blob = torch.load(os.path.join(RUN, "stage3", "ckpt", f"ddm2_{ITER:06d}.pkl"), map_location=dev, weights_only=False)
    c = blob["cfg"]
    net = UNet(in_ch=2, out_ch=2, base_out=c["base_out"], emb_dim=c["emb_dim"]).to(dev)
    model = N2N_DSM(L=c["L"], sigma_min=c["sigma_min"], sigma_max=c["sigma_max"], backbone=net)
    net.load_state_dict(blob["state_dict"]); net.eval()
    x, meta, sig = load_datasets(list(DATASETS))
    folds, combos = cv_folds(), B3.subset()
    sets = [f"single_k{k}" for k in range(K)] + [f"avg{n}" for n in (2, 4, 8)]
    rows = {s: [] for s in sets}
    spread = open(os.path.join(args.out, "spread.jsonl"), "w", encoding="utf-8")
    t0 = time.time()
    centre = {d: sorted(s for dd, s in meta if dd == d)[len([1 for dd, _ in meta if dd == d]) // 2] for d in DATASETS}
    for i, (d, s) in enumerate(meta):
        yt = x[i].float(); ens = x[i].double().numpy(); sg = float(sig[i])
        with torch.no_grad():
            phi, sig_m = ddm2.stage12(m1, yt, dev, sg)
            samples = []
            for k in range(K):
                g = torch.Generator(device=dev).manual_seed(20261116 + 1000 * d + s + 7919 * k)
                samples.append(torch.cat([model.walk_to(yt[j], float(sig_m[j]), 0.0, steps=ddm2.CFG["WALK_STEPS"],
                                                        eta=1.0, sigma_floor=ddm2.CFG["SIG_LO"], generator=g,
                                                        device=dev).cpu() for j in range(yt.shape[0])]).double().numpy())
        S = np.stack(samples)                                 # (K, N, 2, H, W)
        outs = {f"single_k{k}": S[k] for k in range(K)}
        outs.update({f"avg{n}": S[:n].mean(0) for n in (2, 4, 8)})
        for name, x0 in outs.items():
            rows[name] += B3.rows_of(ddm2_cur.score_post(x0, ens, combos), d, s, folds[s], sg)
        v = signal_mask(ens)
        seed_var = S.var(0, ddof=1).sum(1).mean(0)            # per pixel, summed over Re/Im, mean over repetitions
        spread.write(json.dumps(dict(dataset=d, slice=s, sigma_hat=sg,
                                     seed_var_over_sigma2_signal=float(seed_var[v].mean() / (2 * sg ** 2)),
                                     seed_var_over_sigma2_background=float(seed_var[~v].mean() / (2 * sg ** 2)))) + "\n")
        if s == centre[d]:
            np.savez_compressed(os.path.join(args.out, f"central_ds{d}.npz"), samples=S.astype(np.float32),
                                ens=ens.astype(np.float32), sigma=sg, slice=s)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(meta)} slices, {time.time() - t0:.0f} s", flush=True)
    spread.close()
    for name in sets:
        B3.write(os.path.join(args.out, name), rows[name], dict(run=RUN, iter=ITER, datasets=list(DATASETS), set=name,
                                                                 seeds=K, inference="per repetition, walk_to 20, eta 1"))
    print(f"DONE halluc run in {(time.time() - t0) / 60:.1f} min")


def geo(f, a_list):
    import pandas as pd
    d = pd.read_csv(f); d = d[d["region"] == "signal"]
    return {(ds, a): float(np.exp(np.log(g["neff_r0.0000"].clip(lower=1e-6)).mean()))
            for (ds, a), g in d.groupby(["dataset", "a"]) if a in a_list}


def fig(args):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.set_num_threads(4)
    A = (1, 2, 3, 5, 7, 9)
    single = [geo(os.path.join(args.out, f"single_k{k}", "neff.csv"), A) for k in range(K)]
    avg = {n: geo(os.path.join(args.out, f"avg{n}", "neff.csv"), A) for n in (2, 4, 8)}
    ours = geo("runs/base3/AUG_s101/eval_it3000/neff.csv", A)
    sp = [json.loads(l) for l in open(os.path.join(args.out, "spread.jsonl"), encoding="utf-8")]
    L = ["DDM2 hallucination check (descriptive; runs/ddm2cur/s101 it 3000, fixed). Geometric-mean n_eff, signal "
         "region, r = 0, BASE3 split subset, all slices. 'single' = mean over 8 seeds of one-sample n_eff; 'avg K' = "
         "average of K samples per repetition. err_K = 1/n_eff_K fitted as err_inf + v/K (K = 1, 2, 4, 8): sampling "
         "share = v / err_1; n_eff_inf = 1 / err_inf (DDM2 as an estimator).", "",
         "| scan | a | single | avg 2 | avg 4 | avg 8 | n_eff_inf | sampling share | ours |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    nm = {6: "1104c", 8: "1110"}
    for ds in DATASETS:
        for a in A:
            n1 = float(np.mean([s_[(ds, a)] for s_ in single]))
            Ks = np.array([1, 2, 4, 8.]); err = 1 / np.array([n1] + [avg[n][(ds, a)] for n in (2, 4, 8)])
            v, e = np.polyfit(1 / Ks, err, 1)
            L.append(f"| {nm[ds]} | {a} | {n1:.2f} | {avg[2][(ds, a)]:.2f} | {avg[4][(ds, a)]:.2f} | {avg[8][(ds, a)]:.2f} | "
                     f"{1 / e:.2f} | {v / err[0]:.0%} | {ours[(ds, a)]:.2f} |")
    for ds in DATASETS:
        q = [r for r in sp if r["dataset"] == ds]
        L.append(f"\n{nm[ds]}: seed variance of one sample / sigma_hat^2 (per Re/Im channel), mean over slices: signal "
                 f"{np.mean([r['seed_var_over_sigma2_signal'] for r in q]):.3f}, background "
                 f"{np.mean([r['seed_var_over_sigma2_background'] for r in q]):.3f}")
    open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    os.makedirs(args.figdir, exist_ok=True)
    m_ours = B3.load_model("slab", "runs/lever/AUG_s101/foldall/ckpt/mse_003000.pkl", "cpu")
    for ds in DATASETS:
        z = np.load(os.path.join(args.out, f"central_ds{ds}.npz"))
        S, ens, sg, s = z["samples"].astype(np.float64), z["ens"].astype(np.float64), float(z["sigma"]), int(z["slice"])
        x, meta, sig = load_datasets([ds])
        i = [n for n, (_, ss) in enumerate(meta) if ss == s][0]
        nb = B3.neighbours(meta, B3.K_SLAB).numpy()
        nbs = x[nb[i]].double().numpy()
        o = B3.model_decoder(m_ours[0], "cpu")(nbs[:, [0]], sg)[0]       # ours, a = 1 (repetition 0)
        inp, ref, mean8 = ens[0], ens[1:].mean(0), S[:, 0].mean(0)
        sd = np.sqrt(S[:, 0].var(0, ddof=1).mean(0))                     # seed std, per channel
        vmax = np.percentile(cmag(ens.mean(0)), 99.5); lim = 3 * sg
        top = [("input (repetition 1)", inp), ("DDM2 sample, seed 1", S[0, 0]), ("seed 2", S[1, 0]), ("seed 3", S[2, 0]),
               ("DDM2 mean of 8 seeds", mean8), ("Ours", o), ("reference: mean of other 9", ref)]
        bot = [("seed std / sigma (0-1)", sd / sg, "magma", 0, 1), ("seed 1 - seed 2", (S[0, 0] - S[1, 0])[0], "RdBu_r", -lim, lim),
               ("seed 1 - reference", (S[0, 0] - ref)[0], "RdBu_r", -lim, lim), ("mean of 8 - reference", (mean8 - ref)[0], "RdBu_r", -lim, lim),
               ("ours - reference", (o - ref)[0], "RdBu_r", -lim, lim), ("input - reference", (inp - ref)[0], "RdBu_r", -lim, lim)]
        f, ax = plt.subplots(2, 7, figsize=(16, 5))
        for c, (t, im) in enumerate(top):
            ax[0, c].imshow(cmag(im), cmap="gray", vmin=0, vmax=vmax); ax[0, c].set_title(t, fontsize=8)
        for c, (t, im, cm, lo, hi) in enumerate(bot):
            h = ax[1, c].imshow(im, cmap=cm, vmin=lo, vmax=hi); ax[1, c].set_title(t, fontsize=8)
            if c == 0:
                f.colorbar(h, ax=ax[1, c], fraction=0.046)
        for a_ in ax.flat:
            a_.axis("off")
        f.suptitle(f"ASL {nm[ds]} slice {s}, a = 1: DDM2 posterior samples vs estimators. Top: magnitude (one scale). "
                   f"Bottom: seed spread and real-channel differences, ±3σ", fontsize=9)
        f.tight_layout(); f.savefig(os.path.join(args.figdir, f"halluc_{nm[ds]}_s{s}.png"), dpi=150); plt.close(f)
    print("figures ->", args.figdir)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--out", required=True)
    f = sp.add_parser("fig"); f.add_argument("--out", required=True); f.add_argument("--figdir", required=True)
    args = ap.parse_args()
    os.chdir(_common.REPO)
    {"run": run, "fig": fig}[args.cmd](args)


if __name__ == "__main__":
    main()
