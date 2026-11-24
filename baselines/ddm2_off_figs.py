# -*- coding: utf-8 -*-
"""Visual verification of baselines/ddm2_off.py against the official DDM2 modules (local clone, imported, not copied),
on real PRO1 validation slices with the trained stage-I and stage-III networks (CPU only).

Figures (PNG) and a readable summary (summary.md) go to --out:
  fig1_schedule      noise schedule / posterior coefficients: ours vs official
  fig2_stage2        stage II matched state: ours (vectorised argmin) vs the literal official match_state.py loop
                     (float32, norm.fit, early stopping), per repetition over every slice of the scans
  fig3_train_input   stage-III training input built by official p_losses vs ours (same RNG), real data, real network
  fig4_sampler       official p_sample_loop (our trained net plugged in) vs ours, same seed, 3 repetitions
  fig5_behaviour     what the method produces on one slice: input, stage I, DDM2 sample, means over 12 repetitions

    python -I baselines/ddm2_off_figs.py --official %TEMP%/ddm2_official --run runs/pro1/DDM2OFF_s101 --iter 3000 --out runs/pro1/ddm2off_verify
"""
import os, sys, json, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
import ddm2_off as D                                         # noqa: E402
import torch                                                 # noqa: E402
import torch.nn.functional as F                              # noqa: E402
import matplotlib                                            # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

INK, MUTED = "#1f1f1f", "#6b6b6b"
C_OURS, C_OFF = "#2a6fdb", "#e07b00"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def mag(z):
    z = np.asarray(z)
    return np.sqrt(z[0] ** 2 + z[1] ** 2)


def official_tm(X, yb, sap32, curve=False):
    """Literal official match_state.py loop for one image (float32, scipy norm.fit, early stopping)."""
    from scipy.stats import norm
    min_lh, min_t, prev, cur = 999, -1, 999., []
    for t in range(sap32.shape[0]):
        n = X - sap32[t] * yb
        n = n - torch.mean(n)
        std = norm.fit(n.numpy())[1]
        diff = float(np.abs((1 - sap32[t] ** 2).sqrt().numpy() - std))
        cur.append(diff)
        if diff < min_lh:
            min_lh, min_t = diff, t
        if diff > prev:
            break
        prev = diff
    return (min_t, cur) if curve else min_t


def imrow(axs, ims, titles, vmax):
    for ax, im, tt in zip(axs, ims, titles):
        ax.imshow(im, cmap="gray", vmin=0, vmax=vmax); ax.set_title(tt, fontsize=8); ax.axis("off")


def diffpanel(fig, ax, d, title):
    h = ax.imshow(d, cmap="magma"); ax.set_title(title, fontsize=8); ax.axis("off")
    fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--iter", type=int, default=3000); ap.add_argument("--out", required=True)
    ap.add_argument("--exams", type=int, default=2); ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.official)
    from model.mri_modules.diffusion import GaussianDiffusion
    import ddm2
    from _data import load_datasets, prostate_ids
    dev, S, T = "cpu", D.S, D.T
    summ, t0 = [], time.time()
    gd = GaussianDiffusion(denoisor=None, image_size=16, channels=2, loss_type="l2x", schedule_opt=None)
    gd.set_new_noise_schedule(dict(schedule="rev_warmup70", n_timestep=T, linear_start=D.BETA0, linear_end=D.BETA1),
                              torch.device("cpu"))
    gd.set_loss(torch.device("cpu"))
    m1, cfg = D._stage1(args.run, dev)
    net, _ = D.load_net(args.run, args.iter, dev)
    netw = lambda x, lev: net(x, lev.reshape(-1))                    # official passes levels as (b, 1)

    # ---------------- fig 1: schedule
    sap_off = np.asarray(gd.sqrt_alphas_cumprod_prev, dtype=np.float64)
    dd = {"sqrt(alpha_bar_prev)": float(np.abs(sap_off - S["sap"]).max())}
    for k, b in (("c1", "posterior_mean_coef1"), ("c2", "posterior_mean_coef2"), ("logvar", "posterior_log_variance_clipped")):
        dd[k] = float((getattr(gd, b) - S[k]).abs().max())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    t = np.arange(T + 1)
    ax[0].plot(t, S["sap"], color=C_OURS, lw=2, label="ours")
    ax[0].plot(t[::40], sap_off[::40], "o", ms=5, mfc="none", color=C_OFF, label="official (every 40th t)")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("signal level a_t = sqrt(alpha_bar_(t-1))"); ax[0].legend(frameon=False)
    ax[0].set_title("Noise schedule rev_warmup70, T = 1000", fontsize=9)
    ax[1].plot(t, np.sqrt(1 - S["sap"] ** 2), color=C_OURS, lw=2, label="ours")
    ax[1].plot(t[::40], np.sqrt(1 - sap_off[::40] ** 2), "o", ms=5, mfc="none", color=C_OFF, label="official")
    ax[1].set_xlabel("t"); ax[1].set_ylabel("noise level sqrt(1 - a_t^2)"); ax[1].legend(frameon=False)
    ax[1].set_title("max |ours - official|: " + ", ".join(f"{k} {v:.0e}" for k, v in dd.items()), fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig1_schedule.png"), dpi=150); plt.close(fig)
    summ.append("## Fig 1 — schedule\nmax |ours − official|: " + ", ".join(f"{k} = {v:.1e}" for k, v in dd.items()))

    # ---------------- data: whole validation scans (direction x), stage I, stage II
    ids = prostate_ids("val", "x", args.exams)
    x, meta, sig = load_datasets(ids)
    c = D.norm_consts(x, meta)
    sap32 = torch.from_numpy(np.sqrt(np.append(1., np.cumprod(1 - S["betas"])))).float()   # official match_state.py (float32)
    XN, YN, TO, TF = [], [], [], []
    for i in range(len(meta)):
        with torch.no_grad():
            phi, _ = ddm2.stage12(m1, x[i].float(), dev, float(sig[i]))
        cc = c[i].view(-1, 1, 1, 1)
        Xn, yn = x[i].float() / cc, phi / cc
        XN.append(Xn); YN.append(yn)
        TO.append(D.match(Xn, yn).numpy())
        TF.append(np.array([official_tm(Xn[j], yn[j], sap32) for j in range(Xn.shape[0])]))
    TO, TF = np.concatenate(TO), np.concatenate(TF)
    agree, ndiff = int((TO == TF).sum()), int((TO != TF).sum())
    maxdev = int(np.abs(TO - TF).max())
    print(f"stage II on {len(TO)} images: identical {agree}, different {ndiff} (max |dt| {maxdev}); {time.time() - t0:.0f} s", flush=True)
    # example slice: the middle slice of the first scan
    scan0 = [i for i, (d, s) in enumerate(meta) if d == meta[0][0]]
    ie = scan0[len(scan0) // 2]
    Xn, yn = XN[ie], YN[ie]
    tm_e = D.match(Xn, yn)
    order = torch.argsort(tm_e)
    reps = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    fig = plt.figure(figsize=(11, 6.4))
    gs = fig.add_gridspec(2, 4)
    a0 = fig.add_subplot(gs[0, :2])
    for j, col in zip(reps, ("#4c9a2a", C_OURS, "#8e44ad")):
        mt, cur = official_tm(Xn[j], yn[j], sap32, curve=True)
        a = torch.from_numpy(S["sap"]).double()
        Xd, Yd = Xn[j].double().flatten(), yn[j].double().flatten()
        full = [abs(float((1 - a[tt] ** 2).sqrt()) - float(((Xd - a[tt] * Yd) - (Xd - a[tt] * Yd).mean()).std(unbiased=False))) for tt in range(T + 1)]
        to = int(tm_e[j])
        a0.plot(range(T + 1), full, color=col, lw=1.5, label=f"repetition {j + 1}")
        a0.plot([to], [full[to]], "o", color=col, ms=7, mfc="none")
        a0.plot([mt], [cur[mt]], "x", color=C_OFF, ms=8)
    a0.plot([], [], "ko", mfc="none", label="ours: argmin"); a0.plot([], [], "x", color=C_OFF, label="official loop (early stop)")
    a0.set_xlim(0, min(T, int(tm_e.max()) * 2 + 20)); a0.set_xlabel("t"); a0.set_ylabel("|sqrt(1 - a_t^2) - std(X - a_t ybar)|")
    a0.legend(frameon=False, fontsize=7); a0.set_title(f"Stage II on slice {meta[ie][0]} #{meta[ie][1]}", fontsize=9)
    a1 = fig.add_subplot(gs[0, 2:])
    lim = max(TO.max(), TF.max()) + 5
    a1.plot([0, lim], [0, lim], color=MUTED, lw=0.8)
    a1.scatter(TF, TO, s=8, color=C_OURS, alpha=0.5)
    a1.set_xlabel("official match_state.py t_m"); a1.set_ylabel("ours t_m")
    a1.set_title(f"{len(TO)} images ({len(meta)} slices x 12 repetitions): identical {agree}, max |dt| {maxdev}", fontsize=9)
    j = reps[1]; to = int(tm_e[j]); aa = float(S["sap"][to])
    nz = ((Xn[j] - aa * yn[j]) / np.sqrt(1 - aa ** 2)).numpy(); nz = nz - nz.mean()
    vmax = float(np.percentile(mag(Xn[j].numpy()), 99.5))
    axs = [fig.add_subplot(gs[1, k]) for k in range(4)]
    imrow(axs[:2], [mag(Xn[j].numpy()), mag(yn[j].numpy())], [f"|X| repetition {j + 1}", "|ybar| (stage I)"], vmax)
    axs[2].imshow(nz[0], cmap="gray"); axs[2].set_title(f"noise estimate (real), t_m = {to}", fontsize=8); axs[2].axis("off")
    g = np.linspace(-4, 4, 200)
    axs[3].hist(nz.ravel(), bins=80, density=True, color=C_OURS, alpha=0.6)
    axs[3].plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1)
    axs[3].set_title(f"noise estimate, std {nz.std():.3f} vs N(0, 1)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig2_stage2.png"), dpi=150); plt.close(fig)
    q = np.percentile(TO, [0, 5, 50, 95, 100]).tolist()
    summ.append(f"## Fig 2 — stage II (real data, {len(meta)} slices of {ids}, 12 repetitions each)\n"
                f"ours (vectorised argmin, float64) vs literal official loop (float32, norm.fit, early stop): "
                f"identical {agree} / {len(TO)}, different {ndiff}, max |dt| {maxdev}. t_m quantiles 0/5/50/95/100 %: {q}")

    # ---------------- fig 3: training input, official p_losses vs ours, real batch, real network
    X, yb, tmv = Xn, yn, D.match(Xn, yn).clamp_min(1)
    rows, H, W = [], X.shape[-2], X.shape[-1]
    for seed in (7, 21, 99):
        cap = {}
        def capt(xn, lev):
            cap["x"], cap["lev"] = xn.clone(), lev.clone()
            return netw(xn, lev)
        gd.denoisor, gd.denoise_fn = capt, (lambda cond: cond)
        np.random.seed(seed); torch.manual_seed(seed)
        with torch.no_grad():
            out = gd.p_losses(dict(X=X, condition=yb, matched_state=tmv.view(-1, 1).float()))
        np.random.seed(seed); torch.manual_seed(seed)
        tt = np.random.randint(1, T + 1)
        u = torch.FloatTensor(np.random.uniform(S["sap"][tt - 1], S["sap"][tt], size=X.shape[0]))
        perm = torch.randperm(H * W)
        mine = D.train_input(X, yb, tmv, u, perm)
        with torch.no_grad():
            lm = float(F.mse_loss(netw(mine, u), X)); lo = float(out["total_loss"])
        rows.append(dict(seed=seed, t=tt, a=float(u.mean()), din=float((mine - cap["x"]).abs().max()),
                         dlev=float((u.view(-1, 1) - cap["lev"]).abs().max()), loss_off=lo, loss_ours=lm,
                         off=cap["x"][0].numpy(), ours=mine[0].numpy()))
    fig, axs = plt.subplots(len(rows), 5, figsize=(12, 2.6 * len(rows)))
    vmax = float(np.percentile(mag(X[0].numpy()), 99.5))
    for r, axr in zip(rows, axs):
        imrow(axr[:2], [mag(X[0].numpy()), mag(yb[0].numpy())], ["target: |X| (noisy repetition 1)", "|ybar| (stage I)"], vmax)
        vm = float(np.percentile(mag(r["off"]), 99.5))
        imrow(axr[2:4], [mag(r["off"]), mag(r["ours"])],
              [f"official input, t = {r['t']}, a = {r['a']:.3f}", "ours, same RNG"], vm)
        diffpanel(fig, axr[4], mag(r["off"] - r["ours"]) if r["din"] > 0 else np.abs(r["off"][0] - r["ours"][0]),
                  f"|official - ours| (max {r['din']:.1e})\nloss off. {r['loss_off']:.6f} / ours {r['loss_ours']:.6f}")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig3_train_input.png"), dpi=150); plt.close(fig)
    summ.append("## Fig 3 — stage-III training input (official p_losses vs ours, real slice, trained net)\n" + "\n".join(
        f"- seed {r['seed']}: t = {r['t']}, max |input diff| {r['din']:.1e}, max |level diff| {r['dlev']:.1e}, "
        f"loss official {r['loss_off']:.8f} vs ours {r['loss_ours']:.8f}" for r in rows))
    print("fig 3 done", f"{time.time() - t0:.0f} s", flush=True)

    # ---------------- fig 4: sampler, official p_sample_loop (our net) vs ours, same seed
    gd.denoisor = netw
    res = []
    for j in reps:
        m = int(tm_e[j].clamp_min(1))
        torch.manual_seed(11)
        ref = gd.p_sample_loop(dict(X=Xn[j:j + 1].clone()), matched_state=m)
        torch.manual_seed(11)
        got = D.sample(net, Xn[j:j + 1].clone(), torch.tensor([m]))[0]
        res.append(dict(j=j, m=m, ref=ref.numpy(), got=got.numpy(), d=float((ref - got).abs().max())))
        print(f"sampler rep {j + 1}, t_m {m}: max |diff| {res[-1]['d']:.1e}", flush=True)
    fig, axs = plt.subplots(len(res), 5, figsize=(12, 2.6 * len(res)))
    for r, axr in zip(res, axs):
        vmax = float(np.percentile(mag(Xn[r["j"]].numpy()), 99.5))
        imrow(axr[:4], [mag(Xn[r["j"]].numpy()), mag(yn[r["j"]].numpy()), mag(r["ref"]), mag(r["got"])],
              [f"|X| repetition {r['j'] + 1} (t_m = {r['m']})", "|ybar| (stage I, reference)", "official sampler output",
               "ours, same seed"], vmax)
        diffpanel(fig, axr[4], mag(r["ref"] - r["got"]), f"|official - ours| (max {r['d']:.1e})")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig4_sampler.png"), dpi=150); plt.close(fig)
    summ.append("## Fig 4 — sampler (official p_sample_loop with our trained net vs ours, seed 11)\n" + "\n".join(
        f"- repetition {r['j'] + 1}, t_m = {r['m']}: max |diff| {r['d']:.1e}" for r in res))

    # ---------------- fig 5: behaviour on one slice (as scored: per-repetition samples, then averaged)
    g = torch.Generator().manual_seed(5)
    samp = D.sample(net, Xn.clone(), tm_e.clamp_min(1), generator=g).numpy()
    Xa, Ya, Sa = Xn.numpy().mean(0), yn.numpy().mean(0), samp.mean(0)
    vmax = float(np.percentile(mag(Xa), 99.5))
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.8))
    j = reps[1]
    imrow(axs[0], [mag(Xn[j].numpy()), mag(yn[j].numpy()), mag(samp[j]), mag(Xa)],
          [f"|X| repetition {j + 1}", "|stage I|", f"|DDM2 sample| (t_m = {int(tm_e[j])})", "|mean of 12 X| (plain average)"], vmax)
    imrow(axs[1, :2], [mag(Ya), mag(Sa)], ["|mean of 12 stage-I outputs|", "|mean of 12 DDM2 samples| (as scored)"], vmax)
    for k, (im, tt) in enumerate(((mag(Sa) - mag(Xa), "|DDM2 mean| - |plain average|"), (mag(samp[j]) - mag(yn[j].numpy()), "|sample| - |stage I| (rep. shown)"))):
        lim = float(np.percentile(np.abs(im), 99.5))
        h = axs[1, 2 + k].imshow(im, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[1, 2 + k].set_title(tt, fontsize=8); axs[1, 2 + k].axis("off")
        fig.colorbar(h, ax=axs[1, 2 + k], fraction=0.046, pad=0.02)
    fig.suptitle(f"{meta[ie][0]} slice {meta[ie][1]}; t_m of the 12 repetitions: {sorted(tm_e.tolist())}", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig5_behaviour.png"), dpi=150); plt.close(fig)
    summ.append(f"## Fig 5 — behaviour on {meta[ie][0]} slice {meta[ie][1]}\nmatched t_m of the 12 repetitions: {sorted(tm_e.tolist())}")
    open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write(
        f"# DDM2 (ddm2_off.py) vs official modules — visual verification\nrun {args.run}, iter {args.iter}; "
        f"{time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n\n".join(summ) + "\n")
    print("\n\n".join(summ)); print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
