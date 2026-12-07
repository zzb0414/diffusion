# -*- coding: utf-8 -*-
"""PRO1_DIAG D1 (Archive/PRO1_DIAG/PREREGISTRATION.md): ours (SUBM) with a different distribution of the subset size m.

slab_ours.py draws m in 1..N-1 with p(m) proportional to m, so m = 1 (the a = 1 task, which is exactly PER's
training task) gets 1/66 of the draws at N = 12. Here --m-dist uniform draws m uniformly (1/11 each). Everything
else is slab_ours.py unchanged (imported, not edited): the loss below is loss_subm with only the m weights changed.

    python baselines/slab_ours_mdist.py verify                     # linear copy == slab_ours.loss_subm bit for bit
    python baselines/slab_ours_mdist.py train --m-dist uniform <slab_ours.py train arguments>
"""
import os, sys, json
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slab_ours as SO                                       # noqa: E402  (chdir to the repo, paths)


def make_loss(dist):
    def loss(model, xs, sy, p_raw, m_weight=None, target_k=None, ladder_cap=False):
        """slab_ours.loss_subm with p(m) proportional to m ('linear') or constant ('uniform'); ladder_cap as there."""
        assert m_weight is None and target_k is None, (m_weight, target_k)
        B, S5, N, _, H, W = xs.shape
        dev = xs.device
        enss = xs.repeat_interleave(N, dim=0)
        Kn = B * N
        pm = torch.arange(1, N, dtype=torch.float64, device=dev)
        if dist == "uniform":
            pm = torch.ones_like(pm)
        m = torch.multinomial(pm / pm.sum(), Kn, replacement=True) + 1
        rank = torch.rand(Kn, N, device=dev).argsort(1).argsort(1)
        inA = rank < m[:, None]
        wA = inA.to(enss.dtype) / m[:, None]
        wB = (~inA).to(enss.dtype) / (N - m)[:, None]
        X = (wA[:, None, :, None, None, None] * enss).sum(2).reshape(Kn, 2 * S5, H, W)
        T = (wB[:, :, None, None, None] * enss[:, model.K]).sum(1)
        s = sy.to(X.dtype).repeat_interleave(N) / m.to(X.dtype).sqrt()
        if ladder_cap:                          # PRO3: added noise only up to the single-repetition level
            x0, _ = model._tweedie_total(X, s, None, p_raw, cap=sy.to(X.dtype).repeat_interleave(N))
        else:
            x0, _ = model._tweedie_total(X, s, None, p_raw)
        return F.mse_loss(x0, T)
    return loss


def verify():
    torch.manual_seed(0)
    model = SO.build(0.01, 2, "cpu")
    xs = torch.randn(2, 5, 12, 2, 32, 32) * 0.1 + 0.5
    sy = torch.tensor([0.05, 0.07])
    torch.manual_seed(1); a = SO.loss_subm(model, xs, sy, 0.5).item()
    torch.manual_seed(1); b = make_loss("linear")(model, xs, sy, 0.5).item()
    assert a == b, (a, b)
    torch.manual_seed(2); a2 = SO.loss_subm(model, xs, sy, 0.5, ladder_cap=True).item()
    torch.manual_seed(2); b2 = make_loss("linear")(model, xs, sy, 0.5, ladder_cap=True).item()
    assert a2 == b2, (a2, b2)
    print(f"VERIFY OK: capped linear copy == slab_ours.loss_subm(ladder_cap=True) ({a2:.10g})")
    pm = torch.ones(11, dtype=torch.float64)
    m = torch.multinomial(pm / pm.sum(), 110000, replacement=True) + 1
    frac1 = float((m == 1).double().mean())
    assert abs(frac1 - 1 / 11) < 0.005, frac1
    print(f"VERIFY OK: linear copy == slab_ours.loss_subm ({a:.10g}); uniform P(m=1) = {frac1:.4f} (expect {1/11:.4f})")


def main():
    if sys.argv[1:2] == ["verify"]:
        return verify()
    assert sys.argv[1:2] == ["train"] and "--m-dist" in sys.argv, "usage: train --m-dist {uniform,linear} ..."
    i = sys.argv.index("--m-dist"); dist = sys.argv[i + 1]; del sys.argv[i:i + 2]
    assert dist in ("uniform", "linear") and sys.argv[sys.argv.index("--mode") + 1] == "subm"
    SO.LOSS["subm"] = make_loss(dist)
    out = os.path.join(sys.argv[sys.argv.index("--outdir") + 1], "foldall")
    SO.main()
    # slab_ours.train records m_dist "linear" for every subm run; record the distribution actually used.
    f = os.path.join(out, "config.json"); c = json.load(open(f, encoding="utf-8"))
    c["ckpt_cfg"]["m_dist"] = dist; c["m_dist_note"] = "set by baselines/slab_ours_mdist.py (the .pkl cfg says linear)"
    json.dump(c, open(f, "w", encoding="utf-8"), indent=2)
    json.dump(dict(m_dist=dist), open(os.path.join(out, "m_dist.json"), "w"))


if __name__ == "__main__":
    main()
