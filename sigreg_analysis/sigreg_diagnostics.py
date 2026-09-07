from __future__ import annotations
import torch


def _n_slices(sigreg_module) -> int:
    for name in ("num_slices", "num_proj"):
        if hasattr(sigreg_module, name):
            return getattr(sigreg_module, name)
    raise AttributeError("sigreg_module has neither .num_slices nor .num_proj")


@torch.no_grad()
def sigreg_per_sample_typicality(sigreg_module, emb: torch.Tensor) -> torch.Tensor:
    T, B, D = emb.shape
    A = torch.randn(D, _n_slices(sigreg_module), device=emb.device, dtype=emb.dtype)
    A = A / A.norm(p=2, dim=0)
    x_t = (emb @ A).unsqueeze(-1) * sigreg_module.t
    err = (x_t.cos() - sigreg_module.phi).square() + x_t.sin().square()
    score = err @ sigreg_module.weights
    return score.mean(dim=(0, 2))


def sigreg_per_sample_sensitivity(sigreg_module, emb: torch.Tensor) -> torch.Tensor:
    emb = emb.detach().clone().requires_grad_(True)
    stat = sigreg_module(emb)
    (grad,) = torch.autograd.grad(stat, emb)
    return grad.norm(dim=-1).mean(dim=0)


def _self_test():
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from lejepa_tiny.sigreg import SIGReg

    torch.manual_seed(0)
    sr = SIGReg(knots=17, num_slices=256)
    D = 16

    main = torch.randn(1, 180, D)
    collapsed = 0.02 * torch.randn(1, 20, D) + 3.0
    Z = torch.cat([main, collapsed], dim=1)
    is_bad = torch.cat([torch.zeros(180), torch.ones(20)]).bool()

    typ = sigreg_per_sample_typicality(sr, Z)
    sens = sigreg_per_sample_sensitivity(sr, Z)

    print("== typicality (recommended) ==")
    print("  well-formed mean:", typ[~is_bad].mean().item())
    print("  collapsed   mean:", typ[is_bad].mean().item(),
          " (ratio %.2fx -- correctly flags the collapsed cluster)" % (typ[is_bad].mean() / typ[~is_bad].mean()))

    print("== marginal sensitivity (different quantity, diluted by redundancy) ==")
    print("  well-formed mean:", sens[~is_bad].mean().item())
    print("  collapsed   mean:", sens[is_bad].mean().item(),
          " (ratio %.2fx -- LOWER, not higher: redundancy dilutes the marginal signal)" % (sens[is_bad].mean() / sens[~is_bad].mean()))

    Z_base = torch.randn(1, 5000, D)
    typ_base = sigreg_per_sample_typicality(sr, Z_base)
    print("== baseline floor (fully-Gaussian population, num_slices=256) ==")
    print("  mean=%.4f std=%.4f p95=%.4f" % (typ_base.mean(), typ_base.std(), typ_base.quantile(0.95)))


if __name__ == "__main__":
    _self_test()
