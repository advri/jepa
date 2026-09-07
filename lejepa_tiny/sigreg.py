from __future__ import annotations
import torch
import torch.nn as nn


class SIGReg(nn.Module):
    def __init__(self, knots: int = 17, num_slices: int = 256):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        A = torch.randn(proj.size(-1), self.num_slices, device=proj.device, dtype=proj.dtype)
        A = A.div(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


@torch.no_grad()
def sigreg_per_sample_typicality(sigreg_module: SIGReg, proj: torch.Tensor) -> torch.Tensor:
    A = torch.randn(proj.size(-1), sigreg_module.num_slices, device=proj.device, dtype=proj.dtype)
    A = A.div(A.norm(p=2, dim=0))
    x_t = (proj @ A).unsqueeze(-1) * sigreg_module.t
    err = (x_t.cos() - sigreg_module.phi).square() + x_t.sin().square()
    score = err @ sigreg_module.weights
    return score.mean(dim=(0, 2))
