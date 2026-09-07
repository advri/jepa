from __future__ import annotations
from typing import Iterable, List, Optional, Tuple
import torch


def restricted_gap(params: Iterable[torch.nn.Parameter], radius: float = 1.0) -> Tuple[float, float]:
    total_sq = 0.0
    for p in params:
        if p.grad is not None:
            total_sq += p.grad.detach().pow(2).sum().item()
    grad_norm = total_sq ** 0.5
    return radius * grad_norm, grad_norm


class CoCoercivityTracker:

    def __init__(self):
        self._prev: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None

    def update(self, params: Iterable[torch.nn.Parameter]) -> Optional[float]:
        current = [
            (p.detach().clone(), (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)))
            for p in params
        ]
        beta_hat = None
        if self._prev is not None:
            num, den = 0.0, 0.0
            for (z0, g0), (z1, g1) in zip(self._prev, current):
                dz = z1 - z0
                dg = g1 - g0
                num += torch.sum(dg * dz).item()
                den += torch.sum(dg * dg).item()
            if den > 1e-12:
                beta_hat = num / den
        self._prev = current
        return beta_hat
