from __future__ import annotations
from typing import List
import torch

from .richness import RichnessOracle


def greedy_select(
    z_candidates: torch.Tensor,
    reducible_surprise: torch.Tensor,
    richness_oracle: RichnessOracle,
    n_b: int,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> List[int]:
    n_B = z_candidates.shape[0]
    assert n_b <= n_B
    # clone_sigma_inv() returns whatever RichnessOracle.sigma_inv currently is,
    # which starts life on CPU/float32 (see richness.py) -- this function does
    # its own inline Woodbury bookkeeping below (not routed back through
    # RichnessOracle.update()), so it needs its own device/dtype fix rather
    # than relying on richness.py's. Confirmed against a live run: without
    # this, `sigma_inv @ z_pick` a few lines down raises the same "Expected
    # all tensors to be on the same device" RuntimeError richness.py's score()
    # used to.
    sigma_inv = richness_oracle.clone_sigma_inv().to(
        device=z_candidates.device, dtype=z_candidates.dtype
    )
    remaining = list(range(n_B))
    selected: List[int] = []

    for _ in range(n_b):
        idx_tensor = torch.tensor(remaining, dtype=torch.long)
        z_rem = z_candidates[idx_tensor]
        rho = richness_oracle.score(z_rem, sigma_inv=sigma_inv)
        s_rem = reducible_surprise[idx_tensor]
        combined = alpha * s_rem + beta * rho
        best_local = torch.argmax(combined).item()
        best_global = remaining[best_local]

        selected.append(best_global)
        remaining.pop(best_local)

        z_pick = z_candidates[best_global]
        Sz = sigma_inv @ z_pick
        denom = 1.0 + torch.dot(z_pick, Sz)
        sigma_inv = sigma_inv - torch.outer(Sz, Sz) / denom

    return selected
