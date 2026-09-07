from __future__ import annotations
import torch


class RichnessOracle:
    def __init__(self, dim: int, ridge: float = 1.0, forgetting: float = 1.0):
        assert 0.0 < forgetting <= 1.0
        self.dim = dim
        self.forgetting = forgetting
        self.sigma_inv = torch.eye(dim) / ridge
        self.n_updates = 0

    def _match(self, S: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Move S to match z's device/dtype if it doesn't already."""
        if S.device != z.device or S.dtype != z.dtype:
            S = S.to(device=z.device, dtype=z.dtype)
        return S

    def _sigma_inv_like(self, z: torch.Tensor) -> torch.Tensor:
        """sigma_inv is created with no device/dtype (CPU float32) since dim is
        known at construction but the encoder's device/dtype isn't necessarily
        (curriculum_hooks.py constructs this before the first real forward
        pass). Confirmed against a live run: z arrives on cuda:0, so a bare
        `z @ self.sigma_inv` raises "Expected all tensors to be on the same
        device" the first time this is actually called on GPU. Move once,
        in place, rather than assuming callers always match it themselves."""
        self.sigma_inv = self._match(self.sigma_inv, z)
        return self.sigma_inv

    def score(self, z: torch.Tensor, sigma_inv: torch.Tensor | None = None) -> torch.Tensor:
        # An explicitly-passed sigma_inv gets the same treatment as the
        # internal default: diagnostics/curriculum.py's greedy_select passes
        # its own cloned-and-locally-updated copy here (confirmed the actual
        # live crash was through THIS path, not the bare score(z) case --
        # clone_sigma_inv() inherits whatever device/dtype self.sigma_inv
        # happened to be, and greedy_select's own fix at the clone site is
        # the real fix for that call path; this is just defense in depth for
        # any other caller that passes an unmatched sigma_inv directly).
        S = self._sigma_inv_like(z) if sigma_inv is None else self._match(sigma_inv, z)
        Sz = z @ S
        quad = (Sz * z).sum(dim=-1)
        return torch.log1p(quad.clamp_min(0.0))

    def update(self, z: torch.Tensor) -> None:
        self._sigma_inv_like(z)
        lam = self.forgetting
        Sz = self.sigma_inv @ z
        denom = lam + torch.dot(z, Sz)
        self.sigma_inv = (self.sigma_inv - torch.outer(Sz, Sz) / denom) / lam
        self.n_updates += 1

    def update_batch(self, Z: torch.Tensor) -> None:
        for i in range(Z.shape[0]):
            self.update(Z[i])

    def clone_sigma_inv(self) -> torch.Tensor:
        return self.sigma_inv.clone()


def effective_rank(Z: torch.Tensor, eps: float = 1e-12) -> float:
    Zc = Z - Z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zc)
    p = s / (s.sum() + eps)
    p = p.clamp_min(eps)
    H = -(p * p.log()).sum()
    return torch.exp(H).item()
