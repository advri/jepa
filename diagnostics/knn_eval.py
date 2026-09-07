from __future__ import annotations
import torch
import torch.nn.functional as F


@torch.no_grad()
def knn_predict(bank_emb: torch.Tensor, bank_labels: torch.Tensor, query_emb: torch.Tensor,
                 num_classes: int, k: int = 20, temperature: float = 0.07) -> torch.Tensor:
    bank_emb = F.normalize(bank_emb, dim=-1)
    query_emb = F.normalize(query_emb, dim=-1)
    k = min(k, bank_emb.shape[0])

    sims = query_emb @ bank_emb.T
    topk_sims, topk_idx = sims.topk(k, dim=-1)
    topk_labels = bank_labels[topk_idx]
    weights = (topk_sims / temperature).exp()

    N = query_emb.shape[0]
    scores = torch.zeros(N, num_classes, device=query_emb.device, dtype=weights.dtype)
    scores.scatter_add_(1, topk_labels, weights)
    return scores.argmax(dim=-1)


@torch.no_grad()
def knn_accuracy(bank_emb: torch.Tensor, bank_labels: torch.Tensor,
                  query_emb: torch.Tensor, query_labels: torch.Tensor,
                  num_classes: int, k: int = 20, temperature: float = 0.07) -> float:
    pred = knn_predict(bank_emb, bank_labels, query_emb, num_classes, k, temperature)
    return (pred == query_labels).float().mean().item()
