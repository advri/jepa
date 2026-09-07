from __future__ import annotations

import copy
from typing import Callable, Dict, List, Tuple

import torch

import sys as _sys

_sys.path.insert(0, "/path/to/jepa-optimization")  # <-- set this to your checkout, same convention as part1_diagnostics.patch
from diagnostics.curriculum import greedy_select
from diagnostics.richness import RichnessOracle
from diagnostics.surprise import reducible_surprise

Tensor = torch.Tensor
ApplyMasksFn = Callable[[Tensor, List[Tensor], bool], List[Tensor]]


def per_sample_loss_one_group(
    zi: List[Tensor], hi_raw: Tensor, mi_pred: List[Tensor], apply_masks: ApplyMasksFn, loss_exp: float
) -> Tensor:
    hi = apply_masks(hi_raw, mi_pred, concat=False)
    terms = [torch.abs(zij - hij).pow(loss_exp).mean(dim=(1, 2)) / loss_exp for zij, hij in zip(zi, hi)]
    return torch.stack(terms, dim=0).mean(dim=0)


def per_sample_losses_all_groups(
    z: List[List[Tensor]],
    h_raw: List[Tensor],
    masks_pred: List[List[Tensor]],
    apply_masks: ApplyMasksFn,
    loss_exp: float,
) -> List[Tensor]:
    return [
        per_sample_loss_one_group(zi, hi, mi, apply_masks, loss_exp) for zi, hi, mi in zip(z, h_raw, masks_pred)
    ]


def reconstruct_scalar_loss(per_group_losses: List[Tensor], masks_pred: List[List[Tensor]]) -> float:
    total, n = 0.0, 0
    for group_loss, mi in zip(per_group_losses, masks_pred):
        p_i = len(mi)
        total += group_loss.mean().item() * p_i
        n += p_i
    return total / n


class ReferenceStudent:

    def __init__(self, encoder: torch.nn.Module, predictor: torch.nn.Module):
        self.encoder = self._frozen_copy(encoder)
        self.predictor = self._frozen_copy(predictor)

    @staticmethod
    def _frozen_copy(m: torch.nn.Module) -> torch.nn.Module:
        src = m.module if hasattr(m, "module") else m
        out = copy.deepcopy(src).eval()
        for p in out.parameters():
            p.requires_grad_(False)
        return out

    @torch.no_grad()
    def refresh(self, encoder: torch.nn.Module, predictor: torch.nn.Module) -> None:
        src_e = encoder.module if hasattr(encoder, "module") else encoder
        src_p = predictor.module if hasattr(predictor, "module") else predictor
        self.encoder.load_state_dict(src_e.state_dict())
        self.predictor.load_state_dict(src_p.state_dict())

    @torch.no_grad()
    def irreducible_losses_all_groups(
        self,
        clips: List[Tensor],
        h_raw: List[Tensor],
        masks_enc: List[List[Tensor]],
        masks_pred: List[List[Tensor]],
        apply_masks: ApplyMasksFn,
        loss_exp: float,
    ) -> List[Tensor]:
        z = self.encoder(clips, masks_enc)
        z = self.predictor(z, masks_enc, masks_pred)
        return per_sample_losses_all_groups(z, h_raw, masks_pred, apply_masks, loss_exp)


def uniform_select(
    clips: List[Tensor],
    masks_enc: List[List[Tensor]],
    masks_pred: List[List[Tensor]],
    oversample_k: float,
    generator: torch.Generator = None,
) -> Tuple[List[Tensor], List[List[Tensor]], List[List[Tensor]], Dict]:
    g = generator if generator is not None else torch.Generator(device="cpu")
    sel_clips: List[Tensor] = []
    sel_masks_enc: List[List[Tensor]] = []
    sel_masks_pred: List[List[Tensor]] = []
    diagnostics: Dict = {"per_group": []}

    for g_idx, (c_i, menc_i, mpred_i) in enumerate(zip(clips, masks_enc, masks_pred)):
        b_super = c_i.shape[0]
        target_bs_i = max(1, round(b_super / oversample_k))
        perm = torch.randperm(b_super, generator=g)[:target_bs_i].to(c_i.device)

        sel_clips.append(c_i[perm])
        sel_masks_enc.append([m[perm] for m in menc_i])
        sel_masks_pred.append([m[perm] for m in mpred_i])

        diagnostics["per_group"].append(
            {
                "fpc_group": g_idx,
                "super_batch_size": int(b_super),
                "selected_batch_size": int(target_bs_i),
                "reducible_surprise_selected_mean": float("nan"),
                "reducible_surprise_superbatch_mean": float("nan"),
            }
        )
    return sel_clips, sel_masks_enc, sel_masks_pred, diagnostics


def oversample_select(
    clips: List[Tensor],
    masks_enc: List[List[Tensor]],
    masks_pred: List[List[Tensor]],
    encoder: torch.nn.Module,
    predictor: torch.nn.Module,
    target_encoder: torch.nn.Module,
    reference: ReferenceStudent,
    richness_oracle: RichnessOracle,
    apply_masks: ApplyMasksFn,
    loss_exp: float,
    oversample_k: float,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Tuple[List[Tensor], List[List[Tensor]], List[List[Tensor]], Dict]:
    with torch.no_grad():
        h_raw = target_encoder(clips)
        z_all = encoder(clips, masks_enc)
        z_all = predictor(z_all, masks_enc, masks_pred)

        raw_per_group = per_sample_losses_all_groups(z_all, h_raw, masks_pred, apply_masks, loss_exp)
        irr_per_group = reference.irreducible_losses_all_groups(
            clips, h_raw, masks_enc, masks_pred, apply_masks, loss_exp
        )
        reducible_per_group = [reducible_surprise(raw_i, irr_i) for raw_i, irr_i in zip(raw_per_group, irr_per_group)]
        pooled_per_group = [hi.mean(dim=1) for hi in h_raw]

    sel_clips: List[Tensor] = []
    sel_masks_enc: List[List[Tensor]] = []
    sel_masks_pred: List[List[Tensor]] = []
    diagnostics: Dict = {"per_group": []}

    for g, (c_i, menc_i, mpred_i, pooled_i, reducible_i) in enumerate(
        zip(clips, masks_enc, masks_pred, pooled_per_group, reducible_per_group)
    ):
        b_super = pooled_i.shape[0]
        target_bs_i = max(1, round(b_super / oversample_k))
        selected = greedy_select(pooled_i, reducible_i, richness_oracle, n_b=target_bs_i, alpha=alpha, beta=beta)
        idx = torch.tensor(selected, dtype=torch.long, device=pooled_i.device)

        sel_clips.append(c_i[idx])
        sel_masks_enc.append([m[idx] for m in menc_i])
        sel_masks_pred.append([m[idx] for m in mpred_i])
        richness_oracle.update_batch(pooled_i[idx])

        diagnostics["per_group"].append(
            {
                "fpc_group": g,
                "super_batch_size": int(b_super),
                "selected_batch_size": int(target_bs_i),
                "reducible_surprise_selected_mean": reducible_i[idx].mean().item(),
                "reducible_surprise_superbatch_mean": reducible_i.mean().item(),
            }
        )

    return sel_clips, sel_masks_enc, sel_masks_pred, diagnostics
