from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from vjepa_integration.curriculum_hooks import (
    ReferenceStudent,
    oversample_select,
    per_sample_losses_all_groups,
    reconstruct_scalar_loss,
    uniform_select,
)
from diagnostics.richness import RichnessOracle


def apply_masks(x, masks, concat=True):
    all_x = []
    for m in masks:
        mask_keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
        all_x += [torch.gather(x, dim=1, index=mask_keep)]
    if not concat:
        return all_x
    return torch.cat(all_x, dim=0)


class MirrorMultiSeqWrapper(nn.Module):

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x, masks=None):
        if masks is None:
            return [self.backbone(xi) for xi in x]
        outs = [[] for _ in x]
        for i, (xi, mi) in enumerate(zip(x, masks)):
            for mij in mi:
                outs[i] += [self.backbone(xi, masks=mij)]
        return outs


class MirrorPredictorMultiSeqWrapper(nn.Module):

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x, masks_x, masks_y, has_cls=False):
        outs = [[] for _ in x]
        for i, (xi, mxi, myi) in enumerate(zip(x, masks_x, masks_y)):
            for xij, mxij, myij in zip(xi, mxi, myi):
                outs[i] += [self.backbone(xij, mxij, myij, mask_index=i, has_cls=has_cls)]
        return outs


class DummyBackbone(nn.Module):

    def __init__(self, din, dout):
        super().__init__()
        self.proj = nn.Linear(din, dout)
        self.embed_dim = dout

    def forward(self, x, masks=None):
        if masks is not None:
            idx = masks.unsqueeze(-1).repeat(1, 1, x.size(-1))
            x = torch.gather(x, dim=1, index=idx)
        return self.proj(x)


class DummyPredictorBackbone(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x, masks_x, masks_y, mask_index=0, has_cls=False):
        return self.proj(x) + 100.0 * mask_index


def make_toy_model(din=8, d=6):
    encoder = MirrorMultiSeqWrapper(DummyBackbone(din, d))
    target_encoder = MirrorMultiSeqWrapper(DummyBackbone(din, d))
    predictor = MirrorPredictorMultiSeqWrapper(DummyPredictorBackbone(d))
    return encoder, target_encoder, predictor


def make_toy_batch(group_batch_sizes, n_tokens=5, n_keep=3, din=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    clips, masks_enc, masks_pred = [], [], []
    for b in group_batch_sizes:
        clips.append(torch.randn(b, n_tokens, din, generator=g))
        idx = torch.stack([torch.randperm(n_tokens, generator=g)[:n_keep] for _ in range(b)])
        masks_enc.append([idx])
        masks_pred.append([idx])
    return clips, masks_enc, masks_pred


def test_per_sample_matches_scalar_loss():
    torch.manual_seed(0)
    encoder, target_encoder, predictor = make_toy_model()
    clips, masks_enc, masks_pred = make_toy_batch([5, 7])
    loss_exp = 2.0

    with torch.no_grad():
        h_raw = target_encoder(clips)
        z = predictor(encoder(clips, masks_enc), masks_enc, masks_pred)

        h_masked = [apply_masks(hi, mi, concat=False) for hi, mi in zip(h_raw, masks_pred)]
        scalar_loss, n = 0.0, 0
        for zi, hi in zip(z, h_masked):
            for zij, hij in zip(zi, hi):
                scalar_loss += torch.mean(torch.abs(zij - hij) ** loss_exp) / loss_exp
                n += 1
        scalar_loss = float(scalar_loss / n)

        per_group = per_sample_losses_all_groups(z, h_raw, masks_pred, apply_masks, loss_exp)
        reconstructed = reconstruct_scalar_loss(per_group, masks_pred)

    assert len(per_group) == 2
    assert per_group[0].shape == (5,)
    assert per_group[1].shape == (7,)
    assert abs(reconstructed - scalar_loss) / max(abs(scalar_loss), 1e-8) < 1e-4, (reconstructed, scalar_loss)
    print(f"OK  per-sample reconstruction matches scalar loss_fn: {reconstructed:.6f} == {scalar_loss:.6f}")


def test_reference_uses_correct_mask_index():
    torch.manual_seed(0)
    encoder, target_encoder, predictor = make_toy_model()
    reference = ReferenceStudent(encoder, predictor)
    clips, masks_enc, masks_pred = make_toy_batch([4, 4])
    loss_exp = 2.0

    with torch.no_grad():
        h_raw = target_encoder(clips)
        correct = reference.irreducible_losses_all_groups(clips, h_raw, masks_enc, masks_pred, apply_masks, loss_exp)

        wrong_z1 = reference.predictor(
            reference.encoder([clips[1]], [masks_enc[1]]), [masks_enc[1]], [masks_pred[1]]
        )
        from vjepa_integration.curriculum_hooks import per_sample_loss_one_group

        wrong_group1 = per_sample_loss_one_group(wrong_z1[0], h_raw[1], masks_pred[1], apply_masks, loss_exp)

    assert not torch.allclose(correct[1], wrong_group1), "test is supposed to catch a real mask_index bug"
    print("OK  reference scoring uses each group's real mask_index (catches the isolation bug)")


def test_oversample_select_shapes_and_group_independence():
    torch.manual_seed(0)
    encoder, target_encoder, predictor = make_toy_model(din=8, d=6)
    reference = ReferenceStudent(encoder, predictor)
    richness = RichnessOracle(dim=6, ridge=1.0, forgetting=0.98)

    clips, masks_enc, masks_pred = make_toy_batch([12, 20], din=8)
    oversample_k = 4

    sel_clips, sel_menc, sel_mpred, diag = oversample_select(
        clips, masks_enc, masks_pred, encoder, predictor, target_encoder, reference, richness,
        apply_masks, loss_exp=2.0, oversample_k=oversample_k, alpha=1.0, beta=1.0,
    )

    assert len(sel_clips) == 2
    assert sel_clips[0].shape[0] == 3, sel_clips[0].shape
    assert sel_clips[1].shape[0] == 5, sel_clips[1].shape
    assert sel_menc[0][0].shape[0] == 3 and sel_mpred[0][0].shape[0] == 3
    assert sel_menc[1][0].shape[0] == 5 and sel_mpred[1][0].shape[0] == 5
    assert richness.n_updates == 3 + 5, "oracle must be updated with SELECTED clips only, once each"
    assert diag["per_group"][0]["super_batch_size"] == 12
    assert diag["per_group"][1]["super_batch_size"] == 20
    for c in sel_clips:
        assert c.grad_fn is None, "selection must run under no_grad -- nothing selected should carry a graph"
    print("OK  oversample_select: correct per-group shapes, no cross-group leakage, no_grad respected")
    print("    diagnostics:", diag)


def test_reference_refresh_and_isolation():
    torch.manual_seed(0)
    encoder, target_encoder, predictor = make_toy_model()
    reference = ReferenceStudent(encoder, predictor)

    before = reference.encoder.backbone.proj.weight.clone()
    with torch.no_grad():
        for p in encoder.backbone.parameters():
            p.add_(1.0)
    after_live_step = reference.encoder.backbone.proj.weight.clone()
    assert torch.equal(before, after_live_step), "reference must NOT move when the live encoder is updated"

    reference.refresh(encoder, predictor)
    after_refresh = reference.encoder.backbone.proj.weight.clone()
    assert not torch.equal(before, after_refresh), "refresh() must actually pull in the live encoder's new weights"
    for p in reference.encoder.parameters():
        assert not p.requires_grad, "reference parameters must stay frozen"
    print("OK  reference snapshot is isolated from the live model until refresh() is called")


def test_uniform_select_matches_oversample_select_sizing():
    torch.manual_seed(0)
    clips, masks_enc, masks_pred = make_toy_batch([12, 20], din=8)
    oversample_k = 4

    g = torch.Generator().manual_seed(1)
    sel_clips, sel_menc, sel_mpred, diag = uniform_select(clips, masks_enc, masks_pred, oversample_k, generator=g)

    assert sel_clips[0].shape[0] == 3
    assert sel_clips[1].shape[0] == 5
    assert sel_menc[0][0].shape[0] == 3 and sel_mpred[0][0].shape[0] == 3
    assert sel_menc[1][0].shape[0] == 5 and sel_mpred[1][0].shape[0] == 5
    assert diag["per_group"][0]["super_batch_size"] == 12
    assert diag["per_group"][1]["super_batch_size"] == 20
    import math
    assert math.isnan(diag["per_group"][0]["reducible_surprise_selected_mean"])
    print("OK  uniform_select matches oversample_select's per-group target sizes, does no scoring")


if __name__ == "__main__":
    test_per_sample_matches_scalar_loss()
    test_reference_uses_correct_mask_index()
    test_oversample_select_shapes_and_group_independence()
    test_reference_refresh_and_isolation()
    test_uniform_select_matches_oversample_select_sizing()
    print("\nall curriculum_hooks tests passed")
