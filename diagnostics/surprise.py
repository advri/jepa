from __future__ import annotations
import copy
import numpy as np
import torch


class ReferenceModel:

    def __init__(self, source_module: torch.nn.Module):
        self.model = copy.deepcopy(source_module).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def irreducible_loss(self, frames: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        per_sample_loss, _ = self.model.forward_loss(frames, ctx_idx, tgt_idx)
        return per_sample_loss

    @torch.no_grad()
    def refresh(self, source_module: torch.nn.Module) -> None:
        self.model.load_state_dict(source_module.state_dict())


def reducible_surprise(raw_loss_per_sample: torch.Tensor, irreducible_loss_per_sample: torch.Tensor) -> torch.Tensor:
    return raw_loss_per_sample - irreducible_loss_per_sample


def prediction_gain_single(model: torch.nn.Module, forward_loss_fn, sample_args: tuple, lr: float = 1e-2) -> float:
    trial = copy.deepcopy(model)
    trial.zero_grad(set_to_none=True)
    loss_before = forward_loss_fn(trial, *sample_args)
    loss_before.backward()
    with torch.no_grad():
        for p in trial.parameters():
            if p.grad is not None:
                p.sub_(lr * p.grad)
    with torch.no_grad():
        loss_after = forward_loss_fn(trial, *sample_args)
    return loss_before.item() - loss_after.item()


def prediction_gain_batch(model: torch.nn.Module, forward_loss_fn, per_sample_args: list, lr: float = 1e-2) -> torch.Tensor:
    return torch.tensor([prediction_gain_single(model, forward_loss_fn, args, lr) for args in per_sample_args])


def progress_score(e0, e_mid, e_final, eps: float = 1e-8):
    is_torch = hasattr(e0, "clamp")
    lib = torch if is_torch else np
    e0 = e0 if is_torch else np.asarray(e0, dtype=float)
    e_mid = e_mid if is_torch else np.asarray(e_mid, dtype=float)
    e_final = e_final if is_torch else np.asarray(e_final, dtype=float)
    p_half = lib.log((e0 + eps) / (e_mid + eps))
    p_full = lib.log((e0 + eps) / (e_final + eps))
    best = lib.maximum(p_half, p_full)
    zero = torch.zeros_like(best) if is_torch else 0.0
    return lib.maximum(best, zero)


def anti_progress_score(e0, e_mid, e_final, eps: float = 1e-8):
    is_torch = hasattr(e0, "clamp")
    lib = torch if is_torch else np
    e0 = e0 if is_torch else np.asarray(e0, dtype=float)
    e_mid = e_mid if is_torch else np.asarray(e_mid, dtype=float)
    e_final = e_final if is_torch else np.asarray(e_final, dtype=float)
    p_half = lib.log((e0 + eps) / (e_mid + eps))
    p_full = lib.log((e0 + eps) / (e_final + eps))
    worst = lib.minimum(p_half, p_full)
    zero = torch.zeros_like(worst) if is_torch else 0.0
    return lib.maximum(-worst, zero)


def reducible_irreducible_decomposition(mu, z, m, V):
    is_torch = hasattr(mu, "clamp")
    lib = torch if is_torch else np
    diff_pred = mu - z
    diff_mean = mu - m
    lhs = lib.mean(lib.sum(diff_pred * diff_pred, dim=-1) if is_torch else np.sum(diff_pred * diff_pred, axis=-1))
    reducible = lib.mean(lib.sum(diff_mean * diff_mean, dim=-1) if is_torch else np.sum(diff_mean * diff_mean, axis=-1))
    if V.ndim == m.ndim:
        irr_per_sample = lib.sum(V, dim=-1) if is_torch else np.sum(V, axis=-1)
    else:
        irr_per_sample = torch.diagonal(V, dim1=-2, dim2=-1).sum(-1) if is_torch else np.trace(V, axis1=-2, axis2=-1)
    irreducible = lib.mean(irr_per_sample)
    residual = lhs - (reducible + irreducible)
    return lhs, reducible, irreducible, residual


def _self_test():
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
    from toy_video_jepa.model import ToyJEPA, generate_batch
    from toy_video_jepa.train import ExpConfig, build_optim, train_steps, pretrain_reference

    torch.manual_seed(0)
    cfg = ExpConfig()
    live = ToyJEPA(input_dim=cfg.data.grid ** 2, dim=cfg.dim, num_frames=cfg.frames, n_ctx=cfg.n_ctx)
    opt = build_optim(live, cfg.lr)
    train_steps(live, opt, cfg, n_steps=25)
    live.eval()
    reference = pretrain_reference(cfg, steps=300, seed=777)
    ref_wrapper = ReferenceModel(reference)

    batch_size = 40
    frames, labels, corrupted = generate_batch(batch_size, cfg.data)
    ctx_idx, tgt_idx = live.make_mask(batch_size)

    with torch.no_grad():
        raw_loss, _ = live.forward_loss(frames, ctx_idx, tgt_idx)
        irr_loss = ref_wrapper.irreducible_loss(frames, ctx_idx, tgt_idx)
    red = reducible_surprise(raw_loss, irr_loss)

    def floss(m, frames_i, ctx_i, tgt_i):
        per_sample, _ = m.forward_loss(frames_i, ctx_i, tgt_i)
        return per_sample.mean()

    per_sample_args = [(frames[i:i + 1], ctx_idx[i:i + 1], tgt_idx[i:i + 1]) for i in range(batch_size)]
    gain = prediction_gain_batch(live, floss, per_sample_args, lr=0.05)

    def report(name, values):
        clean_mean, corrupt_mean = values[~corrupted].mean().item(), values[corrupted].mean().item()
        print(f"{name:20s} clean={clean_mean:8.4f}  corrupted={corrupt_mean:8.4f}  "
              f"ratio(corrupted/clean)={corrupt_mean / clean_mean:+.3f}")

    report("raw surprise", raw_loss)
    report("reducible surprise", red)
    report("prediction gain", gain)


def _progress_self_test():
    rng = np.random.default_rng(0)
    n = 200

    e0_learn = rng.normal(1.0, 0.1, n).clip(min=0.05)
    e_mid_learn = e0_learn * rng.normal(0.5, 0.08, n).clip(min=0.05)
    e_final_learn = e_mid_learn * rng.normal(0.3, 0.08, n).clip(min=0.02)

    floor = 0.8
    e0_irr = rng.normal(floor, 0.15, n).clip(min=0.05)
    e_mid_irr = rng.normal(floor, 0.15, n).clip(min=0.05)
    e_final_irr = rng.normal(floor, 0.15, n).clip(min=0.05)

    e0_bad = rng.normal(0.3, 0.05, n).clip(min=0.02)
    e_mid_bad = e0_bad * rng.normal(1.5, 0.1, n)
    e_final_bad = e_mid_bad * rng.normal(1.8, 0.1, n)

    prog_learn = progress_score(e0_learn, e_mid_learn, e_final_learn)
    prog_irr = progress_score(e0_irr, e_mid_irr, e_final_irr)
    prog_bad = progress_score(e0_bad, e_mid_bad, e_final_bad)
    anti_learn = anti_progress_score(e0_learn, e_mid_learn, e_final_learn)
    anti_irr = anti_progress_score(e0_irr, e_mid_irr, e_final_irr)
    anti_bad = anti_progress_score(e0_bad, e_mid_bad, e_final_bad)

    print("progress_score      learnable=%.3f  irreducible=%.3f  worsening=%.3f"
          % (prog_learn.mean(), prog_irr.mean(), prog_bad.mean()))
    print("anti_progress_score  learnable=%.3f  irreducible=%.3f  worsening=%.3f"
          % (anti_learn.mean(), anti_irr.mean(), anti_bad.mean()))
    assert prog_learn.mean() > 5 * max(prog_irr.mean(), 1e-6), "progress must clearly separate learnable from flat-noisy"
    assert prog_learn.mean() > prog_bad.mean(), "a worsening sample must not out-score a learnable one on progress"
    assert anti_bad.mean() > anti_learn.mean(), "anti-progress must flag the worsening group hardest"
    assert anti_bad.mean() > anti_irr.mean(), "worsening (actively harmful) should out-flag merely-flat-noisy"
    print("OK  progress_score / anti_progress_score separate learnable / irreducible / worsening as expected")

    d = 5
    mu = rng.normal(0, 1, (2000, d))
    m = mu + rng.normal(0, 0.7, (2000, d))
    var_diag = np.abs(rng.normal(2.0, 0.3, (2000, d)))
    z = m + rng.normal(0, 1, (2000, d)) * np.sqrt(var_diag)

    lhs, reducible, irreducible, residual = reducible_irreducible_decomposition(mu, z, m, var_diag)
    print(f"decomposition check: lhs={lhs:.4f}  reducible+irreducible={reducible + irreducible:.4f}  "
          f"residual={residual:+.4f}  (expect residual ~ 0 up to Monte Carlo noise at N=2000)")
    assert abs(residual) < 0.15 * lhs, "reducible+irreducible should reconstruct the realized error to within MC noise"
    print("OK  reducible_irreducible_decomposition identity holds numerically")


if __name__ == "__main__":
    _self_test()
    print()
    _progress_self_test()
