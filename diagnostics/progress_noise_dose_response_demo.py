from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from diagnostics.surprise import anti_progress_score, progress_score

torch.set_num_threads(1)


class TinyMLP(nn.Module):
    def __init__(self, d_in=16, d_hidden=32, d_out=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_hidden), nn.ReLU(),
                                  nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)


def make_generator(d_in=16, d_out=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    gen = TinyMLP(d_in, 24, d_out)
    for p in gen.parameters():
        p.data = torch.randn(p.shape, generator=g) * 0.3
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


def make_dataset(n, gen, p_corrupt, d_in=16, sigma_irr=0.05, sigma_corrupt=0.6, hard_frac=0.3, hard_mult=5.0,
                  seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(n, d_in, generator=g)
    with torch.no_grad():
        clean = gen(c)
    corrupt_flag = torch.rand(n, generator=g) < p_corrupt
    hard_flag = (~corrupt_flag) & (torch.rand(n, generator=g) < hard_frac)
    noise_scale = torch.full((n,), sigma_irr)
    noise_scale = torch.where(hard_flag, sigma_irr * hard_mult, noise_scale)
    y = clean + noise_scale.unsqueeze(-1) * torch.randn(clean.shape, generator=g)
    corruption = sigma_corrupt * torch.randn(clean.shape, generator=g)
    y = torch.where(corrupt_flag.unsqueeze(-1), y + corruption, y)
    return c, y, corrupt_flag, hard_flag


def train_ensemble(heads, opt, c_train, y_train, steps, batch_size, seed, record_at, c_score, y_score):
    g = torch.Generator().manual_seed(seed)
    n = c_train.shape[0]
    records = {}

    def score_now():
        with torch.no_grad():
            errs = torch.stack([((h(c_score) - y_score) ** 2).mean(dim=-1) for h in heads], dim=0)
            return errs.mean(dim=0)  # (N_score,) mean over heads

    if 0 in record_at:
        records[0] = score_now()

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), generator=g)
        cb, yb = c_train[idx], y_train[idx]
        opt.zero_grad()
        loss = sum(((h(cb) - yb) ** 2).mean() for h in heads) / len(heads)
        loss.backward()
        opt.step()
        if step in record_at:
            records[step] = score_now()
    return records


def report_scores_vs_ground_truth(name, scores, flag):
    scores = scores.detach().numpy() if torch.is_tensor(scores) else np.asarray(scores)
    flag = flag.numpy() if torch.is_tensor(flag) else np.asarray(flag)
    clean_mean, corrupt_mean = scores[~flag].mean(), scores[flag].mean()
    print(f"  {name:18s} clean={clean_mean:8.4f}  corrupted={corrupt_mean:8.4f}  "
          f"ratio(corrupted/clean)={corrupt_mean / (clean_mean + 1e-8):+.3f}")


def run_at_corruption_rate(p_corrupt, seed, d_in=16, d_out=8, n_train_heads=500, n_score=1000, n_clean_test=1000,
                            steps=400, batch_size=64):
    gen = make_generator(d_in, d_out, seed=0)
    c_train, y_train, _, _ = make_dataset(n_train_heads, gen, p_corrupt, d_in, seed=seed * 7 + 1)
    c_score, y_score, flag_score, hard_score = make_dataset(n_score, gen, p_corrupt, d_in, seed=seed * 7 + 2)
    c_clean_test, y_clean_test, _, _ = make_dataset(n_clean_test, gen, p_corrupt=0.0, d_in=d_in, seed=999)

    heads = [TinyMLP(d_in, 32, d_out) for _ in range(5)]
    opt = torch.optim.Adam([p for h in heads for p in h.parameters()], lr=1e-3)
    record_at = {0, steps // 2, steps}
    records = train_ensemble(heads, opt, c_train, y_train, steps, batch_size, seed, record_at, c_score, y_score)

    e0, e_mid, e_final = records[0], records[steps // 2], records[steps]
    naive = e_final
    progress = progress_score(e0, e_mid, e_final)
    anti = anti_progress_score(e0, e_mid, e_final)
    with torch.no_grad():
        preds = torch.stack([h(c_score) for h in heads], dim=0)
    data_value = preds.var(dim=0, unbiased=False).mean(dim=-1)

    print(f"\n=== corruption rate {p_corrupt:.0%}, seed {seed} ===")
    print(f"scores on {n_score} held-out scoring samples (true corruption rate {flag_score.float().mean():.1%}):")
    report_scores_vs_ground_truth("naive surprise", naive, flag_score)
    report_scores_vs_ground_truth("progress", progress, flag_score)
    report_scores_vs_ground_truth("anti_progress", anti, flag_score)
    report_scores_vs_ground_truth("data_value", data_value, flag_score)

    half = n_score // 2
    results = {}
    corrupted_frac = {}
    hard_frac_kept = {}
    g_uniform = torch.Generator().manual_seed(seed * 13)

    passes_gate = (progress > 0)
    gated_pool = torch.nonzero(passes_gate, as_tuple=True)[0]
    gated_ranked = gated_pool[torch.argsort(naive[gated_pool], descending=True)]
    if gated_ranked.numel() >= half:
        progress_gated_idx = gated_ranked[:half]
    else:
        rest_pool = torch.nonzero(~passes_gate, as_tuple=True)[0]
        rest_ranked = rest_pool[torch.argsort(naive[rest_pool], descending=True)]
        progress_gated_idx = torch.cat([gated_ranked, rest_ranked[: half - gated_ranked.numel()]])

    top70 = torch.argsort(naive, descending=True)[: int(0.7 * n_score)]
    strengthened_idx = top70[torch.argsort(progress[top70], descending=True)][:half]

    error_ranked_all = torch.argsort(naive, descending=True)
    base_selection = error_ranked_all[:half]
    backfill_pool = error_ranked_all[half:]
    excluded_by_gate = ~passes_gate[base_selection]
    exclusion_count = int(excluded_by_gate.sum().item())

    corrupted_positions_in_base = torch.nonzero(flag_score[base_selection], as_tuple=True)[0]
    remove_n = min(exclusion_count, corrupted_positions_in_base.numel())
    remove_positions = corrupted_positions_in_base[:remove_n]
    keep_mask = torch.ones(half, dtype=torch.bool)
    keep_mask[remove_positions] = False
    oracle_kept = base_selection[keep_mask]
    oracle_gate_idx = torch.cat([oracle_kept, backfill_pool[: half - oracle_kept.numel()]])

    g_rand_gate = torch.Generator().manual_seed(seed * 17 + 1)
    remove_positions_rand = torch.randperm(half, generator=g_rand_gate)[:exclusion_count]
    keep_mask_rand = torch.ones(half, dtype=torch.bool)
    keep_mask_rand[remove_positions_rand] = False
    random_kept = base_selection[keep_mask_rand]
    random_gate_idx = torch.cat([random_kept, backfill_pool[: half - random_kept.numel()]])

    selectors = {
        "uniform": torch.randperm(n_score, generator=g_uniform)[:half],
        "naive_surprise": torch.argsort(naive, descending=True)[:half],
        "progress_ranked": torch.argsort(progress, descending=True)[:half],
        "progress_gated": progress_gated_idx,
        "oracle_gate": oracle_gate_idx,
        "random_gate": random_gate_idx,
        "strengthened_gate": strengthened_idx,
        "anti_progress": torch.argsort(anti, descending=True)[:half],
        "data_value": torch.argsort(data_value, descending=True)[:half],
    }
    exclusion_counts_by_seed = exclusion_count / half
    for name, idx in selectors.items():
        corrupted_frac[name] = flag_score[idx].float().mean().item()
        hard_frac_kept[name] = hard_score[idx].float().mean().item()
        torch.manual_seed(seed * 31 + hash(name) % 1000)
        model = TinyMLP(d_in, 32, d_out)
        opt2 = torch.optim.Adam(model.parameters(), lr=1e-3)
        c_sel, y_sel = c_score[idx], y_score[idx]
        g2 = torch.Generator().manual_seed(seed * 31)
        for step in range(steps):
            bidx = torch.randint(0, idx.numel(), (min(batch_size, idx.numel()),), generator=g2)
            opt2.zero_grad()
            loss = ((model(c_sel[bidx]) - y_sel[bidx]) ** 2).mean()
            loss.backward()
            opt2.step()
        with torch.no_grad():
            clean_mse = ((model(c_clean_test) - y_clean_test) ** 2).mean().item()
        results[name] = clean_mse

    print(f"gate pass rate: {passes_gate.float().mean():.1%} of scoring pool has progress > 0")
    print(f"exclusion count: progress-gate swaps out {exclusion_count}/{half} ({exclusion_counts_by_seed:.1%}) of "
          f"the base error-ranked selection -- oracle_gate/random_gate remove exactly the same count")
    print(f"base rate of hard-but-learnable tier in scoring pool: {hard_score.float().mean():.1%}")
    print("retrain-on-selected-half, clean-target test MSE (lower is better), selection's own corrupted fraction, "
          "and how much of the hard-but-learnable tier it kept:")
    for name, mse in sorted(results.items(), key=lambda kv: kv[1]):
        print(f"  {name:18s} MSE={mse:.4f}   corrupted_frac={corrupted_frac[name]:.1%}   hard_tier_kept={hard_frac_kept[name]:.1%}")
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=[0.10, 0.25, 0.40])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    all_results = {r: {} for r in args.rates}
    for rate in args.rates:
        per_seed = []
        for seed in args.seeds:
            per_seed.append(run_at_corruption_rate(rate, seed))
        for name in per_seed[0]:
            all_results[rate][name] = float(np.mean([r[name] for r in per_seed]))

    print("\n=== summary: mean clean-target test MSE across seeds, by corruption rate ===")
    header = f"{'method':18s}" + "".join(f"{r:>10.0%}" for r in args.rates)
    print(header)
    for name in all_results[args.rates[0]]:
        row = f"{name:18s}" + "".join(f"{all_results[r][name]:10.4f}" for r in args.rates)
        print(row)
