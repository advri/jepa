"""
downstream_eval.py

Closes the loop the rest of this package leaves open: the paper's Section
7.3/7.4 dose-response and paired-seed comparisons run on a synthetic MLP
testbed (diagnostics/progress_noise_dose_response_demo.py). Nothing in the
jepa-optimization zip yet evaluates real V-JEPA2 features this way. This
module does that: embed a small labeled probe set through a frozen encoder
checkpoint, score it with the repo's own knn_eval.knn_accuracy, and compare
conditions (e.g. curriculum mode="random" vs "richness_surprise") across
matched seeds with the repo's own stats.paired_stats -- the same paired,
Holm-style statistic the paper itself used for the real falsification result
in Section 7.4, just pointed at real features instead of synthetic ones.

WHAT THIS MODULE DOES NOT DO: load a vjepa2 checkpoint or run video
preprocessing. That's deliberately delegated to an `embed_fn` you supply,
built from the REAL, already-tested official loading code rather than a
reimplementation here:

    evals/video_classification_frozen/models.py :: init_module(...)
    evals/video_classification_frozen/eval.py   :: load_pretrained(encoder,
        pretrained_path, checkpoint_key="target_encoder")

`checkpoint_key="target_encoder"` matters: it's the EMA target, the more
stable representation, and it's what these official eval scripts load by
default for exactly this kind of frozen readout -- match that convention
rather than loading the online `encoder` weights instead.

Your embed_fn signature: `Callable[[List[str]], torch.Tensor]`, taking a
list of clip paths and returning one pooled embedding per clip (mean over
tokens, matching the pooling convention already used in diagnostics/richness.py
and diagnostics/surprise.py elsewhere in this codebase).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import torch

# jepa-optimization/ itself should already be on sys.path by the time this
# module is imported from the notebook (same convention as curriculum_hooks.py);
# this is just a defensive fallback so the module is also importable stand-alone.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diagnostics.knn_eval import knn_accuracy   # noqa: E402
from diagnostics.stats import paired_stats        # noqa: E402


EmbedFn = Callable[[List[str]], torch.Tensor]


def embed_clips(embed_fn: EmbedFn, clip_paths: Sequence[str], batch_size: int = 8) -> torch.Tensor:
    """Batch clip_paths through embed_fn (which does the real, expensive frozen
    forward pass) and concatenate. Kept separate from embed_fn itself so a slow
    per-clip embed_fn can still be used without every caller re-implementing
    batching."""
    chunks = []
    for i in range(0, len(clip_paths), batch_size):
        chunk_paths = clip_paths[i : i + batch_size]
        emb = embed_fn(chunk_paths)
        assert emb.dim() == 2 and emb.shape[0] == len(chunk_paths), (
            f"embed_fn must return one pooled embedding per clip, got shape {tuple(emb.shape)} "
            f"for {len(chunk_paths)} clips"
        )
        chunks.append(emb)
    return torch.cat(chunks, dim=0)


def knn_probe_accuracy(
    embed_fn: EmbedFn,
    bank_paths: Sequence[str],
    bank_labels: Sequence[int],
    query_paths: Sequence[str],
    query_labels: Sequence[int],
    num_classes: int,
    k: int = 20,
    batch_size: int = 8,
) -> float:
    """One condition, one seed/checkpoint -> one kNN accuracy number."""
    bank_emb = embed_clips(embed_fn, bank_paths, batch_size)
    query_emb = embed_clips(embed_fn, query_paths, batch_size)
    bank_labels_t = torch.as_tensor(list(bank_labels), dtype=torch.long)
    query_labels_t = torch.as_tensor(list(query_labels), dtype=torch.long)
    return knn_accuracy(bank_emb, bank_labels_t, query_emb, query_labels_t, num_classes=num_classes, k=k)


def compare_conditions_paired(
    condition_embed_fns: Dict[str, Sequence[EmbedFn]],
    bank_paths: Sequence[str],
    bank_labels: Sequence[int],
    query_paths: Sequence[str],
    query_labels: Sequence[int],
    num_classes: int,
    k: int = 20,
    batch_size: int = 8,
) -> Dict[str, object]:
    """
    condition_embed_fns: e.g.
        {
          "random":            [embed_fn_seed0, embed_fn_seed1, embed_fn_seed2],
          "richness_surprise":  [embed_fn_seed0, embed_fn_seed1, embed_fn_seed2],
        }
    Each embed_fn came from a DIFFERENT short training run's checkpoint (same
    seed index => matched pair, same as the paper's paired-seed methodology
    in Section 7.4 -- keep everything else about the two runs identical
    except which curriculum mode was used, exactly like curriculum_hooks.py's
    mode="random" fair-baseline design is meant for).

    Returns per-condition accuracy lists plus a paired_stats comparison for
    every pair of conditions, using the SAME diagnostics.stats.paired_stats
    the paper's own Section 7.4 result was computed with.
    """
    conditions = list(condition_embed_fns.keys())
    n_seeds = {c: len(fns) for c, fns in condition_embed_fns.items()}
    assert len(set(n_seeds.values())) == 1, (
        f"paired comparison needs the same number of seeds per condition, got {n_seeds}"
    )

    accuracies: Dict[str, List[float]] = {}
    for cond, fns in condition_embed_fns.items():
        accs = []
        for seed_idx, embed_fn in enumerate(fns):
            acc = knn_probe_accuracy(
                embed_fn, bank_paths, bank_labels, query_paths, query_labels,
                num_classes=num_classes, k=k, batch_size=batch_size,
            )
            print(f"[downstream_eval] condition={cond!r} seed={seed_idx} kNN acc={acc:.4f}")
            accs.append(acc)
        accuracies[cond] = accs

    pairwise = {}
    for i in range(len(conditions)):
        for j in range(i + 1, len(conditions)):
            a, b = conditions[i], conditions[j]
            stat = paired_stats(accuracies[a], accuracies[b])
            pairwise[f"{a}_vs_{b}"] = stat
            print(f"[downstream_eval] {a} vs {b}: mean_diff={stat['mean_diff']:+.4f} "
                  f"p={stat['p_value']:.4g} cohens_d={stat['cohens_d']:+.3f} (n={stat['n']} paired seeds)")

    return {"accuracies": accuracies, "pairwise": pairwise}


if __name__ == "__main__":
    # Self-test with synthetic clip "paths" (just int-tagged strings) and a
    # fake embed_fn (random projection + a controllable signal), so the
    # bank/query/paired-stats plumbing is verified without needing a GPU,
    # vjepa2, or real video -- swap in a real embed_fn built from
    # evals/video_classification_frozen on Colab; nothing else here changes.
    import random

    random.seed(0)
    torch.manual_seed(0)

    n_classes = 4
    n_per_class = 12
    paths, labels = [], []
    for c in range(n_classes):
        for i in range(n_per_class):
            paths.append(f"class{c}_clip{i}.mp4")
            labels.append(c)
    combined = list(zip(paths, labels))
    random.shuffle(combined)
    paths, labels = zip(*combined)
    split = int(0.6 * len(paths))
    bank_paths, query_paths = paths[:split], paths[split:]
    bank_labels, query_labels = labels[:split], labels[split:]

    class_centers = torch.randn(n_classes, 16)

    def make_fake_embed_fn(signal_strength: float, seed: int) -> EmbedFn:
        g = torch.Generator().manual_seed(seed)
        def embed_fn(chunk_paths: List[str]) -> torch.Tensor:
            out = []
            for p in chunk_paths:
                c = int(p.split("class")[1].split("_")[0])
                noise = torch.randn(16, generator=g)
                out.append(signal_strength * class_centers[c] + (1 - signal_strength) * noise)
            return torch.stack(out)
        return embed_fn

    # "richness_surprise" stands in for a condition whose checkpoints happen to
    # carry a stronger class signal than "random"'s -- verifies compare_conditions_paired
    # actually detects a real, seed-matched difference when one exists.
    condition_embed_fns = {
        "random": [make_fake_embed_fn(0.35, seed=s) for s in range(5)],
        "richness_surprise": [make_fake_embed_fn(0.55, seed=100 + s) for s in range(5)],
    }

    result = compare_conditions_paired(
        condition_embed_fns, bank_paths, bank_labels, query_paths, query_labels,
        num_classes=n_classes, k=5,
    )
    # paired_stats(a, b) reports mean(b) - mean(a) (see diagnostics/stats.py);
    # called here as paired_stats(random, richness_surprise), so a positive
    # mean_diff means richness_surprise scored higher.
    diff = result["pairwise"]["random_vs_richness_surprise"]["mean_diff"]
    assert diff > 0, f"expected richness_surprise (stronger signal) to beat random, got mean_diff={diff}"
    print("OK  compare_conditions_paired detects a real seed-matched accuracy gap "
          f"(richness_surprise - random = {diff:+.4f})")
