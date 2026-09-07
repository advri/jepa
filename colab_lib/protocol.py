"""
protocol.py

Pre-registration + multiple-comparison correction for the curriculum
comparison in Stage B (and Stage C). Fills a real gap: `diagnostics/stats.py`'s
`paired_stats` gives one raw p-value per pair; nothing in the existing
codebase corrects across running SEVERAL pairwise comparisons at once, and
nothing declares a smallest-effect-size-of-interest or writes hypotheses
down before results exist.

Template: the paper's own Section 7.4 methodology (paired seeds,
Holm-corrected contrasts, a declared smallest effect size, a
redundancy-suppressed control point) -- scaled down to what's feasible at
this toy Colab budget, not a claim of matching its statistical power.

Two things this buys over calling `paired_stats` directly:
1. Holm-Bonferroni correction across however many pairwise comparisons you
   run, so "found something at p<0.05" isn't inflated by testing several
   pairs and reporting whichever one happened to clear the bar.
2. A written-down protocol, saved to disk BEFORE any run starts (see
   `save_protocol`, and the notebook cell that calls it before Stage B's
   training cells even build their configs). Pre-registration only means
   something if the hypothesis, primary comparison, and effect-size
   threshold exist before you've seen the numbers -- `save_protocol`
   deliberately refuses to overwrite an existing file so you can't quietly
   revise it after peeking at results.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple


@dataclass
class Protocol:
    primary_hypothesis: str
    primary_comparison: Tuple[str, str]
    secondary_comparisons: List[Tuple[str, str]]
    metric: str
    smallest_effect_size_of_interest: float
    alpha: float = 0.05
    correction: str = "holm"
    n_seeds: int = 2
    negative_control: str = ""
    registered_at_unix: float = field(default_factory=time.time)

    def all_comparisons(self) -> List[Tuple[str, str]]:
        return [self.primary_comparison] + list(self.secondary_comparisons)


def save_protocol(protocol: Protocol, path: str) -> str:
    """Refuses to overwrite an existing file on purpose: a protocol is only
    a real pre-registration if it's written before results exist. If you
    genuinely need to change it, rename/remove the old file explicitly
    rather than silently overwriting it."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(
            f"{path} already exists -- refusing to overwrite a registered protocol. "
            f"Move it aside first if you really mean to replace it."
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(protocol), indent=2))
    print(f"[protocol] registered {p} at unix time {protocol.registered_at_unix:.0f} "
          f"-- do not edit after this point.")
    return str(p)


def load_protocol(path: str) -> Protocol:
    d = json.loads(Path(path).read_text())
    d["primary_comparison"] = tuple(d["primary_comparison"])
    d["secondary_comparisons"] = [tuple(c) for c in d["secondary_comparisons"]]
    return Protocol(**d)


def holm_bonferroni(pvalues: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Holm's step-down procedure. Returns, in the SAME order as `pvalues`,
    whether each hypothesis is rejected at family-wise level `alpha`.

    Sort ascending; for the i-th smallest (1-indexed), reject iff
    p_(i) <= alpha / (n - i + 1) AND every smaller p-value was also
    rejected (step-down: stop at the first failure).

    NaN-safe: `paired_stats` returns NaN when a comparison is degenerate
    (e.g. zero variance across seeds, or n<2) -- a NaN p-value is treated as
    1.0 (never rejected) rather than left to Python's undefined NaN
    ordering/comparison behavior, so a degenerate comparison fails safe
    instead of silently corrupting the other comparisons' ranking."""
    import math
    clean = [1.0 if (isinstance(p, float) and math.isnan(p)) else p for p in pvalues]
    n = len(clean)
    order = sorted(range(n), key=lambda i: clean[i])
    rejected_sorted = [False] * n
    for rank, idx in enumerate(order):  # rank is 0-indexed position in sorted order
        threshold = alpha / (n - rank)
        if clean[idx] <= threshold:
            rejected_sorted[rank] = True
        else:
            break  # step-down: everything after the first failure stays unrejected
    rejected = [False] * n
    for rank, idx in enumerate(order):
        rejected[idx] = rejected_sorted[rank]
    return rejected


def evaluate_against_protocol(
    protocol: Protocol,
    metric_values: Dict[str, List[float]],
    paired_stats_fn: Callable,
) -> Dict[str, object]:
    """Runs every comparison in protocol.all_comparisons() -- primary AND
    secondary together, as ONE family for Holm correction (correcting only
    within "secondary" and reporting the primary uncorrected would defeat
    the point) -- then checks each against the declared
    smallest_effect_size_of_interest. `paired_stats_fn` is passed in rather
    than imported here so this module has no hard dependency on the
    jepa-optimization package layout; pass `diagnostics.stats.paired_stats`."""
    comparisons = protocol.all_comparisons()
    stats = [paired_stats_fn(metric_values[a], metric_values[b]) for a, b in comparisons]
    pvalues = [s["p_value"] for s in stats]
    rejected = holm_bonferroni(pvalues, alpha=protocol.alpha)

    results = []
    for (a, b), stat, rej in zip(comparisons, stats, rejected):
        meets_sesoi = abs(stat["mean_diff"]) >= protocol.smallest_effect_size_of_interest
        if rej and meets_sesoi:
            verdict = "supported"
        elif rej:
            verdict = "statistically significant but below the declared SESOI -- inconclusive, not a finding"
        else:
            verdict = "not significant after Holm correction"
        results.append({
            "comparison": f"{a}_vs_{b}",
            "mean_diff": stat["mean_diff"],
            "p_value": stat["p_value"],
            "holm_rejected": rej,
            "meets_sesoi": meets_sesoi,
            "verdict": verdict,
        })

    primary = results[0]
    print(f"[protocol] PRIMARY  {primary['comparison']}: {primary['verdict']} "
          f"(mean_diff={primary['mean_diff']:+.4f}, p={primary['p_value']:.4g}, "
          f"SESOI={protocol.smallest_effect_size_of_interest})")
    for r in results[1:]:
        print(f"[protocol] secondary {r['comparison']}: {r['verdict']} "
              f"(mean_diff={r['mean_diff']:+.4f}, p={r['p_value']:.4g})")
    return {"protocol": asdict(protocol), "results": results}


def negative_control_split(
    values: List[float], seed: int = 0,
) -> Tuple[List[float], List[float]]:
    """Split one condition's own seed values into two halves (e.g. `random`'s
    seeds) for a null self-check: comparing a group against itself should
    NOT come back Holm-significant. Keep this OUT of the main protocol's
    comparison family (it's a check on the testing procedure, not a
    scientific hypothesis competing for family-wise error control) --
    report it separately, as its own paired_stats call.

    Honesty note: at typical toy-scale seed counts (n=2-3 per half) this
    check has very low power -- a negative result here doesn't strongly
    confirm the pipeline is well-calibrated, it just fails to contradict
    it. A POSITIVE (significant) result, on the other hand, is a real red
    flag worth stopping for."""
    import random as _random
    idx = list(range(len(values)))
    _random.Random(seed).shuffle(idx)
    half = len(idx) // 2
    group_a = [values[i] for i in idx[:half]]
    group_b = [values[i] for i in idx[half:]]
    return group_a, group_b


if __name__ == "__main__":
    # holm_bonferroni against the standard textbook worked example
    # (p = .005, .01, .03, .04 at alpha=.05 -> reject the two smallest, not the two largest)
    pvals = [0.01, 0.04, 0.03, 0.005]
    rejected = holm_bonferroni(pvals, alpha=0.05)
    assert rejected == [True, False, False, True], rejected
    print("OK  holm_bonferroni matches the standard textbook worked example:", rejected)

    # a family that should ALL survive (everything tiny)
    assert holm_bonferroni([0.001, 0.002, 0.003], alpha=0.05) == [True, True, True]
    # a family that should ALL fail (everything large)
    assert holm_bonferroni([0.4, 0.5, 0.6], alpha=0.05) == [False, False, False]
    print("OK  holm_bonferroni all-reject / all-fail edge cases")

    # NaN p-value (e.g. a degenerate zero-variance comparison) must fail safe,
    # not crash and not corrupt the ranking of the OTHER, well-defined p-values
    mixed = [0.001, float("nan"), 0.002]
    rej_mixed = holm_bonferroni(mixed, alpha=0.05)
    assert rej_mixed[1] is False, "a NaN p-value must never be treated as rejected"
    assert rej_mixed[0] and rej_mixed[2], "the two real small p-values should still both reject"
    print("OK  holm_bonferroni treats NaN as p=1.0 (fail-safe) without corrupting the other ranks:", rej_mixed)

    # save_protocol refuses to silently overwrite
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        proto = Protocol(
            primary_hypothesis="richness_surprise beats random on final training loss",
            primary_comparison=("random", "richness_surprise"),
            secondary_comparisons=[("random", "surprise_only"), ("richness_surprise", "surprise_only")],
            metric="final_loss",
            smallest_effect_size_of_interest=0.05,
            n_seeds=4,
            negative_control="split random's own seeds in half; expect no Holm-significant difference",
        )
        path = f"{d}/protocol.json"
        save_protocol(proto, path)
        try:
            save_protocol(proto, path)
            raise AssertionError("save_protocol should have refused to overwrite")
        except FileExistsError:
            print("OK  save_protocol refuses to overwrite an existing registration")

        loaded = load_protocol(path)
        assert loaded.primary_comparison == ("random", "richness_surprise")
        assert loaded.secondary_comparisons == [("random", "surprise_only"), ("richness_surprise", "surprise_only")]
        print("OK  load_protocol round-trips tuples correctly")

        # a fake paired_stats_fn with a known, controllable answer -- exercises
        # evaluate_against_protocol's plumbing without needing diagnostics/stats.py
        def fake_paired_stats(a, b):
            import statistics
            diffs = [y - x for x, y in zip(a, b)]
            mean_diff = sum(diffs) / len(diffs)
            sd = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
            # small made-up p-value scheme: big |mean_diff| relative to spread -> small p
            if not sd or sd == 0:
                p = 1.0 if mean_diff == 0 else 0.001  # a real, nonzero, perfectly-constant
                                                        # difference is strong evidence, not
                                                        # an undefined one -- unlike the real
                                                        # paired_stats (which returns NaN here),
                                                        # this fake keeps the test's plumbing check simple.
            else:
                p = 0.001 if abs(mean_diff) / sd > 2 else 0.5
            return {"mean_diff": mean_diff, "p_value": p}

        metric_values = {
            "random": [3.0, 3.05, 2.98, 3.02],
            "richness_surprise": [2.5, 2.55, 2.48, 2.52],   # clearly lower -- should be "supported"
            "surprise_only": [2.98, 3.01, 2.95, 3.03],      # basically identical to random
        }
        out = evaluate_against_protocol(proto, metric_values, fake_paired_stats)
        by_name = {r["comparison"]: r for r in out["results"]}
        assert by_name["random_vs_richness_surprise"]["verdict"] == "supported"
        assert by_name["random_vs_surprise_only"]["verdict"] != "supported"
        print("OK  evaluate_against_protocol distinguishes a real gap from a null one")

        # SESOI gate: a tiny but "significant" (per fake_paired_stats) difference
        # should be flagged inconclusive, not "supported"
        proto_strict = Protocol(
            primary_hypothesis="x", primary_comparison=("a", "b"), secondary_comparisons=[],
            metric="m", smallest_effect_size_of_interest=10.0,  # deliberately huge threshold
        )
        tiny_gap = {"a": [1.0, 1.0, 1.0], "b": [1.001, 1.001, 1.001]}
        out2 = evaluate_against_protocol(proto_strict, tiny_gap, lambda a, b: {"mean_diff": 0.001, "p_value": 0.001})
        assert out2["results"][0]["verdict"].startswith("statistically significant but below")
        print("OK  SESOI gate correctly downgrades a statistically-tiny-but-'significant' result")

    ga, gb = negative_control_split([1, 2, 3, 4, 5, 6], seed=0)
    assert len(ga) == 3 and len(gb) == 3
    assert set(ga) | set(gb) == {1, 2, 3, 4, 5, 6}
    assert set(ga) & set(gb) == set()
    print("OK  negative_control_split partitions without overlap:", ga, gb)

    print("\nAll protocol.py self-tests passed.")
