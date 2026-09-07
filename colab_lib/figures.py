"""
figures.py

Publication-style figures for the paper, built directly from this
pipeline's own outputs (the Part I CSV log, Stage B's `final_losses` +
`protocol_result`, Stage C's kNN accuracies) -- no separate data-wrangling
step, the same dicts/paths the notebook already has go straight in.

Every figure is saved as BOTH a vector `.pdf` (for `\\includegraphics` in
the paper) and a raster `.png` (300 dpi, for a quick look in the notebook
or a slide). Kept deliberately plain -- no chartjunk, no 3D, no dual
y-axes, despined -- matching the register of the paper's own Figure 1/2
(clean line plots, minimal legend) rather than a "dashboard" look.

Scope, stated up front: this only covers what the rest of this package
actually produces -- the VI-gap/co-coercivity trace (Stage A) and the
curriculum/downstream condition comparisons (Stage B/C). It does NOT
attempt a collapse-threshold figure (the paper's Section 5 / Figure 1
style) -- that analysis is for the SIGReg-regularized LeJEPA/LeWM
objective, which this Colab pipeline never runs against real V-JEPA2 (R≡0
there, see the earlier scoping discussion) -- inventing one here would be
a figure for data that doesn't exist.

`generate_caption` drafts an honestly-worded LaTeX-ready caption from a
`protocol.evaluate_against_protocol` result -- a draft to edit, not a
finished sentence to paste in blind; it says so in its own output.
"""
from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless-safe -- works the same in Colab and in a plain script
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
})

CONDITION_COLORS = {
    "random": "#888888",
    "richness_surprise": "#1f77b4",
    "surprise_only": "#ff7f0e",
    "richness_surprise_nodecay": "#2ca02c",
}
CONDITION_LABELS = {
    "random": "random\n(fair baseline)",
    "richness_surprise": "richness +\nsurprise",
    "surprise_only": "surprise\nonly",
    "richness_surprise_nodecay": "richness + surprise\n(no decay, exploratory)",
}


def _color_for(cond: str) -> str:
    return CONDITION_COLORS.get(cond, "#333333")


def _label_for(cond: str) -> str:
    return CONDITION_LABELS.get(cond, cond)


def _save(fig, save_path: str) -> None:
    base = save_path[: save_path.rfind(".")] if "." in Path(save_path).name else save_path
    Path(base).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.png", bbox_inches="tight")
    print(f"[figures] saved {base}.pdf and {base}.png")


def _read_csv_rows(csv_path: str) -> List[dict]:
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def _draw_vi_gap(ax_gap, ax_beta, csv_path: str) -> None:
    rows = _read_csv_rows(csv_path)
    steps = list(range(len(rows)))  # log-entry order -- always monotonic regardless of
                                      # epoch/itr resetting per epoch, so this never
                                      # needs the epoch-folding heuristic wandb_logging uses
    gap = [float(r["vi_gap_r1"]) if r.get("vi_gap_r1") not in (None, "", "nan") else float("nan") for r in rows]
    beta = [float(r["beta_hat"]) if r.get("beta_hat") not in (None, "", "nan") else float("nan") for r in rows]

    ax_gap.plot(steps, gap, color="#1f77b4", marker="o", ms=3, linewidth=1.2)
    ax_gap.set_ylabel("VI-gap (r=1)")
    ax_beta.plot(steps, beta, color="#d62728", marker="o", ms=3, linewidth=1.2)
    ax_beta.set_ylabel(r"$\hat{\beta}$ (co-coercivity)")
    ax_beta.set_xlabel("logged training step")


def plot_vi_gap_curve(
    csv_path: str, save_path: str, title: str = "Part I diagnostics: VI-gap / co-coercivity",
):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.2, 3.6), sharex=True, layout="constrained")
    _draw_vi_gap(ax1, ax2, csv_path)
    fig.suptitle(title, fontsize=10)
    _save(fig, save_path)
    return fig


def _draw_significance_brackets(
    ax, conditions: List[str], means: List[float], protocol_result: dict,
) -> None:
    idx = {c: i for i, c in enumerate(conditions)}
    finite_means = [m for m in means if m == m]  # drop NaN
    y_top = max(finite_means) if finite_means else 0.0
    y_range = (max(finite_means) - min(finite_means)) if len(finite_means) > 1 else (abs(y_top) or 1.0)
    step = 0.14 * y_range
    level = 1
    for r in protocol_result["results"]:
        a, b = r["comparison"].split("_vs_")
        if a not in idx or b not in idx:
            continue
        x1, x2 = idx[a], idx[b]
        y = y_top + step * level
        if r["holm_rejected"] and r["meets_sesoi"]:
            label = "*"
        elif r["holm_rejected"]:
            label = "\u2020"  # dagger: significant but below the declared SESOI -- inconclusive
        else:
            label = "n.s."
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.15, y + step * 0.15, y], color="black", linewidth=1)
        ax.text((x1 + x2) / 2, y + step * 0.22, label, ha="center", va="bottom", fontsize=9)
        level += 1
    ax.set_ylim(top=y_top + step * (level + 0.6))


def _draw_condition_comparison(
    ax,
    metric_values: Dict[str, List[float]],
    protocol_result: Optional[dict] = None,
    ylabel: str = "",
    seed: int = 0,
) -> None:
    conditions = list(metric_values.keys())
    means = [statistics.mean(v) if v else float("nan") for v in metric_values.values()]
    sems = [
        (statistics.stdev(v) / len(v) ** 0.5) if len(v) > 1 else 0.0
        for v in metric_values.values()
    ]
    x = list(range(len(conditions)))
    colors = [_color_for(c) for c in conditions]

    ax.bar(x, means, yerr=sems, color=colors, capsize=4, alpha=0.85,
           edgecolor="black", linewidth=0.6, zorder=2)

    rng = random.Random(seed)
    for xi, c in zip(x, conditions):
        vals = metric_values[c]
        jitter = [xi + (rng.random() - 0.5) * 0.3 for _ in vals]
        ax.scatter(jitter, vals, color="black", s=14, zorder=3, alpha=0.65)

    ax.set_xticks(x)
    ax.set_xticklabels([_label_for(c) for c in conditions])
    ax.set_ylabel(ylabel)

    if protocol_result is not None:
        _draw_significance_brackets(ax, conditions, means, protocol_result)


def plot_condition_comparison(
    metric_values: Dict[str, List[float]],
    save_path: str,
    protocol_result: Optional[dict] = None,
    ylabel: str = "",
    title: Optional[str] = None,
    lower_is_better: Optional[bool] = None,
):
    fig, ax = plt.subplots(figsize=(4.0, 3.6), layout="constrained")
    _draw_condition_comparison(ax, metric_values, protocol_result, ylabel)
    if title:
        suffix = ""
        if lower_is_better is True:
            suffix = " (lower is better)"
        elif lower_is_better is False:
            suffix = " (higher is better)"
        ax.set_title(title + suffix, fontsize=10)
    _save(fig, save_path)
    return fig


def plot_summary_infographic(
    vi_gap_csv: str,
    final_losses: Dict[str, List[float]],
    protocol_result_loss: dict,
    save_path: str,
    knn_accuracies: Optional[Dict[str, List[float]]] = None,
    protocol_result_knn: Optional[dict] = None,
    suptitle: str = "V-JEPA2 scaling: diagnostics + curriculum comparison (toy scale)",
):
    """One at-a-glance figure combining Stage A's diagnostic trace with the
    Stage B (and, if given, Stage C) condition comparisons -- the single
    figure most likely to actually go in the paper as-is."""
    ncols = 3 if knn_accuracies is not None else 2
    fig = plt.figure(figsize=(3.6 * ncols, 3.8), layout="constrained")
    gs = fig.add_gridspec(2, ncols, hspace=0.15, wspace=0.35)

    ax_gap = fig.add_subplot(gs[0, 0])
    ax_beta = fig.add_subplot(gs[1, 0], sharex=ax_gap)
    _draw_vi_gap(ax_gap, ax_beta, vi_gap_csv)
    ax_gap.set_title("Part I: VI-gap / co-coercivity", fontsize=9)

    ax_loss = fig.add_subplot(gs[:, 1])
    _draw_condition_comparison(ax_loss, final_losses, protocol_result_loss, ylabel="final training loss")
    ax_loss.set_title("Stage B: curriculum comparison", fontsize=9)

    if knn_accuracies is not None:
        ax_knn = fig.add_subplot(gs[:, 2])
        _draw_condition_comparison(ax_knn, knn_accuracies, protocol_result_knn, ylabel="kNN probe accuracy")
        ax_knn.set_title("Stage C: downstream readout", fontsize=9)

    fig.suptitle(suptitle, fontsize=11, y=1.03)
    _save(fig, save_path)
    return fig


def generate_caption(
    protocol_result: dict, metric_label: str = "final training loss", n_seeds: Optional[int] = None,
) -> str:
    """Drafts an honestly-worded caption from an evaluate_against_protocol
    result. A DRAFT to edit, not a finished sentence -- says so at the end
    on purpose, matching the rest of this package's habit of flagging what
    still needs a human check."""
    primary = protocol_result["results"][0]
    proto = protocol_result["protocol"]
    a, b = proto["primary_comparison"]
    n = n_seeds if n_seeds is not None else proto.get("n_seeds")

    if primary["verdict"] == "supported":
        direction = "lower" if primary["mean_diff"] < 0 else "higher"
        core = (
            f"{b} reaches {direction} {metric_label} than {a} "
            f"(Holm-corrected p={primary['p_value']:.3g}, mean difference={primary['mean_diff']:+.4f}, "
            f"n={n} paired seeds), meeting the pre-registered smallest-effect-size-of-interest "
            f"of {proto['smallest_effect_size_of_interest']}."
        )
    elif primary["verdict"].startswith("statistically significant but below"):
        core = (
            f"{b} differs from {a} on {metric_label} at a Holm-corrected p={primary['p_value']:.3g}, "
            f"but the effect (mean difference={primary['mean_diff']:+.4f}, n={n}) falls below the "
            f"pre-registered smallest-effect-size-of-interest of "
            f"{proto['smallest_effect_size_of_interest']} and is treated as inconclusive, not a finding."
        )
    else:
        core = (
            f"No Holm-corrected significant difference was found between {b} and {a} on {metric_label} "
            f"(p={primary['p_value']:.3g}, n={n} paired seeds)."
        )

    return (
        f"Comparison of {metric_label} across curriculum conditions at toy scale on real V-JEPA2 "
        f"(ViT-L/16) features. {core} Error bars show \\pm 1 SEM across seeds; individual seed "
        f"values shown as points. "
        f"[DRAFT CAPTION -- edit before use; state explicitly in the surrounding text that this is "
        f"a plumbing-scale result (toy data, few steps), not a claim about V-JEPA2 at production scale.]"
    )


if __name__ == "__main__":
    # Fully offline self-test -- matplotlib needs no network, so unlike the
    # HF/Hub-dependent modules this one is tested completely end to end here,
    # against a synthetic CSV shaped exactly like the real combined-patch
    # CSVLogger output, and against real protocol.py calls (not a fake stand-in).
    import sys
    import tempfile

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from diagnostics.stats import paired_stats  # the real one, same as elsewhere in this package
    import protocol as protocol_mod  # colab_lib.protocol, imported plainly since we're run as __main__

    with tempfile.TemporaryDirectory() as d:
        # --- fabricate a Part I CSV, same header/column order as the real patched train.py ---
        csv_path = f"{d}/log_r0.csv"
        with open(csv_path, "w") as f:
            f.write("epoch,itr,loss,iter-time(ms),gpu-time(ms),dataload-time(ms),vi_gap_r1,beta_hat,"
                    "curriculum_reducible_surprise_mean,curriculum_super_batch_size\n")
            f.write("1,0,3.21,120,90,10,0.045,nan,0.31,8.0\n")
            for i in range(1, 20):
                f.write(f"1,{i},{3.21 - 0.02*i:.5f},120,90,10,{0.045 - 0.001*i:.5f},{0.01+0.002*i:.5f},"
                        f"{0.31-0.005*i:.5f},8.0\n")

        fig1 = plot_vi_gap_curve(csv_path, f"{d}/vi_gap")
        assert Path(f"{d}/vi_gap.pdf").exists() and Path(f"{d}/vi_gap.png").exists()
        assert Path(f"{d}/vi_gap.pdf").stat().st_size > 0
        print("OK  plot_vi_gap_curve produced a non-empty .pdf and .png")

        # --- fabricate a Stage B comparison with a REAL, noisy gap and REAL protocol.py ---
        rng = random.Random(42)
        final_losses = {
            "random": [3.0 + rng.gauss(0, 0.05) for _ in range(4)],
            "richness_surprise": [2.5 + rng.gauss(0, 0.05) for _ in range(4)],
            "surprise_only": [3.0 + rng.gauss(0, 0.05) for _ in range(4)],
        }
        proto = protocol_mod.Protocol(
            primary_hypothesis="richness_surprise reaches lower final training loss than random",
            primary_comparison=("random", "richness_surprise"),
            secondary_comparisons=[("random", "surprise_only"), ("richness_surprise", "surprise_only")],
            metric="final_loss", smallest_effect_size_of_interest=0.05, n_seeds=4,
        )
        result = protocol_mod.evaluate_against_protocol(proto, final_losses, paired_stats)
        assert result["results"][0]["verdict"] == "supported"

        fig2 = plot_condition_comparison(
            final_losses, f"{d}/stage_b", protocol_result=result,
            ylabel="final training loss", title="Curriculum comparison", lower_is_better=True,
        )
        assert Path(f"{d}/stage_b.pdf").exists()
        print("OK  plot_condition_comparison (with real Holm-corrected significance brackets) rendered")

        knn_acc = {
            "random": [0.55 + rng.gauss(0, 0.03) for _ in range(4)],
            "richness_surprise": [0.68 + rng.gauss(0, 0.03) for _ in range(4)],
            "surprise_only": [0.56 + rng.gauss(0, 0.03) for _ in range(4)],
        }
        proto_knn = protocol_mod.Protocol(
            primary_hypothesis="richness_surprise reaches higher kNN accuracy than random",
            primary_comparison=("random", "richness_surprise"),
            secondary_comparisons=[("random", "surprise_only"), ("richness_surprise", "surprise_only")],
            metric="knn_accuracy", smallest_effect_size_of_interest=0.03, n_seeds=4,
        )
        result_knn = protocol_mod.evaluate_against_protocol(proto_knn, knn_acc, paired_stats)

        fig3 = plot_summary_infographic(
            csv_path, final_losses, result, f"{d}/summary",
            knn_accuracies=knn_acc, protocol_result_knn=result_knn,
        )
        assert Path(f"{d}/summary.pdf").exists() and Path(f"{d}/summary.png").exists()
        print("OK  plot_summary_infographic (3-panel, with kNN) rendered")

        # a second run WITHOUT knn to check the 2-panel branch too
        fig4 = plot_summary_infographic(csv_path, final_losses, result, f"{d}/summary_no_knn")
        assert Path(f"{d}/summary_no_knn.pdf").exists()
        print("OK  plot_summary_infographic's 2-panel (no-kNN) branch also rendered")

        caption = generate_caption(result, metric_label="final training loss", n_seeds=4)
        assert "richness_surprise" in caption and "DRAFT CAPTION" in caption
        assert "lower" in caption  # richness_surprise really is lower here
        print("OK  generate_caption:\n   ", caption)

        plt.close("all")

    print("\nAll figures.py self-tests passed (fully offline -- matplotlib needs no network).")
