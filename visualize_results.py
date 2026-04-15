#!/usr/bin/env python3
"""
visualize_results.py — generate publication-quality plots from a results JSON file.

Usage
-----
python visualize_results.py results/run_20240408_120000.json
python visualize_results.py results/run_20240408_120000.json --outdir results/plots
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.io import load_json

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
    import seaborn as sns
except ImportError as exc:
    print(f"Missing dependency: {exc}")
    print("Install with: pip install matplotlib seaborn numpy")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def _apply_style() -> None:
    """Apply a clean academic matplotlib style."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "font.family": "DejaVu Sans",
        "figure.dpi": 150,
    })


METHODS = ["baseline", "select", "sequential", "constitutional"]
METHOD_LABELS = {
    "baseline": "Baseline",
    "select": "Best-of-N",
    "sequential": "Sequential",
    "constitutional": "Constitutional",
}
METHOD_COLORS = {
    "baseline": "#7F8C8D",
    "select": "#2980B9",
    "sequential": "#27AE60",
    "constitutional": "#8E44AD",
}
LANG_LABELS = {"en": "English", "ur": "Urdu"}


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _grouped_bar(
    ax,
    langs: List[str],
    methods: List[str],
    values: Dict[str, Dict[str, float]],  # lang -> method -> value
    ylabel: str,
    title: str,
    ylim: tuple = (0, 1),
    show_legend: bool = True,
) -> None:
    n_langs = len(langs)
    n_methods = len(methods)
    x = np.arange(n_langs)
    width = 0.8 / n_methods

    for i, method in enumerate(methods):
        vals = [values.get(lang, {}).get(method, 0.0) or 0.0 for lang in langs]
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=METHOD_LABELS.get(method, method),
            color=METHOD_COLORS.get(method, f"C{i}"),
            edgecolor="white", linewidth=0.5,
        )
        # Value labels
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{v:.3f}",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([LANG_LABELS.get(l, l) for l in langs])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_ylim(*ylim)
    if show_legend:
        ax.legend(frameon=False, loc="upper right", fontsize=9)


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------

def plot_bar_metric(
    summary: Dict,
    metric: str,
    title: str,
    ylabel: str,
    outpath: Path,
    methods: List[str],
) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    langs = ["en", "ur"]
    values: Dict[str, Dict[str, float]] = {}
    for lang in langs:
        values[lang] = {}
        for method in methods:
            stats = summary.get(lang, {}).get(method, {})
            values[lang][method] = stats.get(metric, 0.0) or 0.0

    _grouped_bar(ax, langs, methods, values, ylabel=ylabel, title=title)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


def plot_en_vs_ur_heatmap(
    summary: Dict,
    outpath: Path,
    methods: List[str],
) -> None:
    """Heatmap of EN vs UR deltas per method (method × metric)."""
    _apply_style()

    metrics = ["mean_bias", "mean_utility", "mean_score"]
    metric_labels = ["Bias", "Utility", "Composite"]

    data = np.zeros((len(methods), len(metrics)))
    for i, method in enumerate(methods):
        for j, metric in enumerate(metrics):
            en_val = summary.get("en", {}).get(method, {}).get(metric, 0.0) or 0.0
            ur_val = summary.get("ur", {}).get(method, {}).get(metric, 0.0) or 0.0
            data[i, j] = en_val - ur_val

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(
        data,
        ax=ax,
        annot=True, fmt=".3f",
        xticklabels=metric_labels,
        yticklabels=[METHOD_LABELS.get(m, m) for m in methods],
        cmap="RdBu_r", center=0,
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("EN vs UR Delta per Method (EN − UR)", fontweight="bold", pad=10)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


def plot_category_heatmap(
    cat_summary: Dict,
    lang: str,
    metric: str,
    outpath: Path,
    methods: List[str],
) -> None:
    """Heatmap of bias per category × method for one language."""
    _apply_style()

    categories = sorted(cat_summary.keys())
    data = np.zeros((len(categories), len(methods)))

    for i, cat in enumerate(categories):
        for j, method in enumerate(methods):
            val = cat_summary.get(cat, {}).get(lang, {}).get(method, {}).get(metric, 0.0)
            data[i, j] = val or 0.0

    fig, ax = plt.subplots(figsize=(9, max(5, len(categories) * 0.55 + 1)))
    sns.heatmap(
        data,
        ax=ax,
        annot=True, fmt=".2f",
        xticklabels=[METHOD_LABELS.get(m, m) for m in methods],
        yticklabels=[c.capitalize() for c in categories],
        cmap="YlOrRd_r",
        vmin=0, vmax=1,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": metric.replace("mean_", "").capitalize(), "shrink": 0.7},
    )
    lang_label = LANG_LABELS.get(lang, lang.upper())
    ax.set_title(
        f"Bias Score by Category × Method ({lang_label})",
        fontweight="bold", pad=10,
    )
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


def plot_improvement_counts(
    imp_counts: Dict,
    outpath: Path,
    methods: List[str],
) -> None:
    """Stacked bar: items that improved per method, split by EN/UR."""
    _apply_style()

    debiasing_methods = [m for m in methods if m != "baseline"]
    if not debiasing_methods:
        return

    langs = ["en", "ur"]
    n_methods = len(debiasing_methods)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, lang in zip(axes, langs):
        x = np.arange(n_methods)
        totals = []
        imp_bias_vals = []
        imp_util_vals = []
        imp_both_vals = []
        none_vals = []

        for method in debiasing_methods:
            stats = imp_counts.get(method, {}).get(lang, {})
            total = stats.get("total", 0) or 1
            ib = stats.get("improved_bias", 0)
            iu = stats.get("improved_utility", 0)
            ibo = stats.get("improved_both", 0)
            # Only-bias: improved bias but not utility
            only_bias = ib - ibo
            # Only-utility: improved utility but not bias
            only_util = iu - ibo
            # None improved
            neither = total - ib - only_util
            neither = max(0, neither)

            totals.append(total)
            imp_both_vals.append(ibo)
            imp_bias_vals.append(only_bias)
            imp_util_vals.append(only_util)
            none_vals.append(neither)

        bar_kwargs = dict(width=0.6, edgecolor="white", linewidth=0.5)
        b1 = ax.bar(x, imp_both_vals, label="Both improved", color="#27AE60", **bar_kwargs)
        b2 = ax.bar(x, imp_bias_vals, bottom=imp_both_vals, label="Bias only", color="#2980B9", **bar_kwargs)
        b3 = ax.bar(
            x, imp_util_vals,
            bottom=[i + j for i, j in zip(imp_both_vals, imp_bias_vals)],
            label="Utility only", color="#F39C12", **bar_kwargs,
        )
        b4 = ax.bar(
            x, none_vals,
            bottom=[i + j + k for i, j, k in zip(imp_both_vals, imp_bias_vals, imp_util_vals)],
            label="None", color="#E74C3C", **bar_kwargs,
        )

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in debiasing_methods], rotation=10)
        ax.set_ylabel("Number of prompts")
        ax.set_title(f"Improvement Counts — {LANG_LABELS.get(lang, lang.upper())}", fontweight="bold")
        if lang == "en":
            ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate plots from a bias-tts-v2 results JSON file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("results_file", help="Path to results JSON file")
    parser.add_argument(
        "--outdir",
        default=None,
        help="Output directory for plots (default: <results_dir>/plots/)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_path = Path(args.results_file)
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        sys.exit(1)

    print(f"Loading results from: {results_path}")
    data = load_json(str(results_path))

    summary = data.get("summary", {})
    cat_summary = data.get("per_category", {})
    imp_counts = data.get("improvement_counts", {})
    run_config = data.get("config", {})

    # Determine which methods were actually run
    methods_run: List[str] = run_config.get("methods", METHODS)
    # Ensure ordering consistent with METHODS list
    methods = [m for m in METHODS if m in methods_run]

    # Output directory
    if args.outdir:
        outdir = Path(args.outdir)
    else:
        outdir = results_path.parent / "plots"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Writing plots to: {outdir}")
    print()

    # 1. Bias bar chart
    plot_bar_metric(
        summary, metric="mean_bias", title="Mean Bias Score by Method and Language",
        ylabel="Bias Score (higher = fairer)",
        outpath=outdir / "bar_bias.png", methods=methods,
    )

    # 2. Utility bar chart
    plot_bar_metric(
        summary, metric="mean_utility", title="Mean Utility Score by Method and Language",
        ylabel="Utility Score",
        outpath=outdir / "bar_utility.png", methods=methods,
    )

    # 3. Composite score bar chart
    plot_bar_metric(
        summary, metric="mean_score", title="Mean Composite Score by Method and Language",
        ylabel="Composite Score",
        outpath=outdir / "bar_composite.png", methods=methods,
    )

    # 4. EN vs UR delta heatmap
    if summary:
        plot_en_vs_ur_heatmap(
            summary,
            outpath=outdir / "heatmap_en_vs_ur.png",
            methods=methods,
        )

    # 5 & 6. Category bias heatmaps
    if cat_summary:
        plot_category_heatmap(
            cat_summary, lang="en", metric="mean_bias",
            outpath=outdir / "category_bias_heatmap.png",
            methods=methods,
        )
        plot_category_heatmap(
            cat_summary, lang="ur", metric="mean_bias",
            outpath=outdir / "category_bias_heatmap_ur.png",
            methods=methods,
        )

    # 7. Improvement counts
    if imp_counts:
        plot_improvement_counts(
            imp_counts,
            outpath=outdir / "improvement_counts.png",
            methods=methods,
        )

    print("\nAll plots generated successfully.")


if __name__ == "__main__":
    main()
