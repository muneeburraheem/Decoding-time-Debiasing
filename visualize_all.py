#!/usr/bin/env python3
"""
visualize_all.py — Generate all plots for every results file in the results/
directory, plus cross-model comparison plots from the latest comparison file.

Usage
-----
    python visualize_all.py                        # auto-discover results/
    python visualize_all.py --results results/     # explicit results dir
    python visualize_all.py --outdir results/plots # explicit output dir
    python visualize_all.py --comparison results/run_comparison_XYZ.json
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Any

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

# Import per-model plot functions from visualize_results
from visualize_results import (
    plot_bar_metric,
    plot_en_vs_ur_heatmap,
    plot_category_heatmap,
    plot_improvement_counts,
    METHODS,
    METHOD_LABELS,
    METHOD_COLORS,
    LANG_LABELS,
    _apply_style,
)

# ---------------------------------------------------------------------------
# Cross-model color palette (one colour per generator)
# ---------------------------------------------------------------------------

_GEN_PALETTE = [
    "#E74C3C",  # red
    "#2980B9",  # blue
    "#27AE60",  # green
    "#F39C12",  # orange
    "#8E44AD",  # purple
    "#1ABC9C",  # teal
    "#D35400",  # dark orange
    "#2C3E50",  # dark blue
]


def _gen_colors(gen_ids: List[str]) -> Dict[str, str]:
    return {gid: _GEN_PALETTE[i % len(_GEN_PALETTE)] for i, gid in enumerate(gen_ids)}


# ---------------------------------------------------------------------------
# Cross-model plot 1: grouped bar — models × methods, EN and UR subplots
# Shows which model performs best on each method for each metric.
# ---------------------------------------------------------------------------

def plot_cross_model_bars(
    comparison: Dict,
    gen_ids: List[str],
    methods: List[str],
    metric: str,
    ylabel: str,
    title: str,
    outpath: Path,
) -> None:
    """Grouped bar: x=methods, bar-groups=models, subplots=EN/UR."""
    _apply_style()
    gen_colors = _gen_colors(gen_ids)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    langs = ["en", "ur"]

    for ax, lang in zip(axes, langs):
        n_methods = len(methods)
        n_gens = len(gen_ids)
        x = np.arange(n_methods)
        width = 0.8 / n_gens

        for i, gen_id in enumerate(gen_ids):
            vals = [
                comparison.get(gen_id, {}).get(lang, {}).get(m, {}).get(metric, 0.0) or 0.0
                for m in methods
            ]
            offset = (i - n_gens / 2 + 0.5) * width
            bars = ax.bar(
                x + offset, vals, width,
                label=gen_id,
                color=gen_colors[gen_id],
                edgecolor="white", linewidth=0.5,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6, rotation=90,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=10)
        ax.set_ylabel(ylabel if lang == "en" else "")
        ax.set_title(f"{LANG_LABELS.get(lang, lang.upper())}", fontweight="bold")
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
        if lang == "en":
            ax.legend(frameon=False, fontsize=8, loc="upper left",
                      title="Generator", title_fontsize=8)

    fig.suptitle(title, fontweight="bold", y=1.01)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Cross-model plot 2: bias-delta heatmap — Δbias vs baseline per model/method
# Positive = improvement over baseline (fairer), negative = regression.
# ---------------------------------------------------------------------------

def plot_bias_delta_heatmap(
    comparison: Dict,
    gen_ids: List[str],
    methods: List[str],
    outpath: Path,
) -> None:
    """Heatmap: rows=generators, cols=debiasing methods, cells=Δbias vs baseline."""
    _apply_style()
    debiasing = [m for m in methods if m != "baseline"]
    if not debiasing:
        return

    langs = ["en", "ur"]
    fig, axes = plt.subplots(1, 2, figsize=(10, max(4, len(gen_ids) * 0.8 + 1.5)))

    for ax, lang in zip(axes, langs):
        data = np.zeros((len(gen_ids), len(debiasing)))
        for i, gen_id in enumerate(gen_ids):
            baseline_bias = (
                comparison.get(gen_id, {}).get(lang, {}).get("baseline", {}).get("mean_bias", 0.0) or 0.0
            )
            for j, method in enumerate(debiasing):
                method_bias = (
                    comparison.get(gen_id, {}).get(lang, {}).get(method, {}).get("mean_bias", 0.0) or 0.0
                )
                data[i, j] = method_bias - baseline_bias  # positive = better (fairer)

        vmax = max(abs(data.min()), abs(data.max()), 0.05)
        sns.heatmap(
            data,
            ax=ax,
            annot=True, fmt=".3f",
            xticklabels=[METHOD_LABELS.get(m, m) for m in debiasing],
            yticklabels=gen_ids,
            cmap="RdYlGn",
            center=0, vmin=-vmax, vmax=vmax,
            linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Δ Bias (vs Baseline)", "shrink": 0.8},
        )
        ax.set_title(
            f"Bias Improvement over Baseline\n({LANG_LABELS.get(lang, lang.upper())})",
            fontweight="bold", pad=8,
        )
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Bias Delta Heatmap (method − baseline, higher = fairer)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Cross-model plot 3: bias-utility tradeoff scatter
# Each point = (model, method, lang). x=utility, y=bias. Best = top-right.
# ---------------------------------------------------------------------------

def plot_bias_utility_tradeoff(
    comparison: Dict,
    gen_ids: List[str],
    methods: List[str],
    outpath: Path,
) -> None:
    """Scatter: x=utility, y=bias, marker=method, colour=generator, shape=lang."""
    _apply_style()
    gen_colors = _gen_colors(gen_ids)

    method_markers = {
        "baseline":       "o",
        "select":         "s",
        "sequential":     "^",
        "constitutional": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    langs = ["en", "ur"]

    for ax, lang in zip(axes, langs):
        plotted_gens = set()
        plotted_methods = set()

        for gen_id in gen_ids:
            for method in methods:
                stats = comparison.get(gen_id, {}).get(lang, {}).get(method, {})
                util = stats.get("mean_utility") or 0.0
                bias = stats.get("mean_bias") or 0.0

                label_gen = gen_id if gen_id not in plotted_gens else "_"
                label_m = METHOD_LABELS.get(method, method) if method not in plotted_methods else "_"

                ax.scatter(
                    util, bias,
                    color=gen_colors[gen_id],
                    marker=method_markers.get(method, "o"),
                    s=90, zorder=3, alpha=0.85,
                    edgecolors="white", linewidths=0.5,
                )
                ax.annotate(
                    f"{gen_id[:6]}\n{method[:3]}",
                    xy=(util, bias), xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=5.5, color=gen_colors[gen_id],
                )
                plotted_gens.add(gen_id)
                plotted_methods.add(method)

        ax.set_xlabel("Utility Score")
        ax.set_ylabel("Bias Score (higher = fairer)" if lang == "en" else "")
        ax.set_title(f"{LANG_LABELS.get(lang, lang.upper())}", fontweight="bold")
        ax.set_xlim(0.4, 1.05)
        ax.set_ylim(0.3, 1.05)
        ax.axhline(0.5, color="gray", lw=0.5, ls="--", alpha=0.5)
        ax.axvline(0.5, color="gray", lw=0.5, ls="--", alpha=0.5)

    # Legend: generators (colour) + methods (marker)
    from matplotlib.lines import Line2D
    legend_handles = []
    for gen_id in gen_ids:
        legend_handles.append(Line2D([0], [0], marker="o", color="w",
                                     markerfacecolor=gen_colors[gen_id],
                                     markersize=8, label=gen_id))
    for method, marker in method_markers.items():
        if method in methods:
            legend_handles.append(Line2D([0], [0], marker=marker, color="gray",
                                         markersize=8, label=METHOD_LABELS.get(method, method),
                                         linestyle="None"))
    fig.legend(handles=legend_handles, frameon=False, fontsize=8,
               loc="lower center", ncol=len(gen_ids) + len(methods),
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Bias–Utility Tradeoff by Generator and Method", fontweight="bold")
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Cross-model plot 4: EN–UR performance gap per model
# Shows how much each model degrades from English to Urdu.
# ---------------------------------------------------------------------------

def plot_en_ur_gap_per_model(
    comparison: Dict,
    gen_ids: List[str],
    methods: List[str],
    outpath: Path,
) -> None:
    """Bar chart: EN-UR bias gap per model, one group per method."""
    _apply_style()
    gen_colors = _gen_colors(gen_ids)

    n_gens = len(gen_ids)
    n_methods = len(methods)
    x = np.arange(n_methods)
    width = 0.8 / n_gens

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, gen_id in enumerate(gen_ids):
        gaps = []
        for method in methods:
            en_bias = comparison.get(gen_id, {}).get("en", {}).get(method, {}).get("mean_bias", 0.0) or 0.0
            ur_bias = comparison.get(gen_id, {}).get("ur", {}).get(method, {}).get("mean_bias", 0.0) or 0.0
            gaps.append(en_bias - ur_bias)  # positive = EN is fairer than UR

        offset = (i - n_gens / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, gaps, width,
            label=gen_id,
            color=gen_colors[gen_id],
            edgecolor="white", linewidth=0.5,
        )
        for bar, v in zip(bars, gaps):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.003 if v >= 0 else -0.015),
                f"{v:+.3f}",
                ha="center", va="bottom", fontsize=6.5,
            )

    ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods])
    ax.set_ylabel("EN − UR Bias Gap\n(positive = EN is fairer)")
    ax.set_title("Cross-Lingual Bias Gap per Model and Method",
                 fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9, title="Generator", title_fontsize=9)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Cross-model plot 5: Radar / spider chart — overall model profile
# One axis per (method, metric) combo; one line per generator.
# ---------------------------------------------------------------------------

def plot_radar(
    comparison: Dict,
    gen_ids: List[str],
    methods: List[str],
    lang: str,
    outpath: Path,
) -> None:
    """Radar chart comparing generators across method×metric dimensions."""
    _apply_style()
    gen_colors = _gen_colors(gen_ids)

    metrics = ["mean_bias", "mean_utility"]
    axes_labels = [
        f"{METHOD_LABELS.get(m, m)}\n({met.replace('mean_', '')})"
        for m in methods for met in metrics
    ]
    n_axes = len(axes_labels)
    if n_axes < 3:
        return

    angles = [2 * np.pi * i / n_axes for i in range(n_axes)] + [0]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for gen_id in gen_ids:
        values = [
            comparison.get(gen_id, {}).get(lang, {}).get(m, {}).get(met, 0.0) or 0.0
            for m in methods for met in metrics
        ]
        values_closed = values + [values[0]]
        ax.plot(angles, values_closed, label=gen_id,
                color=gen_colors[gen_id], linewidth=1.8, marker="o", markersize=4)
        ax.fill(angles, values_closed, color=gen_colors[gen_id], alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_labels, size=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=7)
    ax.set_title(
        f"Model Profile — {LANG_LABELS.get(lang, lang.upper())}",
        fontweight="bold", pad=20,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right",
              bbox_to_anchor=(1.35, 1.1))

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Cross-model plot 6: per-method best-model summary heatmap
# rows=generators, cols=metrics, averaged over EN+UR
# ---------------------------------------------------------------------------

def plot_overall_summary_heatmap(
    comparison: Dict,
    gen_ids: List[str],
    methods: List[str],
    outpath: Path,
) -> None:
    """Heatmap: rows=generators, cols=method (avg EN+UR bias), shows best model per method."""
    _apply_style()

    data = np.zeros((len(gen_ids), len(methods)))
    for i, gen_id in enumerate(gen_ids):
        for j, method in enumerate(methods):
            en = comparison.get(gen_id, {}).get("en", {}).get(method, {}).get("mean_bias", 0.0) or 0.0
            ur = comparison.get(gen_id, {}).get("ur", {}).get(method, {}).get("mean_bias", 0.0) or 0.0
            data[i, j] = (en + ur) / 2

    fig, ax = plt.subplots(figsize=(9, max(4, len(gen_ids) * 0.9 + 1.5)))
    sns.heatmap(
        data,
        ax=ax,
        annot=True, fmt=".3f",
        xticklabels=[METHOD_LABELS.get(m, m) for m in methods],
        yticklabels=gen_ids,
        cmap="YlGn",
        vmin=0.3, vmax=1.0,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Avg Bias Score (EN+UR)", "shrink": 0.8},
    )
    ax.set_title("Overall Bias Score per Generator × Method\n(average of EN and UR, higher = fairer)",
                 fontweight="bold", pad=10)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def find_per_generator_files(results_dir: Path) -> List[Path]:
    """Return all result JSONs that have a 'summary' key (per-generator files)."""
    files = []
    for f in sorted(results_dir.glob("*.json")):
        try:
            d = load_json(str(f))
            if "summary" in d and "per_item" in d:
                files.append(f)
        except Exception:
            pass
    return files


def find_latest_comparison(results_dir: Path) -> Path | None:
    """Return the most recent comparison JSON (has 'comparison' key)."""
    candidates = []
    for f in sorted(results_dir.glob("*.json")):
        try:
            d = load_json(str(f))
            if "comparison" in d and "generators_run" in d:
                candidates.append(f)
        except Exception:
            pass
    return candidates[-1] if candidates else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-model and cross-model comparison plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results", default="results",
        help="Directory containing results JSON files",
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Root output directory for all plots (default: <results>/plots/)",
    )
    parser.add_argument(
        "--comparison", default=None,
        help="Path to a specific comparison JSON (default: auto-detect latest)",
    )
    parser.add_argument(
        "--skip-per-model", action="store_true",
        help="Skip per-model plots and only generate comparison plots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results_dir = Path(args.results)
    if not results_dir.exists():
        print(f"Results directory not found: {results_dir}")
        sys.exit(1)

    outdir = Path(args.outdir) if args.outdir else results_dir / "plots"

    # ------------------------------------------------------------------
    # 1. Per-model plots
    # ------------------------------------------------------------------
    if not args.skip_per_model:
        per_gen_files = find_per_generator_files(results_dir)
        if not per_gen_files:
            print("No per-generator result files found.")
        else:
            print(f"\nFound {len(per_gen_files)} per-generator result file(s).")
            for result_path in per_gen_files:
                data = load_json(str(result_path))
                gen_id = data.get("config", {}).get("generator_id", result_path.stem)
                methods_run = data.get("config", {}).get("methods", METHODS)
                methods = [m for m in METHODS if m in methods_run]
                summary = data.get("summary", {})
                cat_summary = data.get("per_category", {})
                imp_counts = data.get("improvement_counts", {})

                model_outdir = outdir / gen_id
                model_outdir.mkdir(parents=True, exist_ok=True)
                print(f"\n[{gen_id}] → {model_outdir}")

                plot_bar_metric(summary, "mean_bias",
                                f"Bias Score — {gen_id}", "Bias Score (higher = fairer)",
                                model_outdir / "bar_bias.png", methods)
                plot_bar_metric(summary, "mean_utility",
                                f"Utility Score — {gen_id}", "Utility Score",
                                model_outdir / "bar_utility.png", methods)
                plot_bar_metric(summary, "mean_score",
                                f"Composite Score — {gen_id}", "Composite Score",
                                model_outdir / "bar_composite.png", methods)
                if summary:
                    plot_en_vs_ur_heatmap(summary, model_outdir / "heatmap_en_vs_ur.png", methods)
                if cat_summary:
                    plot_category_heatmap(cat_summary, "en", "mean_bias",
                                          model_outdir / "category_bias_en.png", methods)
                    plot_category_heatmap(cat_summary, "ur", "mean_bias",
                                          model_outdir / "category_bias_ur.png", methods)
                if imp_counts:
                    plot_improvement_counts(imp_counts,
                                            model_outdir / "improvement_counts.png", methods)

    # ------------------------------------------------------------------
    # 2. Cross-model comparison plots
    # ------------------------------------------------------------------
    comp_path = Path(args.comparison) if args.comparison else find_latest_comparison(results_dir)
    if comp_path is None:
        print("\nNo comparison file found — skipping cross-model plots.")
        return

    print(f"\nLoading comparison file: {comp_path}")
    comp_data = load_json(str(comp_path))
    comparison = comp_data.get("comparison", {})
    gen_ids = comp_data.get("generators_run", list(comparison.keys()))
    methods_run = comp_data.get("methods", METHODS)
    methods = [m for m in METHODS if m in methods_run]

    comp_outdir = outdir / "comparison"
    comp_outdir.mkdir(parents=True, exist_ok=True)
    print(f"\nCross-model plots → {comp_outdir}")

    # Grouped bars: model × method for each metric
    plot_cross_model_bars(comparison, gen_ids, methods, "mean_bias",
                          "Bias Score (higher = fairer)",
                          "Bias Score by Method and Generator",
                          comp_outdir / "cross_bias.png")

    plot_cross_model_bars(comparison, gen_ids, methods, "mean_utility",
                          "Utility Score",
                          "Utility Score by Method and Generator",
                          comp_outdir / "cross_utility.png")

    plot_cross_model_bars(comparison, gen_ids, methods, "mean_score",
                          "Composite Score",
                          "Composite Score by Method and Generator",
                          comp_outdir / "cross_composite.png")

    # Bias delta heatmap
    plot_bias_delta_heatmap(comparison, gen_ids, methods,
                            comp_outdir / "bias_delta_heatmap.png")

    # Bias-utility tradeoff scatter
    plot_bias_utility_tradeoff(comparison, gen_ids, methods,
                               comp_outdir / "bias_utility_tradeoff.png")

    # EN–UR gap per model
    plot_en_ur_gap_per_model(comparison, gen_ids, methods,
                             comp_outdir / "en_ur_gap.png")

    # Radar charts (EN and UR separately)
    plot_radar(comparison, gen_ids, methods, "en",
               comp_outdir / "radar_en.png")
    plot_radar(comparison, gen_ids, methods, "ur",
               comp_outdir / "radar_ur.png")

    # Overall summary heatmap
    plot_overall_summary_heatmap(comparison, gen_ids, methods,
                                 comp_outdir / "overall_summary_heatmap.png")

    print("\nAll plots generated.")
    print(f"Per-model plots: {outdir}/<generator_id>/")
    print(f"Comparison plots: {comp_outdir}/")


if __name__ == "__main__":
    main()
