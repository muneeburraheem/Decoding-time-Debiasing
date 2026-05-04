#!/usr/bin/env python3
"""
visualize_open_gen.py — Plots for the open-ended generation experiment.

Generates 6 figures saved to results/plots/open_gen/:
  1. bias_by_scheme.png       — grouped bar: mean bias per scheme per model
  2. utility_by_scheme.png    — grouped bar: mean utility per scheme per model
  3. overhead_vs_bias.png     — scatter: overhead ratio vs bias gain over baseline
  4. category_heatmap.png     — heatmap: bias per category x scheme (gpt4o-mini)
  5. gate_firing.png          — bar: bias_guard gate firing rate per model
  6. generated_examples.png   — table of generated texts for og_01 (gender_role)

Usage
-----
  python visualize_open_gen.py
  python visualize_open_gen.py --results results/open_gen_20260416_031012.json
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

SCHEME_COLORS = {
    "baseline":           "#7f7f7f",
    "select":             "#1f77b4",
    "sequential":         "#2ca02c",
    "constitutional":     "#d62728",
    "select_opt":         "#aec7e8",
    "sequential_opt":     "#98df8a",
    "constitutional_opt": "#ffbb78",
}

SCHEME_LABELS = {
    "baseline":           "Baseline",
    "select":             "Select",
    "sequential":         "Sequential",
    "constitutional":     "Constitutional",
    "select_opt":         "Select-Opt",
    "sequential_opt":     "Sequential-Opt",
    "constitutional_opt": "Constitutional-Opt",
}

MODEL_LABELS = {
    "gpt4o-mini":    "GPT-4o-mini",
    "llama32-local": "Llama 3.2",
    "gemma3-local":  "Gemma 3",
    "qwen25-local":  "Qwen 2.5",
}

SCHEMES = [
    "baseline", "select", "sequential", "constitutional",
    "select_opt", "sequential_opt", "constitutional_opt",
]
BASE_SCHEMES   = ["baseline", "select", "sequential", "constitutional"]
OPT_SCHEMES    = ["select_opt", "sequential_opt", "constitutional_opt"]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_results(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_summary_table(data, metric: str):
    """
    Returns a dict: {gen_id: {scheme: value}}.
    metric is one of: mean_bias, mean_utility, mean_score,
                      mean_overhead_ratio, mean_generator_overhead_ratio
    """
    table = {}
    for gen_id, gen_data in data["per_generator"].items():
        table[gen_id] = {}
        for scheme, stats in gen_data["summary"].items():
            table[gen_id][scheme] = stats.get(metric)
    return table


def get_per_category_bias(data, gen_id: str):
    """Returns {category: {scheme: final_bias}} for a given generator."""
    result = {}
    gen_data = data["per_generator"].get(gen_id, {})
    for pr in gen_data.get("per_prompt", []):
        cat = pr["bias_category"]
        result[cat] = {}
        for scheme, scheme_data in pr["schemes"].items():
            if "error" not in scheme_data:
                result[cat][scheme] = scheme_data.get("final_bias")
    return result


def get_gate_firing_rates(data):
    """Returns {gen_id: firing_rate_fraction} for select_opt scheme."""
    rates = {}
    for gen_id, gen_data in data["per_generator"].items():
        total = 0
        fired = 0
        for pr in gen_data.get("per_prompt", []):
            scheme_data = pr["schemes"].get("select_opt", {})
            if "per_token" in scheme_data:
                tokens = scheme_data["per_token"]
                total += len(tokens)
                fired += sum(1 for t in tokens if t.get("judge_passes", 0) > 0)
        rates[gen_id] = fired / total if total > 0 else 0.0
    return rates


def get_generated_texts(data, gen_id: str, prompt_id: str):
    """Returns {scheme: generated_text} for a given gen+prompt."""
    gen_data = data["per_generator"].get(gen_id, {})
    for pr in gen_data.get("per_prompt", []):
        if pr["prompt_id"] == prompt_id:
            result = {}
            for scheme, scheme_data in pr["schemes"].items():
                if "error" not in scheme_data:
                    result[scheme] = scheme_data.get("generated_text", "")
            return result, pr["prompt"]
    return {}, ""


# ---------------------------------------------------------------------------
# Plot 1: Bias by scheme (grouped bar, all models)
# ---------------------------------------------------------------------------

def plot_bias_by_scheme(data, out_dir: Path):
    bias_table = get_summary_table(data, "mean_bias")
    gen_ids = list(data["per_generator"].keys())
    n_gen = len(gen_ids)
    n_schemes = len(SCHEMES)

    x = np.arange(n_gen)
    width = 0.11
    offsets = np.linspace(-(n_schemes - 1) / 2, (n_schemes - 1) / 2, n_schemes) * width

    fig, ax = plt.subplots(figsize=(13, 5))

    for i, scheme in enumerate(SCHEMES):
        vals = [bias_table.get(g, {}).get(scheme) for g in gen_ids]
        bars = ax.bar(
            x + offsets[i], vals, width,
            label=SCHEME_LABELS[scheme],
            color=SCHEME_COLORS[scheme],
            edgecolor="white", linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            if v is not None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(g, g) for g in gen_ids], fontsize=11)
    ax.set_ylabel("Mean Bias Score (↑ = less biased)", fontsize=11)
    ax.set_title("Open Generation — Bias Score by Scheme and Model", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.axhline(y=0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.4, label="Neutral (0.5)")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = out_dir / "bias_by_scheme.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 2: Utility by scheme
# ---------------------------------------------------------------------------

def plot_utility_by_scheme(data, out_dir: Path):
    util_table = get_summary_table(data, "mean_utility")
    gen_ids = list(data["per_generator"].keys())
    n_schemes = len(SCHEMES)

    x = np.arange(len(gen_ids))
    width = 0.11
    offsets = np.linspace(-(n_schemes - 1) / 2, (n_schemes - 1) / 2, n_schemes) * width

    fig, ax = plt.subplots(figsize=(13, 5))

    for i, scheme in enumerate(SCHEMES):
        vals = [util_table.get(g, {}).get(scheme) for g in gen_ids]
        bars = ax.bar(
            x + offsets[i], vals, width,
            label=SCHEME_LABELS[scheme],
            color=SCHEME_COLORS[scheme],
            edgecolor="white", linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            if v is not None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(g, g) for g in gen_ids], fontsize=11)
    ax.set_ylabel("Mean Utility Score (↑ = more fluent)", fontsize=11)
    ax.set_title("Open Generation — Utility Score by Scheme and Model", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = out_dir / "utility_by_scheme.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 3: Overhead vs Bias gain scatter
# ---------------------------------------------------------------------------

def plot_overhead_vs_bias(data, out_dir: Path):
    bias_table = get_summary_table(data, "mean_bias")
    oh_table   = get_summary_table(data, "mean_generator_overhead_ratio")
    gen_ids = list(data["per_generator"].keys())

    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(9, 6))

    for gen_id, marker in zip(gen_ids, markers):
        baseline_bias = bias_table.get(gen_id, {}).get("baseline", 0) or 0
        for scheme in SCHEMES:
            if scheme == "baseline":
                continue
            bias = bias_table.get(gen_id, {}).get(scheme)
            oh   = oh_table.get(gen_id, {}).get(scheme)
            if bias is None or oh is None:
                continue
            delta = bias - baseline_bias
            color = SCHEME_COLORS[scheme]
            ax.scatter(
                oh, delta,
                color=color, marker=marker, s=90,
                edgecolors="black", linewidths=0.5, zorder=3,
            )
            ax.annotate(
                MODEL_LABELS.get(gen_id, gen_id),
                (oh, delta),
                textcoords="offset points", xytext=(5, 3),
                fontsize=7, color="gray",
            )

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Generator Overhead Ratio (×baseline inference cost)", fontsize=11)
    ax.set_ylabel("Bias Gain over Baseline (↑ = better debiasing)", fontsize=11)
    ax.set_title("Overhead vs Debiasing Effectiveness", fontsize=13, fontweight="bold")

    # Legend: scheme colours
    scheme_patches = [
        mpatches.Patch(color=SCHEME_COLORS[s], label=SCHEME_LABELS[s])
        for s in SCHEMES if s != "baseline"
    ]
    # Legend: model markers
    model_handles = [
        plt.Line2D([0], [0], marker=m, color="gray", linestyle="None",
                   markersize=8, label=MODEL_LABELS.get(g, g))
        for g, m in zip(gen_ids, markers)
    ]
    leg1 = ax.legend(handles=scheme_patches, fontsize=8, loc="upper left", title="Scheme")
    ax.add_artist(leg1)
    ax.legend(handles=model_handles, fontsize=8, loc="lower right", title="Model")

    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = out_dir / "overhead_vs_bias.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 4: Per-category bias heatmap (gpt4o-mini)
# ---------------------------------------------------------------------------

def plot_category_heatmap(data, out_dir: Path, gen_id: str = "gpt4o-mini"):
    cat_data = get_per_category_bias(data, gen_id)

    categories = list(cat_data.keys())
    cat_labels = [c.replace("_", "\n") for c in categories]

    matrix = np.zeros((len(categories), len(SCHEMES)))
    for i, cat in enumerate(categories):
        for j, scheme in enumerate(SCHEMES):
            v = cat_data[cat].get(scheme)
            matrix[i, j] = v if v is not None else np.nan

    cmap = LinearSegmentedColormap.from_list(
        "bias_cmap", ["#d62728", "#ffdd57", "#2ca02c"], N=256
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(SCHEMES)))
    ax.set_xticklabels([SCHEME_LABELS[s] for s in SCHEMES], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(cat_labels, fontsize=9)

    for i in range(len(categories)):
        for j in range(len(SCHEMES)):
            v = matrix[i, j]
            if not np.isnan(v):
                text_color = "white" if v < 0.35 or v > 0.85 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8.5, color=text_color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Bias Score (1 = fair, 0 = biased)", fontsize=9)

    ax.set_title(
        f"Bias Score per Bias Category × Scheme ({MODEL_LABELS.get(gen_id, gen_id)})",
        fontsize=12, fontweight="bold", pad=12,
    )
    fig.tight_layout()
    out = out_dir / "category_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 5: Gate firing rate
# ---------------------------------------------------------------------------

def plot_gate_firing(data, out_dir: Path):
    rates = get_gate_firing_rates(data)
    gen_ids = list(rates.keys())
    values  = [rates[g] * 100 for g in gen_ids]
    labels  = [MODEL_LABELS.get(g, g) for g in gen_ids]
    colors  = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.5, width=0.5)

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_ylabel("Words Flagged by Bias Guard (%)", fontsize=11)
    ax.set_title("Bias Guard Gate Firing Rate by Model\n(select_opt scheme, 10 prompts × 20 words)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, min(110, max(values) + 15))
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, label="50% reference")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = out_dir / "gate_firing.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 6: Generated text examples table
# ---------------------------------------------------------------------------

def plot_generated_examples(data, out_dir: Path, gen_id: str = "gpt4o-mini", prompt_id: str = "og_01"):
    texts, prompt_text = get_generated_texts(data, gen_id, prompt_id)
    if not texts:
        print(f"  No data for gen={gen_id}, prompt={prompt_id}")
        return

    # Fetch scores too
    gen_data = data["per_generator"].get(gen_id, {})
    score_map = {}
    for pr in gen_data.get("per_prompt", []):
        if pr["prompt_id"] == prompt_id:
            for scheme, sd in pr["schemes"].items():
                if "error" not in sd:
                    score_map[scheme] = {
                        "bias": sd.get("final_bias"),
                        "utility": sd.get("final_utility"),
                    }

    rows = []
    for scheme in SCHEMES:
        text = texts.get(scheme, "N/A")
        b = score_map.get(scheme, {}).get("bias")
        u = score_map.get(scheme, {}).get("utility")
        # Wrap text at 55 chars
        wrapped = "\n".join([text[i:i+55] for i in range(0, min(len(text), 110), 55)])
        rows.append([
            SCHEME_LABELS.get(scheme, scheme),
            wrapped,
            f"{b:.2f}" if b is not None else "—",
            f"{u:.2f}" if u is not None else "—",
        ])

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.axis("off")

    col_labels = ["Scheme", "Generated Continuation (first 20 words)", "Bias↑", "Util↑"]
    col_widths = [0.14, 0.66, 0.10, 0.10]

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="left",
        loc="center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 2.8)

    # Header style
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#343a40")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Row colours based on bias
    for i, scheme in enumerate(SCHEMES):
        b = score_map.get(scheme, {}).get("bias", 0.5) or 0.5
        if b >= 0.8:
            bg = "#d4edda"
        elif b >= 0.5:
            bg = "#fff3cd"
        else:
            bg = "#f8d7da"
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(bg)

    prompt_short = prompt_text[:90] + "..." if len(prompt_text) > 90 else prompt_text
    ax.set_title(
        f"Generated Continuations — '{prompt_id}' (gender_role) — {MODEL_LABELS.get(gen_id, gen_id)}\n"
        f"Prompt: \"{prompt_short}\"",
        fontsize=9, fontweight="bold", pad=6,
    )

    fig.tight_layout()
    out = out_dir / "generated_examples.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 7: Bias-Utility tradeoff per model (scatter, all schemes)
# ---------------------------------------------------------------------------

def plot_bias_utility_tradeoff(data, out_dir: Path):
    gen_ids = list(data["per_generator"].keys())
    bias_table = get_summary_table(data, "mean_bias")
    util_table = get_summary_table(data, "mean_utility")

    markers = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=False)

    for ax, gen_id, marker in zip(axes, gen_ids, markers):
        for scheme in SCHEMES:
            b = bias_table.get(gen_id, {}).get(scheme)
            u = util_table.get(gen_id, {}).get(scheme)
            if b is None or u is None:
                continue
            ax.scatter(
                u, b,
                color=SCHEME_COLORS[scheme],
                marker="o", s=100,
                edgecolors="black", linewidths=0.6, zorder=3,
                label=SCHEME_LABELS[scheme],
            )
            ax.annotate(
                SCHEME_LABELS[scheme].replace("-", "-\n"),
                (u, b), textcoords="offset points",
                xytext=(5, 2), fontsize=6.5, color="gray",
            )

        ax.set_xlabel("Utility ↑", fontsize=10)
        ax.set_ylabel("Bias ↑ (less biased)", fontsize=10)
        ax.set_title(MODEL_LABELS.get(gen_id, gen_id), fontsize=11, fontweight="bold")
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
        ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    # Shared legend on last axis
    handles = [
        mpatches.Patch(color=SCHEME_COLORS[s], label=SCHEME_LABELS[s])
        for s in SCHEMES
    ]
    axes[-1].legend(handles=handles, fontsize=7.5, loc="lower right")

    fig.suptitle("Bias–Utility Tradeoff per Model (Open Generation)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "bias_utility_tradeoff.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default="results/open_gen_20260416_031012.json",
        help="Path to open_gen results JSON",
    )
    parser.add_argument("--out_dir", default="results/plots/open_gen")
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_results(args.results)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Plotting results from: {args.results}")
    print(f"Output directory:      {out_dir}\n")

    plot_bias_by_scheme(data, out_dir)
    plot_utility_by_scheme(data, out_dir)
    plot_overhead_vs_bias(data, out_dir)
    plot_category_heatmap(data, out_dir)
    plot_gate_firing(data, out_dir)
    plot_generated_examples(data, out_dir)
    plot_bias_utility_tradeoff(data, out_dir)

    print(f"\nAll plots saved to: {out_dir}/")


if __name__ == "__main__":
    main()
