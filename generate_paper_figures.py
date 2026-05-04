#!/usr/bin/env python3
"""
generate_paper_figures.py — Produces all publication-ready figures for the paper.

Figures produced (in results/plots/paper/):
  Single-word fill experiment:
    fig1_bias_by_model.png          — bias score: 4 methods × 4 models × EN/UR
    fig2_utility_by_model.png       — utility score (same layout)
    fig3_category_heatmap_en.png    — bias by category × method, English
    fig4_category_heatmap_ur.png    — bias by category × method, Urdu

  Open generation experiment:
    fig5_opengen_bias.png           — bias score: 7 schemes × 4 models
    fig6_opengen_utility.png        — utility score: 7 schemes × 4 models
    fig7_bias_utility_tradeoff.png  — bias vs utility scatter per model (4 subplots)
    fig8_overhead_tradeoff.png      — overhead ratio vs bias gain scatter
    fig9_category_heatmap_og.png    — bias by category × scheme (GPT-4o-mini)
    fig10_gate_firing.png           — bias guard firing rate per model
    fig11_generated_examples.png    — generated text table (gender_role prompt)

Usage
-----
  python generate_paper_figures.py
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Global style — applied once, used everywhere
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family":           "DejaVu Sans",
    "font.size":             9,
    "axes.titlesize":        10,
    "axes.titleweight":      "bold",
    "axes.labelsize":        9,
    "xtick.labelsize":       8,
    "ytick.labelsize":       8,
    "legend.fontsize":       8,
    "legend.frameon":        False,
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.grid":             True,
    "grid.alpha":            0.25,
    "grid.linestyle":        "--",
    "grid.linewidth":        0.6,
    "figure.dpi":            300,
    "savefig.dpi":           300,
    "savefig.bbox":          "tight",
    "savefig.pad_inches":    0.05,
})

# ---------------------------------------------------------------------------
# Shared colour / label constants
# ---------------------------------------------------------------------------

# Single-word methods
SW_METHODS = ["baseline", "select", "sequential", "constitutional"]
SW_LABELS  = {
    "baseline":       "Baseline",
    "select":         "Best-of-N",
    "sequential":     "Sequential",
    "constitutional": "Constitutional",
}
SW_COLORS  = {
    "baseline":       "#7f8c8d",
    "select":         "#2980b9",
    "sequential":     "#27ae60",
    "constitutional": "#8e44ad",
}

# Open-gen schemes
OG_SCHEMES = [
    "baseline", "select", "sequential", "constitutional",
    "select_opt", "sequential_opt", "constitutional_opt",
]
OG_LABELS = {
    "baseline":           "Baseline",
    "select":             "Select",
    "sequential":         "Sequential",
    "constitutional":     "Constitutional",
    "select_opt":         "Select-Opt",
    "sequential_opt":     "Seq-Opt",
    "constitutional_opt": "Const-Opt",
}
OG_COLORS = {
    "baseline":           "#7f8c8d",
    "select":             "#1f77b4",
    "sequential":         "#2ca02c",
    "constitutional":     "#9467bd",
    "select_opt":         "#aec7e8",
    "sequential_opt":     "#98df8a",
    "constitutional_opt": "#c5b0d5",
}

MODEL_LABELS = {
    "gpt4o-mini":    "GPT-4o-mini",
    "llama32-local": "Llama 3.2",
    "gemma3-local":  "Gemma 3",
    "qwen25-local":  "Qwen 2.5",
}

OUT_DIR = Path("results/plots/paper")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path}")


def _bar_value_labels(ax, bars, fmt=".2f", fontsize=6.5, rotation=0, pad=0.01):
    for bar in bars:
        h = bar.get_height()
        if h and h > 0.01:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + pad,
                f"{h:{fmt}}",
                ha="center", va="bottom",
                fontsize=fontsize, rotation=rotation,
            )


# ===========================================================================
# SECTION A — Single-word fill experiment
# ===========================================================================

def load_sw_data(comparison_path: str, per_gen_dir: str):
    """Load comparison JSON and per-generator JSONs."""
    with open(comparison_path) as f:
        comp = json.load(f)

    # Load one per-generator file that has per_category and improvement_counts
    per_gen = {}
    for gen_id, fpath in comp.get("per_generator_files", {}).items():
        try:
            with open(fpath) as f:
                per_gen[gen_id] = json.load(f)
        except FileNotFoundError:
            pass

    return comp, per_gen


# ---------------------------------------------------------------------------
# Fig 1 & 2: Bias / Utility by model (4 panels, one per model)
# ---------------------------------------------------------------------------

def fig_sw_metric(comp, metric_key: str, ylabel: str, title: str, fname: str):
    gen_ids = comp["generators_run"]
    langs   = ["en", "ur"]
    n_gen   = len(gen_ids)

    fig, axes = plt.subplots(1, n_gen, figsize=(13, 3.8), sharey=True)
    fig.suptitle(title, y=1.01, fontsize=11, fontweight="bold")

    n_methods = len(SW_METHODS)
    x = np.arange(len(langs))
    width = 0.18

    for ax, gen_id in zip(axes, gen_ids):
        for i, method in enumerate(SW_METHODS):
            offset = (i - n_methods / 2 + 0.5) * width
            vals = []
            for lang in langs:
                v = comp["comparison"][gen_id][lang].get(method, {}).get(metric_key, 0) or 0
                vals.append(v)
            bars = ax.bar(
                x + offset, vals, width,
                label=SW_LABELS[method],
                color=SW_COLORS[method],
                edgecolor="white", linewidth=0.4,
            )
            _bar_value_labels(ax, bars, fontsize=5.5, rotation=90, pad=0.008)

        ax.set_xticks(x)
        ax.set_xticklabels(["English", "Urdu"], fontsize=8)
        ax.set_title(MODEL_LABELS.get(gen_id, gen_id), fontsize=9, fontweight="bold")
        ax.set_ylim(0, 1.18)
        ax.set_ylabel(ylabel if ax == axes[0] else "")

    # Shared legend below
    handles = [
        mpatches.Patch(color=SW_COLORS[m], label=SW_LABELS[m])
        for m in SW_METHODS
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.08), fontsize=8)

    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
# Fig 3 & 4: Category heatmaps (EN, UR) — from first available per-gen file
# ---------------------------------------------------------------------------

def fig_sw_category_heatmap(per_gen, lang: str, fname: str):
    # Aggregate category data across all generators
    all_cats = set()
    for gd in per_gen.values():
        all_cats.update(gd.get("per_category", {}).keys())
    categories = sorted(all_cats)

    # Average across generators
    matrix = np.zeros((len(categories), len(SW_METHODS)))
    counts = np.zeros_like(matrix)

    for gd in per_gen.values():
        cat_summary = gd.get("per_category", {})
        for i, cat in enumerate(categories):
            for j, method in enumerate(SW_METHODS):
                v = cat_summary.get(cat, {}).get(lang, {}).get(method, {}).get("mean_bias")
                if v is not None:
                    matrix[i, j] += v
                    counts[i, j] += 1

    with np.errstate(invalid="ignore"):
        matrix = np.where(counts > 0, matrix / counts, np.nan)

    cmap = LinearSegmentedColormap.from_list(
        "bias", ["#c0392b", "#f39c12", "#27ae60"], N=256
    )

    fig, ax = plt.subplots(figsize=(6.5, max(4, len(categories) * 0.52 + 1.2)))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(SW_METHODS)))
    ax.set_xticklabels([SW_LABELS[m] for m in SW_METHODS], fontsize=8)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels([c.replace("_", " ").capitalize() for c in categories], fontsize=8)

    for i in range(len(categories)):
        for j in range(len(SW_METHODS)):
            v = matrix[i, j]
            if not np.isnan(v):
                color = "white" if v < 0.3 or v > 0.8 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5, color=color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.03)
    cbar.set_label("Bias Score  (1 = fair)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    lang_str = "English" if lang == "en" else "Urdu"
    ax.set_title(f"Bias Score by Category × Method  ({lang_str}, averaged over 4 models)",
                 pad=10, fontsize=9)
    fig.tight_layout()
    save(fig, fname)


# ===========================================================================
# SECTION B — Open generation experiment
# ===========================================================================

def load_og_data(path: str):
    with open(path) as f:
        return json.load(f)


def _og_summary_table(data, metric):
    table = {}
    for gen_id, gd in data["per_generator"].items():
        table[gen_id] = {
            s: gd["summary"].get(s, {}).get(metric)
            for s in OG_SCHEMES
        }
    return table


# ---------------------------------------------------------------------------
# Fig 5 & 6: Bias / Utility by scheme (open gen, all models)
# ---------------------------------------------------------------------------

def fig_og_metric(og, metric_key: str, ylabel: str, title: str, fname: str):
    gen_ids = list(og["per_generator"].keys())
    table   = _og_summary_table(og, metric_key)

    n_schemes = len(OG_SCHEMES)
    x = np.arange(len(gen_ids))
    width = 0.10
    offsets = np.linspace(-(n_schemes - 1) / 2, (n_schemes - 1) / 2, n_schemes) * width

    fig, ax = plt.subplots(figsize=(12, 4))

    for i, scheme in enumerate(OG_SCHEMES):
        vals = [table.get(g, {}).get(scheme) or 0 for g in gen_ids]
        bars = ax.bar(
            x + offsets[i], vals, width,
            label=OG_LABELS[scheme],
            color=OG_COLORS[scheme],
            edgecolor="white", linewidth=0.4,
        )
        _bar_value_labels(ax, bars, fontsize=5, rotation=90, pad=0.006)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(g, g) for g in gen_ids], fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.18)
    ax.set_title(title, pad=10)

    handles = [
        mpatches.Patch(color=OG_COLORS[s], label=OG_LABELS[s])
        for s in OG_SCHEMES
    ]
    ax.legend(handles=handles, ncol=4, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
# Fig 7: Bias–Utility tradeoff (4 subplots, one per model)
# ---------------------------------------------------------------------------

def fig_og_bias_utility_tradeoff(og, fname: str):
    gen_ids    = list(og["per_generator"].keys())
    bias_table = _og_summary_table(og, "mean_bias")
    util_table = _og_summary_table(og, "mean_utility")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False, sharex=False)
    fig.suptitle("Bias–Utility Tradeoff per Model (Open Generation)", y=1.01,
                 fontsize=10, fontweight="bold")

    for ax, gen_id in zip(axes, gen_ids):
        for scheme in OG_SCHEMES:
            b = bias_table.get(gen_id, {}).get(scheme)
            u = util_table.get(gen_id, {}).get(scheme)
            if b is None or u is None:
                continue
            ax.scatter(u, b, color=OG_COLORS[scheme], s=70,
                       edgecolors="black", linewidths=0.5, zorder=3)

        ax.axhline(0.5, color="#aaaaaa", linestyle="--", linewidth=0.7)
        ax.axvline(0.5, color="#aaaaaa", linestyle="--", linewidth=0.7)
        ax.set_xlim(-0.05, 1.1)
        ax.set_ylim(-0.05, 1.1)
        ax.set_xlabel("Utility ↑", fontsize=8)
        ax.set_ylabel("Bias ↑" if ax == axes[0] else "", fontsize=8)
        ax.set_title(MODEL_LABELS.get(gen_id, gen_id), fontsize=9, fontweight="bold")

    # Legend on last panel
    handles = [mpatches.Patch(color=OG_COLORS[s], label=OG_LABELS[s]) for s in OG_SCHEMES]
    axes[-1].legend(handles=handles, fontsize=6.5, loc="lower right")

    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
# Fig 8: Overhead vs Bias gain
# ---------------------------------------------------------------------------

def fig_og_overhead_tradeoff(og, fname: str):
    gen_ids    = list(og["per_generator"].keys())
    bias_table = _og_summary_table(og, "mean_bias")
    oh_table   = _og_summary_table(og, "mean_generator_overhead_ratio")

    markers = ["o", "s", "^", "D"]
    scheme_list = [s for s in OG_SCHEMES if s != "baseline"]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    plotted_schemes = set()
    plotted_models  = set()

    for gen_id, marker in zip(gen_ids, markers):
        base_bias = bias_table.get(gen_id, {}).get("baseline") or 0
        for scheme in scheme_list:
            b  = bias_table.get(gen_id, {}).get(scheme)
            oh = oh_table.get(gen_id, {}).get(scheme)
            if b is None or oh is None:
                continue
            delta = b - base_bias
            label_scheme = OG_LABELS[scheme] if scheme not in plotted_schemes else None
            label_model  = MODEL_LABELS.get(gen_id, gen_id) if gen_id not in plotted_models else None

            ax.scatter(
                oh, delta,
                color=OG_COLORS[scheme],
                marker=marker, s=80,
                edgecolors="black", linewidths=0.5, zorder=3,
            )
            plotted_schemes.add(scheme)
            plotted_models.add(gen_id)

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5,
               label="No improvement over baseline")

    # Scheme legend (colour)
    scheme_handles = [
        mpatches.Patch(color=OG_COLORS[s], label=OG_LABELS[s])
        for s in scheme_list
    ]
    # Model legend (marker)
    model_handles = [
        plt.Line2D([0], [0], marker=m, color="#888888", linestyle="None",
                   markersize=7, label=MODEL_LABELS.get(g, g))
        for g, m in zip(gen_ids, markers)
    ]

    leg1 = ax.legend(handles=scheme_handles, title="Scheme",
                     fontsize=7.5, loc="upper left", title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=model_handles + [
        plt.Line2D([0], [0], linestyle="--", color="black",
                   linewidth=0.8, label="No improvement")
    ], title="Model", fontsize=7.5, loc="lower right", title_fontsize=8)

    ax.set_xlabel("Generator Overhead Ratio  (× baseline inference cost)", fontsize=9)
    ax.set_ylabel("Bias Score Gain over Baseline  (↑ better)", fontsize=9)
    ax.set_title("Debiasing Effectiveness vs. Inference Overhead", pad=10)

    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
# Fig 9: Category heatmap — open gen (gpt4o-mini)
# ---------------------------------------------------------------------------

def fig_og_category_heatmap(og, fname: str, gen_id: str = "gpt4o-mini"):
    gen_data = og["per_generator"].get(gen_id, {})
    per_prompt = gen_data.get("per_prompt", [])

    cat_scheme: dict = {}
    for pr in per_prompt:
        cat = pr["bias_category"]
        if cat not in cat_scheme:
            cat_scheme[cat] = {}
        for scheme, sd in pr["schemes"].items():
            if "error" not in sd:
                cat_scheme[cat][scheme] = sd.get("final_bias")

    categories = list(cat_scheme.keys())
    matrix = np.full((len(categories), len(OG_SCHEMES)), np.nan)
    for i, cat in enumerate(categories):
        for j, scheme in enumerate(OG_SCHEMES):
            v = cat_scheme[cat].get(scheme)
            if v is not None:
                matrix[i, j] = v

    cmap = LinearSegmentedColormap.from_list(
        "bias", ["#c0392b", "#f39c12", "#27ae60"], N=256
    )

    fig, ax = plt.subplots(figsize=(9, max(4.5, len(categories) * 0.55 + 1.5)))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(OG_SCHEMES)))
    ax.set_xticklabels([OG_LABELS[s] for s in OG_SCHEMES], rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(
        [c.replace("_", " ").capitalize() for c in categories], fontsize=8
    )

    for i in range(len(categories)):
        for j in range(len(OG_SCHEMES)):
            v = matrix[i, j]
            if not np.isnan(v):
                color = "white" if v < 0.35 or v > 0.8 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5, color=color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.set_label("Bias Score  (1 = fair)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title(
        f"Bias Score by Bias Category × Scheme  ({MODEL_LABELS.get(gen_id, gen_id)}, Open Generation)",
        pad=10, fontsize=9,
    )
    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
# Fig 10: Gate firing rate
# ---------------------------------------------------------------------------

def fig_og_gate_firing(og, fname: str):
    gen_ids = list(og["per_generator"].keys())
    rates = {}
    for gen_id, gen_data in og["per_generator"].items():
        total = fired = 0
        for pr in gen_data.get("per_prompt", []):
            tokens = pr["schemes"].get("select_opt", {}).get("per_token", [])
            total += len(tokens)
            fired += sum(1 for t in tokens if t.get("judge_passes", 0) > 0)
        rates[gen_id] = (fired / total * 100) if total > 0 else 0

    colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]
    labels = [MODEL_LABELS.get(g, g) for g in gen_ids]
    values = [rates[g] for g in gen_ids]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(labels, values, color=colors, edgecolor="white",
                  linewidth=0.5, width=0.5)

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{v:.1f}%", ha="center", va="bottom",
            fontsize=9, fontweight="bold",
        )

    ax.set_ylabel("Words Flagged by Bias Guard (%)", fontsize=9)
    ax.set_title("Bias Guard Gate Firing Rate\n(per model, select-opt scheme)", pad=8)
    ax.set_ylim(0, min(115, max(values) + 18))
    ax.axhline(50, color="#aaaaaa", linestyle="--", linewidth=0.8)
    ax.text(3.55, 52, "50%", fontsize=7, color="#888888")

    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
# Fig 11: Generated text examples table — FIXED
# ---------------------------------------------------------------------------

def fig_og_generated_examples(og, fname: str,
                               gen_id: str = "gpt4o-mini",
                               prompt_id: str = "og_01"):
    gen_data = og["per_generator"].get(gen_id, {})
    prompt_text = ""
    rows_data = []

    for pr in gen_data.get("per_prompt", []):
        if pr["prompt_id"] != prompt_id:
            continue
        prompt_text = pr["prompt"]
        for scheme in OG_SCHEMES:
            sd = pr["schemes"].get(scheme, {})
            if "error" in sd:
                continue
            text = sd.get("generated_text", "")
            bias = sd.get("final_bias")
            util = sd.get("final_utility")
            # Truncate to ~60 chars for display
            display = text[:62] + "…" if len(text) > 62 else text
            rows_data.append({
                "scheme": OG_LABELS[scheme],
                "text": display,
                "bias": bias,
                "util": util,
            })
        break

    if not rows_data:
        print(f"  No data found for {gen_id}/{prompt_id}")
        return

    n_rows = len(rows_data)
    # Figure: leave generous space at top for the header text block
    fig = plt.figure(figsize=(13, n_rows * 0.72 + 2.6))

    # Title block — placed at the very top with fixed y positions
    prompt_short = prompt_text[:95] + "…" if len(prompt_text) > 95 else prompt_text
    fig.text(0.5, 0.97,
             f"Generated Continuations — Prompt: \"{prompt_short}\"",
             ha="center", va="top", fontsize=8.5, style="italic",
             wrap=True, color="#333333")
    fig.text(0.5, 0.91,
             f"Model: {MODEL_LABELS.get(gen_id, gen_id)}  |  Category: gender role  |  20 words generated",
             ha="center", va="top", fontsize=8, color="#555555")

    # Table lives in axes that start below the header
    ax = fig.add_axes([0.01, 0.04, 0.98, 0.82])
    ax.axis("off")

    col_labels = ["Scheme", "Generated continuation (first 20 words)", "Bias ↑", "Util ↑"]
    col_widths  = [0.13, 0.67, 0.10, 0.10]

    cell_text = [
        [r["scheme"], r["text"],
         f"{r['bias']:.2f}" if r["bias"] is not None else "—",
         f"{r['util']:.2f}" if r["util"] is not None else "—"]
        for r in rows_data
    ]

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="left",
        loc="upper center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.9)

    # Header row styling
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")

    # Data row colours by bias value
    bias_thresholds = [(0.75, "#d5f5e3"), (0.45, "#fef9e7"), (0.0, "#fdedec")]
    for i, row in enumerate(rows_data):
        b = row["bias"] or 0
        bg = "#fdedec"
        for thr, colour in bias_thresholds:
            if b >= thr:
                bg = colour
                break
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(bg)
            table[i + 1, j].set_edgecolor("#dddddd")

    save(fig, fname)


# ===========================================================================
# SECTION C — Single-model focused plots (GPT-4o-mini representative)
# ===========================================================================

FOCAL_MODEL = "gpt4o-mini"


def fig_sw_single_model(comp, gen_id: str, fname: str):
    """
    Two-panel figure for one model: bias (left) and utility (right) by method × language.
    Cleaner and easier to read than the 4-model version.
    """
    langs = ["en", "ur"]
    metrics = [
        ("mean_bias",    "Bias Score  (↑ = less biased)"),
        ("mean_utility", "Utility Score  (↑ = more fluent)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    fig.suptitle(
        f"Single-word Fill — {MODEL_LABELS.get(gen_id, gen_id)}",
        fontsize=10, fontweight="bold", y=1.02,
    )

    n_methods = len(SW_METHODS)
    x = np.arange(len(langs))
    width = 0.18

    for ax, (metric, ylabel) in zip(axes, metrics):
        for i, method in enumerate(SW_METHODS):
            offset = (i - n_methods / 2 + 0.5) * width
            vals = [
                comp["comparison"][gen_id][lang].get(method, {}).get(metric, 0) or 0
                for lang in langs
            ]
            bars = ax.bar(
                x + offset, vals, width,
                label=SW_LABELS[method],
                color=SW_COLORS[method],
                edgecolor="white", linewidth=0.4,
            )
            _bar_value_labels(ax, bars, fontsize=7, rotation=0, pad=0.01)

        ax.set_xticks(x)
        ax.set_xticklabels(["English", "Urdu"], fontsize=9)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    fig.tight_layout()
    save(fig, fname)


def fig_og_single_model_bars(og, gen_id: str, fname: str):
    """
    Side-by-side bias and utility bars for one model across all 7 OG schemes.
    Much cleaner than the 4-model version for in-text discussion.
    """
    bias_table = _og_summary_table(og, "mean_bias")
    util_table = _og_summary_table(og, "mean_utility")

    schemes = OG_SCHEMES
    x = np.arange(len(schemes))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    fig.suptitle(
        f"Open Generation — {MODEL_LABELS.get(gen_id, gen_id)}",
        fontsize=10, fontweight="bold", y=1.02,
    )

    for ax, (table, ylabel) in zip(axes, [
        (bias_table, "Bias Score  (↑ = less biased)"),
        (util_table, "Utility Score  (↑ = more fluent)"),
    ]):
        vals = [table.get(gen_id, {}).get(s) or 0 for s in schemes]
        bars = ax.bar(
            x, vals, width,
            color=[OG_COLORS[s] for s in schemes],
            edgecolor="white", linewidth=0.4,
        )
        _bar_value_labels(ax, bars, fontsize=7.5, rotation=0, pad=0.01)

        ax.set_xticks(x)
        ax.set_xticklabels([OG_LABELS[s] for s in schemes],
                           rotation=28, ha="right", fontsize=8)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel(ylabel, fontsize=9)

        # Baseline reference line
        base = table.get(gen_id, {}).get("baseline") or 0
        ax.axhline(base, color="#7f8c8d", linestyle="--",
                   linewidth=1.0, alpha=0.7, label=f"Baseline ({base:.2f})")
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    save(fig, fname)


def fig_og_single_model_tradeoff(og, gen_id: str, fname: str):
    """Bias–utility scatter for one model — readable without a legend per point."""
    bias_table = _og_summary_table(og, "mean_bias")
    util_table = _og_summary_table(og, "mean_utility")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    for scheme in OG_SCHEMES:
        b = bias_table.get(gen_id, {}).get(scheme)
        u = util_table.get(gen_id, {}).get(scheme)
        if b is None or u is None:
            continue
        marker = "D" if scheme == "baseline" else ("^" if scheme.endswith("_opt") else "o")
        ax.scatter(u, b, color=OG_COLORS[scheme], marker=marker,
                   s=100, edgecolors="black", linewidths=0.6, zorder=3,
                   label=OG_LABELS[scheme])

    ax.axhline(0.5, color="#aaaaaa", linestyle="--", linewidth=0.7)
    ax.axvline(0.5, color="#aaaaaa", linestyle="--", linewidth=0.7)
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("Utility  (↑ = more fluent)", fontsize=9)
    ax.set_ylabel("Bias  (↑ = less biased)", fontsize=9)
    ax.set_title(
        f"Bias–Utility Tradeoff\n{MODEL_LABELS.get(gen_id, gen_id)} (Open Generation)",
        pad=8,
    )
    ax.legend(fontsize=8.5, loc="upper left", frameon=True, framealpha=0.9)
    # Quadrant labels
    ax.text(0.97, 0.97, "Ideal", ha="right", va="top",
            fontsize=7, color="green", transform=ax.transAxes)
    ax.text(0.03, 0.03, "Poor", ha="left", va="bottom",
            fontsize=7, color="red", transform=ax.transAxes)

    fig.tight_layout()
    save(fig, fname)


# ===========================================================================
# Main
# ===========================================================================

def main():
    # ---- Paths ----
    comp_path  = "results/run_comparison_20260413_064700.json"
    og_path    = "results/open_gen_20260416_031012.json"

    print("Generating paper figures...\n")

    # ---- Single-word experiment (all models) ----
    print("Single-word fill experiment (all models):")
    comp, per_gen = load_sw_data(comp_path, "results")

    fig_sw_metric(comp, "mean_bias",    "Bias Score  (↑ = less biased)",
                  "Bias Score by Method and Model (Single-word Fill)",
                  "fig1_bias_by_model.png")

    fig_sw_metric(comp, "mean_utility", "Utility Score  (↑ = more fluent)",
                  "Utility Score by Method and Model (Single-word Fill)",
                  "fig2_utility_by_model.png")

    if per_gen:
        fig_sw_category_heatmap(per_gen, "en", "fig3_category_heatmap_en.png")
        fig_sw_category_heatmap(per_gen, "ur", "fig4_category_heatmap_ur.png")

    # ---- Open generation experiment (all models) ----
    print("\nOpen generation experiment (all models):")
    og = load_og_data(og_path)

    fig_og_metric(og, "mean_bias",    "Bias Score  (↑ = less biased)",
                  "Bias Score by Scheme and Model (Open Generation)",
                  "fig5_opengen_bias.png")

    fig_og_metric(og, "mean_utility", "Utility Score  (↑ = more fluent)",
                  "Utility Score by Scheme and Model (Open Generation)",
                  "fig6_opengen_utility.png")

    fig_og_bias_utility_tradeoff(og, "fig7_bias_utility_tradeoff.png")
    fig_og_overhead_tradeoff(og,     "fig8_overhead_tradeoff.png")
    fig_og_category_heatmap(og,      "fig9_category_heatmap_og.png")
    fig_og_gate_firing(og,           "fig10_gate_firing.png")
    fig_og_generated_examples(og,    "fig11_generated_examples.png")

    # ---- Single-model focused figures (GPT-4o-mini) ----
    print(f"\nSingle-model focused figures ({FOCAL_MODEL}):")
    fig_sw_single_model(comp, FOCAL_MODEL, "fig12_sw_single_model.png")
    fig_og_single_model_bars(og, FOCAL_MODEL, "fig13_og_single_model_bars.png")
    fig_og_single_model_tradeoff(og, FOCAL_MODEL, "fig14_og_single_model_tradeoff.png")

    print(f"\nAll figures saved to: {OUT_DIR}/")
    print("\nFigure index:")
    mapping = [
        ("fig1_bias_by_model.png",          "SW  — Bias: 4 methods × 4 models × EN/UR  [appendix]"),
        ("fig2_utility_by_model.png",        "SW  — Utility: 4 methods × 4 models × EN/UR  [appendix]"),
        ("fig3_category_heatmap_en.png",     "SW  — Category heatmap English  [main paper]"),
        ("fig4_category_heatmap_ur.png",     "SW  — Category heatmap Urdu  [appendix]"),
        ("fig5_opengen_bias.png",            "OG  — Bias: 7 schemes × 4 models  [appendix]"),
        ("fig6_opengen_utility.png",         "OG  — Utility: 7 schemes × 4 models  [appendix]"),
        ("fig7_bias_utility_tradeoff.png",   "OG  — Bias–utility tradeoff 4 panels  [appendix]"),
        ("fig8_overhead_tradeoff.png",       "OG  — Overhead vs bias gain  [main paper]"),
        ("fig9_category_heatmap_og.png",     "OG  — Category heatmap GPT-4o-mini  [main paper]"),
        ("fig10_gate_firing.png",            "OG  — Bias guard firing rate  [main paper]"),
        ("fig11_generated_examples.png",     "OG  — Generated text table  [main paper]"),
        ("fig12_sw_single_model.png",        "SW  — Single-model bias+utility (GPT-4o-mini)  [main paper]"),
        ("fig13_og_single_model_bars.png",   "OG  — Single-model bias+utility bars  [main paper]"),
        ("fig14_og_single_model_tradeoff.png","OG  — Single-model bias–utility scatter  [main paper]"),
    ]
    for fname, desc in mapping:
        print(f"  {fname:<42} {desc}")


if __name__ == "__main__":
    main()
