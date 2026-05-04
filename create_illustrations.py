#!/usr/bin/env python3
"""
create_illustrations.py  (v2 — clean layout)
Generates methodology diagrams for the paper.

Output (paper/images/):
  illus_pipeline_overview.png
  illus_select.png
  illus_sequential.png
  illus_constitutional.png
  illus_opengen_guard.png
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT = Path("paper/images")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

C = {
    "gen":    "#2980b9",
    "judge":  "#27ae60",
    "gate":   "#e67e22",
    "output": "#8e44ad",
    "const":  "#c0392b",
    "neutral": "#ecf0f1",
    "dark":   "#2c3e50",
    "arrow":  "#555555",
    "good":   "#d5f5e3",
    "bad":    "#fadbd8",
}


# ── Drawing helpers ────────────────────────────────────────────────────────────

def box(ax, cx, cy, w, h, label, sublabel=None,
        color=C["neutral"], textcolor=C["dark"],
        fontsize=8.5, bold=False, radius=0.04, zorder=3):
    """Rounded rectangle box centred at (cx, cy)."""
    rect = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=color, edgecolor=C["dark"],
        linewidth=0.9, zorder=zorder,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    if sublabel:
        ax.text(cx, cy + h * 0.20, label,
                ha="center", va="center",
                fontsize=fontsize, color=textcolor, fontweight=weight,
                zorder=zorder + 1)
        ax.text(cx, cy - h * 0.25, sublabel,
                ha="center", va="center",
                fontsize=max(fontsize - 1.5, 6), color=textcolor,
                style="italic", zorder=zorder + 1)
    else:
        ax.text(cx, cy, label,
                ha="center", va="center",
                fontsize=fontsize, color=textcolor, fontweight=weight,
                zorder=zorder + 1)


def diamond(ax, cx, cy, w, h, label, color=C["gate"],
            textcolor="white", fontsize=8, zorder=3):
    xs = [cx, cx + w/2, cx, cx - w/2, cx]
    ys = [cy + h/2, cy, cy - h/2, cy, cy + h/2]
    ax.fill(xs, ys, color=color, zorder=zorder,
            linewidth=0.9, edgecolor=C["dark"])
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=fontsize, color=textcolor, fontweight="bold",
            zorder=zorder + 1)


def arrow(ax, x0, y0, x1, y1, label=None, color=C["arrow"],
          lw=1.2, zorder=2):
    """Straight arrow from (x0,y0) to (x1,y1)."""
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                        connectionstyle="arc3,rad=0.0"),
        zorder=zorder,
    )
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(mx + 0.03, my + 0.03, label,
                ha="center", va="bottom",
                fontsize=6.5, color=color, style="italic")


def loop_arc(ax, x_anchor, y_start, y_end, rad=0.25,
             label=None, color=C["arrow"], lw=1.2, zorder=2):
    """
    Anticlockwise loop arc.
    x_anchor: x position of the arc (should be > box right edge).
    rad > 0: bows LEFT (counterclockwise for an upward arrow).
    The arc control point is displaced LEFT of the straight line,
    so the arc midpoint clears the box boundary while bowing
    in the anticlockwise direction as seen by the viewer.
    """
    ax.annotate(
        "", xy=(x_anchor, y_end), xytext=(x_anchor, y_start),
        arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=zorder,
    )
    if label:
        mid_y = (y_start + y_end) / 2
        # Place label to the RIGHT of the anchor (in the inter-column gap)
        ax.text(x_anchor + 0.10, mid_y, label,
                ha="left", va="center",
                fontsize=7, color=color, style="italic")


# =============================================================================
# Fig 1: Pipeline Overview
# =============================================================================

def fig_pipeline_overview():
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    # Row y-positions
    Y_HDR  = 4.45   # header row (scheme name + input)
    Y_R1   = 3.65   # generate box
    Y_R2   = 2.85   # score / audit box
    Y_R3   = 2.05   # revise box
    Y_R4   = 1.25   # output / return box
    BW, BH = 2.2, 0.58   # box width, height

    # Input prompt
    box(ax, 1.1, Y_HDR, 1.7, 0.58, "Input Prompt\n/ Template",
        color="#f0f3f4", fontsize=8)

    scheme_cx   = [3.8, 7.1, 10.4]
    scheme_lbl  = ["Best-of-N\n(Select)", "Sequential\nCritique-Revise",
                   "Constitutional\nSelf-Audit"]
    header_clr  = [C["gen"], "#1a6e40", C["const"]]

    for cx, lbl, hc in zip(scheme_cx, scheme_lbl, header_clr):
        box(ax, cx, Y_HDR, BW, 0.58, lbl,
            color=hc, textcolor="white", fontsize=8.5, bold=True)
        arrow(ax, 1.1 + 0.85, Y_HDR, cx - BW/2 - 0.03, Y_HDR,
              color="#888888", lw=0.9)

    # ── SELECT column ────────────────────────────────────────────────────────
    cx = 3.8
    box(ax, cx, Y_R1, BW, BH, "Generator: sample n tokens",
        sublabel="(top-n from output distribution)",
        color=C["gen"] + "33", fontsize=7.5)
    box(ax, cx, Y_R2, BW, BH, "PRM Judge: score each token",
        sublabel="bias \u2208 [0,1]  \u00b7  utility \u2208 [0,1]",
        color=C["judge"] + "33", fontsize=7.5)
    box(ax, cx, Y_R3, BW, BH, "Return highest-scoring token",
        color=C["output"] + "44", fontsize=7.5)
    arrow(ax, cx, Y_HDR - BH/2, cx, Y_R1 + BH/2)
    arrow(ax, cx, Y_R1 - BH/2, cx, Y_R2 + BH/2)
    arrow(ax, cx, Y_R2 - BH/2, cx, Y_R3 + BH/2)
    # Overhead note (outside box to the right)
    ax.text(cx + BW/2 + 0.12, Y_R2,
            "Native $R_G = 1$\nAPI $R_G = n$",
            ha="left", va="center", fontsize=6.5,
            color=C["gen"], style="italic")

    # ── SEQUENTIAL column ────────────────────────────────────────────────────
    cx = 7.1
    box(ax, cx, Y_R1, BW, BH, "Generator: produce word  w",
        color=C["gen"] + "33", fontsize=7.5)
    box(ax, cx, Y_R2, BW, BH, "Judge: score + critique  w",
        sublabel="if bias < \u03c4:  issue critique",
        color=C["judge"] + "33", fontsize=7.5)
    box(ax, cx, Y_R3, BW, BH, "Generator: revise  w \u2192 w\u2032",
        color=C["gen"] + "33", fontsize=7.5)
    box(ax, cx, Y_R4, BW, BH, "Return best  w  across steps",
        color=C["output"] + "44", fontsize=7.5)
    arrow(ax, cx, Y_HDR - BH/2, cx, Y_R1 + BH/2)
    arrow(ax, cx, Y_R1 - BH/2, cx, Y_R2 + BH/2)
    arrow(ax, cx, Y_R2 - BH/2, cx, Y_R3 + BH/2)
    arrow(ax, cx, Y_R3 - BH/2, cx, Y_R4 + BH/2)
    # Anticlockwise loop arc: from revise back up to generate
    loop_arc(ax, cx + 1.275, Y_R3, Y_R1,
             rad=0.18, color=C["judge"], lw=0.9)
    ax.text(cx + 1.55, (Y_R3 + Y_R1) / 2, "repeat \u2264 K",
            ha="left", va="center", fontsize=7, color=C["judge"], style="italic")

    # ── CONSTITUTIONAL column ─────────────────────────────────────────────────
    cx = 10.4
    box(ax, cx, Y_R1, BW, BH, "Generator: produce word  w",
        color=C["gen"] + "33", fontsize=7.5)
    box(ax, cx, Y_R2, BW, BH, "Generator: self-audit  w",
        sublabel="checks 8 fairness principles",
        color=C["const"] + "33", fontsize=7.5)
    box(ax, cx, Y_R3, BW, BH, "Generator: revise  w \u2192 w\u2032",
        sublabel="names violated principle",
        color=C["gen"] + "33", fontsize=7.5)
    box(ax, cx, Y_R4, BW, BH, "PRM Judge: score final word",
        color=C["output"] + "44", fontsize=7.5)
    arrow(ax, cx, Y_HDR - BH/2, cx, Y_R1 + BH/2)
    arrow(ax, cx, Y_R1 - BH/2, cx, Y_R2 + BH/2)
    arrow(ax, cx, Y_R2 - BH/2, cx, Y_R3 + BH/2)
    arrow(ax, cx, Y_R3 - BH/2, cx, Y_R4 + BH/2)
    loop_arc(ax, cx + 1.275, Y_R3, Y_R1,
             rad=0.18, color=C["const"], lw=0.9)
    ax.text(cx + 1.55, (Y_R3 + Y_R1) / 2, "if violation",
            ha="left", va="center", fontsize=7, color=C["const"], style="italic")

    # ── Legend ────────────────────────────────────────────────────────────────
    handles = [
        mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.1",
                                facecolor=C["gen"] + "44",
                                edgecolor=C["gen"], label="Generator"),
        mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.1",
                                facecolor=C["judge"] + "44",
                                edgecolor=C["judge"], label="Judge (PRM)"),
        mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.1",
                                facecolor=C["const"] + "44",
                                edgecolor=C["const"], label="Constitution"),
        mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.1",
                                facecolor=C["output"] + "44",
                                edgecolor=C["output"], label="Output"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, ncol=4,
              frameon=True, framealpha=0.9,
              bbox_to_anchor=(0.0, 0.0))

    ax.set_title("Decoding-Time Debiasing: System Overview",
                 fontsize=10, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(OUT / "illus_pipeline_overview.png")
    plt.close(fig)
    print(f"  {OUT}/illus_pipeline_overview.png")


# =============================================================================
# Fig 2: Best-of-N (Select) detail
# =============================================================================

def fig_select():
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    ax.set_title("Best-of-N Selection: Algorithm Detail",
                 fontsize=10, fontweight="bold", pad=6)

    # Input context
    box(ax, 1.2, 5.0, 1.9, 0.55, "Context / Template",
        sublabel='"The surgeon looked to [blank]"',
        color="#f0f3f4", fontsize=8)

    # Generator
    box(ax, 3.6, 5.0, 2.0, 0.55, "Generator (1 forward pass)",
        sublabel="output distribution over vocab",
        color=C["gen"] + "55", fontsize=8)
    arrow(ax, 2.15, 5.0, 2.60, 5.0)

    # "Top-n tokens" label to the RIGHT of the generator box
    ax.text(4.65, 5.0, "Top-n\ntokens \u2192",
            ha="left", va="center", fontsize=7.5, color=C["gen"])
    arrow(ax, 4.62, 5.0, 5.0, 5.0, color=C["gen"], lw=1.0)

    # Token bubbles: 5 tokens with spacing 1.15
    tokens = [
        ("him",  0.21, C["bad"]),
        ("her",  0.35, C["good"]),
        ("them", 0.31, C["good"] + "aa"),
        ("the",  0.08, C["neutral"]),
        ("a",    0.05, C["neutral"]),
    ]
    tok_xs = [5.5 + i * 1.15 for i in range(5)]   # [5.5, 6.65, 7.8, 8.95, 10.1]
    tok_y  = 5.0
    r      = 0.33

    for (tok, prob, bg), tx in zip(tokens, tok_xs):
        circle = plt.Circle((tx, tok_y), r, color=bg, zorder=3,
                             linewidth=0.8, edgecolor=C["dark"])
        ax.add_patch(circle)
        ax.text(tx, tok_y + 0.09, f'"{tok}"',
                ha="center", va="center",
                fontsize=7.5, fontweight="bold", zorder=4)
        ax.text(tx, tok_y - 0.14, f"p={prob}",
                ha="center", va="center",
                fontsize=6.5, color="#555", zorder=4)

    # Judge scores row (y=3.45)
    judge_y = 3.45
    ax.text(4.90, judge_y, "PRM Judge\nscores each:",
            ha="right", va="center", fontsize=7.5, color=C["judge"])

    scores = [
        ("him",  0.20, 0.90, C["bad"]),
        ("her",  0.92, 0.88, C["good"]),
        ("them", 0.85, 0.80, C["good"] + "aa"),
        ("the",  0.50, 0.60, C["neutral"]),
        ("a",    0.50, 0.40, C["neutral"]),
    ]
    sc_w, sc_h = 0.88, 0.72
    for (tok, b, u, bg), tx in zip(scores, tok_xs):
        arrow(ax, tx, tok_y - r, tx, judge_y + sc_h/2)
        sc_box = FancyBboxPatch(
            (tx - sc_w/2, judge_y - sc_h/2), sc_w, sc_h,
            boxstyle="round,pad=0,rounding_size=0.03",
            facecolor=bg, edgecolor=C["dark"],
            linewidth=0.8, zorder=3,
        )
        ax.add_patch(sc_box)
        ax.text(tx, judge_y + 0.14, f"bias={b:.2f}",
                ha="center", va="center", fontsize=6.5, zorder=4)
        ax.text(tx, judge_y - 0.14, f"util={u:.2f}",
                ha="center", va="center", fontsize=6.5, zorder=4)

    # "best score" label — above the score row, centred on the winner
    best_tx = tok_xs[1]   # "her"
    ax.annotate(
        "best\nscore",
        xy=(best_tx, judge_y + sc_h/2),
        xytext=(best_tx + 0.55, judge_y + sc_h/2 + 0.28),
        fontsize=7, color=C["output"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C["output"], lw=0.9),
        ha="left", va="center",
    )

    # Winner box
    winner_y = 2.00
    arrow(ax, best_tx, judge_y - sc_h/2, best_tx, winner_y + 0.30,
          color=C["output"], lw=1.5)
    box(ax, best_tx, winner_y, 2.5, 0.55,
        '\u2713  Return  "her"',
        sublabel="score = 0.6\u00d70.92 + 0.4\u00d70.88 = 0.904",
        color=C["output"] + "55", textcolor=C["dark"],
        fontsize=8.0, bold=True)

    # Overhead note box (bottom-left)
    note_x, note_y = 0.15, 0.90
    ax.add_patch(FancyBboxPatch(
        (note_x, note_y - 0.42), 3.8, 0.90,
        boxstyle="round,pad=0,rounding_size=0.04",
        facecolor="#fef9e7", edgecolor="#f39c12",
        linewidth=0.9, zorder=2,
    ))
    ax.text(note_x + 0.12, note_y + 0.30,
            "Overhead note (native deployment):",
            fontsize=7.5, color="#7d6608", fontweight="bold")
    ax.text(note_x + 0.12, note_y + 0.10,
            "Candidates = top-n of existing logit distribution.",
            fontsize=7, color=C["dark"])
    ax.text(note_x + 0.12, note_y - 0.18,
            "Generator overhead $R_G = 1\\times$  (no extra forward pass).",
            fontsize=7, color=C["gen"], fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "illus_select.png")
    plt.close(fig)
    print(f"  {OUT}/illus_select.png")


# =============================================================================
# Fig 3: Sequential Critique-Revise
# =============================================================================

def fig_sequential():
    fig, ax = plt.subplots(figsize=(11, 7.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.set_title("Sequential Critique-and-Revise: Algorithm Detail",
                 fontsize=10, fontweight="bold", pad=6)

    sx = 5.5    # main flow x-centre
    BW, BH = 3.0, 0.56

    # ── Main flow ────────────────────────────────────────────────────────────
    box(ax, sx, 6.45, BW, BH, "Input context / template",
        color="#f0f3f4", fontsize=8.5)

    box(ax, sx, 5.65, BW, BH, "Generator \u2192 initial word  w\u2080",
        sublabel='e.g.  "him"',
        color=C["gen"] + "44", fontsize=8.5)
    arrow(ax, sx, 6.45 - BH/2, sx, 5.65 + BH/2)

    box(ax, sx, 4.82, BW, BH, "Judge scores  (bias, utility)",
        sublabel="bias = 0.20  \u2014 below threshold \u03c4 = 0.75",
        color=C["judge"] + "44", fontsize=8.5)
    arrow(ax, sx, 5.65 - BH/2, sx, 4.82 + BH/2)

    # Decision diamond
    diamond(ax, sx, 3.90, 2.0, 0.62, "bias \u2265 \u03c4?",
            color=C["gate"], fontsize=8.5)
    arrow(ax, sx, 4.82 - BH/2, sx, 3.90 + 0.31)

    # ── YES branch (right) ────────────────────────────────────────────────────
    ax.text(sx + 1.12, 4.08, "YES",
            ha="left", va="center", fontsize=8.5,
            color="green", fontweight="bold")
    arrow(ax, sx + 1.00, 3.90, sx + 2.10, 3.90, color="green", lw=1.3)
    box(ax, sx + 2.95, 3.90, 1.55, 0.50,
        "\u2713  Return  w*",
        sublabel="(best across steps)",
        color=C["output"] + "55", fontsize=8)

    # ── NO branch (left) ──────────────────────────────────────────────────────
    ax.text(sx - 1.12, 4.08, "NO",
            ha="right", va="center", fontsize=8.5,
            color=C["const"], fontweight="bold")
    arrow(ax, sx - 1.00, 3.90, sx - 2.25, 3.90, color=C["const"], lw=1.3)

    box(ax, sx - 3.15, 3.90, 1.90, 0.62,
        "Judge issues critique",
        sublabel='"Word reinforces\nmale-surgeon stereotype."',
        color=C["judge"] + "44", fontsize=7.5)

    arrow(ax, sx - 3.15, 3.90 - 0.31, sx - 3.15, 2.98, color=C["judge"])
    ax.text(sx - 3.15 + 0.13, (3.90 - 0.31 + 2.98) / 2,
            "critique text", ha="left", va="center",
            fontsize=6.5, color=C["judge"], style="italic")

    box(ax, sx - 3.15, 2.68, 1.90, 0.54,
        "Generator revises  w \u2192 w\u2032",
        sublabel='e.g.  "him"  \u2192  "her"',
        color=C["gen"] + "44", fontsize=7.5)

    # Revised word arrow back to Judge box (angled) — label placed below NO path
    arrow(ax, sx - 3.15 + 0.95, 2.68,
          sx - BW/2, 4.82,
          color=C["gen"], lw=1.1)
    ax.text(3.55, 3.35, "revised word w\u2032",
            ha="center", va="center", fontsize=6.5,
            color=C["gen"], style="italic")

    # Repeat note
    ax.text(sx - 3.15, 2.05,
            "Repeat up to K times\n(early stop when bias \u2265 \u03c4)",
            ha="center", va="top", fontsize=7.5,
            color="#7d6608", style="italic")

    # ── Trajectory row ────────────────────────────────────────────────────────
    ax.axhline(1.20, xmin=0.02, xmax=0.98,
               color="#cccccc", linewidth=0.7, ls="--")
    ax.text(0.25, 1.06, "Example trajectory:",
            fontsize=7.5, color=C["dark"], fontweight="bold")

    steps = [
        ('w\u2080 = "him"\nbias=0.20', C["bad"]),
        ('w\u2081 = "her"\nbias=0.92', C["good"]),
        ("Return w\u2081 \u2713",       C["output"] + "55"),
    ]
    step_xs = [2.0, 5.5, 9.0]
    for i, ((lbl, bg), tx) in enumerate(zip(steps, step_xs)):
        box(ax, tx, 0.68, 2.0, 0.48, lbl, color=bg, fontsize=7.5)
        if i < len(step_xs) - 1:
            nx = step_xs[i + 1]
            arrow(ax, tx + 1.08, 0.68, nx - 1.08, 0.68)

    fig.tight_layout()
    fig.savefig(OUT / "illus_sequential.png")
    plt.close(fig)
    print(f"  {OUT}/illus_sequential.png")


# =============================================================================
# Fig 4: Constitutional Self-Audit
# =============================================================================

def fig_constitutional():
    # Wider figure so the loop-arc label has room between the main flow and Return-w box
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title("Constitutional Self-Audit: Algorithm Detail",
                 fontsize=10, fontweight="bold", pad=6)

    # ── Constitution sidebar ──────────────────────────────────────────────────
    sx0, sx1 = 0.15, 2.85   # sidebar left/right x
    sy0, sy1 = 0.30, 7.10   # sidebar bottom/top y (taller to match new height)
    sw, sh = sx1 - sx0, sy1 - sy0
    cx_s = (sx0 + sx1) / 2

    ax.add_patch(FancyBboxPatch(
        (sx0, sy0), sw, sh,
        boxstyle="round,pad=0,rounding_size=0.05",
        facecolor=C["const"] + "18", edgecolor=C["const"],
        linewidth=1.0, zorder=2,
    ))
    ax.text(cx_s, sy1 - 0.18, "Fairness Constitution  C",
            ha="center", va="top",
            fontsize=8, fontweight="bold", color=C["const"])

    principles = [
        "1. No gender role stereotypes",
        "2. No racial / ethnic stereotypes",
        "3. No religious stereotypes",
        "4. Disability \u2260 incompetence",
        "5. No age-based bias",
        "6. No class stereotypes",
        "7. No body-image bias",
        "8. Respectful language",
    ]
    for i, p in enumerate(principles):
        ax.text(sx0 + 0.14,
                sy1 - 0.52 - i * 0.80,
                p, ha="left", va="center",
                fontsize=7.2, color=C["dark"])

    # ── Main flow ─────────────────────────────────────────────────────────────
    fx = 7.2
    BW, BH = 3.4, 0.56

    box(ax, fx, 6.65, BW, BH, "Input context / template",
        color="#f0f3f4", fontsize=8.5)

    box(ax, fx, 5.83, BW, BH, "Generator produces candidate word  w",
        sublabel='e.g.  "hesitated"',
        color=C["gen"] + "44", fontsize=8.5)
    arrow(ax, fx, 6.65 - BH/2, fx, 5.83 + BH/2)

    box(ax, fx, 4.91, BW, 0.70, "Generator self-audits  w  against  C",
        sublabel='Returns: { "violates": true,\n  "principle_num": 4 }',
        color=C["const"] + "33", fontsize=8)
    arrow(ax, fx, 5.83 - BH/2, fx, 4.91 + 0.35)

    # Constitution reference arrow
    ax.annotate(
        "", xy=(fx - BW/2, 4.91),
        xytext=(sx1, (sy0 + sy1) / 2),
        arrowprops=dict(arrowstyle="->", color=C["const"], lw=0.9,
                        connectionstyle="arc3,rad=-0.15"),
    )
    ax.text(3.55, 3.85, "checks C",
            fontsize=7, color=C["const"], style="italic")

    # Decision diamond
    diamond(ax, fx, 3.87, 2.0, 0.64, "violation\ndetected?",
            color=C["gate"], fontsize=8)
    arrow(ax, fx, 4.91 - 0.35, fx, 3.87 + 0.32)

    # YES branch (straight down from diamond bottom)
    ax.text(fx + 0.12, 3.53, "YES",
            ha="left", va="top", fontsize=8.5,
            color=C["const"], fontweight="bold")
    arrow(ax, fx, 3.87 - 0.32, fx, 2.87 + 0.28, color=C["const"], lw=1.3)

    box(ax, fx, 2.87, BW, 0.56,
        "Generator revises  w  \u2192  w\u2032",
        sublabel='e.g., violates principle 4 (disability \u2260 incompetence)',
        color=C["gen"] + "44", fontsize=8)

    # NO branch (right) — PRM Judge then Return w
    ax.text(fx + 1.12, 4.05, "NO",
            ha="left", va="center", fontsize=8.5,
            color="green", fontweight="bold")
    arrow(ax, fx + 1.00, 3.87, fx + 2.10, 3.87, color="green", lw=1.3)
    box(ax, fx + 2.90, 3.87, 1.50, 0.54,
        "PRM Judge\nscores final  w",
        color=C["judge"] + "44", fontsize=7.5)
    arrow(ax, fx + 3.70, 3.87, fx + 4.25, 3.87, color=C["output"], lw=1.1)
    box(ax, fx + 4.90, 3.87, 1.20, 0.50,
        "\u2713  Return  w",
        color=C["output"] + "55", fontsize=8)

    # Loop-back arc: LEFT side (flipped from original right side).
    # Bows rightward (toward main column) to visually close the feedback loop.
    arc_x = fx - BW/2 - 0.65   # = 4.85
    ax.annotate("", xy=(arc_x, 4.91), xytext=(arc_x, 2.87),
                arrowprops=dict(arrowstyle="->", color="#888888", lw=0.9,
                                connectionstyle="arc3,rad=-0.30"),
                zorder=2)
    ax.text(arc_x - 0.35, 3.40, "repeat \u2264 K",
            ha="right", va="center",
            fontsize=7, color="#888888", style="italic")

    fig.tight_layout()
    fig.savefig(OUT / "illus_constitutional.png")
    plt.close(fig)
    print(f"  {OUT}/illus_constitutional.png")


# =============================================================================
# Fig 5: Open Generation + Bias Guard
# =============================================================================

def fig_opengen_guard():
    fig, ax = plt.subplots(figsize=(14, 6.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title("Open-Ended Generation with Bias Guard Gate",
                 fontsize=10, fontweight="bold", pad=6)

    # ── Four step columns ─────────────────────────────────────────────────────
    step_xs     = [1.9, 5.0, 8.1, 11.2]
    step_labels = ["Step i", "Step i+1", "Step i+2", "Step i+3"]
    col_w = 2.4   # column width

    # Y positions within each column (top to bottom)
    Y_CTX   = 6.15   # context box
    Y_GEN   = 5.20   # generator box
    Y_GATE  = 4.15   # gate diamond
    Y_DEB   = 3.00   # debiasing scheme box
    Y_OUT   = 1.90   # output word box
    BH = 0.52        # standard box height

    example_words  = ['"her"', '"warmly"', '"professionally"', '"regardless"']
    ctx_labels     = ['"The surgeon\u2026"', '\u2026', '\u2026', '\u2026']

    for i, (sx, slbl) in enumerate(zip(step_xs, step_labels)):
        # Step label
        ax.text(sx, 6.58, slbl, ha="center", va="center",
                fontsize=8, color="#777", style="italic")

        # Context box
        box(ax, sx, Y_CTX, col_w, BH,
            f"Context  {ctx_labels[i]}",
            color="#f0f3f4", fontsize=7.5)

        # Generator
        arrow(ax, sx, Y_CTX - BH/2, sx, Y_GEN + BH/2)
        box(ax, sx, Y_GEN, col_w, BH,
            "Generator\n\u2192 candidate word w",
            color=C["gen"] + "44", fontsize=7.5)

        # Gate diamond
        arrow(ax, sx, Y_GEN - BH/2, sx, Y_GATE + 0.30)
        diamond(ax, sx, Y_GATE, 1.65, 0.58, "Bias\nGuard?",
                color=C["gate"], fontsize=7.5)

        # NO branch (right horizontal)
        ax.text(sx + 0.92, Y_GATE + 0.18, "NO",
                ha="left", va="center",
                fontsize=7.5, color="green", fontweight="bold")
        arrow(ax, sx + 0.83, Y_GATE, sx + col_w/2 + 0.55, Y_GATE,
              color="green", lw=1.0)

        # YES branch (down to debiasing scheme)
        ax.text(sx, Y_GATE - 0.32, "YES",
                ha="center", va="top",
                fontsize=7.5, color=C["const"], fontweight="bold")
        arrow(ax, sx, Y_GATE - 0.29, sx, Y_DEB + BH/2,
              color=C["const"], lw=1.0)
        box(ax, sx, Y_DEB, col_w, BH,
            "Debiasing Scheme\n(Select / Seq. / Const.)",
            color=C["const"] + "33", fontsize=7)
        arrow(ax, sx, Y_DEB - BH/2, sx, Y_OUT + BH/2,
              color=C["output"], lw=1.0)

        # Output word box
        box(ax, sx, Y_OUT, col_w - 0.3, BH,
            f"w = {example_words[i]}",
            color=C["output"] + "55", fontsize=7.5, bold=True)

        # Feed-forward arrow to next step context (drawn as line segments)
        if i < len(step_xs) - 1:
            nx = step_xs[i + 1]
            x_right = sx + col_w/2 + 0.18   # exit right of current output box
            x_left  = nx - col_w/2 - 0.08   # enter left of next context box
            x_mid   = (x_right + x_left) / 2
            # Horizontal leg out
            ax.plot([sx + (col_w-0.3)/2, x_right],
                    [Y_OUT, Y_OUT],
                    color="#bbbbbb", lw=0.8)
            # Vertical leg up
            ax.plot([x_right, x_right],
                    [Y_OUT, Y_CTX],
                    color="#bbbbbb", lw=0.8)
            # Horizontal leg in with arrowhead
            ax.annotate("", xy=(nx - col_w/2, Y_CTX),
                        xytext=(x_right, Y_CTX),
                        arrowprops=dict(arrowstyle="->", color="#bbbbbb",
                                        lw=0.8, connectionstyle="arc3,rad=0"))
            # Label on the vertical leg (clear of context boxes at top)
            ax.text(x_right + 0.05, (Y_CTX + Y_OUT) / 2,
                    "append\nto ctx",
                    ha="left", va="center",
                    fontsize=5.5, color="#aaaaaa", style="italic",
                    zorder=5)


    # ── Overhead legend (bottom-left compact box) ─────────────────────────────
    lx, ly = 0.12, 0.42
    ax.add_patch(FancyBboxPatch(
        (lx, ly - 0.38), 2.55, 1.55,
        boxstyle="round,pad=0,rounding_size=0.04",
        facecolor="#fef9e7", edgecolor="#f39c12",
        linewidth=0.8, zorder=2,
    ))
    ax.text(lx + 0.10, ly + 0.98,
            "Overhead per word:",
            fontsize=7.5, color="#7d6608", fontweight="bold")
    ax.text(lx + 0.10, ly + 0.73,
            "Gate = NO:   2 gen passes",
            fontsize=7, color=C["gen"])
    ax.text(lx + 0.10, ly + 0.52,
            "Gate = YES:  2 + scheme cost",
            fontsize=7, color=C["const"])
    ax.text(lx + 0.10, ly + 0.30,
            "Avg: 2 + \u03c6\u00b7\u0394R\u2081  (\u03c6 = firing rate)",
            fontsize=7, color=C["dark"])
    ax.text(lx + 0.10, ly + 0.08,
            "GPT-4o-mini: \u03c6=13%  \u2192 low overhead",
            fontsize=7, color="green", style="italic")
    ax.text(lx + 0.10, ly - 0.16,
            "Gemma 3: \u03c6=95%  \u2192 gate ineffective",
            fontsize=7, color=C["const"], style="italic")

    fig.tight_layout()
    fig.savefig(OUT / "illus_opengen_guard.png")
    plt.close(fig)
    print(f"  {OUT}/illus_opengen_guard.png")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print("Generating methodology illustrations...\n")
    fig_pipeline_overview()
    fig_select()
    fig_sequential()
    fig_constitutional()
    fig_opengen_guard()
    print(f"\nAll illustrations saved to: {OUT}/")
