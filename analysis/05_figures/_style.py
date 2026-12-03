"""
05_figures/_style.py
=====================

Shared aesthetic helpers for publication-ready figures. Imported by every
fig*.py script so the whole figure suite has one consistent look.

Defaults
--------
- Sans-serif (Arial), 9pt body, 8pt ticks, 10pt titles
- Top + right spines removed; thin axes
- Consistent diverging palette (RdBu_r) for signed quantities
- Categorical palette (tab10-like) for the 13 emotion categories, with
  basic vs. complex emotions visually distinguishable
- Saves both .png (300 DPI) and .pdf (vector) per figure

Usage
-----
    from _style import (
        apply_style, save_fig, EMOTION_PALETTE, BASIC_EMOTIONS, COMPLEX_EMOTIONS,
    )
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ...
    save_fig(fig, "fig01_authenticity_accuracy")
"""
from __future__ import annotations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 13-emotion ordering used everywhere
EMOTIONS = [
    "amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
    "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise",
]
BASIC_EMOTIONS = {"anger", "disgust", "fear", "happiness", "sadness", "surprise"}
COMPLEX_EMOTIONS = {"amusement", "awe", "contempt", "embarrassment",
                    "interest", "pride", "shame"}

# Cluster-coordinated, colorblind-friendly emotion palette.
# Each cluster gets a base hue family (drawn from Paul Tol's muted qualitative
# palette, which is the standard journal- and colorblind-friendly choice), and
# each emotion within a cluster gets a distinct shade of that hue. The result:
# at-a-glance cluster identity from color, while every emotion is uniquely
# identifiable by its specific shade. Tick label colors and CLUSTER_TICK_COLOR
# (below) use the family base hue, so figures stay consistent with each other.
EMOTION_PALETTE = {
    # --- Self-conscious negative (ORANGE family) ---
    # Per Bliss's intuition: low-energy negative self-conscious emotions read
    # as warm-but-muted ('orange') rather than alarm-red.
    "sadness":       "#B45200",  # dark orange (darkest within cluster)
    "embarrassment": "#E69F00",  # Okabe-Ito orange (medium)
    "shame":         "#F4B95C",  # light orange

    # --- Positive (green / teal family) ---
    "happiness":     "#117733",  # dark green
    "pride":         "#229966",  # medium green
    "amusement":     "#44AA99",  # teal
    "interest":      "#88CCAA",  # light green

    # --- High-arousal / epistemic (RED family) ---
    # Per Bliss's intuition: high-arousal alarm/wonder emotions read as red.
    "fear":          "#8B0000",  # dark red (darkest within cluster)
    "surprise":      "#CC3333",  # medium red
    "awe":           "#EE6677",  # bright red/pink (Tol bright red)

    # --- Hostile-rejection (blue family) ---
    "anger":         "#332288",  # indigo — darkest
    "contempt":      "#4477AA",  # medium blue
    "disgust":       "#88CCEE",  # cyan — lightest
}

# k=4 cluster membership and shape encoding (from m05c hierarchical clustering).
# Across the figure suite, EMOTION_PALETTE encodes emotion identity (color)
# and CLUSTER_MARKER encodes cluster identity (shape). Basic-vs-complex is
# no longer used as a visual encoding anywhere.
CLUSTER_MEMBERS = {
    "Self-conscious negative":  ("embarrassment", "sadness", "shame"),
    "Positive":                 ("amusement", "happiness", "interest", "pride"),
    "High-arousal / epistemic": ("awe", "fear", "surprise"),
    "Hostile-rejection":        ("anger", "contempt", "disgust"),
}
CLUSTER_MARKER = {
    "Self-conscious negative":  "o",   # circle
    "Positive":                 "s",   # square
    "High-arousal / epistemic": "^",   # triangle
    "Hostile-rejection":        "D",   # diamond
}
CLUSTER_ORDER = list(CLUSTER_MEMBERS.keys())
CLUSTER_TICK_COLOR = {
    "Self-conscious negative":  "#B45200",   # dark orange (family base)
    "Positive":                 "#117733",   # dark green
    "High-arousal / epistemic": "#8B0000",   # dark red (family base)
    "Hostile-rejection":        "#332288",   # indigo
}


def cluster_of(emo: str) -> str:
    """Return the cluster name that contains a given emotion."""
    for cluster, members in CLUSTER_MEMBERS.items():
        if emo in members:
            return cluster
    raise KeyError(f"unknown emotion: {emo}")


# AQ-subscale display ordering + display labels
SUBSCALE_DISPLAY = {
    "aq_total":          "Total AQ",
    "aq_social":         "Social Skill",
    "aq_attn_switch":    "Attention Switching",
    "aq_attn_detail":    "Attention to Detail",
    "aq_communication":  "Communication",
    "aq_imagination":    "Imagination",
}


def apply_style():
    """Apply our journal-ready matplotlib defaults globally."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,   # TrueType — editable in Illustrator
        "ps.fonttype":  42,
    })


def save_fig(fig: plt.Figure, basename: str, transparent: bool = False) -> tuple[Path, Path]:
    """Save a figure as both .png (300dpi) and .pdf (vector). Returns paths."""
    png_path = OUT_DIR / f"{basename}.png"
    pdf_path = OUT_DIR / f"{basename}.pdf"
    fig.savefig(png_path, dpi=300, transparent=transparent)
    fig.savefig(pdf_path, transparent=transparent)
    plt.close(fig)
    return png_path, pdf_path
