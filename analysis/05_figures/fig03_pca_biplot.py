"""
fig03_pca_biplot.py
====================

Figure 4: 2D PCA biplot of the 13 emotion vectors in PC1 × PC2 space.

Same color/shape encoding as Figure 6 (3D PCA face space): emotion identity
is encoded by color, and k=4 cluster membership by marker shape. Emotion
labels are NOT placed on the plot itself; they are listed in a right-side
legend (color key on top, shape key below) so the figure space is uncluttered.

Layout
------
~6.0 × 4.0 inches: a 4.0-inch-wide square plot panel on the left + a
narrower legend column on the right.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from _style import (  # noqa: E402
    apply_style, save_fig, EMOTION_PALETTE,
    CLUSTER_MARKER, CLUSTER_ORDER, cluster_of, EMOTIONS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    apply_style()

    pca = json.loads(
        (REPO_ROOT / "analysis" / "04_exploratory" / "output"
         / "m05_pca.json").read_text()
    )
    pc1 = pca["loadings_pc1"]
    pc2 = pca["loadings_pc2"]
    var_pc1 = pca["explained_variance_ratio"][0] * 100
    var_pc2 = pca["explained_variance_ratio"][1] * 100

    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(
        nrows=1, ncols=2,
        width_ratios=[1.0, 0.45],
        wspace=0.10,
        left=0.10, right=0.97, top=0.92, bottom=0.10,
    )

    # ---- Plot panel (left) -----------------------------------------------
    ax = fig.add_subplot(gs[0, 0])

    ax.axhline(0, color="#BFBFBF", linewidth=0.6, zorder=1)
    ax.axvline(0, color="#BFBFBF", linewidth=0.6, zorder=1)

    for emo in EMOTIONS:
        x, y = pc1[emo], pc2[emo]
        color = EMOTION_PALETTE[emo]
        marker = CLUSTER_MARKER[cluster_of(emo)]
        ax.annotate(
            "", xy=(x, y), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0, alpha=0.55),
        )
        ax.scatter(x, y, s=70, color=color, marker=marker,
                   edgecolor="white", linewidth=1.2, zorder=4)

    # Symmetric, slightly padded limits
    xmax = max(abs(min(pc1.values())), abs(max(pc1.values())))
    ymax = max(abs(min(pc2.values())), abs(max(pc2.values())))
    lim = max(xmax, ymax) * 1.20
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")

    ax.set_xlabel(f"PC1 loading  ({var_pc1:.1f}% variance)")
    ax.set_ylabel(f"PC2 loading  ({var_pc2:.1f}% variance)")
    ax.set_title(
        "PCA on 13-emotion rating matrix",
        fontsize=10,
    )

    # ---- Right-side legends (color key on top, shape key below) ----------
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.set_axis_off()

    # Order emotions by cluster so the color key visually groups them
    ordered_emos = []
    for cluster in CLUSTER_ORDER:
        members = [e for e in EMOTIONS if cluster_of(e) == cluster]
        ordered_emos.extend(members)

    emotion_handles = [
        plt.Line2D([], [], marker=CLUSTER_MARKER[cluster_of(e)], linestyle='none',
                   color=EMOTION_PALETTE[e], markersize=8,
                   markeredgecolor="white", label=e)
        for e in ordered_emos
    ]
    leg_color = ax_leg.legend(
        handles=emotion_handles, title="Emotion (color)",
        loc='upper center', bbox_to_anchor=(0.5, 1.0),
        ncol=1, frameon=False, fontsize=8, title_fontsize=9,
        handletextpad=0.6, labelspacing=0.35,
    )
    ax_leg.add_artist(leg_color)

    cluster_handles = [
        plt.Line2D([], [], marker=CLUSTER_MARKER[c], linestyle='none',
                   color="#555555", markersize=9,
                   markeredgecolor="white", label=c)
        for c in CLUSTER_ORDER
    ]
    ax_leg.legend(
        handles=cluster_handles, title="Cluster (shape)",
        loc='lower center', bbox_to_anchor=(0.5, 0.0),
        ncol=1, frameon=False, fontsize=8, title_fontsize=9,
        handletextpad=0.6, labelspacing=0.45,
    )

    paths = save_fig(fig, "fig03_pca_biplot")
    print(f"✅ fig03: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
