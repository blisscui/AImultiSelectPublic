"""
fig02_correlation_heatmap.py
=============================

Figure 3: 13×13 emotion-rating correlation matrix, sorted by k=4 cluster.

Reveals which emotions blend perceptually in the multi-select paradigm.
Cluster-sorted ordering surfaces the four k=4 clusters as contiguous blocks
along the diagonal.

Layout
------
Single panel, ~6.0 × 5.4 inches.
- Cluster-sorted 13×13 heatmap with diverging RdBu_r palette
- Cell annotations for |r| ≥ 0.20 (skip near-zero clutter)
- Colorbar on the right
- Tick labels in neutral black (no basic-vs-complex coloring) so the only
  blue/red on the figure is the Pearson-r palette itself.
- Thin cluster-boundary lines on top of the heatmap so the four clusters
  read as contiguous blocks.
"""
from __future__ import annotations
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).parent))
from _style import apply_style, save_fig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    apply_style()

    corr = pd.read_csv(
        REPO_ROOT / "analysis" / "04_exploratory" / "output"
        / "m05_correlation_matrix.csv",
        index_col=0,
    )

    # Reorder by Ward-linkage on |corr| so visually adjacent emotions are
    # perceptually adjacent.
    dist = 1.0 - corr.abs().values
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="ward")
    order = leaves_list(Z)
    ordered_emotions = [corr.index[i] for i in order]
    corr_sorted = corr.loc[ordered_emotions, ordered_emotions]

    # k=4 cluster assignments (Ward linkage; from m05c).
    labels_k4 = fcluster(Z, t=4, criterion="maxclust")
    # Reorder cluster labels to match the leaves order
    cluster_by_position = [labels_k4[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    vmax = max(0.6, abs(corr_sorted.values[~np.eye(13, dtype=bool)]).max())
    im = ax.imshow(corr_sorted.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   aspect="equal")

    # Cell annotations (skip diagonal and near-zero)
    for i in range(13):
        for j in range(13):
            if i == j:
                continue
            v = corr_sorted.values[i, j]
            if abs(v) >= 0.20:
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if abs(v) > 0.45 else "black")

    # Cluster-boundary lines drawn on top of the heatmap so the four clusters
    # read as contiguous diagonal blocks. Boundary at every position where the
    # cluster label changes between adjacent leaves.
    boundaries = [i + 0.5 for i in range(12) if cluster_by_position[i] != cluster_by_position[i + 1]]
    for b in boundaries:
        ax.axhline(b, color="black", linewidth=1.6, zorder=3)
        ax.axvline(b, color="black", linewidth=1.6, zorder=3)

    ax.set_xticks(range(13))
    ax.set_yticks(range(13))
    ax.set_xticklabels(ordered_emotions, rotation=45, ha="right")
    ax.set_yticklabels(ordered_emotions)
    # All tick labels in neutral black; cluster identity is conveyed by the
    # boundary lines and the ordering, not by tick color.
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_color("black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Pearson r", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title(
        "Pairwise emotion-rating correlations\n"
        "(rows/columns sorted by k=4 cluster; black lines = cluster boundaries)",
        fontsize=9,
    )

    fig.tight_layout()
    paths = save_fig(fig, "fig02_correlation_heatmap")
    print(f"✅ fig02: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
