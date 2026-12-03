"""
fig04_dendrogram.py
====================

Figure 5: Ward-linkage dendrogram on the 13-emotion correlation distance matrix.

Visualizes the perceptual cluster structure recovered by m05. Leaf labels are
colored by their k=4 cluster assignment (matching the convention used across
Figures 3, 4, and 6). A horizontal cut line marks the four-cluster threshold.

Layout
------
~4.4 × 3.2 inches.
"""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).parent))
from _style import (  # noqa: E402
    apply_style, save_fig,
    CLUSTER_TICK_COLOR, cluster_of, CLUSTER_ORDER,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    apply_style()

    corr = pd.read_csv(
        REPO_ROOT / "analysis" / "04_exploratory" / "output"
        / "m05_correlation_matrix.csv",
        index_col=0,
    )
    dist = 1.0 - corr.abs().values
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="ward")

    # Threshold chosen so the dendrogram visually splits at k=4 clusters.
    labels_k4 = fcluster(Z, t=4, criterion="maxclust")
    # The merge height that produces k=4 is the height of the merge that took
    # us from 4 clusters to 3 (i.e. the (n-k)th merge from the bottom).
    # For n=13 emotions and k=4, that is merge index n-k = 9 in 0-indexed terms.
    cut_height = Z[-4, 2]  # height of the 4th-from-top merge
    color_threshold = cut_height - 1e-6  # just below so 4 colors show

    fig, ax = plt.subplots(figsize=(4.8, 3.4))

    dendrogram(
        Z,
        labels=list(corr.index),
        leaf_rotation=45,
        leaf_font_size=8,
        color_threshold=color_threshold,
        above_threshold_color="#7F8C8D",
        ax=ax,
    )

    # Color leaf labels by k=4 cluster (consistent with Figures 3, 4, and 6)
    for tick in ax.get_xticklabels():
        emo = tick.get_text()
        tick.set_color(CLUSTER_TICK_COLOR[cluster_of(emo)])

    ax.set_ylabel("1 − |Pearson r|  (Ward linkage)")
    ax.set_title(
        "Hierarchical clustering of the 13 emotions\n"
        "(leaf colors = k=4 cluster; dotted line = k=4 cut)",
        fontsize=9,
    )
    ax.axhline(color_threshold, ls=":", color="#7F8C8D", lw=0.8)

    fig.tight_layout()
    paths = save_fig(fig, "fig04_dendrogram")
    print(f"✅ fig04: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
