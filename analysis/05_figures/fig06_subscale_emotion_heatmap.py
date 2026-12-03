"""
fig06_subscale_emotion_heatmap.py
==================================

Figure 6: 6 × 13 heatmap of (AQ predictor × emotion) interaction β values
from m06. Cells with FDR p < 0.05 are outlined; |β| values are annotated.

This is the exploratory grid that anchors Pillar 4 of the paper.

Layout
------
~7.0 × 3.6 inches (double-column journal width).
"""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from _style import apply_style, save_fig, EMOTIONS, SUBSCALE_DISPLAY  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    apply_style()

    beta = pd.read_csv(
        REPO_ROOT / "analysis" / "04_exploratory" / "output"
        / "m06_grid_beta_wide.csv",
        index_col=0,
    )
    p = pd.read_csv(
        REPO_ROOT / "analysis" / "04_exploratory" / "output"
        / "m06_grid_p_wide.csv",
        index_col=0,
    )

    # Reorder rows/cols to canonical
    beta = beta.reindex(index=list(SUBSCALE_DISPLAY.keys()), columns=EMOTIONS)
    p = p.reindex(index=list(SUBSCALE_DISPLAY.keys()), columns=EMOTIONS)

    fig, ax = plt.subplots(figsize=(8.0, 3.4))

    # Symmetric color limit driven by largest |β|
    vmax = float(np.abs(beta.values).max())
    im = ax.imshow(beta.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   aspect="auto")

    # Annotate |β| ≥ 0.05; outline FDR-significant cells
    n_rows, n_cols = beta.shape
    for i in range(n_rows):
        for j in range(n_cols):
            b = beta.values[i, j]
            pp = p.values[i, j]
            if abs(b) >= 0.05:
                ax.text(j, i, f"{b:+.2f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if abs(b) > 0.5 * vmax else "black")
            if not np.isnan(pp) and pp < 0.05:
                ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                       fill=False, edgecolor="black",
                                       linewidth=1.6, zorder=4))

    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right")
    ax.set_yticklabels([SUBSCALE_DISPLAY[k] for k in beta.index])

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("β  (predictor × target interaction)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title(
        "AQ predictor × emotion interactions  "
        "(black outline = FDR p < 0.05 across 78 tests)",
        fontsize=9,
    )

    fig.tight_layout()
    paths = save_fig(fig, "fig06_subscale_emotion_heatmap")
    print(f"✅ fig06: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
