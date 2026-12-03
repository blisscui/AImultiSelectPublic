"""
fig08_pca_3d_facespace.py
==========================

Figure 6: 4-panel visualization of the 3D PCA face space.

Panels A, B, C: 2D projections of the 13 emotion vectors onto each pair of
                principal components (PC1 × PC2, PC1 × PC3, PC2 × PC3).
Panel D:        3D scatter of the 13 emotion vectors in PC1 × PC2 × PC3 space,
                with arrows from the origin and convex-hull edges.

Encoding (per Bliss's spec):
    - Each emotion has its own COLOR (13-color palette from _style.EMOTION_PALETTE).
    - Each k=4 cluster has its own SHAPE (circle / square / triangle / diamond).
    - Two legends live at the bottom of the figure: one mapping emotion → color,
      one mapping cluster → shape. No labels are placed directly on the plot.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.proj3d import proj_transform
from mpl_toolkits.mplot3d.axes3d import Axes3D  # noqa: F401
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).parent))
from _style import apply_style, save_fig, EMOTION_PALETTE  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "analysis" / "04_exploratory" / "output" / "m05c_four_arm_clustering.json"

EMO = ['amusement','anger','awe','contempt','disgust','embarrassment',
       'fear','happiness','interest','pride','sadness','shame','surprise']

# k=4 cluster membership (from m05c)
CLUSTER_MEMBERS = {
    "Self-conscious negative":  ('embarrassment', 'sadness', 'shame'),
    "Positive":                 ('amusement', 'happiness', 'interest', 'pride'),
    "High-arousal / epistemic": ('awe', 'fear', 'surprise'),
    "Hostile-rejection":        ('anger', 'contempt', 'disgust'),
}
# Shape per cluster (only encoding for cluster identity)
CLUSTER_MARKER = {
    "Self-conscious negative":  "o",   # circle
    "Positive":                 "s",   # square
    "High-arousal / epistemic": "^",   # triangle
    "Hostile-rejection":        "D",   # diamond
}
CLUSTER_ORDER = list(CLUSTER_MEMBERS.keys())


def cluster_of(emo):
    for cluster, members in CLUSTER_MEMBERS.items():
        if emo in members:
            return cluster
    raise KeyError(emo)


class Arrow3D(FancyArrowPatch):
    """3D-projection-aware arrow patch."""
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = self._verts3d
        xs2, ys2, _ = proj_transform(xs, ys, zs, self.axes.M)
        self.set_positions((xs2[0], ys2[0]), (xs2[1], ys2[1]))
        return min(zs)


def _2d_panel(ax, emo_vecs_2d, axis_x, axis_y, label_x, label_y, title):
    """One 2D PC-pair panel."""
    ax.axhline(0, color="#BFBFBF", linewidth=0.6, zorder=1)
    ax.axvline(0, color="#BFBFBF", linewidth=0.6, zorder=1)

    for emo, vec in zip(EMO, emo_vecs_2d):
        color  = EMOTION_PALETTE[emo]
        marker = CLUSTER_MARKER[cluster_of(emo)]
        x, y   = vec[axis_x], vec[axis_y]
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.9, alpha=0.45))
        ax.scatter(x, y, s=40, color=color, marker=marker,
                   edgecolor="white", linewidth=0.9, zorder=4)

    arr = np.asarray(emo_vecs_2d)
    xmax = max(abs(arr[:, axis_x].min()), abs(arr[:, axis_x].max()))
    ymax = max(abs(arr[:, axis_y].min()), abs(arr[:, axis_y].max()))
    lim = max(xmax, ymax) * 1.20
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(label_x, fontsize=8)
    ax.set_ylabel(label_y, fontsize=8)
    ax.set_title(title, fontsize=9)


def _3d_panel(ax, emo_vecs_3d, var_pct):
    """3D PCA panel with cluster-shape and emotion-color markers."""
    # Convex hull mesh of the 13 emotion-vector tips
    hull = ConvexHull(emo_vecs_3d)
    for simplex in hull.simplices:
        verts = emo_vecs_3d[simplex]
        ax.plot(np.append(verts[:, 0], verts[0, 0]),
                np.append(verts[:, 1], verts[0, 1]),
                np.append(verts[:, 2], verts[0, 2]),
                color="#BFBFBF", linewidth=0.4, alpha=0.4, zorder=1)

    for emo, vec in zip(EMO, emo_vecs_3d):
        color  = EMOTION_PALETTE[emo]
        marker = CLUSTER_MARKER[cluster_of(emo)]
        arrow  = Arrow3D([0, vec[0]], [0, vec[1]], [0, vec[2]],
                         mutation_scale=8, arrowstyle="->",
                         color=color, lw=0.9, alpha=0.6)
        ax.add_artist(arrow)
        ax.scatter([vec[0]], [vec[1]], [vec[2]], s=55, color=color, marker=marker,
                   edgecolor="white", linewidth=0.9, zorder=5)

    arr = np.asarray(emo_vecs_3d)
    lim = max(np.abs(arr).max() * 1.20, 0.8)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)

    ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}%)", fontsize=8, labelpad=-2)
    ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}%)", fontsize=8, labelpad=-2)
    ax.set_zlabel(f"PC3 ({var_pct[2]:.1f}%)", fontsize=8, labelpad=-2)
    ax.set_title("D. PC1 × PC2 × PC3 (3D)", fontsize=9)
    ax.tick_params(axis='both', which='major', labelsize=7, pad=-2)
    ax.view_init(elev=22, azim=42)


def main():
    apply_style()

    data = json.loads(DATA_PATH.read_text())
    var_pct = [v * 100 for v in data["explained_variance_ratio"]]
    emo_vecs_3d = np.array([data["emotion_vectors_3d"][e] for e in EMO])

    # Layout: 2x2 panels on the left, legend strip on the right (color key
    # stacked over shape key). Per Bliss's request: keys on the side, not the
    # bottom; emotion labels live in the legend rather than on the plot itself.
    fig = plt.figure(figsize=(9.0, 7.2))
    gs = fig.add_gridspec(
        nrows=2, ncols=3,
        width_ratios=[1, 1, 0.55],
        hspace=0.40, wspace=0.30,
        left=0.06, right=0.98, top=0.92, bottom=0.06,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    _2d_panel(ax_a, emo_vecs_3d, axis_x=0, axis_y=1,
              label_x=f"PC1 ({var_pct[0]:.1f}%)",
              label_y=f"PC2 ({var_pct[1]:.1f}%)",
              title="A. PC1 × PC2")

    ax_b = fig.add_subplot(gs[0, 1])
    _2d_panel(ax_b, emo_vecs_3d, axis_x=0, axis_y=2,
              label_x=f"PC1 ({var_pct[0]:.1f}%)",
              label_y=f"PC3 ({var_pct[2]:.1f}%)",
              title="B. PC1 × PC3")

    ax_c = fig.add_subplot(gs[1, 0])
    _2d_panel(ax_c, emo_vecs_3d, axis_x=1, axis_y=2,
              label_x=f"PC2 ({var_pct[1]:.1f}%)",
              label_y=f"PC3 ({var_pct[2]:.1f}%)",
              title="C. PC2 × PC3")

    ax_d = fig.add_subplot(gs[1, 1], projection="3d")
    _3d_panel(ax_d, emo_vecs_3d, var_pct)

    # ---- Right-side legends (color key on top, shape key below) ----
    ax_leg = fig.add_subplot(gs[:, 2])
    ax_leg.set_axis_off()

    # Order emotions by cluster so the key visually groups them. Within each
    # cluster, sort by EMOTION_PALETTE darkness for predictability.
    ordered_emos = []
    for cluster in CLUSTER_ORDER:
        members = [e for e in EMO if cluster_of(e) == cluster]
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

    fig.suptitle(
        "Three-dimensional PCA face space "
        "(colors = emotion identity, grouped by cluster; shapes = k=4 cluster)",
        fontsize=10, y=0.97,
    )
    paths = save_fig(fig, "fig08_pca_3d_facespace")
    print(f"✅ fig08: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
