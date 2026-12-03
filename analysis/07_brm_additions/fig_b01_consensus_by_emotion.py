"""
Figure: prompt agreement and between-participant consistency per emotion.
Inputs : output/b01_stimulus_norms.csv, output/b02_per_face.csv
Output : output/fig_consensus_by_emotion.(png|pdf)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "05_figures"))
from _style import apply_style, EMOTION_PALETTE, BASIC_EMOTIONS
import matplotlib as mpl

apply_style()
mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
norms = pd.read_csv(HERE / "output/b01_stimulus_norms.csv")
agree = pd.read_csv(HERE / "output/b02_per_face.csv")
d = norms.merge(agree[["image", "profile_agreement"]], on="image")
means = d.groupby("target_emotion")["agreement_tie_inclusive"].mean()
ekman = sorted([e for e in means.index if e in BASIC_EMOTIONS], key=lambda e: -means[e])
other = sorted([e for e in means.index if e not in BASIC_EMOTIONS], key=lambda e: -means[e])
order = ekman + other
xpos = {e: i + (0.8 if e in other else 0) for i, e in enumerate(order)}

fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.2), sharex=True)
panels = [("agreement_tie_inclusive", "Prompt agreement\n(proportion of trials)", "A"),
          ("profile_agreement", "Between-participant\nconsistency (mean r)", "B")]
rng = np.random.default_rng(42)
for ax, (col, ylab, letter) in zip(axes, panels):
    for e in order:
        v = d.loc[d.target_emotion == e, col].to_numpy()
        x = xpos[e]
        ax.bar(x, v.mean(), width=0.7, color=EMOTION_PALETTE[e], alpha=0.35, edgecolor=EMOTION_PALETTE[e], linewidth=0.8)
        ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=EMOTION_PALETTE[e], edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_ylim(0, 1); ax.set_ylabel(ylab)
    ax.axvline(len(ekman) - 0.5 + 0.4, color="0.6", lw=0.8, ls="--")
    ax.text(-0.11, 1.0, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
axes[0].text(np.mean([xpos[e] for e in ekman]), 1.02, "Ekman emotions", ha="center", va="bottom", fontsize=8.5, color="0.3")
axes[0].text(np.mean([xpos[e] for e in other]), 1.02, "Other emotions", ha="center", va="bottom", fontsize=8.5, color="0.3")
axes[1].set_xticks([xpos[e] for e in order]); axes[1].set_xticklabels(order, rotation=40, ha="right")
axes[1].set_xlabel("Prompted emotion")
fig.tight_layout()
out = HERE / "output"
fig.savefig(out / "fig_consensus_by_emotion.png", dpi=300); fig.savefig(out / "fig_consensus_by_emotion.pdf")
print("saved")
