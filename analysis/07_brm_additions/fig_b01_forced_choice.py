"""
Figure: AQ x contempt-target interaction, slider ratings vs forced-choice simulation.
Input  : output/b01_forced_choice_contempt.csv
Output : output/fig_forced_choice_simulation.(png|pdf)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "05_figures"))
from _style import apply_style
import matplotlib as mpl

apply_style()
mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
d = pd.read_csv(HERE / "output/b01_forced_choice_contempt.csv")
labels = {"aq_total": "AQ total", "aq_social": "Social Skill", "aq_communication": "Communication"}
d["label"] = d.predictor.map(labels)
y = np.arange(len(d))[::-1]
fig, ax = plt.subplots(figsize=(4.8, 2.9))
h = 0.36
ax.barh(y + h/2, d.slider_z, height=h, color="#332288", label="Slider ratings (0–10)")
ax.barh(y - h/2, d.fc_lmm_z, height=h, color="#BBBBBB", label="Forced-choice simulation")
for yy, a, b, pa, pb in zip(y, d.slider_z, d.fc_lmm_z, d.slider_p, d.fc_lmm_p):
    f = lambda p: "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")
    ax.text(a + 0.08, yy + h/2, f(pa), va="center", fontsize=7.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.text(b + 0.08, yy - h/2, f(pb), va="center", fontsize=7.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax.axvline(1.96, color="0.4", lw=0.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels(d.label)
ax.set_xlabel("z for AQ × contempt-face interaction"); ax.set_xlim(0, 5.6)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.5)
fig.tight_layout()
out = HERE / "output"
fig.savefig(out / "fig_forced_choice_simulation.png", dpi=300); fig.savefig(out / "fig_forced_choice_simulation.pdf")
print("saved")
