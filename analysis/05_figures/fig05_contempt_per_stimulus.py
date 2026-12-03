"""
fig05_contempt_per_stimulus.py
===============================

Figure 5: Per-stimulus contempt rating × continuous AQ-Social subscale,
with regression lines. Four panels (one per contempt-target stimulus)
demonstrating the m04 finding's robustness across the stimulus set.

Layout
------
2 × 2 grid of panels, ~6.4 × 5.0 inches total.
"""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).parent))
from _style import apply_style, save_fig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(42)


def main():
    apply_style()

    canon = pd.read_csv(
        REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
    )["participant_id"].tolist()
    aq = pd.read_csv(
        REPO_ROOT / "analysis" / "02_aq_scoring" / "output" / "aq_scores.csv"
    )
    r = pd.read_csv(REPO_ROOT / "data" / "responses_final.csv")
    r = r[r["participant_id"].isin(canon)].copy()
    r["target_emotion"] = r["image_pathname"].str.strip("/").str.split("/").str[1]
    contempt = r[r["target_emotion"] == "contempt"].merge(
        aq[["participant_id", "aq_social"]], on="participant_id"
    )

    stimuli = sorted(contempt["image_pathname"].unique())
    assert len(stimuli) == 4, f"Expected 4 contempt stimuli, got {len(stimuli)}"

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, stim in zip(axes, stimuli):
        sub = contempt[contempt["image_pathname"] == stim].copy()
        # jitter both axes slightly for visibility
        x_jitter = sub["aq_social"] + RNG.normal(0, 0.10, len(sub))
        y_jitter = sub["contempt"] + RNG.normal(0, 0.10, len(sub))

        ax.scatter(x_jitter, y_jitter, s=22, color="#7F8C8D", alpha=0.55,
                   edgecolor="white", linewidth=0.5, zorder=2)

        # OLS for visual reference (mixed-model β reported in m04)
        if sub["aq_social"].std() > 0:
            slope, intercept, r_val, p_val, _ = linregress(
                sub["aq_social"], sub["contempt"]
            )
            xs = np.linspace(sub["aq_social"].min(),
                             sub["aq_social"].max(), 100)
            ys = intercept + slope * xs
            ax.plot(xs, ys, color="#C0392B", linewidth=1.6, zorder=3,
                    label=f"r = {r_val:+.2f}, p = {p_val:.3f}")
            ax.legend(loc="upper left", frameon=False, fontsize=7.5)

        ax.set_title(Path(stim).name, fontsize=8.5)
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)

    # Outer-only labels
    for i, ax in enumerate(axes):
        if i in (2, 3):
            ax.set_xlabel("AQ Social-Skill subscale (0–10)")
        if i in (0, 2):
            ax.set_ylabel("Contempt rating (0–10)")

    fig.suptitle(
        "Contempt rating × AQ Social-Skill, per contempt-target stimulus\n"
        r"(mixed-model β = +0.20, p < $10^{-5}$; OLS lines per panel for visual reference)",
        fontsize=9, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    paths = save_fig(fig, "fig05_contempt_per_stimulus")
    print(f"✅ fig05: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
