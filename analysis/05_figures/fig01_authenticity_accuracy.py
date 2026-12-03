"""
fig01_authenticity_accuracy.py
===============================

Figure 1: trial-level authenticity vs. accuracy with logistic curve.

Shows the M03 finding (β = +0.029, p = 6.78 × 10⁻⁵) — the methodological
validation pillar of the paper. Faces rated as more authentic are more
accurately categorized.

Layout
------
Single panel, ~3.5 × 3.0 inches (single-column journal width).
- X-axis: authenticity rating (0–10), with light jitter
- Y-axis: is_accurate (0/1), with light jitter
- Translucent points sized by participant trial count
- Overlaid logistic regression fit with 95% CI shading
- Annotated with OR and p-value
"""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from _style import apply_style, save_fig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(42)


def main():
    apply_style()

    # Load canonical-sample trial data
    canon = pd.read_csv(
        REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
    )["participant_id"].tolist()
    r = pd.read_csv(REPO_ROOT / "data" / "responses_final.csv")
    r = r[r["participant_id"].isin(canon)].copy()

    # Recompute is_accurate (matches m02/m03)
    EMO = ["amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
           "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise"]
    r["target_emotion"] = r["image_pathname"].str.strip("/").str.split("/").str[1]
    r["target_rating"] = r.apply(
        lambda row: row[row["target_emotion"]] if row["target_emotion"] in EMO else 0.0,
        axis=1,
    )
    r["max_rating"] = r[EMO].max(axis=1)
    r["is_accurate"] = (
        (r["target_rating"] == r["max_rating"]) & (r["max_rating"] > 0)
    ).astype(int)

    # Fit logistic for the curve (cluster-robust SE matches m03)
    X = sm.add_constant(r["authenticity"].values)
    y = r["is_accurate"].values
    model = sm.Logit(y, X).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": r["participant_id"].values},
        method="bfgs",
    )
    intercept = float(model.params[0])
    slope = float(model.params[1])
    p_val = float(model.pvalues[1])
    or_val = float(np.exp(slope))

    # Predicted curve + 95% CI via delta method
    auth_grid = np.linspace(0, 10, 100)
    Xg = sm.add_constant(auth_grid)
    pred = model.predict(Xg)
    cov = model.cov_params()
    se_pred = np.sqrt(np.einsum("ij,jk,ik->i", Xg, cov, Xg))
    logit_pred = Xg @ model.params
    logit_lo = logit_pred - 1.96 * se_pred
    logit_hi = logit_pred + 1.96 * se_pred
    p_lo = 1 / (1 + np.exp(-logit_lo))
    p_hi = 1 / (1 + np.exp(-logit_hi))

    # Aggregate accuracy by binned authenticity (for big translucent points)
    r["auth_bin"] = pd.cut(r["authenticity"], bins=np.arange(-0.25, 10.76, 0.5),
                           include_lowest=True)
    binned = r.groupby("auth_bin", observed=False).agg(
        auth_mean=("authenticity", "mean"),
        acc_mean=("is_accurate", "mean"),
        n=("is_accurate", "size"),
    ).dropna()

    # ---- plot ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.6, 3.2))

    # Confidence band
    ax.fill_between(auth_grid, p_lo, p_hi, color="#5499C7", alpha=0.22,
                    linewidth=0)
    ax.plot(auth_grid, pred, color="#1F3864", linewidth=1.8,
            label="Logistic fit")

    # Binned empirical accuracy
    sizes = (binned["n"] / binned["n"].max()) * 80 + 8
    ax.scatter(binned["auth_mean"], binned["acc_mean"],
               s=sizes, color="#C0392B", alpha=0.85,
               edgecolor="white", linewidth=0.8, zorder=3,
               label="Binned empirical agreement\n(point size scales with n trials)")

    ax.set_xlabel("Perceived authenticity (0–10)")
    ax.set_ylabel("P(prompt agreement)")
    ax.set_xlim(-0.3, 10.3)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

    # Annotation — format p with proper scientific notation when tiny
    p_str = f"p = {p_val:.2e}" if p_val < 0.001 else f"p = {p_val:.4f}"
    ax.text(0.04, 0.94,
            f"OR per +1 unit = {or_val:.3f}\n"
            f"{p_str}\n"
            f"N = {r['participant_id'].nunique()} pids, "
            f"{len(r):,} trials",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=8, color="#2E2E2E",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BFBFBF",
                      lw=0.5, alpha=0.9))

    ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    fig.tight_layout()
    paths = save_fig(fig, "fig01_authenticity_accuracy")
    print(f"✅ fig01: wrote {paths[0].name}, {paths[1].name}")


if __name__ == "__main__":
    main()
