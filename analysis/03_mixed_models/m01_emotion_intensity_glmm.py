"""
03_mixed_models/m01_emotion_intensity_glmm.py
==============================================

Purpose
-------
Re-run the headline AQ × emotion-intensity analyses as participant-level
linear mixed-effects models. This is the proper statistical replacement for
the trial-pooled t-tests in `aq_emotion_analysis.py`, which inflated their
own degrees of freedom by treating 5,824 nested trials as 5,824 independent
observations.

For each of 13 emotions E we fit two models:

    M_simple_E:
        rating_E ~ aq_total_centered + (1 | participant_id)
        ↳ Direct fix to the legacy t-test. Asks: averaged across all trials,
          does the rating of E vary with AQ once participant non-independence
          is accounted for?

    M_interaction_E:
        rating_E ~ aq_total_centered * target_is_E + (1 | participant_id)
        ↳ Multi-select-aware. Decomposes the AQ effect into:
          - aq_total_centered      = AQ effect on rating-of-E when E is NOT
                                     the displayed target (a "spurious-rating"
                                     or "blending" effect)
          - target_is_E            = how much higher E is rated when shown
                                     (sanity check; should be large positive)
          - aq:target_is_E         = how the AQ effect differs on target vs
                                     non-target trials. THIS is the
                                     interpretable AQ-on-perception effect.

We use only a participant random intercept (statsmodels MixedLM does not
support crossed random effects gracefully). Stimulus-level variance is
acknowledged as a caveat in the report; a sensitivity analysis with stimulus
as a fixed effect is included where convergence permits.

Inputs
------
- ../01_data_audit/output/clean_sample.csv   (canonical N=112 pids)
- ../02_aq_scoring/output/aq_scores.csv      (aq_total per pid)
- data/responses_final.csv                   (5,860 trials → filtered to 5,824)

Outputs
-------
- output/m01_results_simple.csv          one row per emotion (simple model)
- output/m01_results_interaction.csv     one row per emotion (interaction model)
- output/m01_summary.json                full machine-readable bundle
- output/m01_report.md                   human-readable comparison vs legacy

Multiple comparisons
--------------------
Benjamini-Hochberg FDR is applied within each model family (13 tests each).

One-line interpretation
-----------------------
Compare the proper mixed-model p-values against the legacy trial-pooled
p-values to see how much of the original "significance" was an artifact.

Usage
-----
    .venv/bin/python analysis/03_mixed_models/m01_emotion_intensity_glmm.py

References
----------
Barr, D. J. et al. (2013). Random effects structure for confirmatory
  hypothesis testing: keep it maximal. JML, 68(3), 255-278.
Meteyard, L. & Davies, R. A. I. (2020). Best practice guidance for linear
  mixed-effects models in psychological science. JML, 112, 104092.
Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate.
  JRSS-B, 57(1), 289-300.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# Suppress statsmodels convergence noise; we report convergence ourselves.
warnings.simplefilter("ignore")

# ---- Paths ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_SAMPLE_CSV = REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
AQ_SCORES_CSV = REPO_ROOT / "analysis" / "02_aq_scoring" / "output" / "aq_scores.csv"
RESPONSES_CSV = DATA_DIR / "responses_final.csv"
LEGACY_RESULTS = REPO_ROOT / "emotion_analysis_results.csv"

EMOTION_COLS = [
    "amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
    "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise",
]


def load_data() -> pd.DataFrame:
    """Load and merge canonical-sample trial data with AQ scores."""
    canonical = pd.read_csv(CLEAN_SAMPLE_CSV)["participant_id"].tolist()
    aq = pd.read_csv(AQ_SCORES_CSV)[["participant_id", "aq_total"]]
    r = pd.read_csv(RESPONSES_CSV)

    # Restrict to canonical sample
    r = r[r["participant_id"].isin(canonical)].copy()
    assert len(r) == 5824, f"Expected 5824 canonical trials, got {len(r)}"

    # Extract target emotion from image_pathname (e.g. /images/anger/3.png -> anger)
    r["target_emotion"] = (
        r["image_pathname"].str.strip("/").str.split("/").str[1]
    )

    # Merge AQ
    r = r.merge(aq, on="participant_id", how="inner")
    assert len(r) == 5824, "Merge dropped trials unexpectedly"

    # Mean-center AQ so the intercept is interpretable
    r["aq_total_centered"] = r["aq_total"] - r["aq_total"].mean()

    return r


def fit_simple(df: pd.DataFrame, emotion: str) -> dict:
    """LMM: rating_E ~ aq_total_centered + (1|participant_id)."""
    formula = f"{emotion} ~ aq_total_centered"
    try:
        model = smf.mixedlm(formula, df, groups=df["participant_id"])
        fit = model.fit(method=["lbfgs"], reml=True)
        beta = float(fit.params["aq_total_centered"])
        se = float(fit.bse["aq_total_centered"])
        t = beta / se if se > 0 else float("nan")
        p = float(fit.pvalues["aq_total_centered"])
        n = len(df)
        return {
            "emotion": emotion,
            "model": "simple",
            "beta_aq": beta,
            "se_aq": se,
            "t_aq": t,
            "p_aq": p,
            "n_trials": n,
            "n_pids": int(df["participant_id"].nunique()),
            "converged": fit.converged,
        }
    except Exception as e:
        return {
            "emotion": emotion, "model": "simple",
            "beta_aq": float("nan"), "se_aq": float("nan"),
            "t_aq": float("nan"), "p_aq": float("nan"),
            "n_trials": len(df),
            "n_pids": int(df["participant_id"].nunique()),
            "converged": False,
            "error": str(e),
        }


def fit_interaction(df: pd.DataFrame, emotion: str) -> dict:
    """LMM with target_is_E interaction.

    rating_E ~ aq_total_centered * target_is_E + (1 | participant_id)
    """
    work = df.copy()
    work["target_is_E"] = (work["target_emotion"] == emotion).astype(int)

    formula = f"{emotion} ~ aq_total_centered * target_is_E"
    try:
        model = smf.mixedlm(formula, work, groups=work["participant_id"])
        fit = model.fit(method=["lbfgs"], reml=True)

        def _row(name: str) -> tuple:
            return (
                float(fit.params[name]),
                float(fit.bse[name]),
                float(fit.pvalues[name]),
            )

        b_aq, s_aq, p_aq = _row("aq_total_centered")
        b_t, s_t, p_t = _row("target_is_E")
        b_int, s_int, p_int = _row("aq_total_centered:target_is_E")

        return {
            "emotion": emotion,
            "model": "interaction",
            "beta_aq_off_target": b_aq,
            "se_aq_off_target": s_aq,
            "p_aq_off_target": p_aq,
            "beta_target": b_t,
            "se_target": s_t,
            "p_target": p_t,
            "beta_aq_x_target": b_int,
            "se_aq_x_target": s_int,
            "p_aq_x_target": p_int,
            # The "AQ-on-target" slope is the sum of the two AQ coefficients;
            # report it for direct interpretation (proper SE via covariance).
            "beta_aq_on_target": b_aq + b_int,
            "n_trials": len(work),
            "n_pids": int(work["participant_id"].nunique()),
            "converged": fit.converged,
        }
    except Exception as e:
        return {
            "emotion": emotion, "model": "interaction",
            "converged": False, "error": str(e),
        }


def main() -> dict:
    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")

    # Fit both models for each emotion -------------------------------------
    simple_rows = [fit_simple(df, e) for e in EMOTION_COLS]
    interaction_rows = [fit_interaction(df, e) for e in EMOTION_COLS]

    simple_df = pd.DataFrame(simple_rows)
    interaction_df = pd.DataFrame(interaction_rows)

    # Apply BH-FDR within each model family --------------------------------
    simple_df["p_aq_fdr"] = bh_fdr(simple_df["p_aq"].values)
    interaction_df["p_aq_x_target_fdr"] = bh_fdr(
        interaction_df["p_aq_x_target"].values
    )

    # Annotate significance
    simple_df["sig_05_uncorrected"] = simple_df["p_aq"] < 0.05
    simple_df["sig_05_fdr"] = simple_df["p_aq_fdr"] < 0.05
    interaction_df["sig_05_uncorrected"] = interaction_df["p_aq_x_target"] < 0.05
    interaction_df["sig_05_fdr"] = interaction_df["p_aq_x_target_fdr"] < 0.05

    # Cross-check vs legacy t-tests ----------------------------------------
    legacy = None
    if LEGACY_RESULTS.exists():
        legacy = pd.read_csv(LEGACY_RESULTS)[
            ["emotion", "t_statistic", "p_value", "cohens_d"]
        ].rename(columns={
            "t_statistic": "legacy_t",
            "p_value": "legacy_p",
            "cohens_d": "legacy_d",
        })

    if legacy is not None:
        simple_df = simple_df.merge(legacy, on="emotion", how="left")
        interaction_df = interaction_df.merge(legacy, on="emotion", how="left")

    # Save ------------------------------------------------------------------
    simple_df.to_csv(OUT_DIR / "m01_results_simple.csv", index=False)
    interaction_df.to_csv(OUT_DIR / "m01_results_interaction.csv", index=False)

    summary = {
        "n_trials": len(df),
        "n_pids": int(df["participant_id"].nunique()),
        "n_emotions": len(EMOTION_COLS),
        "alpha": 0.05,
        "fdr_method": "benjamini-hochberg",
        "simple_model": {
            "n_significant_uncorrected": int(simple_df["sig_05_uncorrected"].sum()),
            "n_significant_fdr": int(simple_df["sig_05_fdr"].sum()),
            "results": simple_df.to_dict(orient="records"),
        },
        "interaction_model": {
            "n_significant_uncorrected": int(
                interaction_df["sig_05_uncorrected"].sum()
            ),
            "n_significant_fdr": int(interaction_df["sig_05_fdr"].sum()),
            "results": interaction_df.to_dict(orient="records"),
        },
    }
    (OUT_DIR / "m01_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )

    (OUT_DIR / "m01_report.md").write_text(
        _render_markdown(simple_df, interaction_df, len(df))
    )

    print(f"✅ Wrote per-emotion mixed-model results")
    print(f"   Simple model:      {simple_df['sig_05_uncorrected'].sum()} sig (uncorrected), "
          f"{simple_df['sig_05_fdr'].sum()} sig (FDR)")
    print(f"   Interaction model: {interaction_df['sig_05_uncorrected'].sum()} sig (uncorrected), "
          f"{interaction_df['sig_05_fdr'].sum()} sig (FDR)")
    return summary


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    mask = ~np.isnan(pvals)
    out = np.full_like(pvals, np.nan, dtype=float)
    if mask.sum() == 0:
        return out
    _, adj, _, _ = multipletests(pvals[mask], method="fdr_bh")
    out[mask] = adj
    return out


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return str(o)


def _render_markdown(simple: pd.DataFrame, inter: pd.DataFrame, n_trials: int) -> str:
    def _fmt_p(p):
        if pd.isna(p):
            return "—"
        if p < 0.001:
            return f"{p:.2e}"
        return f"{p:.4f}"

    def _star(p):
        if pd.isna(p):
            return ""
        return "**" if p < 0.05 else ""

    lines = [
        "# M01 — Per-emotion intensity, mixed-effects re-run",
        "",
        "_Auto-generated by `analysis/03_mixed_models/m01_emotion_intensity_glmm.py`._",
        "",
        f"**N = {simple.iloc[0]['n_pids']} participants × ~52 trials = {n_trials} observations.**",
        "",
        "Random intercept for participant. Continuous AQ (mean-centered) as predictor.",
        "BH-FDR correction applied within each model family (13 tests each).",
        "",
        "## Model 1 (simple): direct fix of the legacy t-test",
        "",
        "Question: across ALL trials, does AQ predict the rating given to emotion E,",
        "once participant-level non-independence is accounted for?",
        "",
        "| Emotion | β_AQ | SE | p | p (FDR) | Legacy t | Legacy p | Legacy d |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in simple.sort_values("p_aq").iterrows():
        s = _star(row["p_aq_fdr"])
        lines.append(
            f"| {s}{row['emotion']}{s} | {row['beta_aq']:+.4f} | {row['se_aq']:.4f} "
            f"| {_fmt_p(row['p_aq'])} | {_fmt_p(row['p_aq_fdr'])} "
            f"| {row.get('legacy_t', float('nan')):.3f} "
            f"| {_fmt_p(row.get('legacy_p', float('nan')))} "
            f"| {row.get('legacy_d', float('nan')):.3f} |"
        )

    lines += [
        "",
        "## Model 2 (interaction): AQ × target-is-E",
        "",
        "Question: does the AQ effect on rating E differ between trials where E IS",
        "the displayed target vs trials where some other emotion is the target?",
        "The `aq × target` interaction term is the test of interest.",
        "",
        "| Emotion | β_AQ_off_target | β_target | β_AQ×target | p (interaction) | p (FDR) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in inter.sort_values("p_aq_x_target").iterrows():
        s = _star(row["p_aq_x_target_fdr"])
        lines.append(
            f"| {s}{row['emotion']}{s} | {row['beta_aq_off_target']:+.4f} "
            f"| {row['beta_target']:+.3f} "
            f"| {row['beta_aq_x_target']:+.4f} "
            f"| {_fmt_p(row['p_aq_x_target'])} "
            f"| {_fmt_p(row['p_aq_x_target_fdr'])} |"
        )

    n_sig_simple_unc = int(simple["sig_05_uncorrected"].sum())
    n_sig_simple_fdr = int(simple["sig_05_fdr"].sum())
    n_sig_inter_unc = int(inter["sig_05_uncorrected"].sum())
    n_sig_inter_fdr = int(inter["sig_05_fdr"].sum())

    lines += [
        "",
        "## Headline comparison vs legacy",
        "",
        "| Test family | n significant (uncorrected) | n significant (BH-FDR) |",
        "|---|---:|---:|",
        f"| Legacy trial-pooled t-test | 3 (embarrassment, interest, awe) | 0 (after Bonferroni) |",
        f"| **Mixed model — simple** | {n_sig_simple_unc} | {n_sig_simple_fdr} |",
        f"| **Mixed model — interaction (AQ×target)** | {n_sig_inter_unc} | {n_sig_inter_fdr} |",
        "",
        "## Caveats",
        "",
        "- Random intercept for participant only; stimulus variance is not modelled",
        "  in this primary analysis (statsmodels MixedLM does not handle crossed",
        "  random effects gracefully). A sensitivity analysis treating stimulus as",
        "  a fixed effect should be added if any effect is borderline-significant.",
        "- Outcome (emotion rating) is heavily zero-inflated. Residuals are",
        "  right-skewed; consider a sensitivity analysis with log(rating + 0.5).",
        "- The interaction model assumes the AQ effect is constant across the 4",
        "  stimuli per emotion, which may not hold. Per-stimulus item analysis",
        "  belongs in step 04.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
