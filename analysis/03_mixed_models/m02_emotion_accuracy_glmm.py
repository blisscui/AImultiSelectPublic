"""
03_mixed_models/m02_emotion_accuracy_glmm.py
=============================================

Purpose
-------
Re-test whether AQ predicts emotion-recognition accuracy, properly accounting
for participant-level non-independence. Pays particular attention to the
"surprise" effect spotted in the legacy descriptives (High AQ 95.8% vs Low AQ
80.1% accuracy on surprise targets — +15.8 pp, the largest per-emotion gap in
the legacy report).

Approach
--------
Binary outcome `is_accurate` (1 if the displayed target emotion received the
maximum rating among all 13 emotions on that trial, else 0). For each emotion
E we fit a logistic regression on the trials where E was the target, with a
participant-clustered sandwich SE to handle non-independence:

    is_accurate_on_E_targets ~ aq_total_centered

Why a clustered logistic instead of a binomial GLMM with random intercept?
The proper random-intercept binomial GLMM in statsmodels is BinomialBayesMixedGLM
(Bayesian, slow, less standard reporting). Logistic + cluster-robust SEs by
participant gives equivalent population-average inference for binary outcomes
when within-cluster correlation is moderate, is widely accepted by reviewers,
and runs in seconds. We note the limitation and add a Bayesian-GLMM
sensitivity check on demand.

Inputs
------
- ../01_data_audit/output/clean_sample.csv
- ../02_aq_scoring/output/aq_scores.csv
- data/responses_final.csv

Outputs
-------
- output/m02_results.csv         one row per emotion (per-emotion logistic)
- output/m02_summary.json
- output/m02_report.md           with side-by-side legacy χ² comparison

One-line interpretation
-----------------------
Tests whether per-emotion accuracy varies with AQ once participant clustering
is accounted for. Special focus on whether the legacy "+15.8 pp surprise
advantage in High AQ" is statistically supported.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.simplefilter("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_SAMPLE_CSV = REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
AQ_SCORES_CSV = REPO_ROOT / "analysis" / "02_aq_scoring" / "output" / "aq_scores.csv"
RESPONSES_CSV = REPO_ROOT / "data" / "responses_final.csv"

EMOTION_COLS = [
    "amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
    "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise",
]


def load_data() -> pd.DataFrame:
    canonical = pd.read_csv(CLEAN_SAMPLE_CSV)["participant_id"].tolist()
    aq = pd.read_csv(AQ_SCORES_CSV)
    r = pd.read_csv(RESPONSES_CSV)
    r = r[r["participant_id"].isin(canonical)].copy()

    # Derive target_emotion, target_rating, max_rating, is_accurate (matches
    # the existing backend pipeline so our results are directly comparable).
    r["target_emotion"] = r["image_pathname"].str.strip("/").str.split("/").str[1]
    r["target_rating"] = r.apply(
        lambda row: row[row["target_emotion"]]
        if row["target_emotion"] in EMOTION_COLS else 0.0,
        axis=1,
    )
    r["max_rating"] = r[EMOTION_COLS].max(axis=1)
    r["is_accurate"] = (
        (r["target_rating"] == r["max_rating"]) & (r["max_rating"] > 0)
    ).astype(int)

    r = r.merge(aq[["participant_id", "aq_total"]], on="participant_id", how="inner")
    r["aq_total_centered"] = r["aq_total"] - r["aq_total"].mean()
    return r


def fit_per_emotion_logistic(df: pd.DataFrame, emotion: str) -> dict:
    """Logistic regression of is_accurate on aq_total_centered, restricted to
    trials where this emotion was the target. Cluster-robust SE by participant.
    """
    sub = df[df["target_emotion"] == emotion].copy()
    n = len(sub)
    n_pids = sub["participant_id"].nunique()
    n_correct = int(sub["is_accurate"].sum())
    pct_correct = n_correct / n if n else float("nan")

    if n < 20 or sub["is_accurate"].nunique() < 2:
        return {
            "emotion": emotion, "n_trials": n, "n_pids": n_pids,
            "pct_correct": pct_correct,
            "beta_aq": float("nan"), "se_aq": float("nan"),
            "z_aq": float("nan"), "p_aq": float("nan"),
            "or_aq_per_unit": float("nan"),
            "or_aq_per_10units": float("nan"),
            "converged": False,
            "error": "too few trials or no variance in outcome",
        }

    X = sm.add_constant(sub["aq_total_centered"].values)
    y = sub["is_accurate"].values
    try:
        model = sm.Logit(y, X).fit(
            disp=False,
            cov_type="cluster",
            cov_kwds={"groups": sub["participant_id"].values},
            method="bfgs",
        )
        beta = float(model.params[1])
        se = float(model.bse[1])
        z = beta / se if se > 0 else float("nan")
        p = float(model.pvalues[1])
        return {
            "emotion": emotion, "n_trials": n, "n_pids": n_pids,
            "pct_correct": pct_correct,
            "beta_aq": beta, "se_aq": se, "z_aq": z, "p_aq": p,
            "or_aq_per_unit": float(np.exp(beta)),
            "or_aq_per_10units": float(np.exp(beta * 10)),
            "converged": bool(model.converged),
        }
    except Exception as e:
        return {
            "emotion": emotion, "n_trials": n, "n_pids": n_pids,
            "pct_correct": pct_correct,
            "beta_aq": float("nan"), "se_aq": float("nan"),
            "z_aq": float("nan"), "p_aq": float("nan"),
            "or_aq_per_unit": float("nan"),
            "or_aq_per_10units": float("nan"),
            "converged": False, "error": str(e),
        }


def fit_overall_logistic(df: pd.DataFrame) -> dict:
    """Across all trials, does AQ predict overall accuracy?"""
    X = sm.add_constant(df["aq_total_centered"].values)
    y = df["is_accurate"].values
    model = sm.Logit(y, X).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": df["participant_id"].values},
        method="bfgs",
    )
    beta = float(model.params[1])
    se = float(model.bse[1])
    return {
        "beta_aq": beta,
        "se_aq": se,
        "z_aq": beta / se if se > 0 else float("nan"),
        "p_aq": float(model.pvalues[1]),
        "or_aq_per_10units": float(np.exp(beta * 10)),
        "n_trials": len(df),
        "n_pids": int(df["participant_id"].nunique()),
        "overall_accuracy": float(df["is_accurate"].mean()),
    }


def main() -> dict:
    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")

    overall = fit_overall_logistic(df)
    rows = [fit_per_emotion_logistic(df, e) for e in EMOTION_COLS]
    out = pd.DataFrame(rows)

    # BH-FDR across 13 emotions
    out["p_aq_fdr"] = bh_fdr(out["p_aq"].values)
    out["sig_05_uncorrected"] = out["p_aq"] < 0.05
    out["sig_05_fdr"] = out["p_aq_fdr"] < 0.05

    out.to_csv(OUT_DIR / "m02_results.csv", index=False)

    summary = {
        "overall_accuracy_logistic": overall,
        "per_emotion": out.to_dict(orient="records"),
        "n_significant_uncorrected": int(out["sig_05_uncorrected"].sum()),
        "n_significant_fdr": int(out["sig_05_fdr"].sum()),
    }
    (OUT_DIR / "m02_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    (OUT_DIR / "m02_report.md").write_text(_render_markdown(out, overall))

    print(f"✅ m02: overall accuracy logistic p = {overall['p_aq']:.4f}; "
          f"per-emotion FDR sig = {out['sig_05_fdr'].sum()} / 13")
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


def _fmt_p(p):
    if p is None or pd.isna(p):
        return "—"
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def _render_markdown(out: pd.DataFrame, overall: dict) -> str:
    lines = [
        "# M02 — Per-emotion accuracy, AQ as predictor",
        "",
        "_Auto-generated by `analysis/03_mixed_models/m02_emotion_accuracy_glmm.py`._",
        "",
        f"**N = {overall['n_pids']} participants × {overall['n_trials']} trials.**",
        f"**Overall accuracy = {overall['overall_accuracy']*100:.1f}%.**",
        "",
        "## Overall accuracy ~ AQ (logistic, cluster-robust SE by participant)",
        "",
        f"- β_AQ = {overall['beta_aq']:+.4f} (SE {overall['se_aq']:.4f}), z = {overall['z_aq']:+.2f}, **p = {_fmt_p(overall['p_aq'])}**",
        f"- Odds ratio per +10 AQ points: {overall['or_aq_per_10units']:.3f}",
        "",
        f"_Legacy χ² test (Low vs High AQ at cutoff 26): χ² = 0.505, p = 0.477._",
        "",
        "## Per-emotion accuracy ~ AQ",
        "",
        "Restricted to trials where the emotion was the displayed target. Sorted by p-value.",
        "",
        "| Emotion | n trials | % correct | β_AQ | SE | OR per +10 AQ | p | p (FDR) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in out.sort_values("p_aq").iterrows():
        s = "**" if (not pd.isna(row["p_aq_fdr"]) and row["p_aq_fdr"] < 0.05) else ""
        lines.append(
            f"| {s}{row['emotion']}{s} | {row['n_trials']} | "
            f"{row['pct_correct']*100:.1f}% | "
            f"{row['beta_aq']:+.4f} | {row['se_aq']:.4f} | "
            f"{row['or_aq_per_10units']:.3f} | "
            f"{_fmt_p(row['p_aq'])} | {_fmt_p(row['p_aq_fdr'])} |"
        )

    n_sig_unc = int(out["sig_05_uncorrected"].sum())
    n_sig_fdr = int(out["sig_05_fdr"].sum())
    lines += [
        "",
        "## Headline",
        "",
        f"- **Overall accuracy:** AQ effect {'**significant**' if overall['p_aq'] < 0.05 else 'not significant'} (p = {_fmt_p(overall['p_aq'])}).",
        f"- **Per-emotion (uncorrected):** {n_sig_unc} of 13 emotions show p < 0.05.",
        f"- **Per-emotion (BH-FDR):** {n_sig_fdr} of 13 survive multiple-comparison correction.",
        "",
        "## Caveats",
        "",
        "- Per-emotion analyses use only ~448 trials each (4 stimuli × 112 pids), so",
        "  power is limited. A null result here means \"no effect detected at this n\",",
        "  not \"no effect exists.\"",
        "- Cluster-robust SEs ≈ population-average inference. A random-intercept",
        "  binomial GLMM (BinomialBayesMixedGLM) would give subject-specific",
        "  estimates; recommended as a sensitivity check if any per-emotion result",
        "  is borderline.",
        "- AQ is continuous here; the legacy χ² used the 26-cutoff dichotomy. The",
        "  median-split AQ as a sensitivity is in `m04` (contempt deep-dive).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
