"""
04_exploratory/m06_subscale_emotion_interactions.py
====================================================

Purpose
-------
Extend the m04 contempt finding by asking: do *other* (AQ-subscale × emotion)
interactions emerge if we run the full grid? We fit the m01 interaction model
(rating_E ~ predictor_centered * target_is_E + (1|pid)) for every combination
of {6 AQ predictors} × {13 emotions} = 78 LMMs, then BH-FDR-correct across
all 78 tests.

Predictors (rows of the heatmap):
    aq_total, aq_social, aq_attn_switch, aq_attn_detail, aq_communication,
    aq_imagination

Outcomes (columns of the heatmap):
    13 emotion-rating columns

Result: a 6 × 13 grid of β_predictor × target with stars for surviving cells.
This is exploratory — every cell is FDR-corrected against all 78 — but it
identifies which predictor × emotion combinations deserve targeted follow-up.

Inputs
------
- ../01_data_audit/output/clean_sample.csv
- ../02_aq_scoring/output/aq_scores.csv
- data/responses_final.csv

Outputs
-------
- output/m06_grid_long.csv      78 rows: predictor, emotion, β, p, p_FDR, sig
- output/m06_grid_beta_wide.csv 6 × 13 wide table of β_predictor × target
- output/m06_grid_p_wide.csv    6 × 13 wide table of FDR-corrected p
- output/m06_summary.json
- output/m06_report.md          markdown rendering of the heatmap

Multiple comparisons
--------------------
BH-FDR across all 78 cells. (A more conservative alternative would be 13-cell
FDR per predictor; we use the global FDR to be honest about the exploratory
breadth.)
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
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
PREDICTORS = [
    "aq_total", "aq_social", "aq_attn_switch", "aq_attn_detail",
    "aq_communication", "aq_imagination",
]


def load_data() -> pd.DataFrame:
    canonical = pd.read_csv(CLEAN_SAMPLE_CSV)["participant_id"].tolist()
    aq = pd.read_csv(AQ_SCORES_CSV)
    r = pd.read_csv(RESPONSES_CSV)
    r = r[r["participant_id"].isin(canonical)].copy()
    r["target_emotion"] = r["image_pathname"].str.strip("/").str.split("/").str[1]
    r = r.merge(aq, on="participant_id", how="inner")
    for p in PREDICTORS:
        r[f"{p}_centered"] = r[p] - r[p].mean()
    return r


def fit_one_cell(df: pd.DataFrame, predictor: str, emotion: str) -> dict:
    """One LMM for the (predictor × emotion) cell."""
    work = df.copy()
    work["target_is_E"] = (work["target_emotion"] == emotion).astype(int)
    formula = f"{emotion} ~ {predictor}_centered * target_is_E"
    try:
        fit = smf.mixedlm(formula, work, groups=work["participant_id"]).fit(
            method=["lbfgs"], reml=True
        )
        inter_term = f"{predictor}_centered:target_is_E"
        return {
            "predictor": predictor,
            "emotion": emotion,
            "beta_predictor_x_target": float(fit.params[inter_term]),
            "se": float(fit.bse[inter_term]),
            "p": float(fit.pvalues[inter_term]),
            "converged": bool(fit.converged),
        }
    except Exception as e:
        return {
            "predictor": predictor, "emotion": emotion,
            "beta_predictor_x_target": float("nan"),
            "se": float("nan"), "p": float("nan"),
            "converged": False, "error": str(e),
        }


def main() -> dict:
    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")
    print(f"Fitting {len(PREDICTORS)} × {len(EMOTION_COLS)} = "
          f"{len(PREDICTORS) * len(EMOTION_COLS)} LMMs...")

    rows = []
    for p in PREDICTORS:
        for e in EMOTION_COLS:
            rows.append(fit_one_cell(df, p, e))

    long = pd.DataFrame(rows)
    long["p_fdr"] = bh_fdr(long["p"].values)
    long["sig_05_uncorrected"] = long["p"] < 0.05
    long["sig_05_fdr"] = long["p_fdr"] < 0.05

    long.to_csv(OUT_DIR / "m06_grid_long.csv", index=False)

    # Wide-format pivot tables for heatmap rendering -----------------------
    beta_wide = long.pivot(index="predictor", columns="emotion",
                           values="beta_predictor_x_target")
    beta_wide = beta_wide.reindex(index=PREDICTORS, columns=EMOTION_COLS)
    beta_wide.to_csv(OUT_DIR / "m06_grid_beta_wide.csv")

    p_wide = long.pivot(index="predictor", columns="emotion", values="p_fdr")
    p_wide = p_wide.reindex(index=PREDICTORS, columns=EMOTION_COLS)
    p_wide.to_csv(OUT_DIR / "m06_grid_p_wide.csv")

    summary = {
        "n_trials": len(df),
        "n_pids": int(df["participant_id"].nunique()),
        "n_tests": len(long),
        "n_significant_uncorrected": int(long["sig_05_uncorrected"].sum()),
        "n_significant_fdr": int(long["sig_05_fdr"].sum()),
        "fdr_significant_cells": long[long["sig_05_fdr"]].to_dict(orient="records"),
    }
    (OUT_DIR / "m06_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    (OUT_DIR / "m06_report.md").write_text(_render_markdown(long, beta_wide, p_wide, summary))

    print(f"✅ m06 grid: {summary['n_significant_uncorrected']} uncorrected, "
          f"{summary['n_significant_fdr']} survive global BH-FDR (across 78 tests)")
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


def _render_markdown(long, beta, p, s) -> str:
    lines = [
        "# M06 — AQ-subscale × emotion interaction grid",
        "",
        "_Auto-generated by `analysis/04_exploratory/m06_subscale_emotion_interactions.py`._",
        "",
        f"**N = {s['n_pids']} participants × {s['n_trials']} trials.** "
        f"{s['n_tests']} LMMs (6 predictors × 13 emotions).",
        "",
        f"**BH-FDR applied across all {s['n_tests']} tests** (most conservative",
        "framing — every cell is corrected against the whole grid). Cells with",
        "FDR p < 0.05 are bolded.",
        "",
        "## Heatmap of β (predictor × target_is_E interaction)",
        "",
        "Positive β = higher predictor score → higher rating-of-E on E-target trials.",
        "Negative β = higher predictor score → lower rating-of-E on E-target trials.",
        "",
        "| Predictor | " + " | ".join(EMOTION_COLS[:7]) + " |",
        "|---|" + "---|" * 7,
    ]
    # Split heatmap in half for readability
    for pred in PREDICTORS:
        cells = []
        for emo in EMOTION_COLS[:7]:
            b = beta.loc[pred, emo]
            pp = p.loc[pred, emo]
            star = "**" if (not pd.isna(pp) and pp < 0.05) else ""
            cells.append(f"{star}{b:+.3f}{star}")
        lines.append(f"| {pred} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "| Predictor | " + " | ".join(EMOTION_COLS[7:]) + " |",
        "|---|" + "---|" * 6,
    ]
    for pred in PREDICTORS:
        cells = []
        for emo in EMOTION_COLS[7:]:
            b = beta.loc[pred, emo]
            pp = p.loc[pred, emo]
            star = "**" if (not pd.isna(pp) and pp < 0.05) else ""
            cells.append(f"{star}{b:+.3f}{star}")
        lines.append(f"| {pred} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## FDR-significant cells (sorted by |β|)",
        "",
        f"Total: **{s['n_significant_fdr']}** cells survive global BH-FDR.",
        "",
        "| Predictor | Emotion | β | p (raw) | p (FDR) |",
        "|---|---|---:|---:|---:|",
    ]
    sig = long[long["sig_05_fdr"]].copy()
    sig["abs_b"] = sig["beta_predictor_x_target"].abs()
    sig = sig.sort_values("abs_b", ascending=False)
    for _, row in sig.iterrows():
        lines.append(
            f"| {row['predictor']} | {row['emotion']} | "
            f"{row['beta_predictor_x_target']:+.4f} | "
            f"{_fmt_p(row['p'])} | {_fmt_p(row['p_fdr'])} |"
        )

    lines += [
        "",
        "## Headline",
        "",
        f"- Uncorrected significant cells: {s['n_significant_uncorrected']} of {s['n_tests']}",
        f"- BH-FDR-significant cells (corrected across all {s['n_tests']} tests): "
        f"**{s['n_significant_fdr']}**",
        "",
        "## How to read",
        "",
        "- A cell with a large positive β and a star indicates that participants",
        "  scoring higher on that AQ predictor rate the target emotion more",
        "  intensely on trials where it IS shown — relative to the same effect on",
        "  trials where it is NOT shown.",
        "- The contempt column (third) anchors the m04 finding; emerging signals",
        "  in other columns are exploratory leads for the dissertation chapter.",
        "- Subscales with low overall response variance (e.g., aq_imagination,",
        "  capped at 6/10 in this sample) are underpowered.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
