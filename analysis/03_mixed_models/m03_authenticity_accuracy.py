"""
03_mixed_models/m03_authenticity_accuracy.py
=============================================

Purpose
-------
Test whether perceived authenticity of a face predicts whether the participant
correctly categorized the displayed emotion. This is a key supporting result
for Framing A: it validates that the multi-select rating paradigm + the
0–10 authenticity slider together produce a coherent perceptual signal
(faces rated as authentic should also be more accurately categorized).

Three nested models, all with cluster-robust SE by participant:

    M_main:        is_accurate ~ authenticity
    M_with_aq:     is_accurate ~ authenticity + aq_total_centered
    M_interaction: is_accurate ~ authenticity * aq_total_centered

If `M_main` shows a positive authenticity slope, the methodology is validated.
If `M_with_aq` shows a residual AQ effect, that's a separate AQ-on-accuracy
finding. If `M_interaction` shows a significant interaction, that's the
"authenticity buys accuracy more for low-AQ raters" finding (or its inverse).

Inputs
------
- ../01_data_audit/output/clean_sample.csv
- ../02_aq_scoring/output/aq_scores.csv
- data/responses_final.csv

Outputs
-------
- output/m03_results.csv     three rows (one per model)
- output/m03_summary.json
- output/m03_report.md

One-line interpretation
-----------------------
Authenticity ↔ accuracy validates the rating paradigm; the AQ × authenticity
interaction tests whether AQ moderates that relationship.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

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
    r["authenticity_centered"] = r["authenticity"] - r["authenticity"].mean()
    return r


def fit_logistic(df: pd.DataFrame, formula_terms: list[str]) -> dict:
    """Fit logistic regression with cluster-robust SE."""
    X_cols = formula_terms
    X = sm.add_constant(df[X_cols].values)
    y = df["is_accurate"].values
    model = sm.Logit(y, X).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": df["participant_id"].values},
        method="bfgs",
    )

    out = {"converged": bool(model.converged), "n": len(df), "terms": {}}
    for i, term in enumerate(["intercept"] + X_cols):
        out["terms"][term] = {
            "beta": float(model.params[i]),
            "se": float(model.bse[i]),
            "z": float(model.tvalues[i]),
            "p": float(model.pvalues[i]),
            "or_per_unit": float(np.exp(model.params[i])) if i > 0 else None,
        }
    return out


def main() -> dict:
    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")

    # Engineer interaction term up front (sm.add_constant doesn't do interactions)
    df["aq_x_auth"] = df["aq_total_centered"] * df["authenticity_centered"]

    m_main = fit_logistic(df, ["authenticity_centered"])
    m_with_aq = fit_logistic(df, ["authenticity_centered", "aq_total_centered"])
    m_interaction = fit_logistic(
        df, ["authenticity_centered", "aq_total_centered", "aq_x_auth"]
    )

    summary = {
        "n_trials": len(df),
        "n_pids": int(df["participant_id"].nunique()),
        "overall_accuracy": float(df["is_accurate"].mean()),
        "mean_authenticity": float(df["authenticity"].mean()),
        "models": {
            "M_main": m_main,
            "M_with_aq": m_with_aq,
            "M_interaction": m_interaction,
        },
    }
    (OUT_DIR / "m03_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )

    # Long-format results.csv for quick scanning
    rows = []
    for mname, mres in summary["models"].items():
        for term, stats in mres["terms"].items():
            rows.append({"model": mname, "term": term, **stats})
    pd.DataFrame(rows).to_csv(OUT_DIR / "m03_results.csv", index=False)

    (OUT_DIR / "m03_report.md").write_text(_render_markdown(summary))

    print(f"✅ m03: authenticity main effect p = {m_main['terms']['authenticity_centered']['p']:.4f}")
    print(f"   AQ × authenticity interaction p = {m_interaction['terms']['aq_x_auth']['p']:.4f}")
    return summary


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


def _render_markdown(s: dict) -> str:
    lines = [
        "# M03 — Authenticity × accuracy (and AQ moderation)",
        "",
        "_Auto-generated by `analysis/03_mixed_models/m03_authenticity_accuracy.py`._",
        "",
        f"**N = {s['n_pids']} participants × {s['n_trials']} trials.**",
        f"**Overall accuracy = {s['overall_accuracy']*100:.1f}%, mean authenticity = {s['mean_authenticity']:.2f}/10.**",
        "",
        "Logistic regression of trial-level `is_accurate`. Cluster-robust SE by",
        "participant. Both predictors are mean-centered, so the intercept is the",
        "log-odds of being correct at average authenticity and average AQ.",
        "",
    ]

    def _print_model(label, m, terms_to_show):
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Term | β | SE | z | p | OR per +1 unit |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for t in terms_to_show:
            stats = m["terms"][t]
            or_str = f"{stats['or_per_unit']:.4f}" if stats["or_per_unit"] is not None else "—"
            lines.append(
                f"| {t} | {stats['beta']:+.4f} | {stats['se']:.4f} "
                f"| {stats['z']:+.2f} | {_fmt_p(stats['p'])} | {or_str} |"
            )
        lines.append("")

    _print_model("M_main: is_accurate ~ authenticity", s["models"]["M_main"],
                 ["intercept", "authenticity_centered"])
    _print_model("M_with_aq: is_accurate ~ authenticity + AQ", s["models"]["M_with_aq"],
                 ["intercept", "authenticity_centered", "aq_total_centered"])
    _print_model("M_interaction: is_accurate ~ authenticity × AQ",
                 s["models"]["M_interaction"],
                 ["intercept", "authenticity_centered", "aq_total_centered", "aq_x_auth"])

    p_auth = s["models"]["M_main"]["terms"]["authenticity_centered"]["p"]
    or_auth = s["models"]["M_main"]["terms"]["authenticity_centered"]["or_per_unit"]
    p_aq = s["models"]["M_with_aq"]["terms"]["aq_total_centered"]["p"]
    p_int = s["models"]["M_interaction"]["terms"]["aq_x_auth"]["p"]
    or_int = s["models"]["M_interaction"]["terms"]["aq_x_auth"]["or_per_unit"]

    lines += [
        "## Headline",
        "",
        f"- **Authenticity main effect:** p = {_fmt_p(p_auth)} "
        f"(OR = {or_auth:.4f} per +1 authenticity unit). "
        f"{'Validates the rating paradigm.' if p_auth < 0.05 else 'Authenticity does NOT robustly predict accuracy in this sample.'}",
        f"- **AQ effect (controlling for authenticity):** p = {_fmt_p(p_aq)}. "
        f"{'Significant residual AQ effect.' if p_aq < 0.05 else 'No residual AQ effect once authenticity is in the model.'}",
        f"- **AQ × authenticity interaction:** p = {_fmt_p(p_int)} "
        f"(OR per joint +1 unit = {or_int:.4f}). "
        f"{'AQ moderates the authenticity-accuracy link.' if p_int < 0.05 else 'AQ does not moderate the authenticity-accuracy link.'}",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
