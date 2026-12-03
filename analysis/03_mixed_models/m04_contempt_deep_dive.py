"""
03_mixed_models/m04_contempt_deep_dive.py
==========================================

Purpose
-------
Drill into the only AQ × emotion-intensity finding that survived BH-FDR
correction in m01: contempt. We want to know:

  1. Is the contempt × AQ × target interaction robust to AQ operationalisation?
     (continuous, cutoff-26 split, cutoff-32 split, median split)
  2. Is it robust to including stimulus as a fixed effect (the 4 contempt
     stimuli could differ in their AQ sensitivity)?
  3. Which AQ subscale (Social, Attention Switching, Attention to Detail,
     Communication, Imagination) drives the effect?
  4. What does the per-stimulus pattern look like?

Inputs
------
- ../01_data_audit/output/clean_sample.csv
- ../02_aq_scoring/output/aq_scores.csv     (total + 5 subscales + 3 splits)
- data/responses_final.csv

Outputs
-------
- output/m04_contempt_results.csv     long-format results across all sensitivity checks
- output/m04_contempt_per_stimulus.csv per-stimulus mean contempt rating × AQ group
- output/m04_summary.json
- output/m04_report.md

One-line interpretation
-----------------------
Tells us whether the contempt finding is a real, robust signal or a fragile
artefact of one specific AQ cutoff or one stimulus.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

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
TARGET_EMOTION = "contempt"


def load_data() -> pd.DataFrame:
    canonical = pd.read_csv(CLEAN_SAMPLE_CSV)["participant_id"].tolist()
    aq = pd.read_csv(AQ_SCORES_CSV)
    r = pd.read_csv(RESPONSES_CSV)
    r = r[r["participant_id"].isin(canonical)].copy()
    r["target_emotion"] = r["image_pathname"].str.strip("/").str.split("/").str[1]

    r = r.merge(aq, on="participant_id", how="inner")
    # Mean-center continuous AQ + each subscale
    r["aq_total_centered"] = r["aq_total"] - r["aq_total"].mean()
    for sub in ["aq_social", "aq_attn_switch", "aq_attn_detail",
                "aq_communication", "aq_imagination"]:
        r[f"{sub}_centered"] = r[sub] - r[sub].mean()
    r["target_is_contempt"] = (r["target_emotion"] == TARGET_EMOTION).astype(int)
    return r


def fit_lmm_with_aq(df: pd.DataFrame, aq_col: str, label: str) -> dict:
    """LMM: contempt ~ aq_col * target_is_contempt + (1|pid)."""
    formula = f"contempt ~ {aq_col} * target_is_contempt"
    try:
        fit = smf.mixedlm(formula, df, groups=df["participant_id"]).fit(
            method=["lbfgs"], reml=True
        )
        return {
            "spec": label,
            "aq_predictor": aq_col,
            "beta_aq_off_target": float(fit.params[aq_col]),
            "p_aq_off_target": float(fit.pvalues[aq_col]),
            "beta_target": float(fit.params["target_is_contempt"]),
            "p_target": float(fit.pvalues["target_is_contempt"]),
            "beta_aq_x_target": float(fit.params[f"{aq_col}:target_is_contempt"]),
            "p_aq_x_target": float(fit.pvalues[f"{aq_col}:target_is_contempt"]),
            "n_trials": len(df),
            "converged": bool(fit.converged),
        }
    except Exception as e:
        return {"spec": label, "aq_predictor": aq_col, "error": str(e),
                "converged": False}


def fit_lmm_categorical_aq(df: pd.DataFrame, group_col: str, label: str) -> dict:
    """LMM: contempt ~ C(aq_group) * target_is_contempt + (1|pid).
    Treats Low as the reference category, so beta is the High-vs-Low contrast.
    """
    work = df.copy()
    work[group_col] = pd.Categorical(work[group_col], categories=["Low", "High"])
    formula = f"contempt ~ C({group_col}) * target_is_contempt"
    try:
        fit = smf.mixedlm(formula, work, groups=work["participant_id"]).fit(
            method=["lbfgs"], reml=True
        )
        # the dummy coefficient is named "C(<col>)[T.High]"
        high_main = f"C({group_col})[T.High]"
        high_inter = f"C({group_col})[T.High]:target_is_contempt"
        return {
            "spec": label,
            "aq_predictor": group_col,
            "beta_aq_off_target": float(fit.params.get(high_main, np.nan)),
            "p_aq_off_target": float(fit.pvalues.get(high_main, np.nan)),
            "beta_target": float(fit.params["target_is_contempt"]),
            "p_target": float(fit.pvalues["target_is_contempt"]),
            "beta_aq_x_target": float(fit.params.get(high_inter, np.nan)),
            "p_aq_x_target": float(fit.pvalues.get(high_inter, np.nan)),
            "n_trials": len(work),
            "converged": bool(fit.converged),
        }
    except Exception as e:
        return {"spec": label, "aq_predictor": group_col, "error": str(e),
                "converged": False}


def fit_lmm_with_stimulus(df: pd.DataFrame) -> dict:
    """Continuous-AQ model with stimulus identity as a fixed effect.
    Treats the 52 image_pathnames as a fixed factor — costs 51 df but tests
    whether the AQ × target effect survives stimulus-level variance."""
    work = df.copy()
    formula = (
        "contempt ~ aq_total_centered * target_is_contempt + C(image_pathname)"
    )
    try:
        fit = smf.mixedlm(formula, work, groups=work["participant_id"]).fit(
            method=["lbfgs"], reml=True
        )
        return {
            "spec": "continuous + stimulus_FE",
            "aq_predictor": "aq_total_centered",
            "beta_aq_off_target": float(fit.params["aq_total_centered"]),
            "p_aq_off_target": float(fit.pvalues["aq_total_centered"]),
            # target_is_contempt is collinear with stimulus identity (every
            # contempt stimulus IS a target_is_contempt trial), so it gets
            # dropped or reported as nan. We focus on the interaction.
            "beta_aq_x_target": float(
                fit.params.get("aq_total_centered:target_is_contempt", np.nan)
            ),
            "p_aq_x_target": float(
                fit.pvalues.get("aq_total_centered:target_is_contempt", np.nan)
            ),
            "n_trials": len(work),
            "converged": bool(fit.converged),
        }
    except Exception as e:
        return {"spec": "continuous + stimulus_FE", "error": str(e),
                "converged": False}


def per_stimulus_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Mean contempt rating per stimulus × AQ group (cutoff-26 split)."""
    contempt_trials = df[df["target_is_contempt"] == 1].copy()
    grouped = (
        contempt_trials.groupby(["image_pathname", "aq_group_26"])["contempt"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .pivot(index="image_pathname", columns="aq_group_26",
               values=["mean", "std", "count"])
    )
    grouped.columns = ["_".join(c) for c in grouped.columns]
    return grouped.reset_index()


def main() -> dict:
    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")

    # --- Suite of sensitivity models ---------------------------------------
    results = []

    # Continuous AQ (the m01 model, restated)
    results.append(fit_lmm_with_aq(df, "aq_total_centered",
                                   "continuous AQ (primary)"))

    # Each subscale
    for sub in ["aq_social", "aq_attn_switch", "aq_attn_detail",
                "aq_communication", "aq_imagination"]:
        results.append(fit_lmm_with_aq(df, f"{sub}_centered",
                                       f"continuous {sub}"))

    # Three categorical splits
    results.append(fit_lmm_categorical_aq(df, "aq_group_26",
                                          "cutoff 26 (Woodbury-Smith)"))
    results.append(fit_lmm_categorical_aq(df, "aq_group_32",
                                          "cutoff 32 (Baron-Cohen)"))
    results.append(fit_lmm_categorical_aq(df, "aq_group_median",
                                          "median split"))

    # Stimulus fixed-effect sensitivity
    results.append(fit_lmm_with_stimulus(df))

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT_DIR / "m04_contempt_results.csv", index=False)

    # --- Per-stimulus breakdown -------------------------------------------
    per_stim = per_stimulus_breakdown(df)
    per_stim.to_csv(OUT_DIR / "m04_contempt_per_stimulus.csv", index=False)

    summary = {
        "n_trials": len(df),
        "n_pids": int(df["participant_id"].nunique()),
        "n_contempt_trials": int(df["target_is_contempt"].sum()),
        "results": results_df.to_dict(orient="records"),
        "per_stimulus": per_stim.to_dict(orient="records"),
    }
    (OUT_DIR / "m04_summary.json").write_text(
        json.dumps(_clean_nans(summary), indent=2, default=_json_default,
                   allow_nan=False)
    )
    (OUT_DIR / "m04_report.md").write_text(_render_markdown(summary))

    print(f"✅ m04 contempt deep-dive: {len(results)} sensitivity models fitted")
    return summary


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        v = o.item()
        return None if (isinstance(v, float) and np.isnan(v)) else v
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return str(o)


def _clean_nans(obj):
    """Recursively replace numpy/float NaN with None for valid JSON."""
    if isinstance(obj, dict):
        return {k: _clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nans(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (np.floating,)):
        v = obj.item()
        return None if np.isnan(v) else v
    return obj


def _fmt_p(p):
    if p is None or pd.isna(p):
        return "—"
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def _star(p):
    return "**" if (p is not None and not pd.isna(p) and p < 0.05) else ""


def _render_markdown(s: dict) -> str:
    lines = [
        "# M04 — Contempt deep-dive",
        "",
        "_Auto-generated by `analysis/03_mixed_models/m04_contempt_deep_dive.py`._",
        "",
        f"**N = {s['n_pids']} participants × {s['n_trials']} trials "
        f"({s['n_contempt_trials']} contempt-target trials).**",
        "",
        "Drill-down on the only AQ × emotion finding that survived FDR in m01.",
        "Each row below is a separate model; we want to see whether the AQ ×",
        "target interaction is consistent across operationalisations.",
        "",
        "## Sensitivity table",
        "",
        "| Spec | β AQ × target | p (interaction) | converged |",
        "|---|---:|---:|:---:|",
    ]
    for r in s["results"]:
        if "error" in r:
            lines.append(f"| {r['spec']} | ERROR: {r['error'][:50]} | — | ❌ |")
            continue
        b = r.get("beta_aq_x_target", np.nan)
        p = r.get("p_aq_x_target", np.nan)
        st = _star(p)
        b_str = f"{b:+.4f}" if not (b is None or pd.isna(b)) else "—"
        lines.append(
            f"| {st}{r['spec']}{st} | {b_str} | {_fmt_p(p)} | "
            f"{'✅' if r.get('converged') else '❌'} |"
        )

    lines += [
        "",
        "### How to read",
        "",
        "- For continuous-AQ rows, β is the change in contempt rating per +1 AQ point",
        "  on contempt-target trials, ABOVE AND BEYOND the AQ effect on non-target trials.",
        "- For categorical-split rows, β is the High–Low difference in the contempt-rating",
        "  boost on contempt-target trials.",
        "- A consistent positive β across rows = robust effect; sign flips or large",
        "  variation = fragile effect.",
        "",
        "## Per-stimulus breakdown",
        "",
        "Mean contempt rating on each of the 4 contempt-target stimuli, split by",
        "the cutoff-26 AQ group.",
        "",
        "| Stimulus | Low AQ (n) | Low M (SD) | High AQ (n) | High M (SD) | Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in s["per_stimulus"]:
        nl = row.get("count_Low", 0)
        nh = row.get("count_High", 0)
        ml = row.get("mean_Low", np.nan)
        sl = row.get("std_Low", np.nan)
        mh = row.get("mean_High", np.nan)
        sh = row.get("std_High", np.nan)
        delta = (mh - ml) if (not pd.isna(ml) and not pd.isna(mh)) else np.nan
        delta_str = f"{delta:+.2f}" if not pd.isna(delta) else "—"
        lines.append(
            f"| `{row['image_pathname']}` | {int(nl) if not pd.isna(nl) else 0} | "
            f"{ml:.2f} ({sl:.2f}) | {int(nh) if not pd.isna(nh) else 0} | "
            f"{mh:.2f} ({sh:.2f}) | {delta_str} |"
        )

    lines += [
        "",
        "## Interpretation guide",
        "",
        "- **Robust finding**: continuous AQ + ≥2 of {cutoff-26, cutoff-32, median} ",
        "  agree in sign and significance.",
        "- **Subscale isolation**: if one of the 5 subscales is significant and the",
        "  others aren't, the effect is driven by that facet — interpret accordingly.",
        "- **Stimulus-fixed-effect sensitivity**: if the continuous-AQ effect survives",
        "  controlling for stimulus identity, the effect is not a single-image artefact.",
        "- **Per-stimulus table**: large Δ on 1 of 4 stimuli but tiny on the others = ",
        "  fragile; consistent Δ across all 4 = robust.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
