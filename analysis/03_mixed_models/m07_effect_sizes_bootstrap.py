"""
03_mixed_models/m07_effect_sizes_bootstrap.py
==============================================

Purpose
-------
Augment the m02 / m03 / m04 headline analyses with two reviewer-defensible
add-ons that the manuscript needs:

  (a) Effect-size measures appropriate to each model family:
      - Logistic models (m02 overall, m03 main): McFadden's pseudo-R²,
        Tjur's coefficient of discrimination
      - Linear mixed models (m04 contempt headline): marginal R² for the
        focal AQ × target interaction (variance attributable to the fixed
        effect of interest)

  (b) Participant-cluster bootstrap 95% confidence intervals on the focal
      coefficient. Resamples 112 participants with replacement, refits the
      same model, captures the focal beta. Logistic CIs use 1,000 iterations;
      LMM CIs use 200 (mixed-model fits are ~3 s each).

Inputs
------
- ../01_data_audit/output/clean_sample.csv
- ../02_aq_scoring/output/aq_scores.csv
- data/responses_final.csv

Outputs
-------
- output/m07_effect_sizes.json   keyed by analysis name
- output/m07_report.md           human-readable summary

Reproducibility
---------------
Seeds drawn from `analysis/reproducibility/seeds.json`.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.simplefilter("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_SAMPLE_CSV = REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
AQ_SCORES_CSV = REPO_ROOT / "analysis" / "02_aq_scoring" / "output" / "aq_scores.csv"
RESPONSES_CSV = REPO_ROOT / "data" / "responses_final.csv"
SEEDS_JSON = REPO_ROOT / "analysis" / "reproducibility" / "seeds.json"

EMOTION_COLS = [
    "amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
    "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise",
]

N_BOOT_LOGISTIC = 1000   # ~30 s total for both logistic analyses
N_BOOT_LMM      = 200    # ~10 min total for the LMM contempt analysis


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
    r["accurate"] = (
        (r["target_rating"] == r["max_rating"]) & (r["max_rating"] > 0)
    ).astype(int)
    r = r.merge(aq, on="participant_id", how="inner")
    r["aq_total_centered"] = r["aq_total"] - r["aq_total"].mean()
    r["aq_social_centered"] = r["aq_social"] - r["aq_social"].mean()
    r["authenticity_centered"] = r["authenticity"] - r["authenticity"].mean()
    r["target_is_contempt"] = (r["target_emotion"] == "contempt").astype(int)
    return r


# ---------- effect-size helpers ----------------------------------------------

def mcfadden_r2(loglik_full: float, loglik_null: float) -> float:
    """McFadden's pseudo-R² for logistic models."""
    if loglik_null == 0:
        return float("nan")
    return 1.0 - (loglik_full / loglik_null)


def tjur_d(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tjur's coefficient of discrimination: P(y_pred|y=1) − P(y_pred|y=0)."""
    return float(y_pred[y_true == 1].mean() - y_pred[y_true == 0].mean())


# ---------- bootstrap helpers ------------------------------------------------

def participant_bootstrap_logistic(
    df: pd.DataFrame, X_cols: list[str], y_col: str, focal: str,
    n_boot: int, rng: np.random.Generator,
) -> dict:
    """Resample participants with replacement; refit logistic; capture focal β."""
    pids = df["participant_id"].unique()
    n_pids = len(pids)
    estimates = np.empty(n_boot)
    for b in range(n_boot):
        sample_pids = rng.choice(pids, size=n_pids, replace=True)
        # Build the resampled dataframe by concatenating per-pid blocks
        blocks = [df[df["participant_id"] == p] for p in sample_pids]
        boot_df = pd.concat(blocks, ignore_index=True)
        try:
            X = sm.add_constant(boot_df[X_cols].values)
            y = boot_df[y_col].values
            fit = sm.Logit(y, X).fit(disp=False, method="bfgs")
            focal_idx = ["intercept"] + X_cols
            estimates[b] = fit.params[focal_idx.index(focal)]
        except Exception:
            estimates[b] = np.nan

    valid = estimates[~np.isnan(estimates)]
    return {
        "n_boot": int(n_boot),
        "n_valid": int(len(valid)),
        "ci_lo_2.5":  float(np.percentile(valid, 2.5)),
        "ci_hi_97.5": float(np.percentile(valid, 97.5)),
        "median":     float(np.median(valid)),
        "mean":       float(np.mean(valid)),
        "sd":         float(np.std(valid, ddof=1)),
    }


def participant_bootstrap_lmm_focal(
    df: pd.DataFrame, formula: str, focal_term: str,
    n_boot: int, rng: np.random.Generator,
) -> dict:
    """Resample participants with replacement; refit MixedLM; capture focal β."""
    pids = df["participant_id"].unique()
    n_pids = len(pids)
    estimates = np.empty(n_boot)
    for b in range(n_boot):
        sample_pids = rng.choice(pids, size=n_pids, replace=True)
        # MixedLM needs unique groups, so re-label resampled pids
        blocks = []
        for new_pid, p in enumerate(sample_pids):
            block = df[df["participant_id"] == p].copy()
            block["_boot_pid"] = new_pid
            blocks.append(block)
        boot_df = pd.concat(blocks, ignore_index=True)
        try:
            fit = smf.mixedlm(formula, boot_df, groups=boot_df["_boot_pid"]).fit(
                method=["lbfgs"], reml=True
            )
            estimates[b] = float(fit.params[focal_term])
        except Exception:
            estimates[b] = np.nan
        if (b + 1) % 50 == 0:
            print(f"    LMM bootstrap iteration {b + 1}/{n_boot}")

    valid = estimates[~np.isnan(estimates)]
    return {
        "n_boot": int(n_boot),
        "n_valid": int(len(valid)),
        "ci_lo_2.5":  float(np.percentile(valid, 2.5)),
        "ci_hi_97.5": float(np.percentile(valid, 97.5)),
        "median":     float(np.median(valid)),
        "mean":       float(np.mean(valid)),
        "sd":         float(np.std(valid, ddof=1)),
    }


# ---------- main analyses ----------------------------------------------------

def m02_overall_extras(df: pd.DataFrame, rng) -> dict:
    """Overall accuracy ~ AQ. Effect sizes + bootstrap."""
    X = sm.add_constant(df["aq_total_centered"].values)
    y = df["accurate"].values
    fit_full = sm.Logit(y, X).fit(disp=False, method="bfgs")

    X0 = np.ones((len(y), 1))
    fit_null = sm.Logit(y, X0).fit(disp=False, method="bfgs")

    y_pred = fit_full.predict(X)
    r2 = mcfadden_r2(fit_full.llf, fit_null.llf)
    td = tjur_d(y, y_pred)

    boot = participant_bootstrap_logistic(
        df, ["aq_total_centered"], "accurate", "aq_total_centered",
        N_BOOT_LOGISTIC, rng,
    )
    return {
        "model": "accuracy ~ AQ_total (logistic)",
        "focal": "aq_total_centered",
        "beta": float(fit_full.params[1]),
        "se":   float(fit_full.bse[1]),
        "p":    float(fit_full.pvalues[1]),
        "mcfadden_r2": r2,
        "tjur_d": td,
        "bootstrap_95ci": boot,
    }


def m03_authenticity_extras(df: pd.DataFrame, rng) -> dict:
    """Accuracy ~ authenticity. Effect sizes + bootstrap."""
    X = sm.add_constant(df["authenticity_centered"].values)
    y = df["accurate"].values
    fit_full = sm.Logit(y, X).fit(disp=False, method="bfgs")
    fit_null = sm.Logit(y, np.ones((len(y), 1))).fit(disp=False, method="bfgs")

    y_pred = fit_full.predict(X)
    r2 = mcfadden_r2(fit_full.llf, fit_null.llf)
    td = tjur_d(y, y_pred)

    boot = participant_bootstrap_logistic(
        df, ["authenticity_centered"], "accurate", "authenticity_centered",
        N_BOOT_LOGISTIC, rng,
    )
    beta = float(fit_full.params[1])
    return {
        "model": "accuracy ~ authenticity (logistic)",
        "focal": "authenticity_centered",
        "beta": beta,
        "se":   float(fit_full.bse[1]),
        "p":    float(fit_full.pvalues[1]),
        "or_per_unit": float(np.exp(beta)),
        "or_per_10units": float(np.exp(beta * 10)),
        "mcfadden_r2": r2,
        "tjur_d": td,
        "bootstrap_95ci_beta": boot,
        "bootstrap_95ci_or_per_10": {
            "ci_lo": float(np.exp(boot["ci_lo_2.5"] * 10)),
            "ci_hi": float(np.exp(boot["ci_hi_97.5"] * 10)),
        },
    }


def m04_contempt_extras(df: pd.DataFrame, rng) -> dict:
    """Contempt ~ AQ_social × target_is_contempt + (1|pid). Marginal R² + bootstrap."""
    formula = "contempt ~ aq_social_centered * target_is_contempt"
    fit = smf.mixedlm(formula, df, groups=df["participant_id"]).fit(
        method=["lbfgs"], reml=True
    )
    focal_term = "aq_social_centered:target_is_contempt"
    beta = float(fit.params[focal_term])
    se = float(fit.bse[focal_term])
    p = float(fit.pvalues[focal_term])

    # Marginal R² approximation (variance attributable to fixed effects only)
    # (fittedvalues not needed; fixed-effect predictions are computed directly below)
    # statsmodels MixedLM fittedvalues includes random effects; back out by
    # computing X @ beta directly
    X_design = fit.model.exog
    fe_pred = X_design @ fit.fe_params
    var_fe = float(np.var(fe_pred))
    var_re = float(fit.cov_re.iloc[0, 0]) if fit.cov_re is not None else 0.0
    var_resid = float(fit.scale)
    marginal_r2 = var_fe / (var_fe + var_re + var_resid)

    # Variance attributable to the focal interaction term alone
    coef_idx = list(fit.fe_params.index).index(focal_term)
    var_focal = float(np.var(X_design[:, coef_idx] * fit.fe_params[focal_term]))
    focal_r2 = var_focal / (var_fe + var_re + var_resid)

    print(f"  Bootstrapping LMM contempt × AQ-social × target ({N_BOOT_LMM} iter)...")
    boot = participant_bootstrap_lmm_focal(
        df, formula, focal_term, N_BOOT_LMM, rng,
    )

    return {
        "model": "contempt ~ AQ_social × target (LMM)",
        "focal": focal_term,
        "beta": beta,
        "se":   se,
        "p":    p,
        "marginal_r2_full_model": marginal_r2,
        "focal_term_r2_share": focal_r2,
        "var_components": {
            "fixed_effects": var_fe,
            "random_intercept_pid": var_re,
            "residual": var_resid,
        },
        "bootstrap_95ci_beta": boot,
    }


def main():
    seeds = json.loads(SEEDS_JSON.read_text())
    rng = np.random.default_rng(seeds["bootstrap_participant_ci"])

    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")

    print("Bootstrapping m02 (AQ → accuracy)...")
    m02 = m02_overall_extras(df, rng)
    print("Bootstrapping m03 (authenticity → accuracy)...")
    m03 = m03_authenticity_extras(df, rng)
    print("Computing m04 (contempt × AQ-social × target) extras...")
    m04 = m04_contempt_extras(df, rng)

    out = {
        "n_pids": int(df["participant_id"].nunique()),
        "n_trials": len(df),
        "m02_overall_accuracy": m02,
        "m03_authenticity_accuracy": m03,
        "m04_contempt_aq_social": m04,
    }
    (OUT_DIR / "m07_effect_sizes.json").write_text(json.dumps(out, indent=2))
    (OUT_DIR / "m07_report.md").write_text(_render(out))
    print("✅ m07 effect sizes + bootstrap CIs written")


def _render(out: dict) -> str:
    lines = [
        "# M07 — Effect sizes and bootstrap 95% CIs",
        "",
        f"N = {out['n_pids']} participants × {out['n_trials']} trials.",
        "",
    ]
    for key in ("m02_overall_accuracy", "m03_authenticity_accuracy",
                "m04_contempt_aq_social"):
        s = out[key]
        lines += [
            f"## {key}",
            "",
            f"- Model: `{s['model']}`",
            f"- Focal: `{s['focal']}`",
            f"- β = {s['beta']:+.5f}, SE = {s['se']:.5f}, p = {s['p']:.4e}",
        ]
        if "or_per_unit" in s:
            lines += [
                f"- OR per +1 = {s['or_per_unit']:.4f}",
                f"- OR per +10 = {s['or_per_10units']:.4f}",
            ]
        if "mcfadden_r2" in s:
            lines += [
                f"- McFadden pseudo-R² = {s['mcfadden_r2']:.5f}",
                f"- Tjur's D = {s['tjur_d']:.5f}",
            ]
        if "marginal_r2_full_model" in s:
            lines += [
                f"- Marginal R² (full model) = {s['marginal_r2_full_model']:.5f}",
                f"- Focal-term R² share = {s['focal_term_r2_share']:.5f}",
            ]
        boot = s.get("bootstrap_95ci") or s.get("bootstrap_95ci_beta")
        if boot:
            lines += [
                f"- Participant bootstrap 95% CI on β: "
                f"[{boot['ci_lo_2.5']:+.5f}, {boot['ci_hi_97.5']:+.5f}] "
                f"({boot['n_valid']}/{boot['n_boot']} valid iterations)",
            ]
        if "bootstrap_95ci_or_per_10" in s:
            o = s["bootstrap_95ci_or_per_10"]
            lines += [
                f"- Participant bootstrap 95% CI on OR per +10: "
                f"[{o['ci_lo']:.4f}, {o['ci_hi']:.4f}]",
            ]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
