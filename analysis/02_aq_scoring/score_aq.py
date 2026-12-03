"""
02_aq_scoring/score_aq.py
==========================

Purpose
-------
Transparent re-implementation of AQ-50 scoring (Baron-Cohen et al. 2001),
plus the five 10-item subscales, plus three categorical group splits used
for sensitivity analyses downstream.

Inputs
------
- ../01_data_audit/output/clean_sample.csv     (canonical N=112 pids)
- data/aq/aq_questionnaire_new.csv             (q1..q50 raw responses)

Outputs
-------
- output/aq_scores.csv                         one row per pid with:
    participant_id, aq_total, aq_social, aq_attn_switch, aq_attn_detail,
    aq_communication, aq_imagination,
    aq_group_26, aq_group_32, aq_group_median
- output/aq_per_item.csv                       one row per (pid, q_id) with
                                               the binary score (0/1) — for audit
- output/aq_summary.json                       distribution stats
- output/aq_scoring_report.md                  human-readable summary

One-line interpretation
-----------------------
We compute one continuous AQ total + 5 subscale totals per participant, plus
three categorical splits (Baron-Cohen 32+ original cutoff; Woodbury-Smith 26+
clinical cutoff; median split). Continuous AQ is primary; categorical splits
are reported as sensitivity analyses to avoid cutoff-shopping.

Scoring rule (Baron-Cohen et al. 2001)
--------------------------------------
Each of 50 items has a "scoring direction":
  - Positively-scored item (24 items): "Slightly Agree" or "Definitely Agree"
    scores 1; everything else scores 0.
  - Negatively-scored item (26 items): "Slightly Disagree" or "Definitely
    Disagree" scores 1; everything else scores 0.
The total is the sum across 50 items (range 0–50).

Subscales (10 items each, range 0–10)
-------------------------------------
Social Skill          : q1, q11, q13, q15, q22, q36, q44, q45, q47, q48
Attention Switching   : q2, q4, q10, q16, q25, q32, q34, q37, q43, q46
Attention to Detail   : q5, q6, q9, q12, q19, q23, q28, q29, q30, q49
Communication         : q7, q17, q18, q26, q27, q31, q33, q35, q38, q39
Imagination           : q3, q8, q14, q20, q21, q24, q40, q41, q42, q50
(Source: Baron-Cohen et al. 2001, Table 1.)

Cutoffs
-------
- aq_group_26: Low if aq_total < 26 else High  (Woodbury-Smith et al. 2005)
- aq_group_32: Low if aq_total < 32 else High  (Baron-Cohen et al. 2001 original
  screening cutoff). NOTE: with our sample max likely <40, the High group is
  expected to be very small (<6); reported only as a sensitivity check.
- aq_group_median: Low if aq_total <= sample median else High. Median split
  is a known imperfect choice but useful here because the distribution is
  skewed in this sample. Reported as a third sensitivity comparison.

Usage
-----
    .venv/bin/python analysis/02_aq_scoring/score_aq.py

Reproducibility
---------------
Fully deterministic; no RNG used.

References
----------
Baron-Cohen, S., Wheelwright, S., Skinner, R., Martin, J., & Clubley, E.
  (2001). The Autism-Spectrum Quotient (AQ): Evidence from Asperger
  Syndrome/High-Functioning Autism, Males and Females, Scientists and
  Mathematicians. JADD, 31(1), 5-17.
Woodbury-Smith, M. R., Robinson, J., Wheelwright, S., & Baron-Cohen, S.
  (2005). Screening adults for Asperger Syndrome using the AQ: a preliminary
  study of its diagnostic validity. JADD, 35(3), 331-335.
"""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

# ---- Paths ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_SAMPLE_CSV = REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
AQ_CSV = DATA_DIR / "aq" / "aq_questionnaire_new.csv"

# ---- Scoring keys (Baron-Cohen 2001) ---------------------------------------
POSITIVE_ITEMS = {
    2, 4, 5, 6, 7, 9, 12, 13, 16, 18, 19, 20, 21, 22, 23, 26, 33, 35, 39, 41,
    42, 43, 45, 46,
}  # 24 items: agreement -> 1
NEGATIVE_ITEMS = {
    1, 3, 8, 10, 11, 14, 15, 17, 24, 25, 27, 28, 29, 30, 31, 32, 34, 36, 37,
    38, 40, 44, 47, 48, 49, 50,
}  # 26 items: disagreement -> 1
assert len(POSITIVE_ITEMS) == 24
assert len(NEGATIVE_ITEMS) == 26
assert POSITIVE_ITEMS.isdisjoint(NEGATIVE_ITEMS)
assert POSITIVE_ITEMS | NEGATIVE_ITEMS == set(range(1, 51))

AGREE_RESPONSES = {"Slightly Agree", "Definitely Agree"}
DISAGREE_RESPONSES = {"Slightly Disagree", "Definitely Disagree"}

# ---- Subscales (Baron-Cohen 2001, Table 1) ---------------------------------
SUBSCALES = {
    "aq_social":          [1, 11, 13, 15, 22, 36, 44, 45, 47, 48],
    "aq_attn_switch":     [2, 4, 10, 16, 25, 32, 34, 37, 43, 46],
    "aq_attn_detail":     [5, 6, 9, 12, 19, 23, 28, 29, 30, 49],
    "aq_communication":   [7, 17, 18, 26, 27, 31, 33, 35, 38, 39],
    "aq_imagination":     [3, 8, 14, 20, 21, 24, 40, 41, 42, 50],
}
# Sanity check: every q1..q50 belongs to exactly one subscale
all_subscale_items = [q for items in SUBSCALES.values() for q in items]
assert sorted(all_subscale_items) == list(range(1, 51)), \
    "Subscale assignment must cover all 50 items exactly once"


def score_item(response: str, q_id: int) -> int:
    """Score a single AQ response per Baron-Cohen 2001."""
    if q_id in POSITIVE_ITEMS:
        return 1 if response in AGREE_RESPONSES else 0
    elif q_id in NEGATIVE_ITEMS:
        return 1 if response in DISAGREE_RESPONSES else 0
    raise ValueError(f"q{q_id} not in scoring key")


def main() -> dict:
    # 1. Load canonical sample and AQ data ----------------------------------
    canonical = pd.read_csv(CLEAN_SAMPLE_CSV)["participant_id"].tolist()
    aq = pd.read_csv(AQ_CSV)
    aq = aq[aq["participant_id"].isin(canonical)].copy()
    assert len(aq) == len(canonical), \
        f"AQ rows ({len(aq)}) != canonical pids ({len(canonical)})"

    # 2. Score every item ----------------------------------------------------
    per_item_rows = []
    for _, row in aq.iterrows():
        for q_id in range(1, 51):
            per_item_rows.append({
                "participant_id": int(row["participant_id"]),
                "q_id": q_id,
                "response": row[f"q{q_id}"],
                "score": score_item(row[f"q{q_id}"], q_id),
                "direction": "positive" if q_id in POSITIVE_ITEMS else "negative",
            })
    per_item = pd.DataFrame(per_item_rows)

    # 3. Aggregate to per-participant total and subscales -------------------
    pivot = per_item.pivot(
        index="participant_id", columns="q_id", values="score"
    )
    out = pd.DataFrame(index=pivot.index)
    out["aq_total"] = pivot.sum(axis=1)
    for name, items in SUBSCALES.items():
        out[name] = pivot[items].sum(axis=1)

    # 4. Categorical group splits -------------------------------------------
    out["aq_group_26"] = out["aq_total"].apply(
        lambda x: "High" if x >= 26 else "Low"
    )
    out["aq_group_32"] = out["aq_total"].apply(
        lambda x: "High" if x >= 32 else "Low"
    )
    median_aq = out["aq_total"].median()
    out["aq_group_median"] = out["aq_total"].apply(
        lambda x: "High" if x > median_aq else "Low"
    )

    out = out.reset_index().sort_values("participant_id")

    # 5. Distribution summary -----------------------------------------------
    summary = {
        "n": len(out),
        "aq_total": _describe(out["aq_total"]),
        "subscales": {
            name: _describe(out[name]) for name in SUBSCALES
        },
        "group_splits": {
            "cutoff_26_woodbury_smith": _value_counts(out["aq_group_26"]),
            "cutoff_32_baron_cohen":    _value_counts(out["aq_group_32"]),
            "median_split":             _value_counts(out["aq_group_median"]),
        },
        "median_aq": float(median_aq),
    }

    # 6. Cross-check against legacy file (informational) --------------------
    legacy_path = REPO_ROOT / "participant_aq_scores.csv"
    if legacy_path.exists():
        legacy = pd.read_csv(legacy_path)
        merged = out.merge(
            legacy[["participant_id", "aq_score"]],
            on="participant_id", how="inner",
        )
        diffs = (merged["aq_total"] != merged["aq_score"]).sum()
        summary["legacy_cross_check"] = {
            "legacy_file": str(legacy_path.relative_to(REPO_ROOT)),
            "n_pids_in_both": len(merged),
            "n_disagreements": int(diffs),
        }
    else:
        summary["legacy_cross_check"] = None

    # 7. Write outputs -------------------------------------------------------
    out.to_csv(OUT_DIR / "aq_scores.csv", index=False)
    per_item.to_csv(OUT_DIR / "aq_per_item.csv", index=False)
    (OUT_DIR / "aq_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "aq_scoring_report.md").write_text(_render_markdown(summary))

    print(f"✅ Scored AQ for N = {summary['n']}")
    print(f"   Mean total = {summary['aq_total']['mean']:.2f} "
          f"(SD {summary['aq_total']['sd']:.2f}, "
          f"range {summary['aq_total']['min']:.0f}–{summary['aq_total']['max']:.0f})")
    print(f"   Cutoff 26: {summary['group_splits']['cutoff_26_woodbury_smith']}")
    print(f"   Cutoff 32: {summary['group_splits']['cutoff_32_baron_cohen']}")
    print(f"   Median split (median = {median_aq:.1f}): "
          f"{summary['group_splits']['median_split']}")
    if summary["legacy_cross_check"]:
        lc = summary["legacy_cross_check"]
        msg = (f"   Legacy cross-check: {lc['n_disagreements']} disagreements "
               f"out of {lc['n_pids_in_both']} pids")
        print(msg)
    return summary


def _describe(s: pd.Series) -> dict:
    return {
        "n":   int(s.notna().sum()),
        "mean": float(s.mean()),
        "sd":   float(s.std()),
        "min":  float(s.min()),
        "p25":  float(s.quantile(0.25)),
        "median": float(s.median()),
        "p75":  float(s.quantile(0.75)),
        "max":  float(s.max()),
    }


def _value_counts(s: pd.Series) -> dict:
    vc = s.value_counts().to_dict()
    return {str(k): int(v) for k, v in vc.items()}


def _render_markdown(s: dict) -> str:
    lines = [
        "# AQ-50 Scoring Report",
        "",
        "_Auto-generated by `analysis/02_aq_scoring/score_aq.py`._",
        "",
        f"**N = {s['n']}** participants from the canonical sample.",
        "",
        "## Total AQ score (range 0–50)",
        "",
        "| stat | value |",
        "|---|---|",
    ]
    for k, v in s["aq_total"].items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.3f} |")
        else:
            lines.append(f"| {k} | {v} |")

    lines += ["", "## Subscale scores (range 0–10 each)", "",
              "| subscale | mean (SD) | median | range |", "|---|---|---|---|"]
    for name, stats in s["subscales"].items():
        lines.append(
            f"| {name} | {stats['mean']:.2f} ({stats['sd']:.2f}) | "
            f"{stats['median']:.1f} | {stats['min']:.0f}–{stats['max']:.0f} |"
        )

    lines += ["", "## Group splits (sensitivity analyses)", ""]
    for label, counts in s["group_splits"].items():
        lines.append(f"### `{label}`")
        for grp, n in counts.items():
            lines.append(f"- {grp}: {n}")
        lines.append("")

    if s.get("legacy_cross_check"):
        lc = s["legacy_cross_check"]
        lines += [
            "## Cross-check vs legacy file",
            "",
            f"- Legacy file: `{lc['legacy_file']}`",
            f"- Pids in both: {lc['n_pids_in_both']}",
            f"- Disagreements (legacy_aq_score != aq_total): "
            f"**{lc['n_disagreements']}**",
            "",
        ]
        if lc["n_disagreements"] == 0:
            lines.append("✅ Our re-scoring matches the legacy values exactly.")
        else:
            lines.append("⚠️ Disagreements present — investigate before relying.")
        lines.append("")

    lines += [
        "## Decision: continuous as primary, categorical splits as sensitivity",
        "",
        "Downstream analyses use the continuous `aq_total` (and where appropriate",
        "the five continuous subscales) as primary predictors. The three",
        "categorical splits are reported as sensitivity checks to demonstrate that",
        "any group-level pattern is robust to cutoff choice and not the result of",
        "cutoff-shopping.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
