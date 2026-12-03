"""
04_exploratory/m08_cluster_agreement.py
========================================

Purpose
-------
Address PI reviewer comment #27 on Manuscript_v1: "Would accuracy/agreement
increase if you combined ratings within the 4 clusters?"

We compute trial-level prompt-agreement under three definitions:

  (a) EMOTION-level (the existing definition, m02/m03):
      A trial is in agreement if the participant's top-rated category equals
      the AI-prompted target emotion.

  (b) CLUSTER-level (top-1 by emotion, then collapse to cluster):
      A trial is in agreement if the cluster of the participant's top-rated
      category equals the cluster of the AI-prompted target emotion.
      (Within-cluster confusions count as agreement.)

  (c) CLUSTER-level (top-1 by summed cluster rating):
      For each trial, sum the participant's ratings across the emotions in
      each cluster, then take the cluster with the highest summed rating.
      A trial is in agreement if that argmax cluster equals the cluster of
      the AI-prompted emotion. This captures the case where a participant
      spreads probability mass within a cluster without any single emotion
      being the top.

We report each rate with a participant-cluster bootstrap 95% CI (1,000 reps).

Cluster definitions match _style.py (m05c k=4):
  - self-conscious negative: embarrassment, sadness, shame
  - positive:                amusement, happiness, interest, pride
  - high-arousal / epistemic: awe, fear, surprise
  - hostile-rejection:       anger, contempt, disgust

Inputs
------
- ../01_data_audit/output/clean_sample.csv (canonical 112 participants)
- data/responses_final.csv

Outputs
-------
- output/m08_cluster_agreement.json
- output/m08_report.md
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(seed=20260526)
N_BOOT = 1000

EMOTIONS = [
    "amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
    "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise",
]
CLUSTERS = {
    "self-conscious negative":  ("embarrassment", "sadness", "shame"),
    "positive":                 ("amusement", "happiness", "interest", "pride"),
    "high-arousal / epistemic": ("awe", "fear", "surprise"),
    "hostile-rejection":        ("anger", "contempt", "disgust"),
}
EMO_TO_CLUSTER = {e: c for c, members in CLUSTERS.items() for e in members}


def load_data() -> pd.DataFrame:
    clean = pd.read_csv(REPO_ROOT / "analysis" / "01_data_audit"
                        / "output" / "clean_sample.csv")
    keep_pids = set(clean["participant_id"].astype(int).tolist())

    r = pd.read_csv(REPO_ROOT / "data" / "responses_final.csv")
    r = r[r["participant_id"].astype(int).isin(keep_pids)].copy()

    # Derive prompted-target emotion from image_pathname like "/images/contempt/3.png"
    r["target_emotion"] = r["image_pathname"].str.extract(r"/images/([a-z]+)/")[0]
    r = r[r["target_emotion"].isin(EMOTIONS)].copy()
    r["target_cluster"] = r["target_emotion"].map(EMO_TO_CLUSTER)
    return r.reset_index(drop=True)


def compute_agreement(r: pd.DataFrame) -> pd.DataFrame:
    """Add three agreement-flag columns to r."""
    ratings = r[EMOTIONS].to_numpy(dtype=float)

    # Top-1 emotion per trial (np.argmax returns first tie)
    top_idx = np.argmax(ratings, axis=1)
    top_emo = np.array(EMOTIONS)[top_idx]
    top_cluster = np.array([EMO_TO_CLUSTER[e] for e in top_emo])

    # Skip trials where the top rating is 0 (no slider moved) — undefined
    top_val = ratings[np.arange(len(ratings)), top_idx]
    valid = top_val > 0

    # Cluster-sum argmax
    cluster_sums = pd.DataFrame({
        c: ratings[:, [EMOTIONS.index(e) for e in members]].sum(axis=1)
        for c, members in CLUSTERS.items()
    })
    sum_argmax = cluster_sums.idxmax(axis=1).to_numpy()
    sum_max_val = cluster_sums.max(axis=1).to_numpy()
    valid_sum = sum_max_val > 0

    out = r.copy()
    out["valid_top"] = valid
    out["valid_sum"] = valid_sum
    out["agree_emotion"] = (top_emo == r["target_emotion"].to_numpy())
    out["agree_cluster_top"] = (top_cluster == r["target_cluster"].to_numpy())
    out["agree_cluster_sum"] = (sum_argmax == r["target_cluster"].to_numpy())
    return out


def participant_cluster_boot(
    df: pd.DataFrame, valid_col: str, agree_col: str, n_boot: int = N_BOOT
) -> tuple[float, float, float]:
    """Participant-cluster bootstrap: resample participants with replacement."""
    sub = df[df[valid_col]].copy()
    pids = sub["participant_id"].unique()
    rng = np.random.default_rng(seed=RNG.integers(0, 2**31 - 1))

    rates = np.empty(n_boot)
    by_pid = {p: sub[sub["participant_id"] == p][agree_col].to_numpy() for p in pids}
    for b in range(n_boot):
        sample_pids = rng.choice(pids, size=len(pids), replace=True)
        flags = np.concatenate([by_pid[p] for p in sample_pids])
        rates[b] = flags.mean()

    obs = sub[agree_col].mean()
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def main():
    r = load_data()
    flagged = compute_agreement(r)

    n_trials = len(flagged)
    n_pids = flagged["participant_id"].nunique()
    n_valid_top = int(flagged["valid_top"].sum())
    n_valid_sum = int(flagged["valid_sum"].sum())

    # The three agreement rates, with bootstrap CIs
    emo_obs, emo_lo, emo_hi = participant_cluster_boot(
        flagged, "valid_top", "agree_emotion")
    clu_top_obs, clu_top_lo, clu_top_hi = participant_cluster_boot(
        flagged, "valid_top", "agree_cluster_top")
    clu_sum_obs, clu_sum_lo, clu_sum_hi = participant_cluster_boot(
        flagged, "valid_sum", "agree_cluster_sum")

    # Per-cluster breakdown (cluster-top agreement among trials with that target)
    per_cluster = {}
    for c in CLUSTERS:
        sub = flagged[(flagged["target_cluster"] == c) & flagged["valid_top"]]
        per_cluster[c] = {
            "n_trials": int(len(sub)),
            "emotion_agreement": float(sub["agree_emotion"].mean()),
            "cluster_top_agreement": float(sub["agree_cluster_top"].mean()),
        }

    summary = {
        "n_trials_total": int(n_trials),
        "n_participants": int(n_pids),
        "n_valid_trials_top": n_valid_top,
        "n_valid_trials_clustersum": n_valid_sum,
        "n_bootstrap_reps": N_BOOT,
        "rates": {
            "emotion_agreement": {
                "estimate": emo_obs, "boot_ci": [emo_lo, emo_hi],
            },
            "cluster_agreement_top1": {
                "estimate": clu_top_obs, "boot_ci": [clu_top_lo, clu_top_hi],
                "lift_vs_emotion_pp": (clu_top_obs - emo_obs) * 100,
            },
            "cluster_agreement_summed": {
                "estimate": clu_sum_obs, "boot_ci": [clu_sum_lo, clu_sum_hi],
                "lift_vs_emotion_pp": (clu_sum_obs - emo_obs) * 100,
            },
        },
        "per_cluster": per_cluster,
    }

    (OUT_DIR / "m08_cluster_agreement.json").write_text(
        json.dumps(summary, indent=2)
    )

    md = [
        "# m08 — Cluster-level agreement (PI comment #27)",
        "",
        f"N = {n_pids} participants, {n_trials} trials.",
        f"Valid (top-1 rating > 0): {n_valid_top}; "
        f"valid (cluster-sum > 0): {n_valid_sum}.",
        "",
        "## Agreement rates (participant-cluster bootstrap 95% CI)",
        "",
        "| Definition | Rate | 95% CI | Lift vs. emotion-level |",
        "|---|---|---|---|",
        f"| Emotion (top-1 == target) | {emo_obs:.3f} "
        f"| [{emo_lo:.3f}, {emo_hi:.3f}] | — |",
        f"| Cluster (cluster-of-top-1 == cluster-of-target) "
        f"| {clu_top_obs:.3f} | [{clu_top_lo:.3f}, {clu_top_hi:.3f}] "
        f"| +{(clu_top_obs - emo_obs)*100:.1f} pp |",
        f"| Cluster (argmax of cluster-summed ratings) "
        f"| {clu_sum_obs:.3f} | [{clu_sum_lo:.3f}, {clu_sum_hi:.3f}] "
        f"| +{(clu_sum_obs - emo_obs)*100:.1f} pp |",
        "",
        "## Per-cluster top-1 cluster-level agreement",
        "",
        "| Cluster | n trials | Emotion-level | Cluster-level |",
        "|---|---|---|---|",
    ]
    for c, vals in per_cluster.items():
        md.append(
            f"| {c} | {vals['n_trials']} "
            f"| {vals['emotion_agreement']:.3f} "
            f"| {vals['cluster_top_agreement']:.3f} |"
        )
    (OUT_DIR / "m08_report.md").write_text("\n".join(md))

    print("✅ m08 wrote m08_cluster_agreement.json and m08_report.md")
    print(f"   emotion-level:   {emo_obs:.3f}  CI [{emo_lo:.3f}, {emo_hi:.3f}]")
    print(f"   cluster-top1:    {clu_top_obs:.3f}  CI [{clu_top_lo:.3f}, {clu_top_hi:.3f}]  (+{(clu_top_obs-emo_obs)*100:.1f} pp)")
    print(f"   cluster-summed:  {clu_sum_obs:.3f}  CI [{clu_sum_lo:.3f}, {clu_sum_hi:.3f}]  (+{(clu_sum_obs-emo_obs)*100:.1f} pp)")


if __name__ == "__main__":
    main()
