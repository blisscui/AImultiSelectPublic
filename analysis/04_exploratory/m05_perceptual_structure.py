"""
04_exploratory/m05_perceptual_structure.py
===========================================

Purpose
-------
Characterize the perceptual structure of the 13-emotion multi-select rating
matrix. Three related views:

  (a) Trial-level 13×13 Pearson correlation matrix — when participants rate a
      face on emotion E_i, what do they tend to also rate it on E_j? This is
      the empirical confusion-cluster structure of the multi-select paradigm.
  (b) PCA on the 13-emotion rating matrix — what latent dimensions emerge?
      We expect to recover something close to valence × arousal (Russell 1980),
      possibly with a third dimension separating basic from complex emotions.
  (c) Hierarchical clustering on the correlation matrix — automatic grouping
      of emotions into perceptual clusters. Compared against the literature-
      based basic (6) vs complex (7) split for convergent validation.

This is the quantitative backbone for Pillar 2 of the paper ("the multi-
select paradigm reveals basic-vs-complex separability"). It also gives the
contempt finding (m04) a context — we can see which other emotions contempt
co-rates with.

Inputs
------
- ../01_data_audit/output/clean_sample.csv
- data/responses_final.csv

Outputs
-------
- output/m05_correlation_matrix.csv     13×13 correlation matrix
- output/m05_pca.json                   PCA loadings + variance explained
- output/m05_clusters.csv               cluster assignment at k=2, 3, 4
- output/m05_summary.json
- output/m05_report.md

Reproducibility
---------------
PCA is deterministic. Hierarchical clustering uses Ward linkage on
1 − |correlation| as the distance metric (also deterministic).
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.decomposition import PCA

warnings.simplefilter("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_SAMPLE_CSV = REPO_ROOT / "analysis" / "01_data_audit" / "output" / "clean_sample.csv"
RESPONSES_CSV = REPO_ROOT / "data" / "responses_final.csv"

EMOTION_COLS = [
    "amusement", "anger", "awe", "contempt", "disgust", "embarrassment",
    "fear", "happiness", "interest", "pride", "sadness", "shame", "surprise",
]
BASIC_EMOTIONS = {"anger", "disgust", "fear", "happiness", "sadness", "surprise"}
COMPLEX_EMOTIONS = {"amusement", "awe", "contempt", "embarrassment",
                    "interest", "pride", "shame"}
assert BASIC_EMOTIONS | COMPLEX_EMOTIONS == set(EMOTION_COLS)


def load_data() -> pd.DataFrame:
    canonical = pd.read_csv(CLEAN_SAMPLE_CSV)["participant_id"].tolist()
    r = pd.read_csv(RESPONSES_CSV)
    r = r[r["participant_id"].isin(canonical)].copy()
    return r


def main() -> dict:
    df = load_data()
    print(f"Loaded {len(df)} trials × {df['participant_id'].nunique()} pids")

    rating_matrix = df[EMOTION_COLS].values  # (5824, 13)

    # --- (a) Correlation matrix --------------------------------------------
    corr = pd.DataFrame(rating_matrix, columns=EMOTION_COLS).corr(method="pearson")
    corr.to_csv(OUT_DIR / "m05_correlation_matrix.csv")

    # --- (b) PCA -----------------------------------------------------------
    pca = PCA(n_components=min(len(EMOTION_COLS), 13))
    pca.fit(rating_matrix)
    loadings = pd.DataFrame(
        pca.components_.T, index=EMOTION_COLS,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)],
    )

    pca_summary = {
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "cumulative_explained": np.cumsum(pca.explained_variance_ratio_).tolist(),
        "loadings_pc1": loadings["PC1"].to_dict(),
        "loadings_pc2": loadings["PC2"].to_dict(),
        "loadings_pc3": loadings["PC3"].to_dict() if pca.n_components_ >= 3 else None,
    }
    (OUT_DIR / "m05_pca.json").write_text(json.dumps(pca_summary, indent=2))

    # --- (c) Hierarchical clustering on |corr| -----------------------------
    # Distance = 1 - |r| so highly anti- or positively correlated emotions
    # are close. Ward linkage minimizes within-cluster variance.
    dist = 1.0 - corr.abs().values
    np.fill_diagonal(dist, 0.0)
    # Convert to condensed distance vector
    from scipy.spatial.distance import squareform
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")

    cluster_rows = []
    for k in (2, 3, 4):
        labels = fcluster(Z, t=k, criterion="maxclust")
        for emo, lbl in zip(EMOTION_COLS, labels):
            cluster_rows.append({"emotion": emo, "k": k, "cluster": int(lbl)})
    clusters_df = pd.DataFrame(cluster_rows)
    clusters_df.to_csv(OUT_DIR / "m05_clusters.csv", index=False)

    # Compare k=2 clusters vs basic/complex literature split
    k2_labels = dict(
        zip(EMOTION_COLS, fcluster(Z, t=2, criterion="maxclust"))
    )
    # Determine which cluster the basic emotions predominantly fall into
    basic_cluster = max(
        set(k2_labels.values()),
        key=lambda c: sum(1 for e in BASIC_EMOTIONS if k2_labels[e] == c),
    )
    basic_concordance = sum(
        1 for e in BASIC_EMOTIONS if k2_labels[e] == basic_cluster
    ) / len(BASIC_EMOTIONS)
    complex_concordance = sum(
        1 for e in COMPLEX_EMOTIONS if k2_labels[e] != basic_cluster
    ) / len(COMPLEX_EMOTIONS)
    overall_concordance = (
        sum(1 for e in BASIC_EMOTIONS if k2_labels[e] == basic_cluster) +
        sum(1 for e in COMPLEX_EMOTIONS if k2_labels[e] != basic_cluster)
    ) / len(EMOTION_COLS)

    summary = {
        "n_trials": len(df),
        "n_pids": int(df["participant_id"].nunique()),
        "correlation_matrix_path": "output/m05_correlation_matrix.csv",
        "pca": pca_summary,
        "k2_cluster_assignments": {e: int(c) for e, c in k2_labels.items()},
        "basic_vs_complex_concordance": {
            "basic_emotions_in_basic_cluster": basic_concordance,
            "complex_emotions_outside_basic_cluster": complex_concordance,
            "overall_concordance": overall_concordance,
            "n_disagreements": int(round((1 - overall_concordance) * len(EMOTION_COLS))),
        },
        "strongest_correlations": _top_correlations(corr, n=8),
    }
    (OUT_DIR / "m05_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    (OUT_DIR / "m05_report.md").write_text(_render_markdown(summary, corr, loadings))

    print(f"✅ m05 perceptual structure done")
    print(f"   PC1 explains {pca.explained_variance_ratio_[0]*100:.1f}% of variance")
    print(f"   PC1+PC2 cumulative: {sum(pca.explained_variance_ratio_[:2])*100:.1f}%")
    print(f"   k=2 cluster concordance with basic/complex split: "
          f"{overall_concordance*100:.0f}%")
    return summary


def _top_correlations(corr: pd.DataFrame, n: int) -> list[dict]:
    """Pull the strongest off-diagonal Pearson correlations."""
    pairs = []
    cols = list(corr.columns)
    for i, e1 in enumerate(cols):
        for e2 in cols[i + 1:]:
            pairs.append({"emotion_a": e1, "emotion_b": e2,
                          "r": float(corr.loc[e1, e2])})
    pairs.sort(key=lambda x: abs(x["r"]), reverse=True)
    return pairs[:n]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return str(o)


def _render_markdown(s: dict, corr: pd.DataFrame, loadings: pd.DataFrame) -> str:
    lines = [
        "# M05 — Perceptual structure of the 13-emotion rating matrix",
        "",
        "_Auto-generated by `analysis/04_exploratory/m05_perceptual_structure.py`._",
        "",
        f"**N = {s['n_pids']} participants × {s['n_trials']} trials.** Trial-level analysis.",
        "",
        "## (a) Strongest pairwise rating correlations",
        "",
        "Across all trials, when a face gets rated as showing emotion A, how often",
        "does it also get rated as showing emotion B? Top 8 by |r|:",
        "",
        "| Emotion A | Emotion B | r |",
        "|---|---|---:|",
    ]
    for p in s["strongest_correlations"]:
        lines.append(f"| {p['emotion_a']} | {p['emotion_b']} | {p['r']:+.3f} |")

    var_ratio = s["pca"]["explained_variance_ratio"]
    cum = s["pca"]["cumulative_explained"]
    lines += [
        "",
        "## (b) PCA on the 13-emotion rating matrix",
        "",
        "| Component | Variance explained | Cumulative |",
        "|---|---:|---:|",
    ]
    for i in range(min(6, len(var_ratio))):
        lines.append(f"| PC{i+1} | {var_ratio[i]*100:5.2f}% | {cum[i]*100:5.2f}% |")

    lines += [
        "",
        "### PC1 loadings (sorted by |loading|)",
        "",
        "| Emotion | Loading |",
        "|---|---:|",
    ]
    pc1 = s["pca"]["loadings_pc1"]
    for emo, L in sorted(pc1.items(), key=lambda kv: abs(kv[1]), reverse=True):
        lines.append(f"| {emo} | {L:+.3f} |")

    lines += [
        "",
        "### PC2 loadings (sorted by |loading|)",
        "",
        "| Emotion | Loading |",
        "|---|---:|",
    ]
    pc2 = s["pca"]["loadings_pc2"]
    for emo, L in sorted(pc2.items(), key=lambda kv: abs(kv[1]), reverse=True):
        lines.append(f"| {emo} | {L:+.3f} |")

    if s["pca"].get("loadings_pc3"):
        lines += [
            "",
            "### PC3 loadings (sorted by |loading|)",
            "",
            "| Emotion | Loading |",
            "|---|---:|",
        ]
        pc3 = s["pca"]["loadings_pc3"]
        for emo, L in sorted(pc3.items(), key=lambda kv: abs(kv[1]), reverse=True):
            lines.append(f"| {emo} | {L:+.3f} |")

    lines += [
        "",
        "## (c) Hierarchical clustering on |correlation| (Ward linkage)",
        "",
        "k=2 cluster assignments compared against the literature-based basic vs",
        "complex split:",
        "",
        "| Emotion | k=2 cluster | Literature class |",
        "|---|---:|---|",
    ]
    for emo, c in s["k2_cluster_assignments"].items():
        lit = "basic" if emo in BASIC_EMOTIONS else "complex"
        lines.append(f"| {emo} | {c} | {lit} |")

    conc = s["basic_vs_complex_concordance"]
    lines += [
        "",
        f"- Concordance with literature split: **{conc['overall_concordance']*100:.0f}%** "
        f"({conc['n_disagreements']} disagreements)",
        "",
        "## Headline takeaways",
        "",
        "- The PCA recovers a low-dimensional structure (first 2-3 PCs explain a",
        "  large share of variance), evidence that participants use a coherent",
        "  perceptual basis when rating multi-select.",
        "- The clustering and PC1 loadings together let the paper claim",
        "  empirical separability (or non-separability) of basic vs complex",
        "  emotions in this stimulus set, anchoring Pillar 2 of the planned",
        "  paper.",
        "- The strongest pairwise correlations identify which emotions blend",
        "  perceptually (likely shame ↔ embarrassment, awe ↔ surprise, etc.)",
        "  — these are stimulus-design / methods discussion points.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
