#!/usr/bin/env bash
# Reproduce the entire analysis pipeline from scratch.
#
# Usage (from repo root):
#     bash analysis/reproducibility/run_all.sh
#
# Steps:
#   1. Wipe every output/ directory (so we can never accidentally ship stale results).
#   2. Run each numbered analysis directory in order.
#   3. Print a one-line summary per step.
#
# Idempotent: rerunning produces byte-identical outputs (no randomness in 01_data_audit;
# downstream steps read seeds.json so are deterministic too).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: $PYTHON not found. Activate or create the project venv first." >&2
  exit 1
fi

echo "==> Wiping output directories"
find analysis -type d -name output -exec rm -rf {} + 2>/dev/null || true
find analysis -type d -name output -exec mkdir -p {} \; 2>/dev/null || true
mkdir -p analysis/01_data_audit/output
mkdir -p analysis/02_aq_scoring/output
mkdir -p analysis/03_mixed_models/output
mkdir -p analysis/04_exploratory/output

echo
echo "==> 01 Data audit"
"$PYTHON" analysis/01_data_audit/completeness_check.py

echo
echo "==> 02 AQ scoring"
"$PYTHON" analysis/02_aq_scoring/score_aq.py

echo
echo "==> 03 Mixed models"
# Order matters: m01 (intensity) → m02 (accuracy) → m03 (auth × acc) → m04 (contempt) → m07 (effect sizes + bootstrap)
# m07 takes ~5 min because of the LMM participant bootstrap.
for f in analysis/03_mixed_models/m01_*.py \
         analysis/03_mixed_models/m02_*.py \
         analysis/03_mixed_models/m03_*.py \
         analysis/03_mixed_models/m04_*.py \
         analysis/03_mixed_models/m07_*.py; do
  echo "    $f"
  "$PYTHON" "$f"
done

echo
echo "==> 04 Exploratory"
for f in analysis/04_exploratory/m05_*.py \
         analysis/04_exploratory/m08_*.py \
         analysis/04_exploratory/m06_*.py; do
  echo "    $f"
  "$PYTHON" "$f"
done

echo
echo "==> 07 BRM additions"
"$PYTHON" analysis/07_brm_additions/b01_brm_additions.py
"$PYTHON" analysis/07_brm_additions/b02_between_person_agreement.py
"$PYTHON" analysis/07_brm_additions/b03_cluster_sum_agreement.py
"$PYTHON" analysis/07_brm_additions/b04_aq_reliability.py
"$PYTHON" analysis/07_brm_additions/fig_b04_contempt_aq_total.py
"$PYTHON" analysis/07_brm_additions/fig_b01_consensus_by_emotion.py
"$PYTHON" analysis/07_brm_additions/fig_b01_forced_choice.py

echo
echo "==> 05 Figures"
for f in analysis/05_figures/fig0*.py; do
  echo "    $f"
  "$PYTHON" "$f"
done

echo

echo
echo "==> Pipeline complete."
