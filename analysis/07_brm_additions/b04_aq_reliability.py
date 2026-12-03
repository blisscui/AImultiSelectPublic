"""
07_brm_additions/b04_aq_reliability.py
Cronbach's alpha for the AQ-50 total and its five subscales in the analysed
sample (N = 112), from the scored item file written by 02_aq_scoring.
Additive; output: output/b04_aq_reliability.json
"""
import json, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).parent; CA = HERE.parent
sys.path.insert(0, str(CA / "02_aq_scoring"))
SUBSCALES = {"aq_social": [1, 11, 13, 15, 22, 36, 44, 45, 47, 48],
             "aq_attn_switch": [2, 4, 10, 16, 25, 32, 34, 37, 43, 46],
             "aq_attn_detail": [5, 6, 9, 12, 19, 23, 28, 29, 30, 49],
             "aq_communication": [7, 17, 18, 26, 27, 31, 33, 35, 38, 39],
             "aq_imagination": [3, 8, 14, 20, 21, 24, 40, 41, 42, 50]}
keep = pd.read_csv(CA/"01_data_audit/output/clean_sample.csv")["participant_id"]
it = pd.read_csv(CA/"02_aq_scoring/output/aq_per_item.csv")
W = it[it.participant_id.isin(keep)].pivot(index="participant_id", columns="q_id", values="score")
def alpha(X):
    k = X.shape[1]; return float(k/(k-1)*(1 - X.var(ddof=1).sum()/X.sum(1).var(ddof=1)))
out = {"n": int(len(W)), "aq_total": alpha(W[list(range(1, 51))])}
out.update({k: alpha(W[v]) for k, v in SUBSCALES.items()})
json.dump(out, open(HERE/"output/b04_aq_reliability.json", "w"), indent=2); print(json.dumps(out, indent=1))
