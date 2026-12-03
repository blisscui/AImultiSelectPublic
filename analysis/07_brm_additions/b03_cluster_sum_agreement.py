"""
07_brm_additions/b03_cluster_sum_agreement.py
=============================================
Cluster-level agreement defined without any tie-breaking rule. For each trial,
the 13 ratings are summed within each of the four clusters (partition from
m05/m08); the trial agrees when the prompted emotion's cluster has the highest
sum. If two or more clusters tie for the highest sum, the trial earns fractional
credit (1/k when the prompted cluster is among the k tied clusters).

Also reports: emotion-level prompt agreement (tie-inclusive, as in m03), per-cluster
rates, a participant-cluster bootstrap 95% CI, and a chance baseline: the same rule
applied with 10,000 random partitions of the 13 emotions into groups of sizes 4/3/3/3.
Additive; no existing number changes. Output: output/b03_summary.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; CA = ROOT / "analysis"
OUT = Path(__file__).parent / "output"; OUT.mkdir(exist_ok=True)
SEED = json.load(open(CA / "reproducibility" / "seeds.json"))["global"]
rng = np.random.default_rng(SEED)
EMO = ["amusement","anger","awe","contempt","disgust","embarrassment","fear",
       "happiness","interest","pride","sadness","shame","surprise"]
CLUSTERS = {"self-conscious negative": ("embarrassment","sadness","shame"),
            "positive": ("amusement","happiness","interest","pride"),
            "high-arousal / epistemic": ("awe","fear","surprise"),
            "hostile-rejection": ("anger","contempt","disgust")}
names = list(CLUSTERS)
lab = np.array([next(k for k, c in enumerate(names) if e in CLUSTERS[c]) for e in EMO])

keep = pd.read_csv(CA/"01_data_audit/output/clean_sample.csv")["participant_id"]
r = pd.read_csv(ROOT/"data/responses_final.csv"); r = r[r["participant_id"].isin(keep)].reset_index(drop=True)
R = r[EMO].to_numpy(float)
tgt = np.array([EMO.index(s.strip("/").split("/")[1]) for s in r["image_pathname"]])
pid = r["participant_id"].to_numpy()

def credit(labels):
    S = np.zeros((len(R), 4))
    for k in range(4): S[:, k] = R[:, labels == k].sum(1)
    mx = S.max(1, keepdims=True); top = (S == mx)
    return top[np.arange(len(R)), labels[tgt]] / top.sum(1), (top.sum(1) > 1)
c, tie = credit(lab)
# emotion level, tie-inclusive (as m03)
mxe = R.max(1); emo_agree = (R[np.arange(len(R)), tgt] == mxe) & (mxe > 0)

def boot(v, n=1000):
    up = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in up}; out = []
    for _ in range(n):
        s = rng.choice(up, len(up), replace=True)
        out.append(np.concatenate([v[idx[p]] for p in s]).mean())
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]

per = {names[k]: float(c[lab[tgt] == k].mean()) for k in range(4)}
per_emo = {names[k]: float(emo_agree[lab[tgt] == k].mean()) for k in range(4)}
null = np.empty(10000); sizes = [3, 4, 3, 3]
for b in range(10000):
    perm = rng.permutation(13); L = np.empty(13, int); s0 = 0
    for k, sz in enumerate(sizes): L[perm[s0:s0+sz]] = k; s0 += sz
    null[b] = credit(L)[0].mean()
S = dict(n_trials=len(R),
    emotion_level_tie_inclusive=float(emo_agree.mean()), emotion_level_ci=boot(emo_agree.astype(float)),
    cluster_sum=float(c.mean()), cluster_sum_ci=boot(c),
    trials_with_cluster_tie=int(tie.sum()), pct_trials_cluster_tie=float(tie.mean()),
    per_cluster_cluster_sum=per, per_cluster_emotion_level=per_emo,
    null_mean=float(null.mean()), null_95th=float(np.quantile(null, .95)), null_max=float(null.max()),
    p_perm=float((np.sum(null >= c.mean()) + 1) / 10001))
json.dump(S, open(OUT/"b03_summary.json", "w"), indent=2); print(json.dumps(S, indent=1))
