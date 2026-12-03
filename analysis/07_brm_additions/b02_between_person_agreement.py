"""
07_brm_additions/b02_between_person_agreement.py
================================================
Purpose: descriptive test of whether participants agree with EACH OTHER less
about faces prompted with the seven non-Ekman emotions than about faces
prompted with the six Ekman emotions. Additive; no existing number changes.

Per face (52):
  profile_agreement  mean pairwise Pearson r between participants' 13-emotion
                     rating profiles (higher = more consensus about the face)
  top_choice_entropy normalised Shannon entropy of which emotion was rated
                     highest (ties split); 0 = everyone agrees, 1 = uniform
  mean_max_rating    mean of each participant's highest rating (intensity check)
Group comparison: Ekman-6 faces (24) vs other-7 faces (28), Mann-Whitney U.
Outputs: output/b02_per_face.csv, output/b02_summary.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[2]; CA = ROOT / "analysis"
OUT = Path(__file__).parent / "output"; OUT.mkdir(exist_ok=True)
EMO = ["amusement","anger","awe","contempt","disgust","embarrassment","fear",
       "happiness","interest","pride","sadness","shame","surprise"]
EKMAN = {"anger","disgust","fear","happiness","sadness","surprise"}

keep = pd.read_csv(CA/"01_data_audit/output/clean_sample.csv")["participant_id"]
r = pd.read_csv(ROOT/"data/responses_final.csv"); r = r[r["participant_id"].isin(keep)]
r["target"] = r["image_pathname"].str.strip("/").str.split("/").str[1]
rows = []
for img, g in r.groupby("image_pathname"):
    X = g[EMO].to_numpy(float)
    C = np.corrcoef(X); iu = np.triu_indices_from(C, 1); pa = np.nanmean(C[iu])
    mx = X.max(1, keepdims=True); T = ((X == mx) & (mx > 0)).astype(float)
    p = (T / T.sum(1, keepdims=True)).mean(0); p = p[p > 0]
    rows.append(dict(image=img, target=g["target"].iloc[0], group="ekman6" if g["target"].iloc[0] in EKMAN else "other7",
                     profile_agreement=pa, top_choice_entropy=float(-(p*np.log(p)).sum()/np.log(13)),
                     mean_max_rating=float(mx.mean())))
d = pd.DataFrame(rows); d.to_csv(OUT/"b02_per_face.csv", index=False)
S = {}
for m in ["profile_agreement","top_choice_entropy","mean_max_rating"]:
    a, b = d[d.group=="ekman6"][m], d[d.group=="other7"][m]
    u = mannwhitneyu(a, b)
    S[m] = dict(ekman6_median=float(a.median()), other7_median=float(b.median()),
                ekman6_range=[float(a.min()), float(a.max())], other7_range=[float(b.min()), float(b.max())],
                U=float(u.statistic), p=float(u.pvalue), rank_biserial=float(1-2*u.statistic/(len(a)*len(b))))
rho = spearmanr(d.mean_max_rating, d.profile_agreement)
S["intensity_vs_agreement_spearman"] = dict(rho=float(rho.correlation), p=float(rho.pvalue))
S["per_emotion_profile_agreement"] = d.groupby("target")["profile_agreement"].mean().sort_values().round(3).to_dict()
json.dump(S, open(OUT/"b02_summary.json","w"), indent=2)
print(json.dumps(S, indent=1))
