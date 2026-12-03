"""
07_brm_additions/b01_brm_additions.py
=====================================

Purpose
-------
Four small ADDITIVE analyses for the Behavior Research Methods resubmission.
Nothing here changes any number already reported in the manuscript: all
existing outputs (01-06) are read-only inputs. Section 0 recomputes three
headline numbers only to confirm this environment reproduces them.

  0. Sanity check: reproduce m03 accuracy (45.5%), m04 AQ x contempt betas,
     m08 cluster agreement (86.9%).
  1. Multi-select usage + forced-choice comparison:
       1a. how many sliders participants used per trial; share of rating mass
           outside the top-rated emotion (what forced choice would discard);
       1b. contempt x AQ models re-fit with a forced-choice outcome
           (contempt was the top-rated emotion, ties included) using the
           identical m04 specification; logistic check alongside;
       1c. can the four-cluster partition be recovered from forced-choice
           data alone (target x top-choice confusion matrix, Ward, k = 4)?
  2. Per-stimulus norms table for all 52 faces.
  3. Chance baseline for cluster-level agreement (random partitions with the
     same cluster sizes, plus a uniform-random-responding baseline).
  4. Design sensitivity: minimum detectable effects from the existing SEs.

Inputs  : data/responses_final.csv, 01/02 outputs, m03/m06/m07 outputs,
          images/filename_mapping.json, reproducibility/seeds.json
Outputs : output/b01_* (csv, json, report.md)
"""
from __future__ import annotations
import json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[2]
CA = ROOT / "analysis"
OUT = Path(__file__).parent / "output"; OUT.mkdir(exist_ok=True)
SEED = json.load(open(CA / "reproducibility" / "seeds.json"))["global"]
RNG = np.random.default_rng(SEED)

EMO = ["amusement","anger","awe","contempt","disgust","embarrassment","fear",
       "happiness","interest","pride","sadness","shame","surprise"]
CLUSTERS = {  # identical to m08
    "self-conscious negative":  ("embarrassment","sadness","shame"),
    "positive":                 ("amusement","happiness","interest","pride"),
    "high-arousal / epistemic": ("awe","fear","surprise"),
    "hostile-rejection":        ("anger","contempt","disgust"),
}
E2C = {e: c for c, m in CLUSTERS.items() for e in m}
SUBS = ["aq_social","aq_attn_switch","aq_attn_detail","aq_communication","aq_imagination"]

def load():
    keep = pd.read_csv(CA/"01_data_audit/output/clean_sample.csv")["participant_id"]
    aq = pd.read_csv(CA/"02_aq_scoring/output/aq_scores.csv")
    r = pd.read_csv(ROOT/"data/responses_final.csv")
    r = r[r["participant_id"].isin(keep)].copy()
    r["target_emotion"] = r["image_pathname"].str.strip("/").str.split("/").str[1]
    r = r.merge(aq, on="participant_id", how="inner")
    r["aq_total_centered"] = r["aq_total"] - r["aq_total"].mean()
    for s in SUBS: r[f"{s}_centered"] = r[s] - r[s].mean()
    r["target_is_contempt"] = (r["target_emotion"] == "contempt").astype(int)
    R = r[EMO].to_numpy(float)
    mx = R.max(1)
    r["max_rating"] = mx
    tied = (R == mx[:, None]) & (mx[:, None] > 0)          # tie-inclusive top set
    for i, e in enumerate(EMO): r[f"fc_{e}"] = tied[:, i].astype(int)
    r["n_top"] = tied.sum(1)
    r["is_accurate"] = np.array([tied[k, EMO.index(t)] for k, t in enumerate(r["target_emotion"])]).astype(int)
    return r.reset_index(drop=True)

def lmm(df, y, x):
    f = smf.mixedlm(f"{y} ~ {x} * target_is_contempt", df, groups=df["participant_id"]).fit(method=["lbfgs"], reml=True)
    k = f"{x}:target_is_contempt"
    return dict(beta=float(f.params[k]), se=float(f.bse[k]), z=float(f.tvalues[k]), p=float(f.pvalues[k]), converged=bool(f.converged))

def logit(df, y, x):
    f = smf.logit(f"{y} ~ {x} * target_is_contempt", df).fit(disp=0, cov_type="cluster", cov_kwds={"groups": df["participant_id"]})
    k = f"{x}:target_is_contempt"
    return dict(beta=float(f.params[k]), se=float(f.bse[k]), z=float(f.tvalues[k]), p=float(f.pvalues[k]), OR=float(np.exp(f.params[k])))

def ward_k4(D):
    Z = linkage(squareform(D, checks=False), method="ward")
    return fcluster(Z, 4, criterion="maxclust")

def main():
    r = load(); S = {}; N = r["participant_id"].nunique()
    slider_lab = np.array([list(CLUSTERS).index(E2C[e]) for e in EMO])

    # ---- 0. sanity ----
    R = r[EMO].to_numpy(float)
    top1 = np.argmax(R, 1); tgt = np.array([EMO.index(t) for t in r["target_emotion"]])
    m08_rate = float(np.mean(slider_lab[top1] == slider_lab[tgt]))
    S["sanity"] = dict(n_participants=N, n_trials=len(r),
        accuracy_tie_inclusive=float(r["is_accurate"].mean()),
        accuracy_strict_top1_firsttie=float(np.mean(top1 == tgt)),
        cluster_agreement_top1=m08_rate,
        m04_aq_total=lmm(r, "contempt", "aq_total_centered"),
        m04_aq_social=lmm(r, "contempt", "aq_social_centered"))

    # ---- 1a. usage ----
    nz = (R > 0).sum(1)
    tot = R.sum(1); topmass = R.max(1)
    S["usage"] = dict(
        sliders_used_mean=float(nz.mean()), sliders_used_median=float(np.median(nz)),
        pct_trials_1=float(np.mean(nz == 1)), pct_trials_2=float(np.mean(nz == 2)),
        pct_trials_3plus=float(np.mean(nz >= 3)),
        pct_trials_tied_top=float(np.mean(r["n_top"] > 1)),
        rating_mass_outside_top_mean=float(np.mean(1 - topmass / tot)),
        participant_mean_sliders_range=[float(x) for x in r.assign(nz=nz).groupby("participant_id")["nz"].mean().agg(["min","max"])])

    # ---- 1b. AQ x contempt: slider vs forced choice, identical model ----
    rows = []
    for x in ["aq_total_centered","aq_social_centered","aq_communication_centered"]:
        s = lmm(r, "contempt", x); fl = lmm(r, "fc_contempt", x); fg = logit(r, "fc_contempt", x)
        rows.append(dict(predictor=x.replace("_centered",""),
            slider_beta=s["beta"], slider_z=s["z"], slider_p=s["p"],
            fc_lmm_beta=fl["beta"], fc_lmm_z=fl["z"], fc_lmm_p=fl["p"],
            fc_logit_OR=fg["OR"], fc_logit_z=fg["z"], fc_logit_p=fg["p"]))
    fcmp = pd.DataFrame(rows); fcmp.to_csv(OUT/"b01_forced_choice_contempt.csv", index=False)
    S["forced_choice_contempt"] = rows

    # ---- 1c. cluster recovery ----
    # slider route (as in m05): Ward on 1-|r| of rating columns
    C = np.corrcoef(R.T); lab_slider_re = ward_k4(1 - np.abs(C))
    # forced-choice route: target x choice confusion (ties split), row-normalised, symmetrised
    W = r[[f"fc_{e}" for e in EMO]].to_numpy(float); W = W / np.maximum(W.sum(1, keepdims=True), 1)
    conf = np.zeros((13, 13))
    for i in range(13): conf[i] = W[tgt == i].sum(0)
    P = conf / conf.sum(1, keepdims=True); Sim = (P + P.T) / 2
    Dfc = 1 - Sim / Sim.max(); np.fill_diagonal(Dfc, 0)
    lab_fc = ward_k4(Dfc)
    def groups(lab): return sorted([sorted([EMO[i] for i in range(13) if lab[i] == g]) for g in set(lab)], key=len, reverse=True)
    pd.DataFrame(conf, index=EMO, columns=EMO).to_csv(OUT/"b01_forced_choice_confusion.csv")
    S["cluster_recovery"] = dict(
        slider_partition_reproduced_ARI=float(adjusted_rand_score(slider_lab, lab_slider_re)),
        forced_choice_partition=groups(lab_fc),
        forced_choice_vs_slider_ARI=float(adjusted_rand_score(slider_lab, lab_fc)))

    # ---- 2. norms table ----
    mp = json.load(open(ROOT/"stimuli/final/filename_mapping.json"))
    norms = []
    for img, g in r.groupby("image_pathname"):
        e, f = img.strip("/").split("/")[1:]
        orig = mp[e][f]
        m = re.match(rf"{e}_(.+)_(male|female)_(teenager|young_adult|middle-aged_adult|older_adult)_(\d+)\.png", orig)
        row = dict(image=img, target_emotion=e, original_filename=orig,
                   ethnicity=m.group(1) if m else "", gender=m.group(2) if m else "",
                   age_group=m.group(3) if m else "", n_ratings=len(g),
                   agreement_tie_inclusive=g["is_accurate"].mean(),
                   modal_top_emotion=g[[f"fc_{x}" for x in EMO]].sum().idxmax()[3:],
                   authenticity_mean=g["authenticity"].mean(), authenticity_sd=g["authenticity"].std())
        for x in EMO: row[f"{x}_mean"] = g[x].mean(); row[f"{x}_sd"] = g[x].std()
        norms.append(row)
    nt = pd.DataFrame(norms).sort_values(["target_emotion","image"]); nt.to_csv(OUT/"b01_stimulus_norms.csv", index=False)
    S["norms"] = dict(n_faces=len(nt), parse_failures=int((nt["gender"] == "").sum()),
        agreement_range=[float(nt.agreement_tie_inclusive.min()), float(nt.agreement_tie_inclusive.max())],
        faces_modal_top_equals_target=int((nt.modal_top_emotion == nt.target_emotion).sum()))

    # ---- 3. chance baseline for cluster agreement (m08 rule) ----
    sizes = [3, 4, 3, 3]; nperm = 10000; null = np.empty(nperm)
    for b in range(nperm):
        perm = RNG.permutation(13); lab = np.empty(13, int); s0 = 0
        for k, sz in enumerate(sizes): lab[perm[s0:s0+sz]] = k; s0 += sz
        null[b] = np.mean(lab[top1] == lab[tgt])
    uniform = float(np.mean([len(CLUSTERS[E2C[EMO[t]]]) / 13 for t in tgt]))
    S["cluster_chance"] = dict(observed=m08_rate, n_random_partitions=nperm,
        null_mean=float(null.mean()), null_95th=float(np.quantile(null, .95)), null_max=float(null.max()),
        p_perm=float((np.sum(null >= m08_rate) + 1) / (nperm + 1)),
        uniform_random_responding=uniform, emotion_level_chance=1/13,
        emotion_level_observed=float(np.mean(top1 == tgt)))

    # ---- 4. sensitivity from existing SEs (80% / 90% power, two-sided .05) ----
    k80, k90 = norm.ppf(.975) + norm.ppf(.80), norm.ppf(.975) + norm.ppf(.90)
    m07 = json.load(open(CA/"03_mixed_models/output/m07_effect_sizes.json"))
    grid = pd.read_csv(CA/"04_exploratory/output/m06_grid_long.csv")
    def g_se(p, e): return float(grid[(grid.predictor == p) & (grid.emotion == e)]["se"].iloc[0])
    def find_se(key):
        def walk(o):
            if isinstance(o, dict):
                if key in o and isinstance(o[key], dict) and "se" in o[key]: return o[key]["se"]
                for v in o.values():
                    x = walk(v)
                    if x is not None: return x
            return None
        return walk(m07)
    se_auth = find_se("m03_authenticity_accuracy") or 0.00723
    sens = {"authenticity_logodds_per_point": se_auth,
            "aq_total_x_contempt_rating_per_AQpoint": g_se("aq_total","contempt"),
            "aq_social_x_contempt_rating_per_point": g_se("aq_social","contempt")}
    S["sensitivity"] = {k: dict(se=v, mde80=k80*v, mde90=k90*v) for k, v in sens.items()}
    S["sensitivity"]["authenticity_OR_per_point_mde80"] = float(np.exp(k80*se_auth))
    S["sensitivity"]["between_participant_r_mde80_N112"] = float(np.tanh(k80/np.sqrt(N-3)))
    S["sensitivity"]["note"] = "MDE = (z_.975 + z_power) x SE, using SEs already reported; conditional on the design, not a post hoc power estimate."

    json.dump(S, open(OUT/"b01_summary.json", "w"), indent=2, default=float)
    print(json.dumps(S, indent=1, default=float))

if __name__ == "__main__":
    main()
