# b01 — BRM additions (additive only; no existing number changed)

Run: `.venv/bin/python analysis/07_brm_additions/b01_brm_additions.py` (pinned versions; Python 3.10 used here).
Full numbers: `b01_summary.json`. Tables: `b01_stimulus_norms.csv`, `b01_forced_choice_contempt.csv`, `b01_forced_choice_confusion.csv`.

## 0. Sanity check — environment reproduces frozen results exactly
N = 112, 5,824 trials. Accuracy 45.5% (tie-inclusive) / 43.1% (strict top-1, first tie). Cluster agreement 86.9%.
AQ-total x contempt beta = 0.0511 (p = .0027); Social-Skill x contempt beta = 0.2029 (p = 6.4e-06). All match m03/m04/m08.

## 1a. How participants used the sliders
Mean 2.4 sliders above zero per trial (median 2). 31% of trials used one slider, 30% two, 38% three or more.
On average 30% of each trial's rating mass fell outside the top-rated emotion — information forced choice discards.
Participant means ranged from 1.0 to 7.2 sliders per trial.

## 1b. Same contempt model, forced-choice outcome (contempt = top-rated, ties included)
| AQ predictor | Slider (LMM) | Forced choice (same LMM) | Forced choice (logistic) |
|---|---|---|---|
| AQ total | z = 3.00, p = .003 | z = 1.48, p = .139 | z = 0.73, p = .467 |
| Social-Skill | z = 4.51, p < .001 | z = 2.73, p = .006 | z = 2.10, p = .036 |
| Communication | z = 3.53, p < .001 | z = 1.13, p = .258 | z = 0.32, p = .750 |

## 1c. Cluster recovery
Slider ratings (no target labels used): four-cluster partition reproduced exactly (ARI = 1.00).
Forced-choice confusion matrix (requires the prompted labels): recovers 3 of 4 clusters exactly; interest moves from the positive
to the high-arousal cluster (ARI = .75 vs the slider partition).

## 2. Stimulus norms (b01_stimulus_norms.csv)
52 faces; 26 F / 26 M; age 12-16 per group; ethnicity 6-10 per category.
Per-emotion agreement: anger .92, happiness .91, surprise .88, sadness .86, fear .77, disgust .63;
pride .17, interest .19, amusement .23, shame .11, awe .10, contempt .10, embarrassment .05.
All 24 faces for the six Ekman emotions are most often top-rated as their prompted emotion; none of the 28 faces for the
seven other emotions is. Their modal top choice is a cluster-mate basic emotion: amusement -> happiness (4/4), awe -> surprise (4/4),
embarrassment -> sadness (4/4), shame -> sadness (4/4), contempt -> anger (3) / disgust (1), interest -> surprise (3) / contempt (1),
pride -> happiness (2) / contempt (2).

## 3. Chance baseline for cluster agreement (observed 86.9%)
Uniform random responding: 25.4%. Any random partition with the same sizes (3/4/3/3), applied to the actual responses:
mean 54.0%, 95th percentile 64.7%, max of 10,000 = 82.6%. Observed exceeds all 10,000 (p < .0001).
Caveat: the partition was derived from the same ratings (not from target labels), so this is not a fully independent test.

## 4. Design sensitivity (80% power, two-sided alpha = .05; from reported SEs)
Authenticity: smallest detectable OR = 1.020 per point (observed 1.030). AQ-total x contempt: 0.048 rating points per AQ point
(observed 0.051). Social-Skill x contempt: 0.126 per point (observed 0.203). Between-participant correlation: r = .26 with N = 112.
