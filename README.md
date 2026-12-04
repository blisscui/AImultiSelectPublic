# Multi-select emotion rating with AI-generated faces

Materials, data and analysis code for:

> Cui, B., & Bex, P. (submitted). *Beyond forced choice: Multi-select emotion ratings of AI-generated faces*. Manuscript submitted to *Behavior Research Methods*.

Participants rated each of 52 AI-generated faces on 13 emotion sliders (0–10) and one authenticity slider,
instead of choosing a single emotion label. This repository contains everything needed to run the task,
reuse the faces, and reproduce every number in the article.

## Contents

| Folder | What it holds |
|---|---|
| `stimuli/final/` | The 52 faces used in the study (4 per emotion), plus `filename_mapping.json` linking each to its original file name, which encodes emotion, ethnicity, gender and age group |
| `stimuli/candidates/` | All 100 generated candidates (6–12 per emotion) from which the 52 were hand-selected |
| `stimuli/generation/` | Generation script (OpenAI `gpt-image-1`), the 100 prompts and their factor levels, and the renaming script |
| `data/` | De-identified responses (5,860 trials), participant demographics, AQ-50 item responses and item text |
| `analysis/` | Analysis pipeline, numbered in run order, each step writing to its own `output/` folder |
| `app/` | The web experiment (React + TypeScript, Vite; results saved through a Vercel serverless function) |

## Data dictionary

**`data/responses_final.csv`**: one row per trial.
`participant_id`; `image_pathname` (e.g. `/images/contempt/3.png`; the folder name is the prompted emotion);
`response_time_seconds`; `authenticity` (0–10); one column per emotion (0–10, steps of 0.5; 0 = slider not moved).

**`data/participants_final.csv`**: `participant_id`, `age`, `gender`, `first_language`
(languages with fewer than five speakers are grouped as "Other" to protect anonymity).

**`data/aq/aq_questionnaire_new.csv`**: `participant_id`, `q1`–`q50` (Definitely/Slightly Agree/Disagree).
Item wording is in `aq_questions_map.csv`. Scoring is implemented in `analysis/02_aq_scoring/score_aq.py`.

The analysed sample is N = 112 (5,824 trials). `analysis/01_data_audit` documents the two participants excluded
for incomplete data. Record IDs and timestamps have been removed.

## Stimuli

Prompts were built from a template (see `stimuli/generation/prompts/bliss2_prompt_list.csv`) crossing
13 emotions × 7 U.S. Census ethnicity categories × 2 genders × 4 age groups. A random sample of 100 of these
728 combinations was generated with OpenAI's `gpt-image-1` model at 1024×1024 px. The PNGs carry embedded
C2PA content credentials identifying the generator. From these, the authors selected four faces per emotion by hand
to approximate balance across gender (26 F / 26 M), ethnicity (6–10 per category) and age group (12–16 per group).
Per-face rating norms are in `analysis/07_brm_additions/output/b01_stimulus_norms.csv`.

## Reproducing the analyses

Requires Python 3.10+ (original analyses run on 3.12) and the pinned packages in
`analysis/reproducibility/requirements.txt`.

```bash
python -m venv .venv
.venv/bin/pip install -r analysis/reproducibility/requirements.txt
bash analysis/reproducibility/run_all.sh     # about 5 minutes; rebuilds every output/ folder
```

Reproducibility note: re-running the full pipeline from this repository reproduces the committed outputs to within
0.1%. Two expected differences: (1) comparison columns against an earlier, non-public analysis (`legacy_*` fields in
`01`/`02`/`03` outputs) are skipped because those files are not included; (2) on Linux, the participant random-intercept
variance in the contempt × Social-Skill mixed model (`m07`) converges to zero rather than 0.24 (macOS), which changes its
standard error in the fourth decimal (0.0445 vs. 0.0450) and leaves the coefficient and bootstrap interval unchanged.

Random seeds are fixed in `analysis/reproducibility/seeds.json`. `analysis/07_brm_additions/` contains the analyses
added for the article:

| Script | What it does |
|---|---|
| `b01_brm_additions.py` | Slider use; forced-choice simulation (each trial reduced to its highest-rated emotion); per-face norms; chance baseline; design sensitivity |
| `b02_between_person_agreement.py` | How far participants agree with one another about each face |
| `b03_cluster_sum_agreement.py` | Cluster-level agreement from cluster-summed ratings (ties get fractional credit) and its random-partition baseline |
| `b04_aq_reliability.py` | Cronbach's alpha for the AQ total and subscales |
| `fig_b01_*.py`, `fig_b04_*.py` | Figures 2, 5 and 6 of the article |

## Running the experiment

```bash
cd app
npm install
npm run dev          # local version at http://localhost:5173
```

To save responses, deploy to Vercel with a `DATABASE_URL` environment variable pointing to a PostgreSQL
database (the study used Supabase), and replace the address in `ALLOWED_ORIGINS` in `api/save-results.ts` with your own.
The original study deployment is no longer collecting data.
To use different faces, replace the images in `app/public/images/<emotion>/`.

## Ethics

Approved by the Northeastern University Institutional Review Board (IRB 14-09-16). Participants gave
written informed consent, and the de-identified data are shared under the terms of that approval.

## Licence

Code: MIT (`LICENSE`). Data and images: CC BY 4.0 (`LICENSE-DATA.md`).
