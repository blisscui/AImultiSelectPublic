# M07 — Effect sizes and bootstrap 95% CIs

N = 112 participants × 5824 trials.

## m02_overall_accuracy

- Model: `accuracy ~ AQ_total (logistic)`
- Focal: `aq_total_centered`
- β = +0.00375, SE = 0.00446, p = 3.9990e-01
- McFadden pseudo-R² = 0.00009
- Tjur's D = 0.00012
- Participant bootstrap 95% CI on β: [-0.00445, +0.01141] (1000/1000 valid iterations)

## m03_authenticity_accuracy

- Model: `accuracy ~ authenticity (logistic)`
- Focal: `authenticity_centered`
- β = +0.02905, SE = 0.00723, p = 5.8695e-05
- OR per +1 = 1.0295
- OR per +10 = 1.3371
- McFadden pseudo-R² = 0.00202
- Tjur's D = 0.00278
- Participant bootstrap 95% CI on β: [+0.01456, +0.04374] (1000/1000 valid iterations)
- Participant bootstrap 95% CI on OR per +10: [1.1568, 1.5486]

## m04_contempt_aq_social

- Model: `contempt ~ AQ_social × target (LMM)`
- Focal: `aq_social_centered:target_is_contempt`
- β = +0.20286, SE = 0.04496, p = 6.4128e-06
- Marginal R² (full model) = 0.01227
- Focal-term R² share = 0.00354
- Participant bootstrap 95% CI on β: [+0.02198, +0.36802] (200/200 valid iterations)
