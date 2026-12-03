# m08 — Cluster-level agreement (PI comment #27)

N = 112 participants, 5824 trials.
Valid (top-1 rating > 0): 5824; valid (cluster-sum > 0): 5824.

## Agreement rates (participant-cluster bootstrap 95% CI)

| Definition | Rate | 95% CI | Lift vs. emotion-level |
|---|---|---|---|
| Emotion (top-1 == target) | 0.431 | [0.420, 0.442] | — |
| Cluster (cluster-of-top-1 == cluster-of-target) | 0.869 | [0.857, 0.880] | +43.8 pp |
| Cluster (argmax of cluster-summed ratings) | 0.877 | [0.867, 0.887] | +44.6 pp |

## Per-cluster top-1 cluster-level agreement

| Cluster | n trials | Emotion-level | Cluster-level |
|---|---|---|---|
| self-conscious negative | 1343 | 0.317 | 0.950 |
| positive | 1793 | 0.349 | 0.706 |
| high-arousal / epistemic | 1344 | 0.556 | 0.936 |
| hostile-rejection | 1344 | 0.528 | 0.938 |