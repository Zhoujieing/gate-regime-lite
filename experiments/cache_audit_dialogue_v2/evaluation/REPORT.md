# Evaluation generated from saved OOF predictions

Legacy audit: measurements retain known boundary/label limitations.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.701101 | [0.696235, 0.706402] |
| regime | 0.613842 | [0.608584, 0.619381] |
| activation | 0.538080 | [0.533060, 0.543300] |
| logit | 0.707500 | [0.702156, 0.713416] |
| baseline | 0.721192 | [0.715429, 0.727230] |
| full | 0.728710 | [0.723481, 0.734599] |
| baseline+regime | 0.728710 | [0.723481, 0.734599] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.007519 | [0.006093, 0.008927] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
