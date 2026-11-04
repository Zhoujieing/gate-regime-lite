# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 1.000000 | [1.000000, 1.000000] |
| regime | 0.840000 | [0.760000, 1.000000] |
| activation | 0.640000 | [0.160000, 1.000000] |
| logit | 1.000000 | [1.000000, 1.000000] |
| baseline | 1.000000 | [1.000000, 1.000000] |
| full | 0.960000 | [0.840000, 1.000000] |
| baseline+regime | 0.960000 | [0.840000, 1.000000] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | -0.040000 | [-0.160000, 0.000000] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
