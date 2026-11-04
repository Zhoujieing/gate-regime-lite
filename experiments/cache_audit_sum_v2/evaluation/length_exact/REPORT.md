# Evaluation generated from saved OOF predictions

Legacy audit: measurements retain known boundary/label limitations.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| regime | 0.590573 | [0.582183, 0.599105] |
| activation | 0.514022 | [0.507523, 0.520989] |
| logit | 0.737772 | [0.731531, 0.745957] |
| baseline | 0.744905 | [0.738871, 0.752660] |
| full | 0.758703 | [0.752506, 0.766466] |
| baseline+regime | 0.758703 | [0.752506, 0.766466] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.013798 | [0.011586, 0.016142] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
