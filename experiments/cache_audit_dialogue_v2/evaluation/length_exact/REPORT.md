# Evaluation generated from saved OOF predictions

Legacy audit: measurements retain known boundary/label limitations.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| regime | 0.529927 | [0.514867, 0.542450] |
| activation | 0.496339 | [0.485835, 0.512188] |
| logit | 0.534918 | [0.523407, 0.548443] |
| baseline | 0.548388 | [0.536180, 0.560524] |
| full | 0.555114 | [0.541508, 0.567803] |
| baseline+regime | 0.555114 | [0.541508, 0.567803] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.006726 | [-0.002984, 0.013930] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
