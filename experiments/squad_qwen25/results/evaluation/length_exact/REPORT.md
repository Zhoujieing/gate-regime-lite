# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| regime | 0.756924 | [0.750764, 0.762374] |
| activation | 0.623275 | [0.616289, 0.629538] |
| logit | 0.995998 | [0.995437, 0.996549] |
| baseline | 0.996252 | [0.995742, 0.996754] |
| full | 0.996958 | [0.996453, 0.997408] |
| baseline+regime | 0.996958 | [0.996453, 0.997408] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.000706 | [0.000519, 0.000879] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
