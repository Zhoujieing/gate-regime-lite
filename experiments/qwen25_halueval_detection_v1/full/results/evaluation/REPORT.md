# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.958277 | [0.955540, 0.960968] |
| regime | 0.940096 | [0.936938, 0.943308] |
| activation | 0.613940 | [0.607579, 0.620567] |
| logit | 0.983529 | [0.981734, 0.985248] |
| baseline | 0.990826 | [0.989570, 0.992091] |
| full | 0.990901 | [0.989618, 0.992207] |
| baseline+regime | 0.990901 | [0.989618, 0.992207] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.000075 | [-0.000171, 0.000334] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
