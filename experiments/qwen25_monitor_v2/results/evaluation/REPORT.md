# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.958332 | [0.955825, 0.961066] |
| regime | 0.940080 | [0.936387, 0.943120] |
| activation | 0.613835 | [0.608301, 0.620104] |
| logit | 0.983431 | [0.981646, 0.984958] |
| baseline | 0.990892 | [0.989718, 0.992050] |
| full | 0.990970 | [0.989706, 0.992064] |
| baseline+regime | 0.990970 | [0.989706, 0.992064] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.000078 | [-0.000254, 0.000278] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
