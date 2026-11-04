# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.945000 | [0.842500, 1.000000] |
| regime | 0.940000 | [0.852500, 1.000000] |
| activation | 0.605000 | [0.409937, 0.792500] |
| logit | 0.960000 | [0.912500, 0.997500] |
| baseline | 0.955000 | [0.887500, 1.000000] |
| full | 0.972500 | [0.902500, 1.000000] |
| baseline+regime | 0.972500 | [0.902500, 1.000000] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.017500 | [0.000000, 0.040000] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
