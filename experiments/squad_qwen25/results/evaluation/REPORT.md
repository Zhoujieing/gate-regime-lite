# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.499313 | [0.496613, 0.501716] |
| regime | 0.766987 | [0.765275, 0.769076] |
| activation | 0.601884 | [0.599334, 0.604591] |
| logit | 0.995884 | [0.995698, 0.996032] |
| baseline | 0.996429 | [0.996255, 0.996556] |
| full | 0.997019 | [0.996865, 0.997144] |
| baseline+regime | 0.997019 | [0.996865, 0.997144] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.000590 | [0.000539, 0.000642] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
