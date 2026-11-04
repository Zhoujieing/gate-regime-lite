# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| regime | 0.697778 | [0.604444, 0.831111] |
| activation | 0.764444 | [0.608889, 0.915556] |
| logit | 0.902222 | [0.773222, 1.000000] |
| baseline | 0.920000 | [0.822222, 1.000000] |
| full | 0.866667 | [0.746667, 0.982222] |
| baseline+regime | 0.866667 | [0.746667, 0.982222] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | -0.053333 | [-0.164444, 0.048889] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
