# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| regime | 0.770610 | [0.726491, 0.810336] |
| activation | 0.639042 | [0.596520, 0.686688] |
| logit | 0.911565 | [0.887736, 0.940036] |
| baseline | 0.923528 | [0.900919, 0.948089] |
| full | 0.924574 | [0.902717, 0.949265] |
| baseline+regime | 0.924574 | [0.902717, 0.949265] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.001046 | [-0.003831, 0.007019] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
