# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| semantic | 0.632027 | [0.587624, 0.674117] |
| regime | 0.770610 | [0.726491, 0.810336] |
| activation | 0.639042 | [0.596520, 0.686688] |
| logit | 0.911565 | [0.887736, 0.940036] |
| baseline | 0.923528 | [0.900919, 0.948089] |
| full | 0.919626 | [0.895452, 0.943077] |
| regime+semantic | 0.763978 | [0.719690, 0.800828] |
| length+semantic | 0.630854 | [0.588826, 0.672357] |
| baseline+regime | 0.924574 | [0.902717, 0.949265] |
| baseline+semantic | 0.918580 | [0.895439, 0.943223] |
| semantic_pre | 0.609989 | [0.562687, 0.652229] |
| semantic_pre_no_boundary | 0.533134 | [0.489865, 0.578827] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.131951 | [0.083779, 0.174916] |
| length+semantic vs length | +0.130854 | [0.088826, 0.172357] |
| baseline+regime vs baseline | +0.001046 | [-0.003831, 0.007019] |
| baseline+semantic vs baseline | -0.004948 | [-0.012679, 0.002452] |
| full vs baseline+semantic | +0.001046 | [-0.004926, 0.007118] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
