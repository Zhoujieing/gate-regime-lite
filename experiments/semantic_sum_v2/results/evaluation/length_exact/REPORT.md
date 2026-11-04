# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| semantic | 0.745886 | [0.738515, 0.752715] |
| regime | 0.590573 | [0.582183, 0.599105] |
| activation | 0.514022 | [0.507523, 0.520989] |
| logit | 0.737772 | [0.731531, 0.745957] |
| baseline | 0.744905 | [0.738871, 0.752660] |
| full | 0.846883 | [0.840858, 0.854172] |
| regime+semantic | 0.759194 | [0.752603, 0.766401] |
| length+semantic | 0.745967 | [0.738790, 0.752901] |
| baseline+regime | 0.758703 | [0.752506, 0.766466] |
| baseline+semantic | 0.838778 | [0.832611, 0.845647] |
| semantic_pre | 0.744101 | [0.737088, 0.750884] |
| semantic_pre_no_boundary | 0.744161 | [0.736676, 0.751103] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.013308 | [0.011110, 0.015783] |
| length+semantic vs length | +0.245967 | [0.238790, 0.252901] |
| baseline+regime vs baseline | +0.013798 | [0.011586, 0.016142] |
| baseline+semantic vs baseline | +0.093873 | [0.088200, 0.099175] |
| full vs baseline+semantic | +0.008105 | [0.006805, 0.009642] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
