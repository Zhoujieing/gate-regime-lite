# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.557363 | [0.551866, 0.563292] |
| semantic | 0.739865 | [0.733940, 0.745788] |
| regime | 0.588126 | [0.581814, 0.593647] |
| activation | 0.520488 | [0.515192, 0.525150] |
| logit | 0.751358 | [0.745322, 0.757412] |
| baseline | 0.758281 | [0.752414, 0.764250] |
| full | 0.853731 | [0.849653, 0.858471] |
| regime+semantic | 0.753468 | [0.748316, 0.758388] |
| length+semantic | 0.751017 | [0.745202, 0.756930] |
| baseline+regime | 0.769009 | [0.763606, 0.774857] |
| baseline+semantic | 0.847166 | [0.842534, 0.852448] |
| semantic_pre | 0.735045 | [0.729458, 0.740613] |
| semantic_pre_no_boundary | 0.729054 | [0.722726, 0.734827] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.013603 | [0.011008, 0.015232] |
| length+semantic vs length | +0.193654 | [0.186877, 0.202055] |
| baseline+regime vs baseline | +0.010728 | [0.008762, 0.012623] |
| baseline+semantic vs baseline | +0.088885 | [0.085025, 0.093639] |
| full vs baseline+semantic | +0.006565 | [0.005166, 0.007793] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
