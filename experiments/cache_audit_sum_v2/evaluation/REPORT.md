# Evaluation generated from saved OOF predictions

Legacy audit: measurements retain known boundary/label limitations.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.557363 | [0.551866, 0.563292] |
| regime | 0.588126 | [0.581814, 0.593647] |
| activation | 0.520488 | [0.515192, 0.525150] |
| logit | 0.751358 | [0.745322, 0.757412] |
| baseline | 0.758281 | [0.752414, 0.764250] |
| full | 0.769009 | [0.763606, 0.774857] |
| baseline+regime | 0.769009 | [0.763606, 0.774857] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.010728 | [0.008762, 0.012623] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
