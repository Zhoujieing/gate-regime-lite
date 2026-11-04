# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.557363 | [0.551866, 0.563292] |
| semantic | 0.574846 | [0.567924, 0.582555] |
| baseline | 0.557363 | [0.551866, 0.563292] |
| full | 0.590517 | [0.583443, 0.598065] |
| length+semantic | 0.590517 | [0.583443, 0.598065] |
| baseline+semantic | 0.590517 | [0.583443, 0.598065] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| length+semantic vs length | +0.033154 | [0.026492, 0.040237] |
| baseline+semantic vs baseline | +0.033154 | [0.026492, 0.040237] |
| full vs baseline+semantic | +0.000000 | [0.000000, 0.000000] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
