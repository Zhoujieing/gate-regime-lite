# Evaluation generated from saved OOF predictions

Legacy audit: measurements retain known boundary/label limitations.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| semantic | 0.656183 | [0.612692, 0.691196] |
| regime | 0.651770 | [0.619556, 0.684390] |
| activation | 0.569559 | [0.541206, 0.598138] |
| baseline | 0.569712 | [0.540326, 0.597353] |
| full | 0.676360 | [0.644663, 0.705678] |
| regime+semantic | 0.674446 | [0.640361, 0.705024] |
| length+semantic | 0.657050 | [0.614538, 0.689280] |
| baseline+regime | 0.655239 | [0.624725, 0.689736] |
| baseline+semantic | 0.665162 | [0.630793, 0.700748] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.018263 | [-0.001005, 0.044324] |
| length+semantic vs length | +0.157050 | [0.114538, 0.189280] |
| baseline+regime vs baseline | +0.085527 | [0.058458, 0.115950] |
| baseline+semantic vs baseline | +0.095449 | [0.058128, 0.135678] |
| full vs baseline+semantic | +0.011198 | [-0.003865, 0.026865] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
