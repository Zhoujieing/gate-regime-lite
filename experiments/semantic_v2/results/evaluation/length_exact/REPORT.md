# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.500000 | [0.500000, 0.500000] |
| semantic | 0.538229 | [0.523848, 0.553143] |
| regime | 0.529927 | [0.514867, 0.542450] |
| activation | 0.496339 | [0.485835, 0.512188] |
| logit | 0.534918 | [0.523407, 0.548443] |
| baseline | 0.548388 | [0.536180, 0.560524] |
| full | 0.587364 | [0.574943, 0.598965] |
| regime+semantic | 0.556293 | [0.542795, 0.567722] |
| length+semantic | 0.540738 | [0.526905, 0.554668] |
| baseline+regime | 0.555114 | [0.541508, 0.567803] |
| baseline+semantic | 0.580908 | [0.568582, 0.595764] |
| semantic_pre | 0.547425 | [0.537143, 0.558734] |
| semantic_pre_no_boundary | 0.550582 | [0.538037, 0.564087] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.018064 | [0.006466, 0.029397] |
| length+semantic vs length | +0.040738 | [0.026905, 0.054668] |
| baseline+regime vs baseline | +0.006726 | [-0.002984, 0.013930] |
| baseline+semantic vs baseline | +0.032520 | [0.019783, 0.044358] |
| full vs baseline+semantic | +0.006456 | [-0.002241, 0.013821] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
