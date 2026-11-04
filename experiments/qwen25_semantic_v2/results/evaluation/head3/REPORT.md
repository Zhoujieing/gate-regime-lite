# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.952435 | [0.949292, 0.955173] |
| semantic | 0.702998 | [0.693807, 0.712078] |
| baseline | 0.952435 | [0.949292, 0.955173] |
| full | 0.961279 | [0.958581, 0.963806] |
| length+semantic | 0.961279 | [0.958581, 0.963806] |
| baseline+semantic | 0.961279 | [0.958581, 0.963806] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| length+semantic vs length | +0.008843 | [0.007260, 0.010469] |
| baseline+semantic vs baseline | +0.008843 | [0.007260, 0.010469] |
| full vs baseline+semantic | +0.000000 | [0.000000, 0.000000] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
