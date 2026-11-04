# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.699022 | [0.694423, 0.704317] |
| semantic | 0.629609 | [0.623336, 0.634976] |
| baseline | 0.699022 | [0.694423, 0.704317] |
| full | 0.728753 | [0.724025, 0.734003] |
| length+semantic | 0.728753 | [0.724025, 0.734003] |
| baseline+semantic | 0.728753 | [0.724025, 0.734003] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| length+semantic vs length | +0.029732 | [0.026847, 0.032415] |
| baseline+semantic vs baseline | +0.029732 | [0.026847, 0.032415] |
| full vs baseline+semantic | +0.000000 | [0.000000, 0.000000] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
