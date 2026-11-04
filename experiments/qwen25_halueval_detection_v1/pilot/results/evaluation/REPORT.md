# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.964917 | [0.957137, 0.972668] |
| regime | 0.945672 | [0.935834, 0.954915] |
| activation | 0.621377 | [0.600889, 0.641920] |
| logit | 0.984688 | [0.978657, 0.990051] |
| baseline | 0.989763 | [0.984531, 0.994715] |
| full | 0.989819 | [0.984558, 0.994690] |
| baseline+regime | 0.989819 | [0.984558, 0.994690] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| baseline+regime vs baseline | +0.000056 | [-0.000988, 0.001333] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
