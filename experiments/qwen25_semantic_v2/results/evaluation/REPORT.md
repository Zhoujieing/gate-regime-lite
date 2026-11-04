# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.958332 | [0.955825, 0.961066] |
| semantic | 0.912123 | [0.907950, 0.914849] |
| regime | 0.940080 | [0.936387, 0.943120] |
| activation | 0.613835 | [0.608301, 0.620104] |
| logit | 0.983431 | [0.981646, 0.984958] |
| baseline | 0.990892 | [0.989718, 0.992050] |
| full | 0.991419 | [0.990135, 0.992598] |
| regime+semantic | 0.965161 | [0.962682, 0.967496] |
| length+semantic | 0.972108 | [0.969552, 0.974368] |
| baseline+regime | 0.990970 | [0.989706, 0.992064] |
| baseline+semantic | 0.991365 | [0.990091, 0.992592] |
| semantic_pre | 0.923690 | [0.920401, 0.926558] |
| semantic_pre_no_boundary | 0.924268 | [0.920338, 0.927326] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.053038 | [0.050368, 0.056434] |
| length+semantic vs length | +0.013776 | [0.012272, 0.015069] |
| baseline+regime vs baseline | +0.000078 | [-0.000254, 0.000278] |
| baseline+semantic vs baseline | +0.000473 | [0.000183, 0.000740] |
| full vs baseline+semantic | +0.000054 | [-0.000248, 0.000231] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
