# Evaluation generated from saved OOF predictions

Protocol v2; development evaluation, not independent confirmation.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.701101 | [0.696235, 0.706402] |
| semantic | 0.610646 | [0.604188, 0.616263] |
| regime | 0.613842 | [0.608584, 0.619381] |
| activation | 0.538080 | [0.533060, 0.543300] |
| logit | 0.707500 | [0.702156, 0.713416] |
| baseline | 0.721192 | [0.715429, 0.727230] |
| full | 0.756513 | [0.751239, 0.762434] |
| regime+semantic | 0.669462 | [0.662762, 0.674951] |
| length+semantic | 0.732350 | [0.727107, 0.737938] |
| baseline+regime | 0.728710 | [0.723481, 0.734599] |
| baseline+semantic | 0.743766 | [0.738588, 0.749732] |
| semantic_pre | 0.590310 | [0.584224, 0.595489] |
| semantic_pre_no_boundary | 0.617213 | [0.611321, 0.623037] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.058816 | [0.054244, 0.063315] |
| length+semantic vs length | +0.031250 | [0.028614, 0.033642] |
| baseline+regime vs baseline | +0.007519 | [0.006093, 0.008927] |
| baseline+semantic vs baseline | +0.022574 | [0.020187, 0.024867] |
| full vs baseline+semantic | +0.012747 | [0.010820, 0.014404] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
