# Evaluation generated from saved OOF predictions

Legacy audit: measurements retain known boundary/label limitations.

All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.

| Model | AUROC | Bootstrap 95% CI |
|---|---:|---|
| length | 0.958332 | [0.955825, 0.961066] |
| semantic | 0.940434 | [0.937212, 0.943818] |
| regime | 0.813444 | [0.808352, 0.818515] |
| activation | 0.658146 | [0.652798, 0.662735] |
| baseline | 0.959392 | [0.957105, 0.961944] |
| full | 0.976425 | [0.974160, 0.978572] |
| regime+semantic | 0.956604 | [0.953956, 0.959318] |
| length+semantic | 0.972942 | [0.970721, 0.975101] |
| baseline+regime | 0.971415 | [0.969177, 0.973792] |
| baseline+semantic | 0.972988 | [0.970726, 0.975175] |

| Comparison | Delta AUROC | Bootstrap 95% CI |
|---|---:|---|
| regime+semantic vs semantic | +0.016170 | [0.014288, 0.018099] |
| length+semantic vs length | +0.014610 | [0.013299, 0.015836] |
| baseline+regime vs baseline | +0.012022 | [0.010804, 0.013160] |
| baseline+semantic vs baseline | +0.013596 | [0.012363, 0.014702] |
| full vs baseline+semantic | +0.003437 | [0.002711, 0.004270] |

Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.
Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.
No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism.
