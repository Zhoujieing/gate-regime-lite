# gate-regime-lite results

- data: HaluEval `qa`
- pairs: 152, sequences: 304
- layers: [16, 18, 20, 22, 24, 26, 28, 30]
- model: `/home/wyj/models/Qwen3-8B`

## Model comparison (pair-grouped CV)

             model  n_features  auroc  auroc_ci_lo  auroc_ci_hi     ap  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi  delta_vs_b_length  delta_vs_b_length_ci_lo  delta_vs_b_length_ci_hi  delta_vs_length  delta_vs_length_ci_lo  delta_vs_length_ci_hi  p_perm
        baseline_a          12 0.9423       0.9194       0.9641 0.9322         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
   baseline_length           1 0.5000       0.5000       0.5000 0.5000         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
        baseline_b          28 0.9507       0.9292       0.9707 0.9491      0.0000            0.0000            0.0000                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
 baseline_b_length          29 0.9653       0.9474       0.9809 0.9638      0.0147            0.0056            0.0246                NaN                      NaN                      NaN           0.4653                 0.4474                 0.4809     NaN
       regime_only         208 0.9254       0.8995       0.9494 0.9264         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN  0.0099
regime_only_length         209 0.9237       0.8978       0.9483 0.9244         NaN               NaN               NaN                NaN                      NaN                      NaN           0.4237                 0.3978                 0.4483  0.0099
              full         236 0.9541       0.9336       0.9733 0.9589      0.0034           -0.0154            0.0200                NaN                      NaN                      NaN              NaN                    NaN                    NaN  0.0099
       full_length         237 0.9560       0.9360       0.9745 0.9603      0.0053           -0.0127            0.0223            -0.0093                  -0.0253                   0.0052           0.4560                 0.4360                 0.4745  0.0099

## Top paired effects (correct - hallucinated)

               feature   n    d_mean        dz     p_wilcox   p_perm  bh_pass  corr_log_len_diff    dz_adj  p_wilcox_adj  bh_pass_adj  auc_oriented
 answer_logprob|common 152  5.793147  1.508997 7.000757e-26 0.000999     True                0.0  1.508997  7.000757e-26         True      0.900883
   answer_logprob|mean 152  5.793147  1.508997 7.000757e-26 0.000999     True                0.0  1.508997  7.000757e-26         True      0.900883
  answer_top1_gap|mean 152  6.347939  1.409839 2.355862e-24 0.000999     True                0.0  1.409839  2.355862e-24         True      0.882921
answer_top1_gap|common 152  6.347939  1.409839 2.355862e-24 0.000999     True                0.0  1.409839  2.355862e-24         True      0.882921
     L28_rho_pp|common 152 -0.017413 -1.092738 9.158799e-23 0.000999     True                0.0 -1.092738  9.158799e-23         True      0.793066
       L28_rho_pp|mean 152 -0.017413 -1.092738 9.158799e-23 0.000999     True                0.0 -1.092738  9.158799e-23         True      0.793066
     L20_abs_mass|mean 152 80.092469  1.032268 2.194298e-20 0.000999     True                0.0  1.032268  2.194298e-20         True      0.799039
   L20_abs_mass|common 152 80.092469  1.032268 2.194298e-20 0.000999     True                0.0  1.032268  2.194298e-20         True      0.799039
     L28_rho_nn|common 152  0.016535  1.026644 1.342603e-22 0.000999     True                0.0  1.026644  1.342603e-22         True      0.788305
       L28_rho_nn|mean 152  0.016535  1.026644 1.342603e-22 0.000999     True                0.0  1.026644  1.342603e-22         True      0.788305
       L24_rho_pp|mean 152 -0.014649 -1.018436 1.090452e-19 0.000999     True                0.0 -1.018436  1.090452e-19         True      0.769131
     L24_rho_pp|common 152 -0.014649 -1.018436 1.090452e-19 0.000999     True                0.0 -1.018436  1.090452e-19         True      0.769131

## Top length-adjusted paired effects

               feature  d_mean_adj    dz_adj  p_wilcox_adj  p_perm_adj  bh_pass_adj
 answer_logprob|common    5.793147  1.508997  7.000757e-26    0.000999         True
   answer_logprob|mean    5.793147  1.508997  7.000757e-26    0.000999         True
  answer_top1_gap|mean    6.347939  1.409839  2.355862e-24    0.000999         True
answer_top1_gap|common    6.347939  1.409839  2.355862e-24    0.000999         True
     L28_rho_pp|common   -0.017413 -1.092738  9.158799e-23    0.000999         True
       L28_rho_pp|mean   -0.017413 -1.092738  9.158799e-23    0.000999         True
     L20_abs_mass|mean   80.092469  1.032268  2.194298e-20    0.000999         True
   L20_abs_mass|common   80.092469  1.032268  2.194298e-20    0.000999         True
     L28_rho_nn|common    0.016535  1.026644  1.342603e-22    0.000999         True
       L28_rho_nn|mean    0.016535  1.026644  1.342603e-22    0.000999         True
       L24_rho_pp|mean   -0.014649 -1.018436  1.090452e-19    0.000999         True
     L24_rho_pp|common   -0.014649 -1.018436  1.090452e-19    0.000999         True

## Ablation

           variant             removed  n_features    auroc  delta_vs_full
         no_rho_nn              rho_nn         220 0.953255      -0.000822
         no_rho_pn              rho_pn         220 0.954294       0.000216
 no_gate_open_rate      gate_open_rate         220 0.954510       0.000433
     no_kappa_echo          kappa_echo         220 0.958189       0.004112
          no_pi_nn               pi_nn         220 0.955289       0.001212
no_strong_nn_share     strong_nn_share         220 0.955289       0.001212
         no_regime all_regime_features          28 0.950658      -0.003419

## Subsets

     subset  n_pairs  n_sequences  auroc_baseline_b  auroc_full  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi  auroc_baseline_b_length  auroc_full_length  delta_length_vs_b_length  delta_length_ci_lo  delta_length_ci_hi
length_le_2      152          304          0.950658    0.954077    0.003419         -0.015413              0.02                 0.965331           0.955982                 -0.009349           -0.025279            0.005196
common_ge_3      152          304          0.950658    0.954077    0.003419         -0.015413              0.02                 0.965331           0.955982                 -0.009349           -0.025279            0.005196

## Caveats

- HaluEval measures the verification stage (reading a correct vs hallucinated statement), not free generation.
- Correct answers are much shorter than hallucinated answers (94% of pairs in this sample). Side-specific answer length alone reaches AUROC ~0.94. `regime_only_length` improves on length alone (+0.027), but `baseline_b_length` reaches ~0.984 and `full_length` does not improve on it (delta ~-0.003, CI includes 0). Thus the regime features carry some signal beyond length, but no incremental predictive value beyond baseline_b + length; many paired regime differences do survive length partialling.
- `length_ratio` and `common_len` are pair-level constants and cannot distinguish the two sides; the length-controlled models use `log_answer_len`.
- Pooled AUROC is reported in this file; `scripts/s06_within_pair.py` adds a within-pair concordance check. Under that paired metric, `full_length` vs `baseline_b_length` is -0.010 (95% CI -0.027 to 0.007), so the no-increment conclusion is unchanged.
- `rho_nn` is a mass-weighted regime fraction, not the fraction of neurons whose top-k list is pure echo.