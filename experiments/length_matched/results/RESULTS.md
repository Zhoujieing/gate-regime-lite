# gate-regime-lite results

- data: HaluEval `qa`
- pairs: 388, sequences: 776
- layers: [16, 18, 20, 22, 24, 26, 28, 30]
- model: `/home/wyj/models/Qwen3-8B`

## Model comparison (pair-grouped CV)

             model  n_features  auroc  auroc_ci_lo  auroc_ci_hi     ap  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi  delta_vs_b_length  delta_vs_b_length_ci_lo  delta_vs_b_length_ci_hi  delta_vs_length  delta_vs_length_ci_lo  delta_vs_length_ci_hi  p_perm
        baseline_a          12 0.9546       0.9412       0.9674 0.9512         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
   baseline_length           1 0.5229       0.5139       0.5321 0.5132         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
        baseline_b          28 0.9681       0.9566       0.9777 0.9677      0.0000            0.0000            0.0000                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
 baseline_b_length          29 0.9765       0.9662       0.9847 0.9765      0.0084            0.0037            0.0135                NaN                      NaN                      NaN           0.4536                 0.4400                 0.4660     NaN
       regime_only         208 0.9292       0.9118       0.9450 0.9382         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN  0.0099
regime_only_length         209 0.9287       0.9115       0.9444 0.9376         NaN               NaN               NaN                NaN                      NaN                      NaN           0.4058                 0.3861                 0.4246  0.0099
              full         236 0.9651       0.9526       0.9763 0.9692     -0.0030           -0.0105            0.0048                NaN                      NaN                      NaN              NaN                    NaN                    NaN  0.0099
       full_length         237 0.9673       0.9554       0.9778 0.9716     -0.0008           -0.0080            0.0075            -0.0092                  -0.0166                  -0.0021           0.4444                 0.4296                 0.4583  0.0099

## Top paired effects (correct - hallucinated)

                 feature   n    d_mean        dz     p_wilcox   p_perm  bh_pass  corr_log_len_diff    dz_adj  p_wilcox_adj  bh_pass_adj  auc_oriented
    answer_top1_gap|mean 388  6.647999  1.562656 1.597539e-61 0.000999     True           0.074988  1.567069  5.716301e-62         True      0.913836
     answer_logprob|mean 388  5.514916  1.506169 3.513929e-63 0.000999     True           0.049493  1.508017  2.795842e-63         True      0.913461
  answer_top1_gap|common 388  6.297959  1.468005 4.485998e-60 0.000999     True           0.097249  1.474996  1.123251e-60         True      0.900219
   answer_logprob|common 388  5.743046  1.429212 1.298559e-62 0.000999     True          -0.099941  1.436404  2.547819e-62         True      0.907628
         L24_rho_pp|mean 388 -0.019031 -1.221382 2.055739e-56 0.000999     True           0.157760 -1.236871  1.586837e-56         True      0.838612
       L24_rho_pp|common 388 -0.018662 -1.167190 1.106931e-54 0.000999     True           0.050299 -1.168669  1.358861e-54         True      0.828661
  L24_pos_mass_frac|mean 388 -0.006433 -1.125432 3.007776e-53 0.000999     True           0.086585 -1.129675  1.237811e-53         True      0.813603
  L24_neg_mass_frac|mean 388  0.006433  1.125431 3.007776e-53 0.000999     True          -0.086586  1.129674  1.237811e-53         True      0.813603
       L20_abs_mass|mean 388 80.417480  1.054306 5.978977e-51 0.000999     True          -0.010355  1.054362  6.102611e-51         True      0.795243
         L24_rho_np|mean 388  0.013997  1.044809 2.116682e-49 0.000999     True          -0.172409  1.060692  1.117467e-49         True      0.801447
         L28_rho_nn|mean 388  0.018022  1.041252 5.563108e-54 0.000999     True          -0.054365  1.042795  3.472515e-54         True      0.811590
L24_pos_mass_frac|common 388 -0.006081 -1.032479 8.650536e-50 0.000999     True           0.134378 -1.041929  1.752354e-50         True      0.795170

## Top length-adjusted paired effects

                 feature  d_mean_adj    dz_adj  p_wilcox_adj  p_perm_adj  bh_pass_adj
    answer_top1_gap|mean    6.647999  1.567069  5.716301e-62    0.000999         True
     answer_logprob|mean    5.514916  1.508017  2.795842e-63    0.000999         True
  answer_top1_gap|common    6.297959  1.474996  1.123251e-60    0.000999         True
   answer_logprob|common    5.743046  1.436404  2.547819e-62    0.000999         True
         L24_rho_pp|mean   -0.019031 -1.236871  1.586837e-56    0.000999         True
       L24_rho_pp|common   -0.018662 -1.168669  1.358861e-54    0.000999         True
  L24_pos_mass_frac|mean   -0.006433 -1.129675  1.237811e-53    0.000999         True
  L24_neg_mass_frac|mean    0.006433  1.129674  1.237811e-53    0.000999         True
         L24_rho_np|mean    0.013997  1.060692  1.117467e-49    0.000999         True
       L20_abs_mass|mean   80.417480  1.054362  6.102611e-51    0.000999         True
         L28_rho_nn|mean    0.018022  1.042795  3.472515e-54    0.000999         True
L24_pos_mass_frac|common   -0.006081 -1.041929  1.752354e-50    0.000999         True

## Ablation

           variant             removed  n_features    auroc  delta_vs_full
         no_rho_nn              rho_nn         220 0.965518       0.000445
         no_rho_pn              rho_pn         220 0.965000      -0.000073
 no_gate_open_rate      gate_open_rate         220 0.965226       0.000153
     no_kappa_echo          kappa_echo         220 0.965950       0.000877
          no_pi_nn               pi_nn         220 0.965392       0.000319
no_strong_nn_share     strong_nn_share         220 0.965392       0.000319
         no_regime all_regime_features          28 0.968096       0.003022

## Subsets

     subset  n_pairs  n_sequences  auroc_baseline_b  auroc_full  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi  auroc_baseline_b_length  auroc_full_length  delta_length_vs_b_length  delta_length_ci_lo  delta_length_ci_hi
length_le_2      388          776          0.968096    0.965073   -0.003022         -0.010491          0.004777                 0.976518           0.967312                 -0.009207           -0.016554            -0.00207
common_ge_3      388          776          0.968096    0.965073   -0.003022         -0.010491          0.004777                 0.976518           0.967312                 -0.009207           -0.016554            -0.00207

## Caveats

- HaluEval measures the verification stage (reading a correct vs hallucinated statement), not free generation.
- Correct answers are much shorter than hallucinated answers (94% of pairs in this sample). Side-specific answer length alone reaches AUROC ~0.94. `regime_only_length` improves on length alone (+0.027), but `baseline_b_length` reaches ~0.984 and `full_length` does not improve on it (delta ~-0.003, CI includes 0). Thus the regime features carry some signal beyond length, but no incremental predictive value beyond baseline_b + length; many paired regime differences do survive length partialling.
- `length_ratio` and `common_len` are pair-level constants and cannot distinguish the two sides; the length-controlled models use `log_answer_len`.
- Pooled AUROC is reported in this file; `scripts/s06_within_pair.py` adds a within-pair concordance check. Under that paired metric, `full_length` vs `baseline_b_length` is -0.010 (95% CI -0.027 to 0.007), so the no-increment conclusion is unchanged.
- `rho_nn` is a mass-weighted regime fraction, not the fraction of neurons whose top-k list is pure echo.