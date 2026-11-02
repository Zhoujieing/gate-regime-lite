# gate-regime-lite results

- data: HaluEval `qa`
- pairs: 300, sequences: 600
- layers: [16, 18, 20, 22, 24, 26, 28, 30]
- model: `/home/wyj/models/Qwen3-8B`

## Model comparison (pair-grouped CV)

             model  n_features  auroc  auroc_ci_lo  auroc_ci_hi     ap  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi  delta_vs_b_length  delta_vs_b_length_ci_lo  delta_vs_b_length_ci_hi  delta_vs_length  delta_vs_length_ci_lo  delta_vs_length_ci_hi  p_perm
        baseline_a          12 0.7648       0.7312       0.7995 0.7818         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
   baseline_length           1 0.9394       0.9183       0.9585 0.9308         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
        baseline_b          28 0.8671       0.8389       0.8959 0.8869      0.0000            0.0000            0.0000                NaN                      NaN                      NaN              NaN                    NaN                    NaN     NaN
 baseline_b_length          29 0.9844       0.9734       0.9929 0.9844      0.1173            0.0906            0.1429                NaN                      NaN                      NaN           0.0450                 0.0310                 0.0605     NaN
       regime_only         208 0.9220       0.9001       0.9407 0.9273         NaN               NaN               NaN                NaN                      NaN                      NaN              NaN                    NaN                    NaN  0.0099
regime_only_length         209 0.9667       0.9527       0.9788 0.9621         NaN               NaN               NaN                NaN                      NaN                      NaN           0.0273                 0.0115                 0.0426  0.0099
              full         236 0.9329       0.9123       0.9515 0.9350      0.0658            0.0439            0.0893                NaN                      NaN                      NaN              NaN                    NaN                    NaN  0.0099
       full_length         237 0.9812       0.9721       0.9889 0.9805      0.1141            0.0880            0.1398            -0.0031                  -0.0101                   0.0038           0.0419                 0.0252                 0.0596  0.0099

## Top paired effects (correct - hallucinated)

               feature   n    d_mean        dz     p_wilcox   p_perm  bh_pass  corr_log_len_diff    dz_adj  p_wilcox_adj  bh_pass_adj  auc_oriented
        L24_rho_pp|max 300 -0.035453 -1.608515 7.889031e-50 0.000999     True           0.337649 -1.708874  2.185199e-49         True      0.935600
 L24_pos_mass_frac|max 300 -0.014507 -1.488547 6.024622e-49 0.000999     True           0.435124 -1.653261  1.501367e-49         True      0.922328
L22_gate_open_rate|max 300 -0.030139 -1.414203 5.602672e-46 0.000999     True           0.439142 -1.574104  4.343236e-48         True      0.922011
L24_gate_open_rate|max 300 -0.056298 -1.391774 2.270685e-47 0.000999     True           0.319889 -1.468960  4.609635e-47         True      0.908839
        L16_rho_np|max 300 -0.010989 -1.388036 6.045579e-46 0.000999     True           0.270723 -1.441880  3.801968e-47         True      0.898544
    L30_kappa_echo|max 300 -0.053958 -1.352159 1.174321e-45 0.000999     True           0.341539 -1.438669  4.186461e-47         True      0.900578
        L22_rho_pn|max 300 -0.018369 -1.338416 9.585070e-46 0.000999     True           0.542488 -1.593232  1.333121e-48         True      0.908583
        L16_rho_nn|max 300 -0.012554 -1.319311 4.138994e-45 0.000999     True           0.589129 -1.632731  3.648396e-49         True      0.891011
        L22_rho_pp|max 300 -0.015104 -1.280966 2.234353e-43 0.000999     True           0.327316 -1.355641  4.128607e-45         True      0.898178
       L24_rho_pp|mean 300 -0.019968 -1.209368 5.458700e-38 0.000999     True          -0.163907 -1.225948  6.519388e-39         True      0.897811
        L24_rho_pn|max 300 -0.024227 -1.166541 5.906994e-43 0.000999     True           0.320460 -1.231487  2.234353e-43         True      0.875778
    answer_entropy|max 300 -0.685841 -1.158835 1.034322e-45 0.000999     True           0.054725 -1.160574  1.684055e-46         True      0.892628

## Top length-adjusted paired effects

               feature  d_mean_adj    dz_adj  p_wilcox_adj  p_perm_adj  bh_pass_adj
        L24_rho_pp|max   -0.035453 -1.708874  2.185199e-49    0.000999         True
 L24_pos_mass_frac|max   -0.014507 -1.653261  1.501367e-49    0.000999         True
        L16_rho_nn|max   -0.012554 -1.632731  3.648396e-49    0.000999         True
        L22_rho_pn|max   -0.018369 -1.593232  1.333121e-48    0.000999         True
L22_gate_open_rate|max   -0.030139 -1.574104  4.343236e-48    0.000999         True
L20_gate_open_rate|max   -0.030497 -1.499414  1.461419e-47    0.000999         True
L24_gate_open_rate|max   -0.056298 -1.468960  4.609635e-47    0.000999         True
        L16_rho_np|max   -0.010989 -1.441880  3.801968e-47    0.000999         True
    L30_kappa_echo|max   -0.053958 -1.438669  4.186461e-47    0.000999         True
        L20_rho_pp|max   -0.016751 -1.436643  5.026755e-47    0.000999         True
        L20_rho_pn|max   -0.016268 -1.395065  1.417537e-46    0.000999         True
    L28_kappa_echo|max   -0.065072 -1.391675  1.749758e-46    0.000999         True

## Ablation

           variant             removed  n_features    auroc  delta_vs_full
         no_rho_nn              rho_nn         220 0.933106       0.000233
         no_rho_pn              rho_pn         220 0.933717       0.000844
 no_gate_open_rate      gate_open_rate         220 0.933261       0.000389
     no_kappa_echo          kappa_echo         220 0.935017       0.002144
          no_pi_nn               pi_nn         220 0.933639       0.000767
no_strong_nn_share     strong_nn_share         220 0.933639       0.000767
         no_regime all_regime_features          28 0.867094      -0.065778

## Subsets

     subset  n_pairs  n_sequences  auroc_baseline_b  auroc_full  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi  auroc_baseline_b_length  auroc_full_length  delta_length_vs_b_length  delta_length_ci_lo  delta_length_ci_hi
length_le_2       59          118          0.874318    0.828354   -0.045964         -0.089637         -0.000862                 0.913243           0.855214                 -0.058029           -0.100546           -0.013502
 length_2_4      101          202          0.835016    0.902461    0.067444          0.017337          0.120334                 0.985982           0.967356                 -0.018626           -0.035489           -0.005286
length_gt_4      140          280          0.921071    0.973724    0.052653          0.023571          0.083327                 1.000000           0.997143                 -0.002857           -0.006532           -0.000509
common_lt_3       92          184          0.919660    0.967037    0.047377          0.005305          0.097708                 0.983341           0.979560                 -0.003781           -0.026232            0.021039
common_ge_3      208          416          0.860704    0.914999    0.054295          0.023679          0.083010                 0.986085           0.975777                 -0.010309           -0.017498           -0.004068

## Caveats

- HaluEval measures the verification stage (reading a correct vs hallucinated statement), not free generation.
- Correct answers are much shorter than hallucinated answers (94% of pairs in this sample). Side-specific answer length alone reaches AUROC ~0.94. `regime_only_length` improves on length alone (+0.027), but `baseline_b_length` reaches ~0.984 and `full_length` does not improve on it (delta ~-0.003, CI includes 0). Thus the regime features carry some signal beyond length, but no incremental predictive value beyond baseline_b + length; many paired regime differences do survive length partialling.
- `length_ratio` and `common_len` are pair-level constants and cannot distinguish the two sides; the length-controlled models use `log_answer_len`.
- Pooled AUROC is reported in this file; `scripts/s06_within_pair.py` adds a within-pair concordance check. Under that paired metric, `full_length` vs `baseline_b_length` is -0.010 (95% CI -0.027 to 0.007), so the no-increment conclusion is unchanged.
- `rho_nn` is a mass-weighted regime fraction, not the fraction of neurons whose top-k list is pure echo.