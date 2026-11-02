# gate-regime-lite results

- data: HaluEval `qa`
- pairs: 20, sequences: 40
- layers: [16, 18, 20, 22, 24, 26, 28, 30]
- model: `/home/wyj/models/Qwen3-8B`

## Model comparison (pair-grouped CV)

      model  n_pairs  n_sequences  n_features  auroc       ap  auroc_ci_lo  auroc_ci_hi  cv_folds  delta_vs_a  delta_vs_a_ci_lo  delta_vs_a_ci_hi  delta_vs_b  delta_vs_b_ci_lo  delta_vs_b_ci_hi   p_perm
 baseline_a       20           40          12 0.7350 0.771313     0.558312     0.896312         5         NaN               NaN               NaN         NaN               NaN               NaN      NaN
 baseline_b       20           40          28 0.7800 0.763068     0.654875     0.888937         5      0.0450         -0.055500          0.127625         NaN               NaN               NaN      NaN
       full       20           40         236 0.8675 0.809505     0.747250     0.972750         5      0.1325          0.007250          0.227750      0.0875         -0.025000          0.156437 0.047619
full_length       20           40         238 0.8675 0.810756     0.748437     0.972750         5      0.1325          0.015937          0.227750      0.0875         -0.020125          0.152500 0.047619

## Top paired effects (correct - hallucinated)

               feature  n      d_mean        dz  p_wilcox   p_perm  bh_pass  auc_oriented
        L16_rho_np|max 20   -0.011626 -1.645891  0.000002 0.009901     True        0.9275
 L24_pos_mass_frac|max 20   -0.014702 -1.461029  0.000010 0.009901     True        0.9225
      L28_abs_mass|max 20 -456.784326 -1.433187  0.000013 0.009901     True        0.9100
        L24_rho_pp|max 20   -0.028290 -1.410781  0.000063 0.009901     True        0.8450
    L30_kappa_echo|max 20   -0.055941 -1.323564  0.000019 0.009901     True        0.9225
    answer_entropy|max 20   -0.593284 -1.291088  0.000036 0.009901     True        0.8875
        L20_rho_pn|max 20   -0.014133 -1.247095  0.000019 0.009901     True        0.7950
 L26_neg_mass_frac|max 20   -0.011119 -1.244018  0.000036 0.009901     True        0.9000
L24_gate_open_rate|max 20   -0.043932 -1.238717  0.000134 0.009901     True        0.8325
 L20_neg_mass_frac|max 20   -0.005862 -1.226320  0.000036 0.009901     True        0.8075
        L22_rho_pn|max 20   -0.018598 -1.205651  0.000210 0.009901     True        0.8700
 L28_pos_mass_frac|max 20   -0.012518 -1.203217  0.000036 0.009901     True        0.8775

## Ablation

           variant             removed  n_features  auroc  delta_vs_full
         no_rho_nn              rho_nn         220 0.8700         0.0025
         no_rho_pn              rho_pn         220 0.8700         0.0025
 no_gate_open_rate      gate_open_rate         220 0.8700         0.0025
     no_kappa_echo          kappa_echo         220 0.8675         0.0000
          no_pi_nn               pi_nn         220 0.8700         0.0025
no_strong_nn_share     strong_nn_share         220 0.8700         0.0025
         no_regime all_regime_features          28 0.7800        -0.0875

## Subsets

     subset  n_pairs  n_sequences    auroc       ap  auroc_ci_lo  auroc_ci_hi
length_gt_4       11           22 0.818182 0.713502     0.595041      1.00000
common_lt_3        7           14 0.918367 0.932540     0.673469      1.00000
common_ge_3       13           26 0.834320 0.806619     0.638905      0.95858

## Caveats

- HaluEval measures the verification stage (reading a correct vs hallucinated statement), not free generation.
- Correct answers are much shorter than hallucinated answers; prefix alignment and length controls reduce but do not eliminate this confound.
- Single model, single dataset, no intervention/SAE/attention analysis.
- `rho_nn` is a mass-weighted regime fraction, not the fraction of neurons whose top-k list is pure echo.