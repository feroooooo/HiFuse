#!/usr/bin/env bash
set -euo pipefail

read -ra SEEDS <<< "${SEEDS:-2026 2027 2028 2029 2030}"
CONFIG_ROOT=configs/analysis/ablation/inter
SUMMARY_RESULT_ROOT=results/analysis/ablation/inter
CONFIGS=(
  "configs/analysis/ablation/inter/main_result.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/eva02_only_model.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/internvit_only_model.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/final_only_layers.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/intermediate_only_layers.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/raw_only_priors.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/gaussianblur_only_priors.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/foveablur_only_priors.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/single_raw_feature_baseline.yaml"
  "configs/analysis/ablation/inter/ablations/A_image_candidate_sources/single_raw_intermediate_layer_baseline.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B1_prior_level/prior_element_wise_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B1_prior_level/prior_mean_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B2_layer_level/layer_element_wise_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B2_layer_level/layer_mean_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B2_layer_level/layer_scalar_weight_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B3_model_score_level/score_mean_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/B3_model_score_level/model_feature_scalar_weight_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/all_levels_mean_fusion.yaml"
  "configs/analysis/ablation/inter/ablations/B_level_wise_fusion/flat_concat.yaml"
  "configs/analysis/ablation/inter/ablations/C_auxiliary_loss/auxiliary_loss_off.yaml"
  "configs/analysis/ablation/inter/ablations/E_normalization_temperature/eeg_score_l2norm_on.yaml"
  "configs/analysis/ablation/inter/ablations/E_normalization_temperature/image_feature_l2norm_on.yaml"
  "configs/analysis/ablation/inter/ablations/E_normalization_temperature/image_score_l2norm_off.yaml"
  "configs/analysis/ablation/inter/ablations/E_normalization_temperature/init_temperature_0.04.yaml"
  "configs/analysis/ablation/inter/ablations/E_normalization_temperature/init_temperature_0.07.yaml"
  "configs/analysis/ablation/inter/ablations/E_normalization_temperature/learnable_temperature.yaml"
  "configs/analysis/ablation/inter/ablations/F_layer_adapter_dropout/F1_mlp_adapter_variants/mlp_gelu_ln.yaml"
  "configs/analysis/ablation/inter/ablations/F_layer_adapter_dropout/F1_mlp_adapter_variants/mlp_gelu.yaml"
  "configs/analysis/ablation/inter/ablations/F_layer_adapter_dropout/F2_mlp_dropout_sensitivity/mlp_dropout_0.3.yaml"
  "configs/analysis/ablation/inter/ablations/F_layer_adapter_dropout/F2_mlp_dropout_sensitivity/mlp_dropout_0.5.yaml"
  "configs/analysis/ablation/inter/ablations/F_layer_adapter_dropout/F2_mlp_dropout_sensitivity/mlp_dropout_0.85.yaml"
)

for seed in "${SEEDS[@]}"; do
  echo "[seed] ${seed}"
  for config in "${CONFIGS[@]}"; do
    echo "[run] seed=${seed} config=${config}"
    SEED="$seed" CONFIG="$config" bash scripts/retrieval/train.sh
  done
done

case "${DRY_RUN:-}" in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) exit 0 ;;
esac

python -m analysis.compute_seed_results \
  --config-root "$CONFIG_ROOT" \
  --result-root "$SUMMARY_RESULT_ROOT" \
  --seeds "${SEEDS[@]}"
