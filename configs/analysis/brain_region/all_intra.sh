#!/usr/bin/env bash
set -euo pipefail

read -ra SEEDS <<< "${SEEDS:-2026 2027 2028 2029 2030}"
CONFIG_ROOT=configs/analysis/brain_region/intra
SUMMARY_RESULT_ROOT=results/analysis/brain_region/intra
SAVE_WEIGHTS_SEED=2026
SAVE_WEIGHTS_DIR=tmp/brain_region_save_weights

for seed in "${SEEDS[@]}"; do
  for config in "$CONFIG_ROOT"/*.yaml; do
    stem=$(basename "$config" .yaml)
    if [[ "$seed" == "$SAVE_WEIGHTS_SEED" ]]; then
      mkdir -p "$SAVE_WEIGHTS_DIR"
      run_config="$SAVE_WEIGHTS_DIR/$(basename "$config")"
      sed -e "s|^profile: auto$|profile: analysis_brain_region_intra_${stem}|" \
          -e "s|^    output_dir: auto$|    output_dir: \${RESULT_ROOT}/analysis/brain_region/intra/${stem}|" \
          -e 's|^    save_weights: false$|    save_weights: true|' "$config" > "$run_config"
    else
      run_config="$config"
    fi
    echo "[run] seed=${seed} config=${run_config}"
    SEED="$seed" CONFIG="$run_config" bash scripts/retrieval/train.sh
  done
done

case "${DRY_RUN:-}" in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) exit 0 ;;
esac

python -m analysis.compute_seed_results \
  --config-root "$CONFIG_ROOT" \
  --result-root "$SUMMARY_RESULT_ROOT" \
  --seeds "${SEEDS[@]}"
