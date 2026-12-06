#!/usr/bin/env bash
set -euo pipefail

read -ra SEEDS <<< "${SEEDS:-2026 2027 2028 2029 2030}"
CONFIG_ROOT=configs/analysis/single_ensemble/intra
SUMMARY_RESULT_ROOT=results/analysis/single_ensemble/intra

for seed in "${SEEDS[@]}"; do
  for config in "$CONFIG_ROOT"/models/singles/*.yaml "$CONFIG_ROOT"/models/single_param_matched.yaml; do
    echo "[run] seed=${seed} config=${config}"
    SEED="$seed" CONFIG="$config" bash scripts/retrieval/train.sh
  done
done

case "${DRY_RUN:-}" in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) exit 0 ;;
esac

python -m analysis.compute_seed_results \
  --config-root "$CONFIG_ROOT/models" \
  --result-root "$SUMMARY_RESULT_ROOT/models" \
  --seeds "${SEEDS[@]}"
bash scripts/analysis/analyze.sh eval_ensemble --config "$CONFIG_ROOT/eval.yaml" --seeds "${SEEDS[@]}"
