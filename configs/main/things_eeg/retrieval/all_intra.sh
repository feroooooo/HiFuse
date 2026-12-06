#!/usr/bin/env bash
set -euo pipefail

read -ra SEEDS <<< "${SEEDS:-2026 2027 2028 2029 2030}"
CONFIG_ROOT=configs/main/things_eeg/retrieval/intra
SUMMARY_RESULT_ROOT=results/main/things_eeg/retrieval/intra

for seed in "${SEEDS[@]}"; do
  for model in single hifuse; do
    echo "[run] seed=${seed} model=${model}"
    SEED="$seed" CONFIG="$CONFIG_ROOT/$model.yaml" bash scripts/retrieval/train.sh
  done
done

case "${DRY_RUN:-}" in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) exit 0 ;;
esac

python -m analysis.compute_seed_results \
  --config-root "$CONFIG_ROOT" \
  --result-root "$SUMMARY_RESULT_ROOT" \
  --seeds "${SEEDS[@]}"
