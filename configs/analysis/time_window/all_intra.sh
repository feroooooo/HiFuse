#!/usr/bin/env bash
set -euo pipefail

read -ra SEEDS <<< "${SEEDS:-2026 2027 2028 2029 2030}"
CONFIG_ROOT=configs/analysis/time_window/intra
SUMMARY_RESULT_ROOT=results/analysis/time_window/intra
SLIDING=(win_0_200 win_100_300 win_200_400 win_300_500 win_400_600 win_500_700 win_600_800 win_700_900 win_800_1000)
CUMULATIVE=(win_0_100 win_0_300 win_0_400 win_0_500 win_0_600 win_0_700 win_0_800 win_0_900)
REVERSE=(win_100_1000 win_200_1000 win_300_1000 win_400_1000 win_500_1000 win_600_1000 win_700_1000 win_900_1000)

run_group() {
  for seed in "${SEEDS[@]}"; do
    for name in "$@"; do
      echo "[run] seed=${seed} config=${name}"
      SEED="$seed" CONFIG="$CONFIG_ROOT/$name.yaml" bash scripts/retrieval/train.sh
    done
  done
}

run_group "${SLIDING[@]}"
run_group "${CUMULATIVE[@]}"
run_group "${REVERSE[@]}"

case "${DRY_RUN:-}" in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) exit 0 ;;
esac

python -m analysis.compute_seed_results \
  --config-root "$CONFIG_ROOT" \
  --result-root "$SUMMARY_RESULT_ROOT" \
  --seeds "${SEEDS[@]}"
