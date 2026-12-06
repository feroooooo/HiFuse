#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../../.." && pwd)
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DEVICE="${DEVICE:-cuda:0}"

for method in hifuse single; do
    CONFIG="configs/main/things_eeg/reconstruction/intra/head/${method}.yaml" \
        bash scripts/reconstruction/train_head.sh --device "$DEVICE"
done

CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
    bash scripts/reconstruction/generate.sh --device "$DEVICE"

CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
    bash scripts/reconstruction/evaluate.sh --device "$DEVICE" \
    --summary-dir results/main/things_eeg/reconstruction/intra
