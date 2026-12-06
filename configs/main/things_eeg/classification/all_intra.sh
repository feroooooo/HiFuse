#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../../.." && pwd)
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DEVICE="${DEVICE:-cuda:0}"

for method in hifuse single; do
    CONFIG="configs/main/things_eeg/classification/intra/image_prototype/${method}.yaml" \
        bash scripts/classification/evaluate_image_prototype.sh --device "$DEVICE" --reuse-prototypes
    CONFIG="configs/main/things_eeg/classification/intra/text_prototype/${method}.yaml" \
        bash scripts/classification/train_text_head.sh --device "$DEVICE"
done
