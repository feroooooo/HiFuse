#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:?Set CONFIG to the image prototype evaluation YAML}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m classification.evaluate_image_prototype --config "$CONFIG" "$@"
