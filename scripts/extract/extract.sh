#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'
trap 'echo "Script Error"' ERR

CONFIG="${CONFIG:?set CONFIG}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

ARGS=(
    --config "$CONFIG"
)

if [[ -n "${BATCH_SIZE:-}" ]]; then
    ARGS+=(--batch-size "$BATCH_SIZE")
fi

if [[ -n "${SEED:-}" ]]; then
    ARGS+=(--seed "$SEED")
fi

if [[ -n "${JOBS:-}" && -n "${GROUP:-}" ]]; then
    echo "JOBS and GROUP are mutually exclusive" >&2
    exit 1
fi

if [[ -n "${JOBS:-}" ]]; then
    ARGS+=(--jobs "$JOBS")
elif [[ -n "${GROUP:-}" ]]; then
    ARGS+=(--group "$GROUP")
fi

if [[ -n "${JOB_DEVICE_MAP:-}" ]]; then
    ARGS+=(--job-device-map "$JOB_DEVICE_MAP")
else
    if [[ -n "${DEVICES:-}" ]]; then
        ARGS+=(--devices "$DEVICES")
    fi
    if [[ -n "${PARALLEL:-}" ]]; then
        ARGS+=(--parallel "$PARALLEL")
    fi
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m extract.extract_feature "${ARGS[@]}"
