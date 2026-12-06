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

if [[ -n "${SEED:-}" ]]; then
    ARGS+=(--seed "$SEED")
fi

selection_count=0
if [[ -n "${JOB:-}" ]]; then
    selection_count=$((selection_count + 1))
fi
if [[ -n "${JOBS:-}" ]]; then
    selection_count=$((selection_count + 1))
fi
if [[ -n "${GROUP:-}" ]]; then
    selection_count=$((selection_count + 1))
fi
if [[ "$selection_count" -gt 1 ]]; then
    echo "JOB, JOBS, and GROUP are mutually exclusive" >&2
    exit 1
fi

if [[ -n "${JOB:-}" ]]; then
    ARGS+=(--job "$JOB")
elif [[ -n "${JOBS:-}" ]]; then
    ARGS+=(--jobs "$JOBS")
elif [[ -n "${GROUP:-}" ]]; then
    ARGS+=(--group "$GROUP")
fi

if [[ -n "${JOB_DEVICE_MAP:-}" && ( -n "${DEVICE:-}" || -n "${DEVICES:-}" || -n "${PARALLEL:-}" ) ]]; then
    echo "JOB_DEVICE_MAP cannot be combined with DEVICE, DEVICES, or PARALLEL" >&2
    exit 1
fi

if [[ -n "${DEVICE:-}" && -n "${DEVICES:-}" ]]; then
    echo "DEVICE and DEVICES are mutually exclusive" >&2
    exit 1
fi

if [[ -n "${DEVICE:-}" ]]; then
    ARGS+=(--device "$DEVICE")
elif [[ -n "${DEVICES:-}" ]]; then
    ARGS+=(--devices "$DEVICES")
fi

if [[ -n "${PARALLEL:-}" ]]; then
    ARGS+=(--parallel "$PARALLEL")
fi

if [[ -n "${JOB_DEVICE_MAP:-}" ]]; then
    ARGS+=(--job-device-map "$JOB_DEVICE_MAP")
fi

normalize_bool_env() {
    local value
    value=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    case "$value" in
        1|true|yes|on) printf '%s\n' "true" ;;
        0|false|no|off) printf '%s\n' "false" ;;
        auto|"") printf '%s\n' "auto" ;;
        *)
            echo "Unsupported boolean env value: $1" >&2
            return 1
            ;;
    esac
}

if [[ -n "${FAIL_FAST:-}" ]]; then
    if [[ "$(normalize_bool_env "$FAIL_FAST")" == "true" ]]; then
        ARGS+=(--fail-fast)
    fi
fi

if [[ -n "${DRY_RUN:-}" ]]; then
    if [[ "$(normalize_bool_env "$DRY_RUN")" == "true" ]]; then
        ARGS+=(--dry-run)
    fi
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m retrieval.train "${ARGS[@]}"
