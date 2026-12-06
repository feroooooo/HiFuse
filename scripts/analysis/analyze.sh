#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

case "${1:-}" in
    compute_avg_results|compute_seed_results|prepare_large_gallery|eval_large_gallery|eval_ensemble|eval_trial_average|eval_fusion_contribution|prepare_frequency_band)
        ANALYSIS_MODULE="analysis.$1"
        ;;
    *)
        echo "Usage: $0 {compute_avg_results|compute_seed_results|prepare_large_gallery|eval_large_gallery|eval_ensemble|eval_trial_average|eval_fusion_contribution|prepare_frequency_band} [arguments...]" >&2
        exit 2
        ;;
esac

shift
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m "$ANALYSIS_MODULE" "$@"
