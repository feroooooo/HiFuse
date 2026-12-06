import os
import sys

# Huge-page madvise on large arrays stalls in kernel compaction on fragmented hosts
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import torch

# Per-sample CPU ops spin in OpenMP barriers when concurrent jobs each use all cores
torch.set_num_threads(min(8, torch.get_num_threads()))

from retrieval.trainer import (
    build_training_match_spec,
    normalize_match_spec,
    plan_job_history,
    run_profile_mode,
    run_training,
)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" not in argv:
        print(
            "`train.py` requires `--config` and profile-based execution.",
            file=sys.stderr,
        )
        return 2
    return run_profile_mode(argv, script_path=os.path.abspath(__file__))


if __name__ == "__main__":
    sys.exit(main())
