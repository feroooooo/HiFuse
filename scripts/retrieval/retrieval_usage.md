# Retrieval Training Guide

Retrieval training runs uniformly through `scripts/retrieval/train.sh` and profile YAML files under `configs/{main,analysis,baselines}/**/*.yaml`. Each profile YAML specifies model, data, and optimization semantics while runtime scheduling parameters are passed via environment variables.

## 1. Entrypoint

Run from the repository root after activating the `hifuse` environment:

```bash
conda activate hifuse
bash scripts/retrieval/train.sh
```

## 2. Input Organization

Training profiles reside under `configs/main/` (main retrieval models), `configs/analysis/` (ablations and diagnostic analyses), and `configs/baselines/` (`ats`, `blurfusion`, `neurobridge`, `nice`, `shallowalign`, `ubp`). Each THINGS-EEG profile defines 10 subject jobs (`sub-01` through `sub-10`) and each THINGS-MEG profile defines 4 subject jobs (`sub-01` through `sub-04`), with `groups.all` running all subjects.

By default, reproduction configs set `dataset.val_mode: none` and report `last` test metrics (`test best` is logged for reference only).

Every training profile uses the following top-level structure (full schema template at `configs/templates/retrieval.yaml`):

- `profile`: profile identifier (derived automatically from the config relative path when omitted or set to `auto`)
- `default_env`: repository-root-relative path to `scripts/retrieval/default_env.yaml`
- `path_env_key`: path environment scope (`things_eeg` or `things_meg`)
- `shared`: shared training parameters across jobs (`runtime`, `optimization`, `dataset`, `loss`, `eeg_augmentation`, `image_features`, `model`, `evaluation`, `reproducibility`)
- `jobs`: per-subject job overrides
- `groups`: named job subsets for batch execution

Automatic derivation rules for `configs/{main,analysis,baselines}/**/*.yaml`:

- When `profile` is omitted or `auto`, it resolves to `<path_segments_after_configs>_<stem>` in lowercase with non-alphanumeric characters replaced by `_`.
- When `shared.runtime.output_dir` is omitted or `auto`, it resolves to `${RESULT_ROOT}/<path_segments_after_configs>/<stem>` (default `RESULT_ROOT` is `./results`).
- Profiles outside `configs/{main,analysis,baselines}/` must specify explicit `profile` and `runtime.output_dir` values.

## 3. Path Placeholders and External Profiles

Environment variable expansion is supported on `runtime.output_dir`, `dataset.eeg_data_dir`, `dataset.train_subject_assignment_file`, `dataset.text_feature_dir`, and `image_features.source_path.root` using `${EEG_DATA_DIR}`, `${IMAGE_FEATURE_ROOT}`, and `${RESULT_ROOT}` (falling back to `default_env.path_env.<path_env_key>`).

`image_features.source_path.template` supports `{family}`, `{backbone}`, `{layer}`, and `{prior}`, resolving each prior source directory to load `train.npy` and `test.npy` (or an explicit `{prior: ..., path: ...}` override).

External profiles outside the repository are supported by passing an absolute `CONFIG` path with explicit `profile`, `runtime.output_dir`, `EEG_DATA_DIR`, `IMAGE_FEATURE_ROOT`, and `RESULT_ROOT`.

## 4. Parameter Reference

### 1. Environment Variables

| Variable | Type / Values | Description | Default Source |
| --- | --- | --- | --- |
| `CONFIG` | profile YAML path | Training profile to execute | Required |
| `JOB` | single job name | Run a single job | unset |
| `JOBS` | comma-separated job names | Run multiple jobs | unset |
| `GROUP` | key in `groups` | Run a named job group | `default_env.runtime_env.GROUP` |
| `SEED` | integer or unset | Seed override; appends `seed_<SEED>` to `output_dir` | unset |
| `DEVICE` | `0`, `cuda:0`, `cpu` | Single-device override | unset |
| `DEVICES` | comma-separated devices | Devices for automatic queue scheduling | `default_env.runtime_env.DEVICES` |
| `PARALLEL` | positive integer | Concurrent job slots in automatic scheduling | `default_env.runtime_env.PARALLEL` |
| `JOB_DEVICE_MAP` | comma-separated `job:device` pairs | Explicit per-job device assignment | unset |
| `FAIL_FAST` | `1/true/yes/on` or `0/false/no/off` | Terminate remaining jobs on first failure | off |
| `DRY_RUN` | `1/true/yes/on` or `0/false/no/off` | Preview commands, history reuse, and aggregation without training | off |
| `EEG_DATA_DIR` | directory path | Preprocessed EEG/MEG directory | `default_env.path_env.<path_env_key>.EEG_DATA_DIR` |
| `IMAGE_FEATURE_ROOT` | directory path | Extracted image feature root | `default_env.path_env.<path_env_key>.IMAGE_FEATURE_ROOT` |
| `RESULT_ROOT` | directory path | Training output root | `default_env.path_env.<path_env_key>.RESULT_ROOT` |

`JOB`, `JOBS`, and `GROUP` are mutually exclusive; `DEVICE`, `DEVICES`, and `JOB_DEVICE_MAP` are mutually exclusive.

### 2. Job Configuration Summary

See `configs/templates/retrieval.yaml` for the full annotated schema. Key semantics:

- **Trial averaging**: `train_data_average` and `test_data_average` control repetition averaging independently per split. Optional `*_ratio` in `(0, 1]` or positive integer `*_count` subsamples repetitions deterministically using `(seed, split, subject_id, object_idx, image_idx)` without replacement (nested prefix permutations on train, direct sampling on test).
- **Hierarchy and fusion modes**:
  - **Feature mode** (`model_level.mode: feature`): `source_feature_l2norm -> prior adapter -> prior fusion -> layer adapter -> layer fusion -> model adapter -> model feature fusion -> image modality adapter -> contrastive loss` (also supports `flat_concat` and `flat_scalar_weight`).
  - **Score mode** (`model_level.mode: score`): each visual model fuses its own priors and layers, maps EEG and image features through per-model modality adapters into per-model score matrices, and combines them via `model_level` (`score_mean` or `score_scalar`), with optional per-branch auxiliary contrastive loss (`model_level.auxiliary_loss`).
- **Validation modes** (`dataset.val_mode`): `none`, `subject` (held-out `val_subject_ids`), `split` (within-subject sample split by `val_split_ratio`), or `class_split` (held-out training concepts across all training subjects).
- **Training subsets & step caps**: `train_images_per_concept`, `train_concept_count`, and `train_subject_assignment_file` are mutually exclusive data-scaling controls requiring `train_data_average=true`, `val_mode=none`, and an explicit `seed`. `optimization.max_steps` caps total optimizer steps and allows the final epoch to finish mid-epoch while still running evaluation and checkpoint updates.

## 5. Scheduling Examples

```bash
# Default group (all subjects) with seed override
SEED=2026 CONFIG=configs/main/things_eeg/retrieval/intra/hifuse.yaml \
bash scripts/retrieval/train.sh

# Multi-GPU automatic queue scheduling
SEED=2026 CONFIG=configs/main/things_eeg/retrieval/inter/hifuse.yaml \
DEVICES=0,1 PARALLEL=2 \
bash scripts/retrieval/train.sh

# Single subject job on one GPU
SEED=2026 CONFIG=configs/main/things_eeg/retrieval/intra/hifuse.yaml \
JOB=sub-01 DEVICE=0 \
bash scripts/retrieval/train.sh

# Dry-run preview
SEED=2026 CONFIG=configs/main/things_eeg/retrieval/intra/hifuse.yaml \
DRY_RUN=1 bash scripts/retrieval/train.sh
```

## 6. Outputs, History Reuse, and Aggregation

Each job creates `<output_dir>/<YYYYMMDD-HHMMSS>-<output_name>/` containing `metadata.yaml`, `train.log`, TensorBoard event files, `result.csv`, `checkpoint_summary.json`, and optional `.pth` checkpoints (`save_weights: true`).

- **History reuse & archiving**: Before launching a job, the scheduler compares the current job's match spec against finished runs sharing the same `output_name`. If the latest finished run matches, training is skipped (`[skip]`) and its result is reused; older duplicates or mismatched finished runs are moved to `<output_dir>/_archived/`. Incomplete run directories missing `result.csv` are left untouched and skipped to avoid colliding with active runs.
- **Automatic subject aggregation**: After each completed or reused job, `analysis.compute_avg_results` updates `<output_dir>/avg_results.csv` across all finished subject runs in that directory.
