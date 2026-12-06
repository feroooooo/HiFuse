# Image Feature Extraction Guide

Image feature extraction runs uniformly through `scripts/extract/extract.sh` and profile YAML files (`extract.yaml` inside each experiment directory or `configs/baselines/**/extract/*.yaml`). Each profile YAML defines extraction semantics while runtime scheduling parameters are passed via environment variables.

## 1. Entrypoint

Run from the repository root after activating the `hifuse` environment:

```bash
conda activate hifuse
bash scripts/extract/extract.sh
```

## 2. Input Organization

Feature extraction takes two inputs:

- An extract profile YAML (`CONFIG`)
- Runtime environment variables

Extract profiles are co-located by experiment section:

- **Main experiments (`configs/main/`)**:
  - `configs/main/things_eeg/retrieval/extract.yaml` (12 visual sources for HiFuse on THINGS-EEG)
  - `configs/main/things_eeg/classification/extract.yaml` (manifest mode for classification reference images)
  - `configs/main/things_eeg/reconstruction/extract.yaml` (regression target `clip/ViT-H-14/final/raw`)
  - `configs/main/things_meg/retrieval/extract.yaml` (12 visual sources for HiFuse on THINGS-MEG)
- **Analysis experiments (`configs/analysis/`)**:
  - `configs/analysis/large_gallery/extract.yaml` (manifest mode for cross-concept distractor gallery)
  - `configs/analysis/visual_source_variants/extract.yaml` (visual source replacement variants)
- **External baselines (`configs/baselines/`)**:
  - `configs/baselines/things_eeg/extract/{ats,blurfusion,neurobridge,nice,shallowalign,ubp}.yaml`
  - `configs/baselines/things_meg/extract/{blurfusion,neurobridge,shallowalign,ubp}.yaml`

Every extract profile follows the same top-level schema (full template at `configs/templates/extract.yaml`):

- `default_env`: repository-root-relative path to the default environment YAML
- `path_env_key`: path environment scope (`things_eeg` or `things_meg`)
- `shared`: shared extraction parameters across jobs
- `jobs`: per-candidate or per-backbone job overrides
- `groups`: named job subsets for batch execution

Both `shared` and `jobs.<job>` use four semantic blocks: `path`, `model`, `feature`, and `augmentation`.

In directory mode (`image_set_dir`), `num_images_per_object` for each split is inferred automatically from concept subdirectories under `image_set_dir/train_images` and `image_set_dir/test_images`. Replacing `image_set_dir` with `image_manifest` switches to manifest mode, reading image paths row-by-row from the CSV `image_path` column and writing a single `image_prototype.npy` array. Exactly one of `image_set_dir` and `image_manifest` must be specified.

## 3. Path Placeholders

Environment variable expansion is supported on path fields (`image_set_dir`, `image_manifest`, `output_root`) for `${IMAGE_SET_DIR}` and `${IMAGE_FEATURE_ROOT}`, falling back to `default_env.path_env.<path_env_key>` when unset in the shell:

```yaml
default_env: scripts/extract/default_env.yaml
path_env_key: things_eeg

shared:
  path:
    image_set_dir: ${IMAGE_SET_DIR}
    output_root: ${IMAGE_FEATURE_ROOT}
```

Actual outputs are written under `${output_root}/${family}/${backbone}/${target}`.

## 4. Parameter Reference

### 1. Environment Variables

| Variable | Type / Values | Description | Default Source |
| --- | --- | --- | --- |
| `CONFIG` | profile YAML path | Extract profile to execute | Required |
| `GROUP` | key in `groups` | Job group to run | `default_env.runtime_env.GROUP` |
| `JOBS` | comma-separated job names | Explicit job list (mutually exclusive with `GROUP`) | unset |
| `DEVICES` | comma-separated devices (`0`, `cuda:0`, `cpu`) | Devices used by automatic queue scheduling | `default_env.runtime_env.DEVICES` |
| `PARALLEL` | positive integer | Total concurrent job slots in automatic mode | `default_env.runtime_env.PARALLEL` |
| `JOB_DEVICE_MAP` | comma-separated `job:device` pairs | Explicit per-job device binding (overrides `DEVICES` and `PARALLEL`) | unset |
| `BATCH_SIZE` | positive integer | Forward batch size for the vision encoder | `default_env.runtime_env.BATCH_SIZE` |
| `SEED` | integer or unset | Random seed for stochastic augmentations | `default_env.runtime_env.SEED` |
| `MODEL_CACHE_DIR` | directory path or unset | Secondary model checkpoint cache directory | `default_env.runtime_env.MODEL_CACHE_DIR` |
| `IMAGE_SET_DIR` | directory path | Dataset `image_set` root directory | `default_env.path_env.<path_env_key>.IMAGE_SET_DIR` |
| `IMAGE_FEATURE_ROOT` | directory path | Dataset extracted feature root directory | `default_env.path_env.<path_env_key>.IMAGE_FEATURE_ROOT` |

Runtime rules:

- `JOBS` and `GROUP` are mutually exclusive.
- `JOB_DEVICE_MAP` takes precedence over `DEVICES` and `PARALLEL`.
- When `MODEL_CACHE_DIR` is set, checkpoints resolve first from the default Hugging Face cache, then `MODEL_CACHE_DIR`, downloading into `MODEL_CACHE_DIR` if absent in both.
- If a job fails, remaining queued jobs continue running and the scheduler exits with a non-zero status code at the end.

### 2. Top-Level Profile Fields

| Field | Type / Values | Description | Constraint |
| --- | --- | --- | --- |
| `profile` | string or null | Profile identifier recorded in metadata | Optional |
| `default_env` | repo-relative path | Default environment YAML file | Required |
| `path_env_key` | `things_eeg`, `things_meg`, or custom key | Scope in `default_env.path_env` | Required |
| `shared` | mapping | Shared parameters across jobs | Optional |
| `jobs` | mapping of job specs | Executable extraction jobs | Required, non-empty |
| `groups` | mapping of job lists | Named job groups | Optional (`GROUP=all` runs all jobs if `all` is omitted) |

### 3. Job Semantic Block Fields

| Block | Field | Type / Options | Default / Constraint |
| --- | --- | --- | --- |
| `path` | `image_set_dir` | path string (`${IMAGE_SET_DIR}`) | Mutually exclusive with `image_manifest`; expects `train_images` and `test_images` |
| `path` | `image_manifest` | CSV path with `image_path` column | Mutually exclusive with `image_set_dir`; writes `image_prototype.npy` |
| `path` | `output_root` | path string (`${IMAGE_FEATURE_ROOT}`) | Required; outputs go to `${output_root}/${family}/${backbone}/${target}` |
| `model` | `family` | `clip`, `eva02`, `dinov2`, `internvit` | Required |
| `model` | `backbone` | family-specific model name | Required |
| `model` | `pretrained` | `auto` or checkpoint/model ID | Required; `auto` selects the default checkpoint |
| `feature` | `feature_source` | `final`, `intermediate` | Required |
| `feature` | `feature_layers` | list of 1-based positive integers | Required when `feature_source=intermediate`; see [vision_backbone/models](../../src/module/vision_backbone/models/) |
| `feature` | `feature_readout` | `auto`, `gap`, `gmp`, `gem_p3`, `cls`, `mean_patch`, `mean_all` | Default `auto` (`gap` for CNNs, `cls` for ViTs) |
| `feature` | `also_extract_final` | boolean | Default `false`; valid when `feature_source=intermediate` |
| `feature` | `feature_candidate_name` | directory name string | Defaults to lowercase `aug_type` (`raw` is reserved for `aug_type=None`) |
| `augmentation` | `aug_type` | `None`, `GaussianBlur`, `GaussianNoise`, `LowResolution`, `Mosaic`, `RandomCrop`, `ColorJitter`, `GrayScale`, `FoveaBlur` | Required; `None` writes to `<target>/raw` |
| `augmentation` | `repeat_times` | positive integer | Default `1`; stacks repeated stochastic extractions along axis 0 |
| `augmentation` | `gaussian_blur_kernel_size` | positive odd integer | Default `15`; `GaussianBlur` only |
| `augmentation` | `gaussian_blur_fluctuation_range` | non-negative integer | Default `0`; `GaussianBlur` only |
| `augmentation` | `blur_kernel_size` | positive odd integer | Default `51`; `FoveaBlur` only |
| `augmentation` | `system_g` | float | Default `3.0`; `FoveaBlur` (`exp` curve) |
| `augmentation` | `curve_type` | `exp`, `linear`, `quadratic`, `log`, `brachistochrone` | Default `exp`; `FoveaBlur` only |

Key behaviors:

- Supported backbones with `pretrained: auto`:
  - `clip`: `RN50`, `RN101`, `ViT-B-16`, `ViT-B-32`, `ViT-L-14`, `ViT-H-14`, `ViT-g-14`, `ViT-bigG-14`
  - `eva02`: `EVA02-B-16`, `EVA02-L-14`, `EVA02-L-14-336`, `EVA02-E-14`, `EVA02-E-14-plus`
  - `dinov2`: `dinov2-small`, `dinov2-base`, `dinov2-large`, `dinov2-giant`, `dinov2-with-registers-small`, `dinov2-with-registers-base`, `dinov2-with-registers-large`, `dinov2-with-registers-giant`
  - `internvit`: `InternViT-6B-224px`, `InternViT-6B-448px-V1-0`, `InternViT-6B-448px-V1-2`, `InternViT-6B-448px-V1-5`, `InternViT-6B-448px-V2_5`, `InternViT-300M-448px`, `InternViT-300M-448px-V2_5`
- `dinov2-with-registers-*` skips both `CLS` and register tokens when `feature_readout=mean_patch`, averaging patch tokens only.
- Extracted features are saved without L2 normalization; feature normalization is controlled at training time.

## 5. Scheduling Modes

### 1. Automatic Queue Scheduling

Creates `min(num_jobs, PARALLEL)` worker slots bound round-robin across `DEVICES`:

```bash
CONFIG=configs/main/things_eeg/retrieval/extract.yaml \
DEVICES=0,1 \
PARALLEL=2 \
bash scripts/extract/extract.sh
```

### 2. Explicit Per-Job Device Mapping

```bash
CONFIG=configs/baselines/things_eeg/extract/ubp.yaml \
JOBS=raw,k45,k51,k57 \
JOB_DEVICE_MAP='raw:0,k45:1,k51:1,k57:3' \
BATCH_SIZE=32 \
SEED=2025 \
bash scripts/extract/extract.sh
```

### 3. Single Job Execution

```bash
CONFIG=configs/baselines/things_eeg/extract/ubp.yaml \
JOBS=k51 \
DEVICES=0 \
BATCH_SIZE=64 \
SEED=2025 \
bash scripts/extract/extract.sh
```

## 6. Output Layout and Reuse

- Directory mode (`aug_type: None` -> `raw`, otherwise `<candidate>`):
  ```text
  <target>/<candidate>/train.npy       # shape [repeat, num_objects, images_per_object, dim]
  <target>/<candidate>/test.npy
  <target>/<candidate>/metadata.yaml
  ```
- Manifest mode:
  ```text
  <target>/<candidate>/image_prototype.npy   # shape [repeat, total_images, dim]
  <target>/<candidate>/metadata.yaml
  ```
- When all target arrays for a job already exist on disk, extraction is skipped and `metadata.yaml` is refreshed.
