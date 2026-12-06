# Prototype Classification Guide

Both prototype classification routes perform 200-way zero-shot EEG classification on top of frozen retrieval checkpoints. The **image-prototype** route encodes independent reference images per concept into class prototypes (supporting score-mode models, where each visual source provides reference features of shape `[1, total_images, dim]` covering all test classes 0-199). The **text-prototype** route trains a single-layer linear head on cached frozen EEG latents to match CLIP text prototypes.

## Data and Checkpoints

Classification Python modules reside in `src/classification/`, and shell entrypoints reside in `scripts/classification/`. All commands run from the repository root, and relative paths inside YAML configs resolve from the repository root.

```bash
conda activate hifuse
bash scripts/classification/prepare_image_prototype.sh
```

`prepare_image_prototype.sh` excludes test stimulus filenames from the full THINGS object image set and writes `data/things_eeg/classification/image_prototype/image_prototype.csv`. Reference image features are extracted via the `image_manifest` mode of the [Feature Extraction Guide](../extract/extract_usage.md) using the same visual sources, checkpoints, and priors as the retrieval model.

Each source cache under `<feature_root>/<family>/<backbone>/<layer>/<prior>/` contains `image_prototype.npy` and extraction `metadata.yaml`, with rows ordered identically to the CSV manifest. Source retrieval run directories must contain `metadata.yaml`, `checkpoint_summary.json`, and the selected checkpoint file.

## Image-Prototype Evaluation

Evaluation configs are standalone YAML files pointing to finished retrieval runs. Model architecture, EEG preprocessing, subjects, and seed are restored automatically from run metadata.

```yaml
image_manifest: data/things_eeg/classification/image_prototype/image_prototype.csv
feature_root: data/things_eeg/classification/image_prototype/image_prototype_feature
checkpoint: auto
source_root: results/main/things_eeg/retrieval/intra/single
output_root: results/main/things_eeg/classification/intra/image_prototype/single
```

`checkpoint: auto` selects `val_best` when validation was enabled and `last` otherwise (`val_best` or `last` may also be set explicitly; `test_best` is disallowed). Setting `source_root` automatically discovers all finished `seed_*/<timestamp>-sub-XX` runs under that directory (alternatively, explicit `jobs.<name>.run_dir` entries can be listed). The 5-seed batch entry script is `configs/main/things_eeg/classification/all_intra.sh`.

```bash
CONFIG=configs/main/things_eeg/classification/intra/image_prototype/single.yaml \
bash scripts/classification/evaluate_image_prototype.sh
```

CLI arguments forwarded to `classification.evaluate_image_prototype`:

| Argument | Default | Description |
| --- | --- | --- |
| `--jobs` | all jobs | Space-separated job names to run |
| `--device` | `cpu` | Compute device, e.g., `cuda:0` |
| `--batch-size` | `256` | Batch size for reference-image and EEG encoding |
| `--threads` | `4` | PyTorch CPU thread count |
| `--reuse-prototypes` | off | Reuse cached `class_prototype.npz` in the output directory |

Each reference image passes through the model's source adapters, prior/layer fusion, and image modality adapter, then is averaged per class and L2-normalized within each backbone branch. Test EEG uses the checkpoint's preprocessing and trial-averaging configuration, and scoring reuses the trained EEG adapters and model-level score fusion weights.

## Outputs and Aggregation

Outputs are written to `<output_root>/seed_<seed>/<source_run_dir_name>/`:

| File | Contents |
| --- | --- |
| `class_prototype.npz` | `model_ids`, `class_indices`, and `[200, dim]` prototypes (`branch_0`, `branch_1`, ...) |
| `predictions.csv` | Sample and subject IDs, ground-truth class, top-5 predicted classes, and scores (`repetition_index = -1` when averaged) |
| `result.csv` | `test top1` and `test top5` in percent |
| `metadata.yaml` | Source checkpoint and selection policy, class/source ordering, extraction metadata, model config, seed, and normalization |

Prototypes are rebuilt by default; pass `--reuse-prototypes` only when checkpoints, manifests, features, and model configs are unchanged.

Upon completion, `analysis.compute_avg_results` writes `avg_results.csv` inside each `seed_<seed>/` directory. Across multiple seeds, call `analysis.compute_seed_results` on the corresponding config and result roots.

## Text-Prototype Data Preparation

The text-prototype route encodes concept names with a CLIP text encoder using a unified prompt template across training and test classes:

```bash
bash scripts/classification/prepare_text_prototype.sh
bash scripts/classification/extract_text_prototype.sh --device cuda:0
```

`prepare_text_prototype.py` enumerates `data/things_eeg/image_set/train_images/` (1,654 concepts) and `test_images/` (200 concepts) to write `data/things_eeg/classification/text_prototype/text_prototype.csv` with columns `split`, `class_index`, `object_id`, `object_name`, `prompt`, and `ambiguous`. `object_name` strips leading numeric IDs and trailing homonym suffixes while replacing underscores with spaces, using the prompt template `a photo of a {object_name}` (customizable via `--template`, which must contain `{object_name}`). Homonym concepts with numeric suffixes (such as `bat1`/`bat2`) share the same prompt (`ambiguous=1`). `class_index` aligns with the EEG object axis in each split.

`extract_text_prototype.py` loads `open_clip` (`--backbone ViT-H-14`, `--pretrained laion2b_s32b_b79k`), encodes prompts in manifest order, L2-normalizes embeddings, and writes `<output-root>/clip/<backbone>/text_prototype.npy` (default `data/things_eeg/classification/text_prototype/text_prototype_feature/`, shape `[1854, 1024]`) plus `metadata.yaml`. Model caching follows `--model-cache-dir`, `MODEL_CACHE_DIR`, or the default Hugging Face cache; pass `--force` to overwrite existing outputs.

## Text Head Training and Evaluation

`classification.train_text_head` runs three steps: caching frozen EEG latents, training a single-layer linear text head on the cache, and evaluating the final-epoch head on the 200 test classes. The frozen retrieval checkpoint runs in `eval()` mode, and latents are taken directly from the EEG encoder output prior to per-branch EEG modality adapters without extra normalization.

```yaml
text_manifest: data/things_eeg/classification/text_prototype/text_prototype.csv
text_prototype: data/things_eeg/classification/text_prototype/text_prototype_feature/clip/ViT-H-14/text_prototype.npy
checkpoint: auto
source_root: results/main/things_eeg/retrieval/intra/single
output_root: results/main/things_eeg/classification/intra/text_prototype/single
head:
  temperature: 0.07
  epochs: 100
  batch_size: 1024
  lr: 1.0e-3
  weight_decay: 1.0e-2
```

Run from the repository root:

```bash
CONFIG=configs/main/things_eeg/classification/intra/text_prototype/single.yaml \
bash scripts/classification/train_text_head.sh --device cuda:0
```

`--jobs` selects specific jobs (all jobs run serially by default); `--device` defaults to `cpu`, while `--batch-size` (default `256`) and `--threads` (default `4`) apply during latent caching. Existing `eeg_latent.npz` caches are reused unless `--force` is passed; `--cache-only` stops after writing caches. Once all jobs finish, `analysis.compute_avg_results` generates `avg_results.csv` per seed directory.

### Latent Cache

Cached latents are saved to `<run_dir>/eeg_latent.npz` alongside the retrieval checkpoint and shared across downstream tasks (`np.load(path, allow_pickle=False)`):

| Key | Contents |
| --- | --- |
| `train_latent`, `test_latent` | `[num_samples, d_eeg]` float32 EEG encoder outputs |
| `train_labels`, `test_labels` | Split-local class indices aligned with the EEG object axis |
| `train_sample_indices`, `test_sample_indices` | `[num_samples, 4]` columns `(subject, class_index, image_index, repetition_index)` (`-1` when trial-averaged) |
| `sample_index_columns` | Column names for `*_sample_indices` |
| `checkpoint`, `checkpoint_policy`, `checkpoint_epoch`, `seed` | Source checkpoint path, policy, epoch, and random seed |
| `eeg_config_yaml`, `latent_layer` | Source EEG configuration and latent tap point |

### Head Training and Test

The head is `Linear(d_eeg, d_text)`. L2-normalized outputs are compared via cosine similarity against all 1,654 training text prototypes, divided by `temperature` as logits `S` (`[B, 1654]`), and optimized with cross-entropy loss `CE(S, y)` using AdamW for `epochs` epochs without early stopping. At test time, projected EEG latents are matched against the 200 unseen test text prototypes to report 200-way top-1 and top-5 accuracy.

Outputs under `<output_root>/seed_<seed>/<source_run_dir_name>/`:

| File | Contents |
| --- | --- |
| `head_last.pth` | Final-epoch head `state_dict`, input/output dims, temperature, and epoch |
| `head_summary.json` | Per-epoch training loss, completed epochs, parameter count, source checkpoint, and head config |
| `predictions.csv` | Per-sample top-5 classes and cosine similarities |
| `result.csv` | `test top1` and `test top5` |
| `metadata.yaml` | Source checkpoint, latent cache, text manifest/prototype metadata, test prompts, head config, and metrics |
