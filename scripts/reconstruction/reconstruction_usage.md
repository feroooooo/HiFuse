# Image Reconstruction Guide

The reconstruction pipeline trains a lightweight linear regression head on cached frozen EEG latents from retrieval checkpoints to predict CLIP ViT-H-14 image embeddings, which then condition frozen SDXL-Turbo + IP-Adapter image generation. Python modules reside in `src/reconstruction/`, and shell entrypoints reside in `scripts/reconstruction/`. All commands run from the repository root, and relative config paths resolve from the repository root.

## Regression Head Training

`reconstruction.train_head` loads `<run_dir>/eeg_latent.npz` from each source retrieval run directory (automatically invoking the [latent cache routine](../classification/classification_usage.md#latent-cache) if absent), trains a linear regression head, and exports predicted embeddings for the 200 test stimuli. The 5-seed end-to-end batch script is `configs/main/things_eeg/reconstruction/all_intra.sh`.

```yaml
image_feature_dir: data/things_eeg/image_feature/clip/ViT-H-14/final/raw
image_set_dir: data/things_eeg/image_set
checkpoint: auto
source_root: results/main/things_eeg/retrieval/intra/single
output_root: results/main/things_eeg/reconstruction/intra/single
head:
  epochs: 100
  batch_size: 1024
  lr: 1.0e-3
  weight_decay: 1.0e-2
  infonce_weight: 0.5
  temperature: 0.07
```

`train.npy` (`[1, 1654, 10, 1024]`) and `test.npy` (`[1, 200, 1, 1024]`) under `image_feature_dir` are flattened to `[16540, 1024]` and `[200, 1024]` while preserving embedding norms and verifying row-by-row alignment against `(class_index, image_index)` in `eeg_latent.npz`. Test stimulus paths are read from `image_set_dir/test_images/` in sorted concept/filename order.

```bash
CONFIG=configs/main/things_eeg/reconstruction/intra/head/single.yaml \
bash scripts/reconstruction/train_head.sh --device cuda:0
```

`--jobs` selects specific jobs (all jobs run serially by default); `--device` defaults to `cpu`, and `--threads` defaults to `4`.

The regression head is `Linear(d_eeg, 1024)` with bias and unnormalized outputs. The training objective is `mse + infonce_weight * infonce`: MSE operates on unnormalized predictions and targets, while symmetric bidirectional EEG-image InfoNCE operates on L2-normalized copies with temperature `temperature`. Optimization uses AdamW for `epochs` epochs without a validation split, saving the final-epoch head.

Outputs under `<output_root>/seed_<seed>/<source_run_dir_name>/`:

| File | Contents |
| --- | --- |
| `head_last.pth` | Final-epoch head `state_dict`, input/output dims, and epoch |
| `head_summary.json` | Per-epoch losses (`total`, `mse`, `infonce`), wall time, parameter count, source checkpoint, diagnostics, and head config |
| `predicted_features.npz` | `test_predicted` (`[200, 1024]`, norms preserved), `test_sample_indices`, `test_image_paths`, `feature_dim` |
| `metadata.yaml` | Source checkpoint and latent cache, EEG config, target feature metadata, head config, final losses, and test diagnostics |

## Image Generation

`reconstruction.generate` conditions frozen SDXL-Turbo + IP-Adapter on CLIP ViT-H-14 image embeddings (with optional coarse-structure `img2img` initialization). Default `txt2img` settings follow ENIGMA: `stabilityai/sdxl-turbo` (`fp16` variant, with fp32 sliced VAE decoding), `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl_vit-h.safetensors`, scale `1.0`), 4 steps, `guidance_scale=0.0`, empty prompt, 512x512 output resolution, and JPEG quality 75. Embeddings are passed directly via `ip_adapter_image_embeds` without loading the CLIP image encoder.

```yaml
image_set_dir: data/things_eeg/image_set
generation:
  model: stabilityai/sdxl-turbo
  variant: fp16
  ip_adapter: h94/IP-Adapter
  ip_adapter_subfolder: sdxl_models
  ip_adapter_weight: ip-adapter_sdxl_vit-h.safetensors
  ip_adapter_scale: 1.0
  num_inference_steps: 4
  guidance_scale: 0.0
  strength: null
  init_blur_sigma: 0.0
  seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  jpeg_quality: 75
targets:
  gt_embedding:
    features: data/things_eeg/image_feature/clip/ViT-H-14/final/raw/test.npy
    output_dir: results/main/things_eeg/reconstruction/intra/gt_embedding
  single:
    head_root: results/main/things_eeg/reconstruction/intra/single
```

`features` accepts either `[1, 200, 1, 1024]` `.npy` ground-truth embeddings or `predicted_features.npz` (`test_predicted`); `head_root` expands to all `seed_*/<run>/predicted_features.npz` runs beneath it. Optional `init_images` or `init_root` switches to `AutoPipelineForImage2Image` (resizing to 512x512, applying optional Gaussian blur `init_blur_sigma`, and denoising with `strength` in `(0, 1]`). All sampling seeds for a stimulus are denoised in one batch (~10 GB peak VRAM).

```bash
CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
bash scripts/reconstruction/generate.sh --device cuda:0 --targets gt_embedding
```

`--targets` selects specific target groups; `--runs` filters expanded run names with quoted globs (matching the flag in [Reconstruction Evaluation](#reconstruction-evaluation)); `--device` defaults to `cuda:0`. Completed stimuli are skipped unless `--force` is passed.

Outputs in each target run directory:

| File | Contents |
| --- | --- |
| `images/<stimulus_idx>_<sample_idx>.jpg` | Generated JPEG images (1-based 3-digit stimulus index and 2-digit sample index) |
| `samples.csv` | `class_index`, `sample_index` (0-based), `seed`, `gt_image_path`, `image_path` |
| `metadata.yaml` | Feature source and norm statistics, stimulus ordering, generation settings, device, and runtime |

## Reconstruction Evaluation

`reconstruction.evaluate` reads `targets` and `generation.seeds` from the generation YAML and evaluates each run's `samples.csv`. Each sampling index is evaluated across all 200 stimuli first, then averaged across sampling seeds.

```bash
CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
bash scripts/reconstruction/evaluate.sh --device cuda:0 --targets gt_embedding

CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
bash scripts/reconstruction/evaluate.sh --device cuda:0 \
  --summary-dir results/main/things_eeg/reconstruction/intra
```

`--targets` defaults to all targets; `--runs` filters expanded run names via quoted globs (e.g., `--runs 'single/seed_2026/*sub-01' 'hifuse/seed_2026/*sub-01'`); `--batch-size` defaults to `16` and `--threads` defaults to `4`. Existing `result.csv` files matching protocol and seeds are skipped unless `--force` is passed.

Input preprocessing follows ENIGMA: ground-truth stimuli use tensor bilinear resizing to 224x224, generated JPEGs use PIL bicubic resizing to 224x224, and metric-specific resolutions use antialiased tensor bilinear resizing without center cropping in float32:

| Metric | Preprocessing and Backbone | Direction |
| --- | --- | --- |
| PixCorr | 512x512 RGB pixel-wise Pearson correlation | Higher is better |
| SSIM | 512x512 grayscale, Gaussian weights, `sigma=1.5`, `use_sample_covariance=False`, `data_range=1` | Higher is better |
| AlexNet(2), AlexNet(5) | 256x256, ImageNet norm, `IMAGENET1K_V1` `features.4` and `features.11` | Higher is better |
| Inception | 342x342, ImageNet norm, Inception-V3 `IMAGENET1K_V1` `avgpool` | Higher is better |
| CLIP | 224x224, CLIP norm, `open_clip` `ViT-L-14` (`openai` weights, QuickGELU) | Higher is better |
| SwAV | 224x224, ImageNet norm, `facebookresearch/swav` ResNet-50 `avgpool`, correlation distance | Lower is better |

AlexNet, Inception, and CLIP compute two-way identification accuracy (strictly higher Pearson correlation with the matched ground-truth image than with each non-matching ground-truth image; protocol `enigma-seven-corrected-two-way-v1`).

Evaluation outputs written per run directory:

| File | Contents |
| --- | --- |
| `image_metrics.csv` | Sample metadata from `samples.csv` plus all 7 per-image metrics |
| `sample_metrics.csv` | Mean metrics across all stimuli for each sampling seed |
| `result.csv` | Single-row mean across sampling seeds for all 7 metrics |
| `evaluation.json` | Protocol identifier, model weights, preprocessing, device, runtime, stimulus count, and seeds |

When `--summary-dir` is passed, completed methods are aggregated first across subjects per seed and then across seeds (mean and sample standard deviation, `ddof=1`), writing `seed_results_long.csv`, `seed_summary.csv`, and (when both `single` and `hifuse` are complete) `fusion_gain_by_seed.csv` (`HiFuse - Single`; negative SwAV delta indicates improvement). Pass `--summary-only --summary-dir <dir>` to re-aggregate existing `result.csv` files without loading evaluation backbones.
