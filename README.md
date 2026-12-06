# HiFuse: A Hierarchical Visual Fusion Framework for Unified EEG Visual Decoding

HiFuse is a hierarchical visual fusion framework for neural visual decoding from EEG and MEG signals. It integrates multi-source visual representations across visual priors, network layers, and vision backbones, supporting zero-shot image retrieval, zero-shot prototype classification, image reconstruction, and diagnostic analysis experiments. All commands below run from the repository root, with datasets, experiment outputs, and temporary files stored under `data/`, `results/`, and `tmp/`.

## Configuration and Output Layout

`configs/` and `results/` mirror each other across three top-level sections (full schema templates are provided in `configs/templates/`), with each experiment directory co-locating its feature extraction profile (`extract.yaml`) and training/evaluation configs:

- `main/`: **Main experiments**, covering zero-shot retrieval, prototype classification, and image reconstruction on THINGS-EEG, plus zero-shot retrieval on THINGS-MEG.
- `analysis/`: **Analysis experiments**, covering retrieval ablations, single-source and score-ensemble comparisons, large-gallery retrieval, branch contribution decomposition, temporal windows, brain regions, frequency bands, EEG encoder comparisons, visual source variants, hyperparameter sensitivity, and training data/subject scaling.
- `baselines/`: **External baselines** integrated into the unified framework (`nice`, `neurobridge`, `ubp`, `ats`, `blurfusion`, `shallowalign`).

## Environment Setup and Pretrained Weights

Create the `hifuse` conda environment and install dependencies:

```bash
conda create -n hifuse python=3.12 -y
conda activate hifuse
pip install -r requirements.txt
```

Pretrained weights used for visual feature extraction, text encoding, and image reconstruction (OpenCLIP, EVA-02, InternViT-6B, DINOv2, SDXL-Turbo, and IP-Adapter) are automatically downloaded on first run into the standard Hugging Face cache directory (configurable via `HF_HOME`). When extracting InternViT features, hardware-accelerated FlashAttention is enabled automatically if `flash-attn` is installed, and falls back to standard PyTorch attention otherwise.

## Data Download and Preprocessing

Download scripts for raw THINGS-EEG and THINGS-MEG recordings are located in `scripts/download/`:

```bash
bash scripts/download/download_eeg.sh
bash scripts/download/download_meg.sh
```

Place the official stimulus image directories under `data/things_eeg/image_set/{train_images,test_images}` (plus `data/things_eeg/image_set/object_images` for image-prototype classification and large-gallery analysis) and `data/things_meg/image_set/object_images`, then run standardized signal preprocessing:

```bash
bash scripts/preprocess/preprocess_eeg.sh --mvnn --precision fp16
bash scripts/preprocess/preprocess_meg.sh --zscore
```

## Main Experiments (`main/`)

### 1. Visual Feature Extraction and Zero-Shot Retrieval

Extract the 12 visual candidate sources used by HiFuse and train the retrieval model (shown for intra-subject THINGS-EEG):

```bash
CONFIG=configs/main/things_eeg/retrieval/extract.yaml \
bash scripts/extract/extract.sh

SEED=2026 CONFIG=configs/main/things_eeg/retrieval/intra/hifuse.yaml \
bash scripts/retrieval/train.sh
```

Batch 5-seed entry scripts are provided at `configs/main/things_eeg/retrieval/{all_intra,all_inter}.sh`; THINGS-MEG configs are located under `configs/main/things_meg/retrieval/`. See [Feature Extraction Guide](scripts/extract/extract_usage.md) and [Retrieval Training Guide](scripts/retrieval/retrieval_usage.md) for parameter and scheduling details.

### 2. Zero-Shot Prototype Classification

Run 200-way zero-shot classification on top of frozen retrieval checkpoints along both the image-prototype and text-prototype routes:

```bash
bash scripts/classification/prepare_image_prototype.sh
CONFIG=configs/main/things_eeg/classification/extract.yaml \
bash scripts/extract/extract.sh
CONFIG=configs/main/things_eeg/classification/intra/image_prototype/hifuse.yaml \
bash scripts/classification/evaluate_image_prototype.sh --device cuda:0

bash scripts/classification/prepare_text_prototype.sh
bash scripts/classification/extract_text_prototype.sh --device cuda:0
CONFIG=configs/main/things_eeg/classification/intra/text_prototype/hifuse.yaml \
bash scripts/classification/train_text_head.sh --device cuda:0
```

See [Prototype Classification Guide](scripts/classification/classification_usage.md) for details.

### 3. Image Reconstruction

Train a linear regression head on cached frozen EEG latents to predict CLIP ViT-H-14 image embeddings, then generate and evaluate reconstructions with frozen SDXL-Turbo and IP-Adapter:

```bash
CONFIG=configs/main/things_eeg/reconstruction/extract.yaml \
bash scripts/extract/extract.sh
CONFIG=configs/main/things_eeg/reconstruction/intra/head/hifuse.yaml \
bash scripts/reconstruction/train_head.sh --device cuda:0
CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
bash scripts/reconstruction/generate.sh --device cuda:0
CONFIG=configs/main/things_eeg/reconstruction/intra/generate.yaml \
bash scripts/reconstruction/evaluate.sh --device cuda:0 --summary-dir results/main/things_eeg/reconstruction/intra
```

See [Image Reconstruction Guide](scripts/reconstruction/reconstruction_usage.md) for details.

## Analysis Experiments and External Baselines (`analysis/`, `baselines/`)

- Analysis experiments run via `scripts/retrieval/train.sh` (or `configs/analysis/<topic>/all_*.sh`) and `scripts/analysis/analyze.sh`; see [Analysis Guide](scripts/analysis/analysis_usage.md).
- External baseline configs reside under `configs/baselines/things_{eeg,meg}/`: run the corresponding `extract/<method>.yaml` profile first, then launch `{intra,inter}/<method>.yaml` via `scripts/retrieval/train.sh`.

## Inspecting Results

Outputs are written to `results/{main,analysis,baselines}/` mirroring the `configs/` hierarchy. Each timestamped run directory saves `result.csv`, `metadata.yaml`, `checkpoint_summary.json`, and training logs, while directory-level `avg_results.csv` and `seed_summary.csv` aggregate metrics across subjects and random seeds. Final metrics report `val best` when a validation split is enabled and `last` otherwise (`test best` is recorded for reference only).

See [scripts/README.md](scripts/README.md) for an index of all script entrypoints.
