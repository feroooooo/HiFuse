# HiFuse

This is the official implementation of *"HiFuse: A Hierarchical Visual Fusion Framework for Unified EEG Visual Decoding"*.

<p align="center">
  <a href="https://arxiv.org/abs/2612.12650"><img src="https://img.shields.io/badge/Paper-arXiv.2612.12650-B31B1B.svg" alt="arXiv"></a>
</p>

![framework](./figure/framework.png)

HiFuse is a hierarchical visual fusion framework for neural visual decoding from EEG and MEG signals. It integrates multi-source visual representations across visual priors, network layers, and vision backbones, supporting zero-shot image retrieval, zero-shot prototype classification, image reconstruction, and diagnostic analysis experiments.

## Environment Setup

Verified environment:
- Python 3.12
- CUDA 12.6
- PyTorch 2.6.0

Create the conda environment:
```bash
conda create -n hifuse python=3.12 -y
conda activate hifuse
```

Install required dependencies:
```bash
pip install -r requirements.txt
```

## Data Preparation

Download THINGS-EEG from the [OSF repository](https://osf.io/y63gw/files) (Images) and [OSF repository](https://osf.io/crxs4/) (EEG), and THINGS-MEG from the [OSF repository](https://osf.io/jum2f/files/rdxy2) (THINGS `object_images`) and [OpenNeuro](https://openneuro.org/datasets/ds004212/versions/2.0.1) (MEG). Either dataset can be downloaded and trained individually. Organize the raw data according to the following directory structure:

THINGS-EEG (~126 GB)
```text
data
└── things_eeg
    ├── image_set
    │   ├── train_images
    │   ├── test_images
    │   └── object_images       # optional: required for image-prototype classification & large-gallery analysis
    └── raw_eeg
        ├── sub-01
        ├── ...
        └── sub-10
```

THINGS-MEG (~36 GB)
```text
data
└── things_meg
    ├── image_set
    │   └── object_images
    ├── raw_meg
    │   ├── sub-01
    │   │   ├── preprocessed_P1-epo-1.fif
    │   │   ├── preprocessed_P1-epo-2.fif
    │   │   ├── preprocessed_P1-epo-3.fif
    │   │   └── preprocessed_P1-epo.fif
    │   ├── ...
    │   └── sub-04
    └── sourcedata
        ├── sample_attributes_P1.csv
        ├── ...
        └── sample_attributes_P4.csv
```

The raw EEG and MEG recordings can be obtained using the provided download scripts, whereas the stimulus image sets (`train_images`, `test_images`, and `object_images`) must be downloaded manually:

```bash
# THINGS-EEG
bash scripts/download/download_eeg.sh

# THINGS-MEG
bash scripts/download/download_meg.sh
```

💡 **Tip:** `data/things_eeg/image_set/object_images` comes from the same [THINGS object image database](https://osf.io/jum2f/files/rdxy2) used by THINGS-MEG and can be symlinked if both datasets are prepared.

## Data Preprocessing

Run standardized signal preprocessing on the raw EEG and MEG recordings:

```bash
# THINGS-EEG
bash scripts/preprocess/preprocess_eeg.sh --mvnn --precision fp16

# THINGS-MEG
bash scripts/preprocess/preprocess_meg.sh --zscore
```

💡 **Tip:** Passing `--precision fp16` reduces both disk storage and in-memory footprint by saving preprocessed signals in half precision, typically with negligible impact on decoding performance.

## Configuration and Output Layout

All commands run from the repository root, with datasets, experiment outputs, and temporary files stored under `data/`, `results/`, and `tmp/`. `configs/` and `results/` mirror each other across three top-level sections (full schema templates are provided in `configs/templates/`):

- `main/`: **Main experiments**, covering zero-shot retrieval, prototype classification, and image reconstruction on THINGS-EEG, plus zero-shot retrieval on THINGS-MEG.
- `analysis/`: **Analysis experiments**, covering retrieval ablations, single-source and score-ensemble comparisons, large-gallery retrieval, branch contribution decomposition, temporal windows, brain regions, frequency bands, EEG encoder comparisons, visual source variants, hyperparameter sensitivity, and training data/subject scaling.
- `baselines/`: **External baselines** integrated into the unified framework (`nice`, `neurobridge`, `ubp`, `ats`, `blurfusion`, `shallowalign`).

## Main Experiments

Pretrained weights used for visual feature extraction, text encoding, and image reconstruction (OpenCLIP, EVA-02, InternViT-6B, DINOv2, SDXL-Turbo, and IP-Adapter) are automatically downloaded on first run into the standard Hugging Face cache directory (configurable via `HF_HOME`).

### 1. Visual Feature Extraction and Zero-Shot Retrieval

Extract the 12 visual candidate sources used by HiFuse and train the retrieval model:

```bash
# THINGS-EEG: extract features
CONFIG=configs/main/things_eeg/retrieval/extract.yaml \
bash scripts/extract/extract.sh

# THINGS-EEG: intra-subject retrieval
SEED=2026 CONFIG=configs/main/things_eeg/retrieval/intra/hifuse.yaml \
bash scripts/retrieval/train.sh

# THINGS-EEG: inter-subject retrieval (leave-one-subject-out)
SEED=2026 CONFIG=configs/main/things_eeg/retrieval/inter/hifuse.yaml \
bash scripts/retrieval/train.sh
```

For THINGS-MEG:

```bash
# THINGS-MEG: extract features
CONFIG=configs/main/things_meg/retrieval/extract.yaml \
bash scripts/extract/extract.sh

# THINGS-MEG: intra-subject / inter-subject retrieval
SEED=2026 CONFIG=configs/main/things_meg/retrieval/intra/hifuse.yaml \
bash scripts/retrieval/train.sh

SEED=2026 CONFIG=configs/main/things_meg/retrieval/inter/hifuse.yaml \
bash scripts/retrieval/train.sh
```

Batch 5-seed entry scripts for THINGS-EEG are provided at `configs/main/things_eeg/retrieval/{all_intra,all_inter}.sh`. See [Feature Extraction Guide](scripts/extract/extract_usage.md) and [Retrieval Training Guide](scripts/retrieval/retrieval_usage.md) for parameter and scheduling details.

💡 **Tip:** When extracting InternViT-6B features, hardware-accelerated FlashAttention is enabled automatically if `flash-attn` is installed, and falls back to standard PyTorch attention otherwise.

### 2. Zero-Shot Prototype Classification

Run 200-way zero-shot classification on top of frozen retrieval checkpoints along both the image-prototype and text-prototype routes (batch script: `configs/main/things_eeg/classification/all_intra.sh`):

```bash
# Image-prototype route
bash scripts/classification/prepare_image_prototype.sh
CONFIG=configs/main/things_eeg/classification/extract.yaml \
bash scripts/extract/extract.sh
CONFIG=configs/main/things_eeg/classification/intra/image_prototype/hifuse.yaml \
bash scripts/classification/evaluate_image_prototype.sh --device cuda:0

# Text-prototype route
bash scripts/classification/prepare_text_prototype.sh
bash scripts/classification/extract_text_prototype.sh --device cuda:0
CONFIG=configs/main/things_eeg/classification/intra/text_prototype/hifuse.yaml \
bash scripts/classification/train_text_head.sh --device cuda:0
```

See [Prototype Classification Guide](scripts/classification/classification_usage.md) for details.

### 3. Image Reconstruction

Train a linear regression head on cached frozen EEG latents to predict CLIP ViT-H-14 image embeddings, then generate and evaluate reconstructions with frozen SDXL-Turbo and IP-Adapter (batch script: `configs/main/things_eeg/reconstruction/all_intra.sh`):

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

## Analysis Experiments and External Baselines

- **Analysis experiments**: run via `scripts/retrieval/train.sh` (or batch scripts `configs/analysis/<topic>/all_*.sh`) and `scripts/analysis/analyze.sh`; see [Analysis Guide](scripts/analysis/analysis_usage.md).
- **External baselines**: configs reside under `configs/baselines/things_{eeg,meg}/`. Run the corresponding `extract/<method>.yaml` profile first, then launch `{intra,inter}/<method>.yaml` via `scripts/retrieval/train.sh`.

## Inspecting Results

Outputs are written to `results/{main,analysis,baselines}/` mirroring the `configs/` hierarchy. Each timestamped run directory saves `result.csv`, `metadata.yaml`, `checkpoint_summary.json`, and training logs, while directory-level `avg_results.csv` and `seed_summary.csv` aggregate metrics across subjects and random seeds.

See [scripts/README.md](scripts/README.md) for an index of all script entrypoints.

## Acknowledgements

We thank the authors of the following datasets and prior works that made this project possible:

- [A large and rich EEG dataset for modeling human visual object recognition](https://www.alegifford.com/projects/eeg_dataset/) [THINGS-EEG]
- [THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in human brain and behavior](https://elifesciences.org/articles/82580) [THINGS-MEG]
- [Decoding Natural Images from EEG for Object Recognition](https://github.com/eeyhsong/NICE-EEG) [NICE, ICLR 2024]
- [Bridging the Vision-Brain Gap with an Uncertainty-Aware Blur Prior](https://github.com/HaitaoWuTJU/Uncertainty-aware-Blur-Prior) [UBP, CVPR 2025]
- [NeuroBridge: Bio-Inspired Self-Supervised EEG-to-Image Decoding via Cognitive Priors and Bidirectional Semantic Alignment](https://github.com/feroooooo/NeuroBridge) [NeuroBridge, AAAI 2026]
- [Shrinking the Teacher: An Adaptive Teaching Paradigm for Asymmetric EEG-Vision Alignment](https://github.com/LukunWuXDU/ATS) [ATS, AAAI 2026]
- [Leveraging Visual Blur Perception Characteristics for EEG Decoding](https://github.com/makeitperfect/VisualEEGDecoding) [BlurFusion, AAAI 2026]
- [Deep Models, Shallow Alignment: Uncovering the Granularity Mismatch in Neural Decoding](https://github.com/yangdu-neuroai/shallow-alignment) [ShallowAlign, TMLR 2026]

## Citation

If you find our work helpful in your research, please consider citing:

```bibtex
@article{zhang2026hifuse,
  title={HiFuse: A Hierarchical Visual Fusion Framework for Unified EEG Visual Decoding},
  author={Zhang, Wenjiang and Zhang, Chen and Zhao, Huimin and Zhong, Suyu},
  journal={arXiv preprint arXiv:2612.12650},
  year={2026}
}
```

## Contact

For any inquiries or further information, feel free to contact: wjzhang1218@gmail.com
