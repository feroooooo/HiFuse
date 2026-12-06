# Analysis Experiments and Evaluation Guide

Configs for retrieval ablations, single-source and score-ensemble comparisons, large-gallery retrieval, branch contribution decomposition, temporal windows, brain regions, frequency bands, EEG encoder comparisons, visual source variants, hyperparameter sensitivity, and training data/subject scaling reside under `configs/analysis/`, with default outputs written to `results/analysis/`. Pure training analyses run directly via `scripts/retrieval/train.sh` (or `all_*.sh` inside each topic directory); analyses requiring preprocessing or post-hoc frozen-checkpoint evaluation reside in `src/analysis/` and run through `scripts/analysis/analyze.sh`. All commands run from the repository root.

```bash
conda activate hifuse
bash scripts/analysis/analyze.sh <subcommand> [args...]
```

## 1. Large-Gallery Retrieval (`large_gallery`)

1. Generate the cross-concept distractor image manifest (excluding images shown in the training split) and extract features in manifest mode:

```bash
bash scripts/analysis/analyze.sh prepare_large_gallery
CONFIG=configs/analysis/large_gallery/extract.yaml \
GROUP=all bash scripts/extract/extract.sh
```

Within-concept distractor images reuse the manifest and extracted features prepared for classification under `data/things_eeg/classification/image_prototype/`.

2. Evaluate frozen main retrieval checkpoints across gallery sizes of 200, 1,000, 2,000, 5,000, and the full 9,567-image pool at both image and concept levels:

```bash
bash scripts/analysis/analyze.sh eval_large_gallery \
  --config configs/analysis/large_gallery/intra/hifuse.yaml --device cuda:0
bash scripts/analysis/analyze.sh eval_large_gallery \
  --config configs/analysis/large_gallery/intra/single.yaml --device cuda:0
```

Outputs are written to `results/analysis/large_gallery/intra/{hifuse,single}/large_gallery_long.csv`.

## 2. Single-Source and Score Ensemble (`single_ensemble`)

After training all 12 single-source models (plus the parameter-matched Single baseline), run `eval_ensemble` to evaluate individual sources and the equal-weight score-averaging ensemble on both 200-way and large-gallery retrieval:

```bash
bash configs/analysis/single_ensemble/all_intra.sh
bash configs/analysis/single_ensemble/all_inter.sh
```

Or run the ensemble evaluation standalone:

```bash
bash scripts/analysis/analyze.sh eval_ensemble \
  --config configs/analysis/single_ensemble/intra/eval.yaml \
  --seeds 2026 2027 2028 2029 2030 --device cuda:0
```

Outputs are written to `results/analysis/single_ensemble/{intra,inter}/eval/{ensemble_long,ensemble_summary}.csv`.

## 3. Branch Contribution Decomposition (`fusion_contribution`)

Decompose the test-set score of score-mode HiFuse into exact covariance contribution shares across vision backbones and network layers, along with effective prior-level weights:

```bash
bash scripts/analysis/analyze.sh eval_fusion_contribution \
  --runs results/main/things_eeg/retrieval/intra/hifuse \
  --output results/analysis/fusion_contribution/intra/fusion_contribution.csv \
  --device cuda:0

bash scripts/analysis/analyze.sh eval_fusion_contribution \
  --runs results/main/things_eeg/retrieval/inter/hifuse \
  --output results/analysis/fusion_contribution/inter/fusion_contribution.csv \
  --device cuda:0
```

## 4. Trial Averaging Analysis (`trial_average`)

- **Test-only repetition subsampling** (reusing frozen main retrieval checkpoints across 1, 2, 5, 10, 20, 40, and 80 averaged test repetitions):

```bash
bash scripts/analysis/analyze.sh eval_trial_average \
  --config configs/analysis/trial_average/test_only/eval.yaml \
  --seeds 2026 2027 2028 2029 2030 --device cuda:0
```

- **Train x Test repetition grid**: train `configs/analysis/trial_average/train_test_grid/intra/train_{1,2,3}.yaml` via `scripts/retrieval/train.sh` first, then run:

```bash
bash scripts/analysis/analyze.sh eval_trial_average \
  --config configs/analysis/trial_average/train_test_grid/eval.yaml \
  --seeds 2026 2027 2028 2029 2030 --device cuda:0
```

## 5. Frequency Band Input Preparation (`frequency_band`)

Generate bandpass (`only`) and bandstop (`drop`) trial-averaged EEG inputs across delta, theta, alpha, beta, and gamma bands from raw continuous recordings (see [Frequency Band README](../../configs/analysis/frequency_band/README.md)):

```bash
bash scripts/analysis/analyze.sh prepare_frequency_band \
  --output-dir data/things_eeg/frequency_band
```

## 6. Subject and Seed Result Aggregation (`compute_avg_results`, `compute_seed_results`)

Aggregate per-subject `result.csv` files inside a single run directory into `avg_results.csv`, or aggregate `avg_results.csv` across multiple random seeds for a config tree into `seed_results_long.csv`, `seed_summary.csv`, and `seed_subject_summary.csv`:

```bash
bash scripts/analysis/analyze.sh compute_avg_results \
  --result_dir results/main/things_eeg/retrieval/intra/hifuse/seed_2026

bash scripts/analysis/analyze.sh compute_seed_results \
  --config-root configs/main/things_eeg/retrieval/intra \
  --result-root results/main/things_eeg/retrieval/intra \
  --seeds 2026 2027 2028 2029 2030
```
