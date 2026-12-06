# Frequency Band Analysis

This experiment compares bandpass (`only`) and bandstop (`drop`) settings on THINGS-EEG across five canonical frequency bands: delta (1-4 Hz), theta (4-8 Hz), alpha (8-13 Hz), beta (13-30 Hz), and gamma (30-80 Hz). Continuous EEG recordings are filtered independently per session using a zero-phase bidirectional 4th-order Butterworth IIR filter in second-order sections (SOS) form, followed by the standard broadband pipeline: baseline correction, resampling to 250 Hz, 0-1 s post-stimulus epoching, and trial sorting. Each filtered condition reuses the MVNN spatial whitening matrix estimated from the broadband training trials of the same subject and session without extra line-noise filtering.

## Preprocessing

Run from the repository root:

```bash
conda activate hifuse
bash scripts/analysis/analyze.sh prepare_frequency_band \
  --output-dir data/things_eeg/frequency_band
```

Use `--subjects` to process a subset of subjects. Raw continuous recordings are read from `data/things_eeg/raw_eeg/`, and reference metadata/settings are read from `data/things_eeg/preprocessed_eeg/`. Outputs store float32 trial-averaged arrays while keeping a length-1 repetition axis so the standard training pipeline can load them directly.

The output root contains:

- `{only,drop}_{delta,theta,alpha,beta,gamma}/sub-XX/{train,test}.npy`: trial-averaged training and test EEG arrays.
- `info.json` inside each condition directory: band range, filter parameters, whitening provenance, averaging mode, and array shapes.
- `whitening/sub-XX_ses-YY.npy`: spatial whitening matrix estimated from broadband training trials.
- `sub-XX.json`: timestamp, raw sampling rate, numerical check against existing fp16 broadband inputs, and per-stage timings; its presence marks the subject complete and skips it on subsequent runs.
- `completion.json`: summary written once all requested subjects finish.
- `filter_responses_1000hz.npz`: bidirectional magnitude responses at the 1,000 Hz design sampling rate.

Keep the generated condition directories under `data/things_eeg/frequency_band/` so `dataset.eeg_data_dir: ./data/things_eeg/frequency_band/<condition>` resolves directly during training.

## Training and Summary

Training profiles are located at `configs/analysis/frequency_band/intra/{only,drop}_{delta,theta,alpha,beta,gamma}.yaml`. Each profile covers all 10 subjects using the intra-subject HiFuse setup (all channels, 0-1 s window, BVE encoder, batch size 1024, 150 epochs, learning rate 1e-3, weight decay 1e-2, fixed temperature 1.0, `val_mode: none`, reporting `last`).

Preview or run all 5 seeds (2026-2030) and generate `seed_summary.csv` from the repository root:

```bash
conda activate hifuse
DRY_RUN=1 bash configs/analysis/frequency_band/all_intra.sh
bash configs/analysis/frequency_band/all_intra.sh
```

Run a single condition:

```bash
CONFIG=configs/analysis/frequency_band/intra/only_delta.yaml \
SEED=2026 bash scripts/retrieval/train.sh
```

Outputs are written to `results/analysis/frequency_band/intra/<condition>/seed_<seed>/`.
