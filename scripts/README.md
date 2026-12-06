# Scripts

`scripts/` provides unified shell entrypoints and usage guides across seven workflow stages. Every script automatically switches to the repository root and adds `src/` to `PYTHONPATH`.

| Stage | Entrypoint Scripts | Config Locations | Documentation |
| --- | --- | --- | --- |
| Data Download | `scripts/download/download_eeg.sh`<br>`scripts/download/download_meg.sh` | - | [README](../README.md#data-download-and-preprocessing) |
| Signal Preprocessing | `scripts/preprocess/preprocess_eeg.sh`<br>`scripts/preprocess/preprocess_meg.sh` | - | [README](../README.md#data-download-and-preprocessing) |
| Feature Extraction | `scripts/extract/extract.sh` | `scripts/extract/default_env.yaml`<br>`configs/main/**/extract.yaml`<br>`configs/analysis/{large_gallery,visual_source_variants}/extract.yaml`<br>`configs/baselines/things_{eeg,meg}/extract/*.yaml` | [extract_usage.md](extract/extract_usage.md) |
| Retrieval Training | `scripts/retrieval/train.sh` | `scripts/retrieval/default_env.yaml`<br>`configs/main/things_{eeg,meg}/retrieval/{intra,inter}/*.yaml`<br>`configs/analysis/**/*.yaml`<br>`configs/baselines/things_{eeg,meg}/{intra,inter}/*.yaml` | [retrieval_usage.md](retrieval/retrieval_usage.md) |
| Prototype Classification | `scripts/classification/prepare_image_prototype.sh`<br>`scripts/classification/evaluate_image_prototype.sh`<br>`scripts/classification/prepare_text_prototype.sh`<br>`scripts/classification/extract_text_prototype.sh`<br>`scripts/classification/train_text_head.sh` | `configs/main/things_eeg/classification/intra/{image_prototype,text_prototype}/*.yaml` | [classification_usage.md](classification/classification_usage.md) |
| Image Reconstruction | `scripts/reconstruction/train_head.sh`<br>`scripts/reconstruction/generate.sh`<br>`scripts/reconstruction/evaluate.sh` | `configs/main/things_eeg/reconstruction/intra/head/*.yaml`<br>`configs/main/things_eeg/reconstruction/intra/generate.yaml` | [reconstruction_usage.md](reconstruction/reconstruction_usage.md) |
| Analysis and Aggregation | `scripts/analysis/analyze.sh` | `configs/analysis/{large_gallery,single_ensemble,trial_average,frequency_band}/` | [analysis_usage.md](analysis/analysis_usage.md) |
