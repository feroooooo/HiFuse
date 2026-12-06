from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader

from module.dataset import EEGPreImageDataset
from retrieval.checkpoint import (
    runtime_specs_from_metadata,
    _metadata_subjects,
    load_models_from_metadata,
)


def _project_path(path: Any) -> Any:
    if not isinstance(path, str) or not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.normpath(path)


def build_dataset_from_metadata(metadata: dict[str, Any], *, split: str) -> EEGPreImageDataset:
    if split not in {"train", "val", "test"}:
        raise ValueError("`split` must be `train`, `val`, or `test`.")
    runtime_specs = runtime_specs_from_metadata(metadata)
    image_features = runtime_specs.get("image_features") or {}
    eeg_input = (metadata.get("input") or {}).get("eeg") or {}
    text_input = (metadata.get("input") or {}).get("text") or {}
    data_average = eeg_input.get("data_average") or {}
    train_split = split == "train"
    average_key = "train" if train_split else "test"
    runtime = metadata.get("runtime") or {}
    return EEGPreImageDataset(
        subject_ids=_metadata_subjects(metadata, split),
        eeg_data_dir=_project_path(eeg_input.get("data_dir")),
        selected_channels=list(eeg_input.get("selected_channels") or []),
        time_window=list(eeg_input.get("time_window") or []),
        text_feature_dir=_project_path(text_input.get("feature_dir")) or "",
        average=bool(data_average.get(average_key, True)),
        _random=bool(eeg_input.get("data_random", False)) if train_split else False,
        train=train_split,
        data_average_ratio=data_average.get(f"{average_key}_ratio"),
        data_average_count=data_average.get(f"{average_key}_count"),
        average_split=average_key,
        random_seed=runtime.get("seed"),
        image_sources=image_features.get("sources"),
        source_tree=image_features.get("source_tree"),
        source_feature_l2norm=bool(image_features.get("source_feature_l2norm", False)),
    )


def _move_image_batch_to_device(image_feature_batch, device):
    if isinstance(image_feature_batch, (list, tuple)):
        return [candidate_feature.to(device) for candidate_feature in image_feature_batch]
    return image_feature_batch.to(device)


def load_feature_mode_embeddings(
    *,
    metadata: dict[str, Any],
    checkpoint_path: str,
    split: str,
    batch_size: int,
    device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset = build_dataset_from_metadata(metadata, split=split)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    runtime_specs = runtime_specs_from_metadata(metadata)
    if ((runtime_specs.get("fusion") or {}).get("mode") != "feature"):
        raise ValueError("Analysis embedding export requires feature-mode image fusion.")
    model, image_fusion = load_models_from_metadata(metadata, checkpoint_path, device=device)

    eeg_features = []
    image_features = []
    image_indices = []
    with torch.no_grad():
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            image_feature_batch = _move_image_batch_to_device(batch[1], device)
            subject_id_batch = batch[3].to(device)
            dataset_index_batch = batch[7].cpu().numpy()
            if ((metadata.get("model") or {}).get("eeg_encoder") or {}).get("type") == "ATM":
                eeg_latent_batch = model(eeg_batch, subject_id_batch)
            else:
                eeg_latent_batch = model(eeg_batch)
            image_feature_batch = image_fusion.encode_feature(
                image_feature_batch,
                sample_indices=dataset_index_batch,
            )
            eeg_feature_batch = image_fusion.encode_eeg(eeg_latent_batch)
            eeg_features.append(eeg_feature_batch.cpu().numpy())
            image_features.append(image_feature_batch.cpu().numpy())
            image_indices.append(batch[5].cpu().numpy())

    return (
        np.concatenate(eeg_features, axis=0),
        np.concatenate(image_features, axis=0),
        np.concatenate(image_indices, axis=0),
    )


def compute_feature_similarity(eeg_features: np.ndarray, image_features: np.ndarray) -> np.ndarray:
    return cosine_similarity(eeg_features, image_features)
