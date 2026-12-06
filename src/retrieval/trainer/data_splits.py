from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np
from torch.utils.data import DataLoader

from module.dataset import EEGPreImageDataset, EEGPreImageDatasetView, RandomSmooth
from module.profile_utils import flow_style_list
from retrieval.train_config import TrainJobConfig


@dataclass
class PreparedTrainingData:
    train_source_dataset: EEGPreImageDataset
    train_dataset: EEGPreImageDataset | EEGPreImageDatasetView
    val_dataset: EEGPreImageDataset | EEGPreImageDatasetView | None
    test_dataset: EEGPreImageDataset
    train_dataloader: DataLoader
    val_dataloader: DataLoader | None
    test_dataloader: DataLoader
    val_split_summary: list[dict[str, Any]] | None
    val_class_split_info: dict[str, Any] | None
    train_subset_info: dict[str, Any] | None


def build_dataset_image_kwargs(runtime_specs: dict[str, Any]) -> dict[str, Any]:
    image_features = runtime_specs.get("image_features") or {}
    return {
        "image_sources": image_features.get("sources"),
        "source_tree": image_features.get("source_tree"),
        "source_feature_l2norm": image_features.get("source_feature_l2norm", False),
    }


def build_training_subset_view(
    dataset: EEGPreImageDataset | EEGPreImageDatasetView,
    *,
    images_per_concept: int | None,
    concept_count: int | None,
    seed: int | None,
    subject_assignment_file: str | None = None,
):
    if images_per_concept is None and concept_count is None and not subject_assignment_file:
        return dataset, None

    num_objects = dataset.num_objects
    num_images = dataset.num_images_per_object
    if subject_assignment_file:
        with open(subject_assignment_file, encoding="utf-8") as handle:
            assignment = json.load(handle)
        positions = np.asarray(assignment["subject_positions_by_stimulus"])
        if assignment["seed"] != seed or assignment["subject_count"] != dataset.num_subjects:
            raise ValueError("Subject assignment seed and subject_count must match the training configuration.")
        if positions.shape != (num_objects, num_images) or not np.issubdtype(positions.dtype, np.integer):
            raise ValueError("Subject assignment must be an integer array shaped [concepts, images_per_concept].")
        if np.any(positions < 0) or np.any(positions >= dataset.num_subjects):
            raise ValueError("Subject assignment contains out-of-range subject positions.")
        stimulus_count = num_objects * num_images
        sample_indices = positions.reshape(-1) * stimulus_count + np.arange(stimulus_count)
        counts = np.bincount(positions.reshape(-1), minlength=dataset.num_subjects)
        subset_info = {
            "subject_assignment_file": subject_assignment_file,
            "seed": seed,
            "source_concept_count": num_objects,
            "source_images_per_concept": num_images,
            "selected_sample_count": stimulus_count,
            "samples_by_subject": [
                {"subject_id": subject_id, "count": int(count)}
                for subject_id, count in zip(dataset.subject_ids, counts)
            ],
        }
        return EEGPreImageDatasetView(dataset, sample_indices, train=True), subset_info

    rng = np.random.default_rng(seed)
    if images_per_concept is not None:
        if not 1 <= images_per_concept <= num_images:
            raise ValueError(f"`train_images_per_concept` must be between 1 and {num_images}.")
        stimulus_indices = np.concatenate(
            [
                object_idx * num_images + rng.permutation(num_images)[:images_per_concept]
                for object_idx in range(num_objects)
            ]
        )
    else:
        if concept_count is None or not 1 <= concept_count <= num_objects:
            raise ValueError(f"`train_concept_count` must be between 1 and {num_objects}.")
        object_indices = rng.permutation(num_objects)[:concept_count]
        stimulus_indices = (object_indices[:, None] * num_images + np.arange(num_images)).reshape(-1)

    stimulus_indices = np.sort(stimulus_indices)
    sample_indices = np.concatenate(
        [
            subject_idx * num_objects * num_images + stimulus_indices
            for subject_idx in range(dataset.num_subjects)
        ]
    )
    subset_info = {
        "seed": seed,
        "source_concept_count": num_objects,
        "source_images_per_concept": num_images,
        "selected_stimulus_indices": flow_style_list(stimulus_indices.tolist()),
    }
    return EEGPreImageDatasetView(dataset, sample_indices, train=True), subset_info


def build_subject_split_views(
    dataset: EEGPreImageDataset,
    *,
    val_ratio: float,
):
    subject_index_groups = dataset.get_subject_sample_index_groups()

    train_index_groups = []
    val_index_groups = []
    split_summary = []
    for subject_id, subject_indices in zip(dataset.subject_ids, subject_index_groups):
        shuffled_indices = np.random.permutation(subject_indices)
        train_count = int(shuffled_indices.shape[0] * (1 - val_ratio))
        val_count = shuffled_indices.shape[0] - train_count
        if train_count <= 0 or val_count <= 0:
            raise ValueError(
                "Each subject must retain at least one train sample and one validation sample when "
                f"`val_mode=split` is enabled. Subject {subject_id} produced "
                f"train_count={train_count}, val_count={val_count}."
            )
        train_index_groups.append(np.sort(shuffled_indices[:train_count]))
        val_index_groups.append(np.sort(shuffled_indices[train_count:]))
        split_summary.append(
            {
                "subject_id": int(subject_id),
                "train_count": int(train_count),
                "val_count": int(val_count),
            }
        )

    train_indices = np.concatenate(train_index_groups, axis=0)
    val_indices = np.concatenate(val_index_groups, axis=0)
    train_view = EEGPreImageDatasetView(dataset, train_indices, train=True)
    val_view = EEGPreImageDatasetView(dataset, val_indices, train=False)
    return train_view, val_view, split_summary


def build_class_split_views(
    dataset: EEGPreImageDataset,
    *,
    val_ratio: float,
):
    if dataset.random:
        raise ValueError("`class_split` requires stable dataset indices and does not support random sampling.")

    object_indices = np.arange(dataset.num_objects, dtype=np.int64)
    shuffled_object_indices = np.random.permutation(object_indices)
    train_object_count = int(dataset.num_objects * (1 - val_ratio))
    val_object_count = dataset.num_objects - train_object_count
    if train_object_count <= 0 or val_object_count <= 0:
        raise ValueError(
            "The class-level validation split must retain at least one train object and one validation object. "
            f"`val_mode=class_split` produced train_object_count={train_object_count}, "
            f"val_object_count={val_object_count}."
        )

    train_object_indices = np.sort(shuffled_object_indices[:train_object_count])
    val_object_indices = np.sort(shuffled_object_indices[train_object_count:])

    samples_per_object = dataset.num_images_per_object
    if not dataset.average:
        samples_per_object *= dataset.num_repetitions
    samples_per_subject = dataset.num_objects * samples_per_object

    def build_indices_for_objects(selected_object_indices):
        index_groups = []
        for subject_idx in range(dataset.num_subjects):
            subject_offset = subject_idx * samples_per_subject
            for object_idx in selected_object_indices:
                object_offset = subject_offset + int(object_idx) * samples_per_object
                index_groups.append(
                    np.arange(object_offset, object_offset + samples_per_object, dtype=np.int64)
                )
        return np.concatenate(index_groups, axis=0)

    train_indices = build_indices_for_objects(train_object_indices)
    val_indices = build_indices_for_objects(val_object_indices)
    split_summary = [
        {
            "subject_id": int(subject_id),
            "train_count": int(train_object_count * samples_per_object),
            "val_count": int(val_object_count * samples_per_object),
            "train_object_count": int(train_object_count),
            "val_object_count": int(val_object_count),
        }
        for subject_id in dataset.subject_ids
    ]
    class_split_info = {
        "train_object_count": int(train_object_count),
        "val_object_count": int(val_object_count),
        "val_object_indices": [int(object_idx) for object_idx in val_object_indices],
    }

    train_view = EEGPreImageDatasetView(dataset, np.sort(train_indices), train=True)
    val_view = EEGPreImageDatasetView(dataset, np.sort(val_indices), train=False)
    return train_view, val_view, split_summary, class_split_info


def format_average_repetition_summary(dataset) -> str | None:
    metadata = dataset.get_average_repetition_metadata()
    if metadata is None:
        return None

    grouped_counts: dict[tuple[int, int], int] = {}
    for item in metadata["by_subject"]:
        key = (item["selected"], item["total"])
        grouped_counts[key] = grouped_counts.get(key, 0) + 1
    count_summary = ", ".join(
        f"selected={selected}/{total} ({subject_count} subjects)"
        for (selected, total), subject_count in grouped_counts.items()
    )
    return f"mode={metadata['mode']}, {count_summary}"


def log_average_repetition_summary(log_fn, label: str, dataset) -> None:
    summary = format_average_repetition_summary(dataset)
    if summary is not None:
        log_fn(f"{label} repetition averaging: {summary}")


def build_datasets_and_loaders(cfg: TrainJobConfig, log) -> PreparedTrainingData:
    image_options = build_dataset_image_kwargs(cfg.runtime_specs)

    print("\n>>> Loading Train Data <<<")
    eeg_transform = None
    if cfg.eeg_aug and cfg.eeg_aug_type == "smooth":
        eeg_transform = RandomSmooth(kernel_size=5, smooth_prob=0.3)

    train_source_dataset = EEGPreImageDataset(
        subject_ids=cfg.train_subject_ids,
        eeg_data_dir=cfg.eeg_data_dir,
        selected_channels=cfg.selected_channels,
        time_window=cfg.time_window,
        text_feature_dir=cfg.text_feature_dir,
        average=cfg.train_data_average,
        _random=cfg.data_random,
        eeg_transform=eeg_transform,
        train=True,
        eeg_test_aug=cfg.eeg_test_aug,
        frozen_eeg_prior=cfg.frozen_eeg_prior,
        data_average_ratio=cfg.train_data_average_ratio,
        data_average_count=cfg.train_data_average_count,
        average_split="train",
        random_seed=cfg.seed,
        **image_options,
    )
    log_average_repetition_summary(log, "train", train_source_dataset)

    val_dataset = None
    val_split_summary = None
    val_class_split_info = None
    if cfg.val_mode == "split":
        train_dataset, val_dataset, val_split_summary = build_subject_split_views(
            train_source_dataset,
            val_ratio=cfg.val_split_ratio,
        )
        log(f"Validation mode: split (ratio={cfg.val_split_ratio:.4f}, seed={cfg.seed})")
        log_average_repetition_summary(log, "validation train-side", val_dataset)
        log(f"train source data length: {len(train_source_dataset)}")
        for split_item in val_split_summary:
            log(
                f"Split subject {split_item['subject_id']:02d}: "
                f"train={split_item['train_count']}, val={split_item['val_count']}"
            )
    elif cfg.val_mode == "class_split":
        train_dataset, val_dataset, val_split_summary, val_class_split_info = build_class_split_views(
            train_source_dataset,
            val_ratio=cfg.val_split_ratio,
        )
        log(f"Validation mode: class_split (ratio={cfg.val_split_ratio:.4f}, seed={cfg.seed})")
        log_average_repetition_summary(log, "validation train-side", val_dataset)
        log(f"train source data length: {len(train_source_dataset)}")
        log(
            f"Class split objects: train={val_class_split_info['train_object_count']}, "
            f"val={val_class_split_info['val_object_count']}"
        )
        log(f"Class split val object indices: {val_class_split_info['val_object_indices']}")
        for split_item in val_split_summary:
            log(
                f"Class split subject {split_item['subject_id']:02d}: "
                f"train={split_item['train_count']}, val={split_item['val_count']}"
            )
    else:
        train_dataset = train_source_dataset
        log(f"Validation mode: {cfg.val_mode}")

    train_dataset, train_subset_info = build_training_subset_view(
        train_dataset,
        images_per_concept=cfg.train_images_per_concept,
        concept_count=cfg.train_concept_count,
        seed=cfg.seed,
        subject_assignment_file=cfg.train_subject_assignment_file,
    )
    if train_subset_info is not None:
        log(f"Training subset: {len(train_dataset)} / {len(train_source_dataset)} samples (seed={cfg.seed})")

    log(f"EEG sample points: {train_dataset.num_sample_points}")
    log(f"feature dimension: {train_dataset.feature_dim}")
    log(f"target feature dimension: {cfg.feature_dim}")
    if train_dataset.candidate_feature_dims:
        log(f"image candidate feature dimensions: {train_dataset.candidate_feature_dims}")
    log(f"data length: {len(train_dataset)}")
    log(f"number of channels: {train_dataset.channels_num}")

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=cfg.train_drop_last,
        num_workers=0,
    )
    log(f"training dataloader batches per epoch: {len(train_dataloader)} (drop_last={cfg.train_drop_last})")

    val_dataloader = None
    if cfg.val_mode == "subject":
        print("\n>>> Loading Validation Data <<<")
        val_dataset = EEGPreImageDataset(
            subject_ids=cfg.val_subject_ids,
            eeg_data_dir=cfg.eeg_data_dir,
            selected_channels=cfg.selected_channels,
            time_window=cfg.time_window,
            text_feature_dir=cfg.text_feature_dir,
            average=cfg.test_data_average,
            _random=False,
            eeg_transform=eeg_transform,
            train=False,
            eeg_test_aug=cfg.eeg_test_aug,
            frozen_eeg_prior=cfg.frozen_eeg_prior,
            data_average_ratio=cfg.test_data_average_ratio,
            data_average_count=cfg.test_data_average_count,
            average_split="test",
            random_seed=cfg.seed,
            **image_options,
        )
        log(f"validation data length: {len(val_dataset)}")
        log_average_repetition_summary(log, "validation test-side", val_dataset)
        val_dataloader = DataLoader(val_dataset, batch_size=min(200, len(val_dataset)), shuffle=False)
    elif cfg.val_mode in ("split", "class_split") and val_dataset is not None:
        log(f"validation data length: {len(val_dataset)}")
        val_dataloader = DataLoader(val_dataset, batch_size=min(200, len(val_dataset)), shuffle=False)

    print("\n>>> Loading Test Data <<<")
    test_dataset = EEGPreImageDataset(
        subject_ids=cfg.test_subject_ids,
        eeg_data_dir=cfg.eeg_data_dir,
        selected_channels=cfg.selected_channels,
        time_window=cfg.time_window,
        text_feature_dir=cfg.text_feature_dir,
        average=cfg.test_data_average,
        _random=False,
        eeg_transform=eeg_transform,
        train=False,
        eeg_test_aug=cfg.eeg_test_aug,
        frozen_eeg_prior=cfg.frozen_eeg_prior,
        data_average_ratio=cfg.test_data_average_ratio,
        data_average_count=cfg.test_data_average_count,
        average_split="test",
        random_seed=cfg.seed,
        **image_options,
    )
    test_dataloader = DataLoader(test_dataset, batch_size=min(200, len(test_dataset)), shuffle=False)
    log(f"test data length: {len(test_dataset)}")
    log_average_repetition_summary(log, "test-side", test_dataset)

    return PreparedTrainingData(
        train_source_dataset=train_source_dataset,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=test_dataloader,
        val_split_summary=val_split_summary,
        val_class_split_info=val_class_split_info,
        train_subset_info=train_subset_info,
    )
