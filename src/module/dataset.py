import os
import json
import random
import hashlib
from typing import Any

import torch
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm


class RandomSmooth:
    """Apply moving-average smoothing along the time axis per channel with probability `smooth_prob`."""

    def __init__(self, kernel_size: int = 5, smooth_prob: float = 0.5):
        self.kernel_size = kernel_size
        self.smooth_prob = smooth_prob

    def __call__(self, eeg_data: np.ndarray) -> np.ndarray:
        ch, time_len = eeg_data.shape
        smoothed = np.copy(eeg_data)
        for c in range(ch):
            if np.random.rand() < self.smooth_prob:
                for t in range(time_len):
                    left = max(0, t - self.kernel_size // 2)
                    right = min(time_len, t + self.kernel_size // 2 + 1)
                    smoothed[c, t] = np.mean(eeg_data[c, left:right])
        return smoothed


def _validate_data_average_sampling_config(*, average, data_average_ratio, data_average_count):
    if isinstance(data_average_ratio, bool):
        raise ValueError("`data_average_ratio` must be a float in (0, 1], not a boolean.")
    if isinstance(data_average_count, bool):
        raise ValueError("`data_average_count` must be a positive integer, not a boolean.")
    if data_average_count is not None and not isinstance(data_average_count, int):
        raise ValueError("`data_average_count` must be a positive integer.")
    data_average_ratio = None if data_average_ratio is None else float(data_average_ratio)
    if data_average_ratio is not None and not 0 < data_average_ratio <= 1:
        raise ValueError("`data_average_ratio` must be between 0 and 1.")
    if data_average_count is not None and data_average_count <= 0:
        raise ValueError("`data_average_count` must be a positive integer.")
    if data_average_ratio is not None and data_average_count is not None:
        raise ValueError("`data_average_ratio` and `data_average_count` are mutually exclusive.")
    if not average and (data_average_ratio is not None or data_average_count is not None):
        raise ValueError("`data_average_ratio` and `data_average_count` require `average=True`.")
    return data_average_ratio, data_average_count


def _resolve_average_selection(total_repetitions, *, data_average_count, data_average_ratio):
    total_repetitions = int(total_repetitions)
    if data_average_count is not None:
        if data_average_count > total_repetitions:
            raise ValueError(
                "`data_average_count` cannot exceed the number of repetitions in the current split: "
                f"{data_average_count} > {total_repetitions}."
            )
        return data_average_count, "count"

    if data_average_ratio is not None:
        subset_size = int(round(total_repetitions * data_average_ratio))
        subset_size = max(1, min(total_repetitions, subset_size))
        return subset_size, "ratio"

    return total_repetitions, "all"


def _build_average_rng(*, random_seed, average_split, subject_id, object_idx, image_idx):
    seed_material = (
        f"{random_seed}:{average_split}:average:{int(subject_id)}:{int(object_idx)}:{int(image_idx)}"
    ).encode("utf-8")
    sample_seed = int.from_bytes(
        hashlib.blake2b(seed_material, digest_size=8).digest(),
        byteorder="little",
        signed=False,
    )
    return np.random.default_rng(sample_seed)


def _average_eeg_repetitions(
    eeg_data,
    *,
    subject_id,
    random_seed,
    average_split,
    data_average_count,
    data_average_ratio,
):
    """Average the repetition axis of `[objects, images, repetitions, ...]` EEG data.

    Returns `(averaged, total_repetitions, selected_repetitions, selection_mode)`.
    """
    total_repetitions = int(eeg_data.shape[2])
    selected_repetitions, selection_mode = _resolve_average_selection(
        total_repetitions,
        data_average_count=data_average_count,
        data_average_ratio=data_average_ratio,
    )
    if selected_repetitions == total_repetitions:
        return np.mean(eeg_data, axis=2), total_repetitions, selected_repetitions, selection_mode

    averaged = np.empty(
        (eeg_data.shape[0], eeg_data.shape[1], *eeg_data.shape[3:]),
        dtype=eeg_data.dtype,
    )
    for object_idx in range(eeg_data.shape[0]):
        for image_idx in range(eeg_data.shape[1]):
            repetition_rng = _build_average_rng(
                random_seed=random_seed,
                average_split=average_split,
                subject_id=subject_id,
                object_idx=object_idx,
                image_idx=image_idx,
            )
            if average_split == "train":
                repetition_indices = repetition_rng.permutation(total_repetitions)[:selected_repetitions]
            else:
                repetition_indices = repetition_rng.choice(
                    total_repetitions,
                    size=selected_repetitions,
                    replace=False,
                )
            averaged[object_idx, image_idx] = np.mean(
                eeg_data[object_idx, image_idx, repetition_indices],
                axis=0,
            )
    return averaged, total_repetitions, selected_repetitions, selection_mode


def _select_channels_and_time_window(eeg_data, *, all_channels, selected_channels, time_window):
    if selected_channels is not None and len(selected_channels) > 0:
        selected_idx = [all_channels.index(ch) for ch in selected_channels]
        eeg_data = np.take(eeg_data, selected_idx, axis=-2)
    start, end = time_window
    end = min(end, eeg_data.shape[-1])
    return eeg_data[..., start:end]


def load_subject_eeg(
    subject_id: int,
    eeg_data_dir: str,
    *,
    selected_channels=None,
    time_window=(0, 250),
    average: bool = True,
    data_average_count=None,
    data_average_ratio=None,
    random_seed=None,
    train: bool = False,
):
    """Load one subject's preprocessed EEG without any image or text features.

    The preprocessing (repetition averaging, channel selection, time window) matches
    `EEGPreImageDataset` for the same arguments, so the result is identical to the array
    the dataset would hold in `eeg_data_list`. Returns `[objects, images, channels, time]`
    when `average=True`, otherwise `[objects, images, repetitions, channels, time]`. The
    object axis follows the official THINGS-EEG object order of the split, so it can be
    used directly as classification labels.
    """
    data_average_ratio, data_average_count = _validate_data_average_sampling_config(
        average=average,
        data_average_ratio=data_average_ratio,
        data_average_count=data_average_count,
    )
    with open(os.path.join(eeg_data_dir, "info.json"), "r") as handle:
        all_channels = json.load(handle)["ch_names"]

    subject_id = int(subject_id)
    split = "train" if train else "test"
    eeg_data = np.load(os.path.join(eeg_data_dir, f"sub-{subject_id:02}", f"{split}.npy"))
    if average:
        eeg_data, _, _, _ = _average_eeg_repetitions(
            eeg_data,
            subject_id=subject_id,
            random_seed=0 if random_seed is None else int(random_seed),
            average_split=split,
            data_average_count=data_average_count,
            data_average_ratio=data_average_ratio,
        )
    return _select_channels_and_time_window(
        eeg_data,
        all_channels=all_channels,
        selected_channels=selected_channels,
        time_window=time_window,
    )


class EEGPreImageDataset(Dataset):
    def __init__(
        self, 
        subject_ids: list[int], 
        eeg_data_dir: str,
        selected_channels: list[str],
        time_window: list[int],
        text_feature_dir: str,
        average: bool = True, 
        _random: bool = False,
        eeg_transform=None,
        train=True,
        eeg_test_aug=False,
        frozen_eeg_prior=False,
        data_average_ratio=None,
        data_average_count=None,
        average_split=None,
        random_seed=None,
        image_sources=None,
        source_tree=None,
        source_feature_l2norm=False,
    ):
        super().__init__()
        self.subject_ids = subject_ids
        self.average = average
        self.random = _random
        self.eeg_transform = eeg_transform
        self.image_sources = self._parse_image_sources(image_sources)
        self.parsed_source_tree = self._parse_source_tree(source_tree)
        self.text_feature_dir = text_feature_dir
        self.train = train
        self.eeg_test_aug = eeg_test_aug
        self.frozen_eeg_prior = frozen_eeg_prior
        self.source_feature_l2norm = bool(source_feature_l2norm)
        self.data_average_ratio, self.data_average_count = _validate_data_average_sampling_config(
            average=self.average,
            data_average_ratio=data_average_ratio,
            data_average_count=data_average_count,
        )
        self.average_split = average_split or ("train" if train else "test")
        self.random_seed = 0 if random_seed is None else int(random_seed)
        self.average_repetition_counts = []
        self.average_selection_mode = None
        self.image_source_tree = self.parsed_source_tree
        
        with open(os.path.join(eeg_data_dir, "info.json"), 'r') as handle:
            self.info = json.load(handle)
        
        self.all_channels = self.info['ch_names']
        
        self.eeg_data_list = []
        for subject_id in tqdm(subject_ids, desc="Subjects", position=0):
            subject_dir = os.path.join(eeg_data_dir, f"sub-{subject_id:02}")
            if train:
                eeg_data_path = os.path.join(subject_dir, "train.npy")
            else:
                eeg_data_path = os.path.join(subject_dir, "test.npy")

            eeg_data = np.load(eeg_data_path)
            # shape: (1654, 10, 4, 63, 250)
            if self.average:
                eeg_data = self._average_eeg_repetitions(eeg_data, subject_id=subject_id)
            eeg_data = _select_channels_and_time_window(
                eeg_data,
                all_channels=self.all_channels,
                selected_channels=selected_channels,
                time_window=time_window,
            )
            self.channels_num = eeg_data.shape[-2]
            
            # If it's the training set and a transform is specified, apply the EEG data transformation
            if self.frozen_eeg_prior:
                if self.eeg_transform is not None and (self.train or self.eeg_test_aug):
                    for object_idx in tqdm(range(eeg_data.shape[0]), desc="Objects", position=1, leave=False):
                        for image_idx in range(eeg_data.shape[1]):
                            if not self.average:
                                for repetition_idx in range(eeg_data.shape[2]):
                                    eeg_data[object_idx, image_idx, repetition_idx] = self.eeg_transform(eeg_data[object_idx, image_idx, repetition_idx])
                            else:
                                eeg_data[object_idx, image_idx] = self.eeg_transform(eeg_data[object_idx, image_idx])

            self.eeg_data_list.append(eeg_data)

        self._validate_subject_eeg_shapes()

        reference_eeg_data = self.eeg_data_list[0]
        self.num_subjects = len(self.eeg_data_list)
        self.num_objects = reference_eeg_data.shape[0]
        self.num_images_per_object = reference_eeg_data.shape[1]
        if not self.average:
            self.num_repetitions = reference_eeg_data.shape[2]
        self.num_channels = reference_eeg_data.shape[-2]
        self.num_sample_points = reference_eeg_data.shape[-1]
        
        self.feature_dim = None
        self.candidate_feature_dims = []
        self.image_feature_paths = []
        self._load_image_features()
        if self.image_source_tree is None:
            self.image_source_tree = self._build_image_source_tree_from_sources()
        if self.image_source_tree is not None:
            self._validate_image_source_tree()
        
        if self.text_feature_dir is not None and self.text_feature_dir != '':
            if train:
                self.text_feature_path = os.path.join(self.text_feature_dir, "train.npy")
            else:
                self.text_feature_path = os.path.join(self.text_feature_dir, "test.npy")
        
        if self.feature_dim is None:
            raise ValueError("No image feature files were loaded.")
        if self.text_feature_dir is not None and self.text_feature_dir != '':
            self.text_features = np.load(self.text_feature_path)

        self.dataset_length = self._resolve_length()
    
    def __len__(self):
        return self.dataset_length

    def _parse_source_tree(self, source_tree):
        if source_tree in (None, ""):
            return None
        if not isinstance(source_tree, dict):
            raise ValueError("`source_tree` must be a mapping.")
        image_features = source_tree.get("image_features")
        if isinstance(image_features, dict) and isinstance(image_features.get("source_tree"), dict):
            return image_features["source_tree"]
        if isinstance(source_tree.get("source_tree"), dict):
            return source_tree["source_tree"]
        return source_tree

    def _source_to_mapping(self, source, source_idx):
        if isinstance(source, dict):
            source_mapping = dict(source)
        else:
            source_mapping = {
                key: getattr(source, key)
                for key in (
                    "candidate_index",
                    "model_index",
                    "layer_index",
                    "prior_index",
                    "family",
                    "backbone",
                    "layer",
                    "prior",
                    "model_id",
                    "layer_id",
                    "prior_id",
                    "path",
                    "train_path",
                    "test_path",
                    "feature_dim",
                )
                if hasattr(source, key)
            }
        candidate_index = source_mapping.get("candidate_index")
        if not isinstance(candidate_index, int) or isinstance(candidate_index, bool):
            raise ValueError(
                f"`image_sources[{source_idx}].candidate_index` must be an integer."
            )
        for field_name in ("model_id", "layer_id", "prior_id"):
            if field_name not in source_mapping:
                parts = [
                    source_mapping.get("family"),
                    source_mapping.get("backbone"),
                    source_mapping.get("layer"),
                    source_mapping.get("prior"),
                ]
                if all(isinstance(part, str) and part for part in parts):
                    source_mapping["model_id"] = "/".join(parts[:2])
                    source_mapping["layer_id"] = "/".join(parts[:3])
                    source_mapping["prior_id"] = "/".join(parts)
                    break
        for field_name in ("model_id", "layer_id", "prior_id"):
            if not isinstance(source_mapping.get(field_name), str) or not source_mapping[field_name]:
                raise ValueError(f"`image_sources[{source_idx}].{field_name}` must be a non-empty string.")
        if not any(source_mapping.get(field_name) for field_name in ("path", "train_path", "test_path")):
            raise ValueError(
                f"`image_sources[{source_idx}]` must define `path`, `train_path`, or `test_path`."
            )
        return source_mapping

    def _parse_image_sources(self, sources):
        if sources in (None, ""):
            raise ValueError("`image_sources` must be a non-empty list.")
        if isinstance(sources, dict):
            image_features = sources.get("image_features")
            if isinstance(image_features, dict) and isinstance(image_features.get("sources"), list):
                sources = image_features["sources"]
            elif isinstance(sources.get("sources"), list):
                sources = sources["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError("`image_sources` must be a non-empty list.")

        parsed_sources = [
            self._source_to_mapping(source, source_idx)
            for source_idx, source in enumerate(sources)
        ]
        parsed_sources = sorted(parsed_sources, key=lambda source: source["candidate_index"])
        candidate_indices = [source["candidate_index"] for source in parsed_sources]
        expected_indices = list(range(len(parsed_sources)))
        if candidate_indices != expected_indices:
            raise ValueError(
                "`image_sources` candidate indices must cover all sources exactly once: "
                f"expected {expected_indices}, got {candidate_indices}."
            )
        prior_ids = [source["prior_id"] for source in parsed_sources]
        if len(set(prior_ids)) != len(prior_ids):
            raise ValueError("`image_sources` contains duplicate `prior_id` values.")
        return parsed_sources

    def _resolve_feature_path(self, source):
        split_path_key = "train_path" if self.train else "test_path"
        split_path = source.get(split_path_key)
        if isinstance(split_path, str) and split_path:
            return split_path
        source_dir = source.get("path")
        if not isinstance(source_dir, str) or not source_dir:
            raise ValueError(f"Image source `{source['prior_id']}` is missing a feature path.")
        return os.path.join(source_dir, "train.npy" if self.train else "test.npy")

    def _load_image_features(self):
        self.image_source_features = []
        self.image_feature_paths = []
        for source in self.image_sources:
            feature_path = self._resolve_feature_path(source)
            image_feature = np.load(feature_path)
            image_feature = self._maybe_normalize_image_feature(image_feature)
            self.image_source_features.append(image_feature)
            self.image_feature_paths.append(feature_path)
            self._register_candidate_feature_dim(image_feature, feature_path)
        self.num_image_sources = len(self.image_source_features)

    def _build_image_source_tree_from_sources(self):
        if self.parsed_source_tree is not None:
            return self.parsed_source_tree

        hierarchy = {"models": []}
        model_entries: dict[str, dict[str, Any]] = {}
        layer_entries: dict[str, dict[str, Any]] = {}
        for source in self.image_sources:
            model_id = source["model_id"]
            layer_id = source["layer_id"]
            model_entry = model_entries.get(model_id)
            if model_entry is None:
                model_entry = {"name": model_id, "layers": []}
                model_entries[model_id] = model_entry
                hierarchy["models"].append(model_entry)

            layer_entry = layer_entries.get(layer_id)
            if layer_entry is None:
                layer_entry = {"name": layer_id.split("/")[-1], "priors": []}
                layer_entries[layer_id] = layer_entry
                model_entry["layers"].append(layer_entry)

            layer_entry["priors"].append(
                {
                    "name": source["prior_id"].split("/")[-1],
                    "candidate_index": source["candidate_index"],
                }
            )
        return hierarchy

    def _record_average_repetition_counts(
        self,
        *,
        subject_id,
        total_repetitions,
        selected_repetitions,
        selection_mode,
    ):
        subject_id = int(subject_id)
        total_repetitions = int(total_repetitions)
        selected_repetitions = int(selected_repetitions)
        selection_mode = str(selection_mode)

        if self.average_selection_mode is None:
            self.average_selection_mode = selection_mode
        elif self.average_selection_mode != selection_mode:
            raise ValueError(
                "EEG data uses inconsistent repetition averaging modes across subjects: "
                f"{self.average_selection_mode} vs {selection_mode}."
            )

        if self.average_repetition_counts and selection_mode != "all":
            reference = self.average_repetition_counts[0]
            if reference["total"] != total_repetitions:
                raise ValueError(
                    "EEG data uses inconsistent repetition counts across subjects for "
                    f"`{selection_mode}` averaging: {reference['total']} vs {total_repetitions}."
                )
            if reference["selected"] != selected_repetitions:
                raise ValueError(
                    "EEG data uses inconsistent selected repetition counts across subjects for "
                    f"`{selection_mode}` averaging: {reference['selected']} vs {selected_repetitions}."
                )

        self.average_repetition_counts.append(
            {
                "subject_id": subject_id,
                "total": total_repetitions,
                "selected": selected_repetitions,
            }
        )

    def get_average_repetition_metadata(self):
        if not self.average_repetition_counts:
            return None
        return {
            "mode": self.average_selection_mode,
            "by_subject": [dict(item) for item in self.average_repetition_counts],
        }

    def _validate_subject_eeg_shapes(self):
        if not self.eeg_data_list:
            raise ValueError("EEG dataset requires at least one subject.")

        reference_subject_id = int(self.subject_ids[0])
        reference_shape = tuple(self.eeg_data_list[0].shape)
        for subject_id, eeg_data in zip(self.subject_ids[1:], self.eeg_data_list[1:]):
            current_shape = tuple(eeg_data.shape)
            if current_shape != reference_shape:
                raise ValueError(
                    "EEG output shapes must be consistent across subjects after repetition "
                    "averaging, channel selection, and time-window selection: "
                    f"sub-{int(subject_id):02d} has shape {current_shape}, expected "
                    f"{reference_shape} from sub-{reference_subject_id:02d}."
                )

    def _resolve_average_selection(self, total_repetitions):
        return _resolve_average_selection(
            total_repetitions,
            data_average_count=self.data_average_count,
            data_average_ratio=self.data_average_ratio,
        )

    def _build_average_rng(self, *, subject_id, object_idx, image_idx):
        return _build_average_rng(
            random_seed=self.random_seed,
            average_split=self.average_split,
            subject_id=subject_id,
            object_idx=object_idx,
            image_idx=image_idx,
        )

    def _average_eeg_repetitions(self, eeg_data, *, subject_id):
        averaged, total_repetitions, selected_repetitions, selection_mode = _average_eeg_repetitions(
            eeg_data,
            subject_id=subject_id,
            random_seed=self.random_seed,
            average_split=self.average_split,
            data_average_count=self.data_average_count,
            data_average_ratio=self.data_average_ratio,
        )
        self._record_average_repetition_counts(
            subject_id=subject_id,
            total_repetitions=total_repetitions,
            selected_repetitions=selected_repetitions,
            selection_mode=selection_mode,
        )
        return averaged

    def _resolve_length(self):
        if self.average and self.random:
            length = self.num_objects * self.num_images_per_object
        elif self.average and not self.random:
            length = self.num_objects * self.num_images_per_object * self.num_subjects
        elif not self.average and self.random:
            length = self.num_objects * self.num_images_per_object
        else:  # not self.average and not self.random
            length = self.num_objects * self.num_images_per_object * self.num_repetitions * self.num_subjects
        return length

    def _resolve_view_config(self, train_view=None):
        if train_view is None:
            train_view = self.train
        return {
            'train_view': train_view,
            'apply_eeg_transform': train_view or self.eeg_test_aug,
        }

    def _validate_image_source_tree(self):
        models = self.image_source_tree.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError("`image_source_tree.models` must be a non-empty list.")

        candidate_indices = []
        for model_idx, model in enumerate(models):
            if not isinstance(model, dict):
                raise ValueError(f"Hierarchy model {model_idx} must be a mapping.")
            layers = model.get("layers")
            if not isinstance(layers, list) or not layers:
                raise ValueError(f"Hierarchy model {model_idx} must contain a non-empty `layers` list.")
            for layer_idx, layer in enumerate(layers):
                if not isinstance(layer, dict):
                    raise ValueError(f"Hierarchy model {model_idx} layer {layer_idx} must be a mapping.")
                priors = layer.get("priors")
                if not isinstance(priors, list) or not priors:
                    raise ValueError(
                        f"Hierarchy model {model_idx} layer {layer_idx} must contain a non-empty `priors` list."
                    )
                for prior_idx, prior in enumerate(priors):
                    if not isinstance(prior, dict):
                        raise ValueError(
                            f"Hierarchy model {model_idx} layer {layer_idx} prior {prior_idx} must be a mapping."
                        )
                    candidate_index = prior.get("candidate_index")
                    if not isinstance(candidate_index, int) or isinstance(candidate_index, bool):
                        raise ValueError(
                            f"Hierarchy model {model_idx} layer {layer_idx} prior {prior_idx} "
                            "`candidate_index` must be an integer."
                        )
                    candidate_indices.append(candidate_index)

        expected_indices = list(range(self.num_image_sources))
        if sorted(candidate_indices) != expected_indices:
            raise ValueError(
                "Image source tree candidate indices must cover all candidates exactly once: "
                f"expected {expected_indices}, got {sorted(candidate_indices)}."
            )

    def _sample_image_source_feature(self, feature_array, object_idx, image_idx):
        rep_idx = random.randint(0, feature_array.shape[0] - 1)
        return feature_array[rep_idx, object_idx, image_idx]

    def _l2_normalize_last_dim(self, feature):
        norm = np.linalg.norm(feature, axis=-1, keepdims=True)
        eps = np.finfo(norm.dtype).tiny if np.issubdtype(norm.dtype, np.floating) else 1e-12
        return feature / np.maximum(norm, eps)

    def _maybe_normalize_image_feature(self, feature):
        if not self.source_feature_l2norm:
            return feature
        return self._l2_normalize_last_dim(feature)

    def _register_candidate_feature_dim(self, feature, feature_path):
        feature_dim = feature.shape[-1]
        self.candidate_feature_dims.append(feature_dim)
        if self.feature_dim is None:
            self.feature_dim = feature_dim

    def _get_candidate_feature(self, candidate_idx, object_idx, image_idx):
        if candidate_idx < 0 or candidate_idx >= self.num_image_sources:
            raise IndexError(
                f"Candidate index {candidate_idx} is out of range for {self.num_image_sources} image sources."
            )
        return self._sample_image_source_feature(self.image_source_features[candidate_idx], object_idx, image_idx)

    def _get_all_candidate_features(self, object_idx, image_idx):
        candidate_features = [
            self._get_candidate_feature(candidate_idx, object_idx, image_idx)
            for candidate_idx in range(self.num_image_sources)
        ]
        if len(set(self.candidate_feature_dims)) == 1:
            return np.stack(candidate_features, axis=0)
        return tuple(candidate_features)

    def _to_float_tensor(self, feature):
        if isinstance(feature, (list, tuple)):
            return [
                torch.tensor(candidate_feature, dtype=torch.float32)
                for candidate_feature in feature
            ]
        return torch.tensor(feature, dtype=torch.float32)

    def _resolve_sample_index(self, index):
        # When averaging, use default 0
        repetition_idx = 0

        # Average & Random: Loop through objects and images, random subject
        if self.average and self.random:
            subject_idx = random.randint(0, len(self.subject_ids) - 1)
            object_idx = index // self.num_images_per_object
            image_idx = index % self.num_images_per_object

        # Average & Not Random: Loop through all subjects and images
        elif self.average and not self.random:
            subject_idx = index // (self.num_objects * self.num_images_per_object)
            object_idx = (index % (self.num_objects * self.num_images_per_object)) // self.num_images_per_object
            image_idx = index % self.num_images_per_object

        # Not Average & Random: Loop through objects and images, random subject and repetition
        elif not self.average and self.random:
            subject_idx = random.randint(0, self.num_subjects - 1)
            repetition_idx = random.randint(0, self.num_repetitions - 1)
            object_idx = index // self.num_images_per_object
            image_idx = index % self.num_images_per_object

        # Not Average & Not Random: Complete loop through all EEG data
        else:
            subject_idx = index // (self.num_objects * self.num_images_per_object * self.num_repetitions)
            object_idx = (index % (self.num_objects * self.num_images_per_object * self.num_repetitions)) // (self.num_images_per_object * self.num_repetitions)
            image_idx = (index % (self.num_images_per_object * self.num_repetitions)) // self.num_repetitions
            repetition_idx = index % self.num_repetitions
        return subject_idx, object_idx, image_idx, repetition_idx

    def get_subject_sample_index_groups(self):
        if self.random:
            raise ValueError(
                "Subject-wise index grouping requires stable dataset indices and does not support random sampling."
            )
        if self.average:
            samples_per_subject = self.num_objects * self.num_images_per_object
        else:
            samples_per_subject = self.num_objects * self.num_images_per_object * self.num_repetitions
        return [
            np.arange(
                subject_idx * samples_per_subject,
                (subject_idx + 1) * samples_per_subject,
                dtype=np.int64,
            )
            for subject_idx in range(self.num_subjects)
        ]

    def get_sample(
        self,
        index,
        *,
        output_index=None,
        train_view=None,
    ):
        index = int(index)
        sample_index = index if output_index is None else int(output_index)
        view_config = self._resolve_view_config(train_view)
        subject_idx, object_idx, image_idx, repetition_idx = self._resolve_sample_index(index)

        if self.average:
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx]
        else:
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx][repetition_idx]

        # If it's the training set and a transform is specified, apply the EEG data transformation
        if not self.frozen_eeg_prior:
            if self.eeg_transform is not None and view_config['apply_eeg_transform']:
                eeg_data = self.eeg_transform(eeg_data)

        image_feature = self._get_all_candidate_features(object_idx, image_idx)

        if self.text_feature_dir is not None and self.text_feature_dir != '':
            text_feature = self.text_features[object_idx][image_idx]
        else:
            text_feature = np.zeros((self.feature_dim,))
        
        return (
            torch.tensor(eeg_data, dtype=torch.float32), 
            self._to_float_tensor(image_feature),
            torch.tensor(text_feature, dtype=torch.float32),
            self.subject_ids[subject_idx], 
            object_idx, 
            image_idx, 
            repetition_idx,
            sample_index,
        )

    def __getitem__(self, index):
        return self.get_sample(index)


class EEGPreImageDatasetView(Dataset):
    def __init__(self, base_dataset: EEGPreImageDataset, sample_indices, *, train: bool):
        super().__init__()
        self.base_dataset = base_dataset
        self.train = bool(train)
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        if self.sample_indices.ndim != 1:
            raise ValueError("`sample_indices` must be a 1D array.")
        if self.sample_indices.size == 0:
            raise ValueError("`sample_indices` must not be empty.")
        if np.any(self.sample_indices < 0) or np.any(self.sample_indices >= len(self.base_dataset)):
            raise ValueError("`sample_indices` contains out-of-range values.")
        if np.unique(self.sample_indices).size != self.sample_indices.size:
            raise ValueError("`sample_indices` must not contain duplicates.")

        self.dataset_length = int(self.sample_indices.size)

    def __getattr__(self, name):
        return getattr(self.base_dataset, name)

    def __len__(self):
        return self.dataset_length

    def __getitem__(self, index):
        base_index = int(self.sample_indices[index])
        return self.base_dataset.get_sample(
            base_index,
            output_index=index,
            train_view=self.train,
        )
