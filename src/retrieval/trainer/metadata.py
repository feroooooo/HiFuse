from __future__ import annotations

import copy
import json
import os
from typing import Any

from module.profile_utils import (
    PROJECT_ROOT,
    flow_style_list,
    prune_none_values,
)
from retrieval.train_config import TrainJobConfig
from module.util import relativize_project_root_paths


METADATA_FILE_NAME = "metadata.yaml"
RESULT_FILE_NAME = "result.csv"
_LEGACY_RUNTIME_SPECS_KEY = "can" + "onical_runtime"


def load_data_info(eeg_data_dir: str) -> tuple[dict[str, Any], str]:
    data_info_path = os.path.join(eeg_data_dir, "info.json")
    if not os.path.exists(data_info_path):
        raise FileNotFoundError(f"Data info file not found: {data_info_path}")

    with open(data_info_path, "r", encoding="utf-8") as f:
        data_info = json.load(f)

    if not isinstance(data_info, dict):
        raise ValueError(f"Data info file must contain a JSON object: {data_info_path}")

    return data_info, data_info_path


def count_trainable_parameters(module: Any | None) -> int:
    if module is None:
        return 0
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def parameter_count_to_m(parameter_count: int) -> float:
    return round(parameter_count / 1_000_000, 6)


def build_trainable_parameter_count_m(
    *,
    eeg_encoder_num_params: int,
    source_adapter_num_params: int,
    fusion_num_params: int,
    modality_adapter_num_params: int,
    loss_num_params: int,
) -> dict[str, Any]:
    by_module_counts = {
        "eeg_encoder": eeg_encoder_num_params,
        "source_adapter": source_adapter_num_params,
        "fusion": fusion_num_params,
        "modality_adapter": modality_adapter_num_params,
        "loss": loss_num_params,
    }
    return {
        "total": parameter_count_to_m(sum(by_module_counts.values())),
        "by_module": {name: parameter_count_to_m(count) for name, count in by_module_counts.items()},
    }


def relativized_runtime_specs(runtime_specs: dict[str, Any]) -> dict[str, Any]:
    return relativize_project_root_paths(prune_none_values(runtime_specs), PROJECT_ROOT)


def normalize_match_path(path: Any) -> Any:
    if not isinstance(path, str) or not path:
        return path
    normalized_path = os.path.normpath(path)
    if os.path.isabs(normalized_path):
        normalized_path = os.path.relpath(normalized_path, PROJECT_ROOT)
    return normalized_path


def _strip_legacy_match_fields(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if key == "diagnostics_column_id":
                continue
            if key == "residual" and isinstance(item, dict) and set(item.keys()).issubset({"eeg", "subject"}):
                eeg_enabled = isinstance(item.get("eeg"), dict) and item["eeg"].get("enabled") is True
                sub_enabled = isinstance(item.get("subject"), dict) and item["subject"].get("enabled") is True
                if not eeg_enabled and not sub_enabled:
                    continue
            cleaned[key] = _strip_legacy_match_fields(item)
        return cleaned
    if isinstance(value, list):
        return [_strip_legacy_match_fields(item) for item in value]
    return value


def normalize_match_spec(match_spec: dict[str, Any]) -> dict[str, Any]:
    spec = prune_none_values(_strip_legacy_match_fields(copy.deepcopy(match_spec)))

    input_block = spec.get("input", {})
    eeg_input = input_block.get("eeg", {})
    if "data_dir" in eeg_input:
        eeg_input["data_dir"] = normalize_match_path(eeg_input["data_dir"])
    data_average = eeg_input.get("data_average")
    if isinstance(data_average, dict):
        for split_name in ("train", "test"):
            ratio_key = f"{split_name}_ratio"
            count_key = f"{split_name}_count"
            if data_average.get(ratio_key) == 1.0 and data_average.get(count_key) is None:
                del data_average[ratio_key]
    train_subset = eeg_input.get("train_subset")
    if isinstance(train_subset, dict) and "subject_assignment_file" in train_subset:
        norm_assign = normalize_match_path(train_subset["subject_assignment_file"])
        if isinstance(norm_assign, str):
            parent_name = os.path.basename(os.path.dirname(norm_assign))
            if parent_name.startswith("seed_"):
                norm_assign = os.path.join(parent_name, os.path.basename(norm_assign))
        train_subset["subject_assignment_file"] = norm_assign

    image_input = input_block.get("image", {})
    source_path = image_input.get("source_path")
    if isinstance(source_path, dict) and "root" in source_path:
        source_path["root"] = normalize_match_path(source_path["root"])

    text_input = input_block.get("text", {})
    if "feature_dir" in text_input:
        text_input["feature_dir"] = normalize_match_path(text_input["feature_dir"])

    training_block = spec.get("training", {})
    eeg_aug = training_block.get("eeg_augmentation")
    if isinstance(eeg_aug, dict) and eeg_aug.get("enabled") is False:
        eeg_aug.pop("type", None)

    eval_block = spec.get("evaluation", {})
    if isinstance(eval_block.get("metrics"), list):
        eval_block["metrics"] = ["mrr" if m == "map" else m for m in eval_block["metrics"]]

    return spec


def build_training_match_spec(
    *,
    cfg: TrainJobConfig,
    resolved_extra_checkpoints: list[str],
) -> dict[str, Any]:
    runtime_specs = relativized_runtime_specs(cfg.runtime_specs)
    match_spec = {
        "input": {
            "eeg": {
                "data_dir": cfg.eeg_data_dir,
                "subjects": {
                    "train": list(cfg.train_subject_ids),
                    "val": list(cfg.val_subject_ids),
                    "test": list(cfg.test_subject_ids),
                },
                "selected_channels": list(cfg.selected_channels),
                "time_window": list(cfg.time_window),
                "data_average": {
                    "train": cfg.train_data_average,
                    "train_ratio": cfg.train_data_average_ratio,
                    "train_count": cfg.train_data_average_count,
                    "test": cfg.test_data_average,
                    "test_ratio": cfg.test_data_average_ratio,
                    "test_count": cfg.test_data_average_count,
                },
                "data_random": cfg.data_random,
                "train_subset": {
                    "images_per_concept": cfg.train_images_per_concept,
                    "concept_count": cfg.train_concept_count,
                    "subject_assignment_file": cfg.train_subject_assignment_file,
                },
            },
            "image": {
                "source_path": runtime_specs.get("image_features", {}).get("source_path"),
                "source_feature_l2norm": runtime_specs.get("image_features", {}).get("source_feature_l2norm"),
                "sources": runtime_specs.get("image_features", {}).get("sources"),
                "source_tree": runtime_specs.get("image_features", {}).get("source_tree"),
            },
            "text": {
                "feature_dir": cfg.text_feature_dir,
            },
        },
        "training": {
            "num_epochs": cfg.num_epochs,
            "max_steps": cfg.max_steps,
            "batch_size": cfg.batch_size,
            "dataloader": {
                "train_drop_last": cfg.train_drop_last,
            },
            "optimization": {
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "lr_scheduler": cfg.lr_scheduler,
                "lr_scheduler_step_size": cfg.lr_scheduler_step_size,
                "lr_scheduler_gamma": cfg.lr_scheduler_gamma,
            },
            "loss": {
                "init_temperature": cfg.init_temperature,
                "temperature_learnable": cfg.t_learnable,
                "softplus": cfg.softplus,
                "alpha": cfg.alpha,
                "beta": cfg.beta,
            },
            "eeg_augmentation": {
                "enabled": cfg.eeg_aug,
                "type": cfg.eeg_aug_type,
                "test_enabled": cfg.eeg_test_aug,
                "frozen_eeg_prior": cfg.frozen_eeg_prior,
            },
            "image_fusion": runtime_specs.get("fusion"),
        },
        "model": {
            "eeg_encoder": {
                "type": cfg.eeg_encoder_type,
                "latent_dim": cfg.eeg_latent_dim,
            },
            "modality_adapters": runtime_specs.get("modality_adapters"),
            "target_feature_dim": cfg.feature_dim,
        },
        "evaluation": {
            "metrics": list(cfg.eval_metrics),
            "validation": {
                "mode": cfg.val_mode,
                "split_ratio": cfg.val_split_ratio,
            },
            "checkpoints": {
                "save_weights": cfg.save_weights,
                "requested_extra": list(cfg.extra_checkpoints),
                "resolved_extra": list(resolved_extra_checkpoints),
            },
            "early_stopping": {
                "monitor": cfg.early_stop_monitor,
                "patience": cfg.early_stop_patience if cfg.early_stop_monitor else None,
                "min_delta": cfg.early_stop_min_delta if cfg.early_stop_monitor else None,
            },
        },
        "runtime": {
            "output_name": cfg.output_name,
        },
        "runtime_specs": runtime_specs,
    }
    return normalize_match_spec(match_spec)


def extract_training_match_spec(metadata: dict[str, Any]) -> dict[str, Any]:
    input_block = metadata.get("input", {})
    eeg_input = input_block.get("eeg", {})
    eeg_subjects = eeg_input.get("subjects", {})
    image_input = input_block.get("image", {})
    text_input = input_block.get("text", {})

    training_block = metadata.get("training", {})
    dataloader_block = training_block.get("dataloader", {})
    optimization_block = training_block.get("optimization", {})
    loss_block = training_block.get("loss", {})
    eeg_augmentation = training_block.get("eeg_augmentation", {})

    model_block = metadata.get("model", {})
    eeg_encoder = model_block.get("eeg_encoder", {})

    evaluation_block = metadata.get("evaluation", {})
    validation_block = evaluation_block.get("validation", {})
    checkpoints_block = evaluation_block.get("checkpoints", {})
    early_stopping_block = evaluation_block.get("early_stopping", {})

    runtime_block = metadata.get("runtime", {})
    runtime_specs = metadata.get("runtime_specs")
    if runtime_specs is None:
        runtime_specs = metadata.get(_LEGACY_RUNTIME_SPECS_KEY)
    if runtime_specs is None:
        raise ValueError("Training metadata does not contain runtime_specs.")

    match_spec = {
        "input": {
            "eeg": {
                "data_dir": eeg_input.get("data_dir"),
                "subjects": {
                    "train": eeg_subjects.get("train"),
                    "val": eeg_subjects.get("val"),
                    "test": eeg_subjects.get("test"),
                },
                "selected_channels": eeg_input.get("selected_channels"),
                "time_window": eeg_input.get("time_window"),
                "data_average": {
                    "train": (eeg_input.get("data_average") or {}).get("train"),
                    "train_ratio": (eeg_input.get("data_average") or {}).get("train_ratio"),
                    "train_count": (eeg_input.get("data_average") or {}).get("train_count"),
                    "test": (eeg_input.get("data_average") or {}).get("test"),
                    "test_ratio": (eeg_input.get("data_average") or {}).get("test_ratio"),
                    "test_count": (eeg_input.get("data_average") or {}).get("test_count"),
                },
                "data_random": eeg_input.get("data_random"),
                "train_subset": eeg_input.get("train_subset"),
            },
            "image": {
                "source_path": image_input.get("source_path"),
                "source_feature_l2norm": image_input.get("source_feature_l2norm"),
                "sources": image_input.get("sources"),
                "source_tree": image_input.get("source_tree"),
            },
            "text": {
                "feature_dir": text_input.get("feature_dir"),
            },
        },
        "training": {
            "num_epochs": training_block.get("num_epochs"),
            "max_steps": training_block.get("max_steps"),
            "batch_size": training_block.get("batch_size"),
            "dataloader": {
                "train_drop_last": dataloader_block.get("train_drop_last"),
            },
            "optimization": {
                "learning_rate": optimization_block.get("learning_rate"),
                "weight_decay": optimization_block.get("weight_decay"),
                "lr_scheduler": optimization_block.get("lr_scheduler"),
                "lr_scheduler_step_size": optimization_block.get("lr_scheduler_step_size"),
                "lr_scheduler_gamma": optimization_block.get("lr_scheduler_gamma"),
            },
            "loss": {
                "init_temperature": loss_block.get("init_temperature"),
                "temperature_learnable": loss_block.get("temperature_learnable"),
                "softplus": loss_block.get("softplus"),
                "alpha": loss_block.get("alpha"),
                "beta": loss_block.get("beta"),
            },
            "eeg_augmentation": {
                "enabled": eeg_augmentation.get("enabled"),
                "type": eeg_augmentation.get("type"),
                "test_enabled": eeg_augmentation.get("test_enabled"),
                "frozen_eeg_prior": eeg_augmentation.get("frozen_eeg_prior"),
            },
            "image_fusion": training_block.get("image_fusion"),
        },
        "model": {
            "eeg_encoder": {
                "type": eeg_encoder.get("type"),
                "latent_dim": eeg_encoder.get("latent_dim"),
            },
            "modality_adapters": model_block.get("modality_adapters"),
            "target_feature_dim": model_block.get("target_feature_dim"),
        },
        "evaluation": {
            "metrics": evaluation_block.get("metrics"),
            "validation": {
                "mode": validation_block.get("mode"),
                "split_ratio": validation_block.get("split_ratio"),
            },
            "checkpoints": {
                "save_weights": checkpoints_block.get("save_weights"),
                "requested_extra": checkpoints_block.get("requested_extra"),
                "resolved_extra": checkpoints_block.get("resolved_extra"),
            },
            "early_stopping": {
                "monitor": early_stopping_block.get("monitor"),
                "patience": early_stopping_block.get("patience"),
                "min_delta": early_stopping_block.get("min_delta"),
            },
        },
        "runtime": {
            "output_name": runtime_block.get("output_name"),
        },
        "runtime_specs": runtime_specs,
    }
    return normalize_match_spec(match_spec)


def build_training_metadata(
    *,
    cfg: TrainJobConfig,
    runtime_device: str,
    log_dir: str,
    profile_provenance: dict[str, Any],
    data_info: dict[str, Any],
    data_info_path: str,
    resolved_extra_checkpoints: list[str],
    eeg_sample_points: int,
    loaded_image_feature_dim: int,
    target_feature_dim: int,
    candidate_feature_dims: list[int],
    channels_num: int,
    train_source_dataset_len: int,
    train_dataset_len: int,
    val_dataset_len: int | None,
    test_dataset_len: int,
    train_dataloader_batches: int,
    val_dataloader_batches: int | None,
    test_dataloader_batches: int,
    val_split_summary: list[dict[str, Any]] | None,
    val_class_split_info: dict[str, Any] | None,
    train_average_repetitions: dict[str, Any] | None,
    test_average_repetitions: dict[str, Any] | None,
    eeg_encoder_num_params: int,
    trainable_parameter_count_m: dict[str, Any],
    image_fusion_num_params: int | None,
    train_subset_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runtime_specs = cfg.runtime_specs
    channel_names = data_info.get("ch_names")
    if not isinstance(channel_names, list):
        channel_names = None

    times = data_info.get("times")
    full_time_range_seconds = None
    full_sample_count = None
    if isinstance(times, list) and times:
        full_time_range_seconds = flow_style_list([times[0], times[-1]])
        full_sample_count = len(times)

    metadata = {
        "provenance": {
            "config": profile_provenance.get("config_path"),
            "profile": profile_provenance.get("profile_name"),
            "job": profile_provenance.get("job_name"),
            "selection_mode": profile_provenance.get("selection_mode"),
            "selection_value": profile_provenance.get("selection_value"),
        },
        "input": {
            "eeg": {
                "data_dir": cfg.eeg_data_dir,
                "subjects": {
                    "train": flow_style_list(cfg.train_subject_ids),
                    "val": flow_style_list(cfg.val_subject_ids),
                    "test": flow_style_list(cfg.test_subject_ids),
                },
                "selected_channels": cfg.selected_channels,
                "time_window": flow_style_list(cfg.time_window),
                "data_average": {
                    "train": cfg.train_data_average,
                    "train_ratio": cfg.train_data_average_ratio,
                    "train_count": cfg.train_data_average_count,
                    "test": cfg.test_data_average,
                    "test_ratio": cfg.test_data_average_ratio,
                    "test_count": cfg.test_data_average_count,
                },
                "data_random": cfg.data_random,
                "train_subset": {
                    "images_per_concept": cfg.train_images_per_concept,
                    "concept_count": cfg.train_concept_count,
                    "subject_assignment_file": cfg.train_subject_assignment_file,
                },
                "preprocessing": {
                    "source_file": data_info_path,
                    "normalization": data_info.get("normalization"),
                    "sfreq": data_info.get("sfreq"),
                    "precision": data_info.get("precision"),
                    "baseline_duration": data_info.get("baseline_duration"),
                    "after_duration": data_info.get("after_duration"),
                    "preprocess_seed": data_info.get("seed"),
                    "channel_count": len(channel_names) if channel_names is not None else None,
                    "channel_names": channel_names,
                    "full_time_range_seconds": full_time_range_seconds,
                    "full_sample_count": full_sample_count,
                    "train_data_shape": flow_style_list(data_info.get("train_data_shape")),
                    "test_data_shape": flow_style_list(data_info.get("test_data_shape")),
                    "train_average_repetitions": train_average_repetitions,
                    "test_average_repetitions": test_average_repetitions,
                },
            },
            "image": {
                "source_path": runtime_specs.get("image_features", {}).get("source_path"),
                "source_feature_l2norm": runtime_specs.get("image_features", {}).get("source_feature_l2norm"),
                "sources": runtime_specs.get("image_features", {}).get("sources"),
                "source_tree": runtime_specs.get("image_features", {}).get("source_tree"),
                "candidate_feature_dims": flow_style_list(candidate_feature_dims),
            },
            "text": {
                "feature_dir": cfg.text_feature_dir,
            },
        },
        "training": {
            "num_epochs": cfg.num_epochs,
            "max_steps": cfg.max_steps,
            "batch_size": cfg.batch_size,
            "dataloader": {
                "train_drop_last": cfg.train_drop_last,
            },
            "optimization": {
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "lr_scheduler": cfg.lr_scheduler,
                "lr_scheduler_step_size": cfg.lr_scheduler_step_size,
                "lr_scheduler_gamma": cfg.lr_scheduler_gamma,
            },
            "loss": {
                "init_temperature": cfg.init_temperature,
                "temperature_learnable": cfg.t_learnable,
                "softplus": cfg.softplus,
                "alpha": cfg.alpha,
                "beta": cfg.beta,
            },
            "eeg_augmentation": {
                "enabled": cfg.eeg_aug,
                "type": cfg.eeg_aug_type,
                "test_enabled": cfg.eeg_test_aug,
                "frozen_eeg_prior": cfg.frozen_eeg_prior,
            },
            "image_fusion": runtime_specs.get("fusion"),
        },
        "model": {
            "eeg_encoder": {
                "type": cfg.eeg_encoder_type,
                "latent_dim": cfg.eeg_latent_dim,
                "trainable_parameter_count": eeg_encoder_num_params,
                "trainable_parameter_count_m": round(eeg_encoder_num_params / 1e6, 2),
            },
            "modality_adapters": runtime_specs.get("modality_adapters"),
            "trainable_parameter_count_m": trainable_parameter_count_m,
            "target_feature_dim": cfg.feature_dim,
        },
        "evaluation": {
            "metrics": flow_style_list(cfg.eval_metrics),
            "validation": {
                "mode": cfg.val_mode,
                "split_ratio": cfg.val_split_ratio,
                "split_summary": val_split_summary,
                "class_split": val_class_split_info,
            },
            "checkpoints": {
                "save_weights": cfg.save_weights,
                "requested_extra": flow_style_list(cfg.extra_checkpoints),
                "resolved_extra": flow_style_list(resolved_extra_checkpoints),
            },
            "early_stopping": {
                "monitor": cfg.early_stop_monitor,
                "patience": cfg.early_stop_patience if cfg.early_stop_monitor else None,
                "min_delta": cfg.early_stop_min_delta if cfg.early_stop_monitor else None,
            },
        },
        "runtime": {
            "device": runtime_device,
            "requested_device": cfg.device,
            "seed": cfg.seed,
            "output_dir": cfg.output_dir,
            "output_name": cfg.output_name,
        },
        "runtime_specs": runtime_specs,
        "artifact": {
            "log_dir": log_dir,
            "eeg_sample_points": eeg_sample_points,
            "loaded_image_feature_dim": loaded_image_feature_dim,
            "target_feature_dim": target_feature_dim,
            "resolved_channel_count": channels_num,
            "dataset_lengths": {
                "train_source": train_source_dataset_len,
                "train": train_dataset_len,
                "val": val_dataset_len,
                "test": test_dataset_len,
            },
            "dataloader_batches": {
                "train": train_dataloader_batches,
                "val": val_dataloader_batches,
                "test": test_dataloader_batches,
            },
            "image_fusion_trainable_parameter_count": image_fusion_num_params,
            "train_subset": train_subset_info,
        },
    }
    return relativize_project_root_paths(prune_none_values(metadata), PROJECT_ROOT)
