from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from module.eeg_encoder import SUPPORTED_EEG_ENCODERS
from module.profile_utils import normalize_device_spec


SUPPORTED_EVAL_METRICS = ("top1", "top3", "top5", "mrr", "similarity")
SUPPORTED_VAL_MODES = ("none", "subject", "split", "class_split")
SUPPORTED_LR_SCHEDULERS = ("none", "step")
SUPPORTED_EEG_AUG_TYPES = ("smooth",)
EXTRA_CHECKPOINT_CHOICES = ("auto", "none", "test_best", "val_best")
EARLY_STOP_MODES = {
    "train_loss": "min",
    "val_loss": "min",
    "val_top1": "max",
    "val_top5": "max",
}


def resolve_extra_checkpoints(extra_checkpoints, val_mode: str):
    raw_extra_checkpoints = list(dict.fromkeys(extra_checkpoints or ["auto"]))

    if "auto" in raw_extra_checkpoints and len(raw_extra_checkpoints) > 1:
        raise ValueError("`auto` cannot be combined with other `--extra_checkpoints` values.")
    if "none" in raw_extra_checkpoints and len(raw_extra_checkpoints) > 1:
        raise ValueError("`none` cannot be combined with other `--extra_checkpoints` values.")

    if raw_extra_checkpoints == ["auto"]:
        resolved_extra_checkpoints = ["test_best"]
        if val_mode != "none":
            resolved_extra_checkpoints.append("val_best")
    elif raw_extra_checkpoints == ["none"]:
        resolved_extra_checkpoints = []
    else:
        resolved_extra_checkpoints = raw_extra_checkpoints

    if val_mode == "none":
        invalid_policies = [
            policy_name
            for policy_name in resolved_extra_checkpoints
            if policy_name == "val_best"
        ]
        if invalid_policies:
            invalid_str = ", ".join(invalid_policies)
            raise ValueError(
                f"`--extra_checkpoints` contains validation-dependent policies without validation data: {invalid_str}."
            )

    return raw_extra_checkpoints, resolved_extra_checkpoints

TOP_LEVEL_PROFILE_KEYS = {
    "profile",
    "default_env",
    "path_env_key",
    "shared",
    "jobs",
    "groups",
}
PROFILE_BLOCK_NAMES = (
    "runtime",
    "optimization",
    "dataset",
    "loss",
    "eeg_augmentation",
    "image_features",
    "model",
    "evaluation",
    "reproducibility",
)
PATH_ENV_KEYS = ("EEG_DATA_DIR", "IMAGE_FEATURE_ROOT", "RESULT_ROOT")
RUNTIME_DEFAULT_ENV_KEYS = ("GROUP", "DEVICES", "PARALLEL")
PATH_FIELD_NAMES = {
    "output_dir",
    "eeg_data_dir",
    "text_feature_dir",
    "train_subject_assignment_file",
}


@dataclass
class TrainJobConfig:
    device: str = "cuda:0"
    num_epochs: int = 50
    max_steps: int | None = None
    batch_size: int = 1024
    train_drop_last: bool = True
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    lr_scheduler: str = "none"
    lr_scheduler_step_size: int = 50
    lr_scheduler_gamma: float = 0.1
    output_dir: str = "./result"
    output_name: str | None = None
    save_weights: bool = False

    train_subject_ids: list[int] = field(default_factory=lambda: [8])
    val_mode: str = "none"
    val_subject_ids: list[int] = field(default_factory=list)
    val_split_ratio: float = 0.05
    test_subject_ids: list[int] = field(default_factory=lambda: [8])
    train_images_per_concept: int | None = None
    train_concept_count: int | None = None
    train_subject_assignment_file: str | None = None
    train_data_average: bool = False
    train_data_average_ratio: float | None = None
    train_data_average_count: int | None = None
    test_data_average: bool = False
    test_data_average_ratio: float | None = None
    test_data_average_count: int | None = None
    data_random: bool = False
    eeg_data_dir: str = "./things_eeg/data/preprocessed_eeg"
    selected_channels: list[str] = field(default_factory=list)
    time_window: list[int] = field(default_factory=lambda: [0, 250])
    text_feature_dir: str = ""

    init_temperature: float = 0.07
    t_learnable: bool = False
    softplus: bool = False
    alpha: float = 1.0
    beta: float = 1.0

    eeg_aug: bool = False
    eeg_aug_type: str = "smooth"
    eeg_test_aug: bool = False
    frozen_eeg_prior: bool = False

    eeg_encoder_type: str = "EEGProject"
    eeg_latent_dim: int = 1024
    feature_dim: int = 512

    extra_checkpoints: list[str] = field(default_factory=lambda: ["auto"])
    eval_metrics: list[str] = field(default_factory=lambda: ["top1", "top5"])
    early_stop_monitor: str | None = None
    early_stop_patience: int = 0
    early_stop_min_delta: float = 0.001

    seed: int | None = None
    runtime_specs: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class ResolvedTrainJob:
    job_name: str
    merged_config: dict[str, Any]
    flat_args: dict[str, Any]
    runtime_specs: dict[str, Any]
    job_config: TrainJobConfig
    output_dir: str
    config_device: str | None


def _coerce_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be an integer.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{field_name}` must be an integer.") from exc


def _coerce_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be a number.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{field_name}` must be a number.") from exc


def _coerce_int_list(value: Any, field_name: str, *, allow_empty: bool) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"`{field_name}` must be a list.")
    if not value and not allow_empty:
        raise ValueError(f"`{field_name}` must not be empty when explicitly set.")
    return [_coerce_int(item, field_name) for item in value]


def _coerce_str_list(value: Any, field_name: str, *, allow_empty: bool) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"`{field_name}` must be a list.")
    if not value and not allow_empty:
        raise ValueError(f"`{field_name}` must not be empty when explicitly set.")
    return [str(item) for item in value]


def build_train_job_config(
    flat_args: dict[str, Any],
    runtime_specs: dict[str, Any],
    *,
    device_override: str | None = None,
) -> TrainJobConfig:
    cfg = TrainJobConfig(runtime_specs=runtime_specs)

    if device_override is not None:
        cfg.device = normalize_device_spec(device_override)
    elif flat_args.get("device") is not None:
        cfg.device = normalize_device_spec(str(flat_args["device"]))

    int_fields = (
        "num_epochs",
        "max_steps",
        "batch_size",
        "lr_scheduler_step_size",
        "train_images_per_concept",
        "train_concept_count",
        "train_data_average_count",
        "test_data_average_count",
        "eeg_latent_dim",
        "feature_dim",
        "early_stop_patience",
        "seed",
    )
    for field_name in int_fields:
        if flat_args.get(field_name) is not None:
            setattr(cfg, field_name, _coerce_int(flat_args[field_name], field_name))

    float_fields = (
        "learning_rate",
        "weight_decay",
        "lr_scheduler_gamma",
        "val_split_ratio",
        "train_data_average_ratio",
        "test_data_average_ratio",
        "init_temperature",
        "alpha",
        "beta",
        "early_stop_min_delta",
    )
    for field_name in float_fields:
        if flat_args.get(field_name) is not None:
            setattr(cfg, field_name, _coerce_float(flat_args[field_name], field_name))

    bool_fields = (
        "train_drop_last",
        "save_weights",
        "train_data_average",
        "test_data_average",
        "data_random",
        "t_learnable",
        "softplus",
        "eeg_aug",
        "eeg_test_aug",
        "frozen_eeg_prior",
    )
    for field_name in bool_fields:
        if flat_args.get(field_name) is not None:
            setattr(cfg, field_name, bool(flat_args[field_name]))

    str_fields = (
        "lr_scheduler",
        "output_dir",
        "output_name",
        "val_mode",
        "train_subject_assignment_file",
        "eeg_data_dir",
        "text_feature_dir",
        "eeg_aug_type",
        "eeg_encoder_type",
            "early_stop_monitor",
    )
    for field_name in str_fields:
        if flat_args.get(field_name) is not None:
            setattr(cfg, field_name, str(flat_args[field_name]))

    if flat_args.get("train_subject_ids") is not None:
        cfg.train_subject_ids = _coerce_int_list(flat_args["train_subject_ids"], "train_subject_ids", allow_empty=False)
    if flat_args.get("val_subject_ids") is not None:
        cfg.val_subject_ids = _coerce_int_list(flat_args["val_subject_ids"], "val_subject_ids", allow_empty=True)
    if flat_args.get("test_subject_ids") is not None:
        cfg.test_subject_ids = _coerce_int_list(flat_args["test_subject_ids"], "test_subject_ids", allow_empty=False)
    if flat_args.get("time_window") is not None:
        time_window = _coerce_int_list(flat_args["time_window"], "time_window", allow_empty=False)
        if len(time_window) != 2:
            raise ValueError("`time_window` must contain exactly 2 integers.")
        cfg.time_window = time_window
    if flat_args.get("selected_channels") is not None:
        cfg.selected_channels = _coerce_str_list(flat_args["selected_channels"], "selected_channels", allow_empty=True)
    if flat_args.get("extra_checkpoints") is not None:
        cfg.extra_checkpoints = _coerce_str_list(flat_args["extra_checkpoints"], "extra_checkpoints", allow_empty=False)
    if flat_args.get("eval_metrics") is not None:
        cfg.eval_metrics = _coerce_str_list(flat_args["eval_metrics"], "eval_metrics", allow_empty=False)

    validate_train_job_config(cfg)
    return cfg


def validate_train_job_config(cfg: TrainJobConfig) -> None:
    errors: list[str] = []

    if not isinstance(cfg.runtime_specs, dict) or not cfg.runtime_specs:
        raise ValueError("Training job config requires resolved `runtime_specs`.")

    if cfg.max_steps is not None and cfg.max_steps <= 0:
        errors.append("`max_steps` must be a positive integer.")

    if cfg.lr_scheduler not in SUPPORTED_LR_SCHEDULERS:
        errors.append(f"`lr_scheduler` must be one of {SUPPORTED_LR_SCHEDULERS}, got `{cfg.lr_scheduler}`.")
    if cfg.val_mode not in SUPPORTED_VAL_MODES:
        errors.append(f"`val_mode` must be one of {SUPPORTED_VAL_MODES}, got `{cfg.val_mode}`.")
    if cfg.eeg_encoder_type not in SUPPORTED_EEG_ENCODERS:
        errors.append(f"`eeg_encoder_type` must be one of {SUPPORTED_EEG_ENCODERS}, got `{cfg.eeg_encoder_type}`.")
    if cfg.eeg_aug and cfg.eeg_aug_type not in SUPPORTED_EEG_AUG_TYPES:
        errors.append(f"`eeg_aug_type` must be one of {SUPPORTED_EEG_AUG_TYPES}, got `{cfg.eeg_aug_type}`.")

    if cfg.val_mode == "none":
        if cfg.val_subject_ids:
            errors.append("`val_subject_ids` requires `val_mode=subject`.")
    elif cfg.val_mode == "subject":
        if not cfg.val_subject_ids:
            errors.append("`val_mode=subject` requires at least one `val_subject_ids` entry.")
    elif cfg.val_mode in ("split", "class_split"):
        if cfg.val_subject_ids:
            errors.append(f"`val_mode={cfg.val_mode}` does not use `val_subject_ids`.")
        if not 0 < cfg.val_split_ratio < 1:
            errors.append(f"`val_split_ratio` must be between 0 and 1 when `val_mode={cfg.val_mode}` is enabled.")
        if cfg.data_random:
            errors.append(f"`val_mode={cfg.val_mode}` requires stable dataset indices and does not support `data_random`.")

    def validate_average_sampling(split_name: str, average_enabled: bool, ratio: float | None, count: int | None):
        if ratio is not None and not 0 < ratio <= 1:
            errors.append(f"`{split_name}_data_average_ratio` must be between 0 and 1.")
        if count is not None and count <= 0:
            errors.append(f"`{split_name}_data_average_count` must be a positive integer.")
        if ratio is not None and count is not None:
            errors.append(
                f"`{split_name}_data_average_ratio` and `{split_name}_data_average_count` are mutually exclusive."
            )
        if not average_enabled and (ratio is not None or count is not None):
            errors.append(
                f"`{split_name}_data_average_ratio` and `{split_name}_data_average_count` "
                f"require `{split_name}_data_average=true`."
            )

    validate_average_sampling(
        "train",
        cfg.train_data_average,
        cfg.train_data_average_ratio,
        cfg.train_data_average_count,
    )
    validate_average_sampling(
        "test",
        cfg.test_data_average,
        cfg.test_data_average_ratio,
        cfg.test_data_average_count,
    )

    subset_counts = (cfg.train_images_per_concept, cfg.train_concept_count)
    if any(count is not None for count in subset_counts) or cfg.train_subject_assignment_file:
        if any(count is not None and count <= 0 for count in subset_counts):
            errors.append("Training subset counts must be positive integers.")
        if all(count is not None for count in subset_counts) or (
            cfg.train_subject_assignment_file and any(count is not None for count in subset_counts)
        ):
            errors.append(
                "`train_images_per_concept`, `train_concept_count`, and `train_subject_assignment_file` are mutually exclusive."
            )
        if not cfg.train_data_average or cfg.data_random or cfg.val_mode != "none":
            errors.append("Training subsets require averaged training EEG, stable indices, and `val_mode=none`.")
        if cfg.seed is None:
            errors.append("Training subsets require an explicit `seed`.")
        if cfg.train_subject_assignment_file and cfg.train_subject_ids != sorted(cfg.train_subject_ids):
            errors.append("`train_subject_assignment_file` requires ascending `train_subject_ids`.")

    if cfg.early_stop_monitor:
        if cfg.early_stop_monitor not in EARLY_STOP_MODES:
            valid_monitors = ", ".join(sorted(EARLY_STOP_MODES))
            errors.append(f"`early_stop.monitor` must be one of: {valid_monitors}.")
        if cfg.early_stop_patience <= 0:
            errors.append("`early_stop.patience` must be greater than 0 when `early_stop.monitor` is set.")
        if cfg.early_stop_monitor.startswith("val_") and cfg.val_mode == "none":
            errors.append("`early_stop.monitor` using validation metrics requires `val_mode` != `none`.")
    elif cfg.early_stop_patience > 0:
        errors.append("`early_stop.patience` requires `early_stop.monitor` to be set.")

    if cfg.early_stop_min_delta < 0:
        errors.append("`early_stop.min_delta` must be non-negative.")
    if cfg.weight_decay < 0:
        errors.append("`weight_decay` must be non-negative.")
    if cfg.lr_scheduler == "step":
        if cfg.lr_scheduler_step_size <= 0:
            errors.append("`lr_scheduler_step_size` must be greater than 0 when `lr_scheduler=step`.")
        if cfg.lr_scheduler_gamma <= 0:
            errors.append("`lr_scheduler_gamma` must be greater than 0 when `lr_scheduler=step`.")

    unsupported_checkpoints = sorted(set(cfg.extra_checkpoints) - set(EXTRA_CHECKPOINT_CHOICES))
    if unsupported_checkpoints:
        errors.append(f"`extra_checkpoints` contains unsupported values: {unsupported_checkpoints}.")
    else:
        try:
            resolve_extra_checkpoints(cfg.extra_checkpoints, cfg.val_mode)
        except ValueError as exc:
            errors.append(str(exc))

    invalid_eval_metrics = sorted(set(cfg.eval_metrics) - set(SUPPORTED_EVAL_METRICS))
    if invalid_eval_metrics:
        errors.append(
            f"`eval_metrics` contains unsupported values: {', '.join(invalid_eval_metrics)}. "
            f"Supported metrics: {', '.join(SUPPORTED_EVAL_METRICS)}."
        )
    missing_required_eval_metrics = [
        metric_name for metric_name in ("top1", "top5") if metric_name not in cfg.eval_metrics
    ]
    if missing_required_eval_metrics:
        errors.append(f"`eval_metrics` must always include {', '.join(missing_required_eval_metrics)}.")

    train_fusion = (cfg.runtime_specs.get("fusion") or {}).get("train") or {}
    model_level = train_fusion.get("model_level") if isinstance(train_fusion.get("model_level"), dict) else {}
    prior_level = train_fusion.get("prior_level") if isinstance(train_fusion.get("prior_level"), dict) else {}
    if prior_level.get("type") == "confidence_interval":
        if model_level.get("mode", "feature") != "feature":
            errors.append("`confidence_interval` prior fusion is only supported in feature mode.")
        if cfg.data_random:
            errors.append("`confidence_interval` requires stable dataset indices and does not support `data_random`.")
        confidence_interval = (
            prior_level.get("confidence_interval")
            if isinstance(prior_level.get("confidence_interval"), dict)
            else {}
        )
        alpha = confidence_interval.get("alpha", 0.05)
        gamma = confidence_interval.get("gamma", 0.3)
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < float(alpha) < 1:
            errors.append("`confidence_interval.alpha` must be between 0 and 1.")
        if not isinstance(gamma, (int, float)) or isinstance(gamma, bool) or not 0 <= float(gamma) <= 1:
            errors.append("`confidence_interval.gamma` must be in [0, 1].")
        routes = confidence_interval.get("routes") if isinstance(confidence_interval.get("routes"), dict) else {}
        route_values = [routes.get("low", 0), routes.get("medium", 1), routes.get("high", 2)]
        if any(not isinstance(value, int) or isinstance(value, bool) for value in route_values):
            errors.append("`confidence_interval.routes` values must be integers.")
        elif len(set(route_values)) != 3:
            errors.append("`confidence_interval.routes` values must be distinct.")
        elif any(value < 0 for value in route_values):
            errors.append("`confidence_interval.routes` values must be non-negative.")

    if errors:
        raise ValueError("\n".join(errors))
