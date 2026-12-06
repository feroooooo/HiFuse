from __future__ import annotations

import argparse
import copy
import os
import re
from typing import Any

from omegaconf import OmegaConf

from module.profile_utils import (
    PROJECT_ROOT,
    expand_env_placeholders,
    load_path_env_defaults,
    load_runtime_env_defaults,
    normalize_device_spec,
    parse_job_csv,
    recursive_merge,
    resolve_project_root_relative_path,
)

from .fusion_specs import assert_mapping, check_unknown_fields, resolve_runtime_specs
from .schema import (
    PATH_ENV_KEYS,
    PATH_FIELD_NAMES,
    PROFILE_BLOCK_NAMES,
    RUNTIME_DEFAULT_ENV_KEYS,
    TOP_LEVEL_PROFILE_KEYS,
    ResolvedTrainJob,
    build_train_job_config,
)


AUTO_DERIVE_VALUES = {"auto", "__auto__"}
AUTO_OUTPUT_SECTIONS = {"main", "analysis", "baselines"}


def _normalize_config_path(config_path: str) -> str:
    if os.path.isabs(config_path):
        return os.path.abspath(config_path)
    return os.path.abspath(os.path.join(PROJECT_ROOT, config_path))


def _relative_config_parts(config_path: str) -> list[str]:
    normalized_path = _normalize_config_path(config_path)
    relative_path = os.path.relpath(normalized_path, PROJECT_ROOT)
    return relative_path.split(os.sep)


def _config_stem(config_path: str) -> str:
    return os.path.splitext(os.path.basename(config_path))[0]


def _is_auto_derived_value(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return not stripped or stripped.lower() in AUTO_DERIVE_VALUES


def _slugify_profile_part(value: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    if not slug:
        raise ValueError(f"Cannot derive profile name from empty path part: {value!r}")
    return slug


def derive_train_profile_name(config_path: str) -> str:
    parts = _relative_config_parts(config_path)
    stem = _config_stem(config_path)

    if len(parts) >= 3 and parts[0] == "configs" and parts[1] in AUTO_OUTPUT_SECTIONS:
        profile_parts = [*parts[1:-1], stem]
    else:
        profile_parts = [*parts[:-1], stem]

    return "_".join(_slugify_profile_part(part) for part in profile_parts)


def derive_train_output_dir(config_path: str) -> str:
    parts = _relative_config_parts(config_path)
    stem = _config_stem(config_path)

    if len(parts) >= 3 and parts[0] == "configs" and parts[1] in AUTO_OUTPUT_SECTIONS:
        output_parts = [*parts[1:-1], stem]
        return "${RESULT_ROOT}/" + "/".join(output_parts)

    relative_path = os.path.relpath(_normalize_config_path(config_path), PROJECT_ROOT)
    raise ValueError(
        "Automatic `output_dir` derivation only supports "
        "`configs/{main,analysis,baselines}/**/*.yaml`; external profiles require an explicit output directory: "
        f"{relative_path}"
    )


def apply_derived_train_profile_defaults(config_path: str, profile: dict[str, Any]) -> None:
    if _is_auto_derived_value(profile.get("profile")):
        profile["profile"] = derive_train_profile_name(config_path)

    derived_output_dir: str | None = None

    def get_derived_output_dir() -> str:
        nonlocal derived_output_dir
        if derived_output_dir is None:
            derived_output_dir = derive_train_output_dir(config_path)
        return derived_output_dir

    jobs = profile.get("jobs")
    job_requires_default_output_dir = False
    if isinstance(jobs, dict):
        for job_fields in jobs.values():
            if not isinstance(job_fields, dict):
                continue
            runtime = job_fields.get("runtime")
            if isinstance(runtime, dict):
                if _is_auto_derived_value(runtime.get("output_dir")):
                    if "output_dir" in runtime:
                        runtime["output_dir"] = get_derived_output_dir()
                    else:
                        job_requires_default_output_dir = True
            else:
                job_requires_default_output_dir = True

    shared = profile.get("shared")
    if shared is None:
        if not job_requires_default_output_dir:
            return
        shared = {}
        profile["shared"] = shared
    elif not isinstance(shared, dict):
        return

    runtime = shared.get("runtime")
    runtime_has_explicit_output_dir = isinstance(runtime, dict) and not _is_auto_derived_value(
        runtime.get("output_dir")
    )
    if runtime_has_explicit_output_dir:
        return
    if not job_requires_default_output_dir and runtime is None:
        return
    if not job_requires_default_output_dir and isinstance(runtime, dict) and "output_dir" not in runtime:
        return

    if runtime is None:
        runtime = {}
        shared["runtime"] = runtime
    if isinstance(runtime, dict) and _is_auto_derived_value(runtime.get("output_dir")):
        runtime["output_dir"] = get_derived_output_dir()


def validate_profile_section(section_name: str, section: dict[str, Any]) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"`{section_name}` must be a mapping.")

    unknown_blocks = sorted(set(section) - set(PROFILE_BLOCK_NAMES))
    if unknown_blocks:
        raise ValueError(
            f"Unsupported blocks in {section_name}: {unknown_blocks}. "
            f"Supported blocks: {sorted(PROFILE_BLOCK_NAMES)}"
        )

    for block_name, block_fields in section.items():
        if not isinstance(block_fields, dict):
            raise ValueError(f"`{section_name}.{block_name}` must be a mapping.")


def merge_profile_sections(shared: dict[str, Any], job_fields: dict[str, Any]) -> dict[str, Any]:
    return recursive_merge(shared, job_fields)


def load_train_profile(config_path: str) -> dict[str, Any]:
    config_obj = OmegaConf.load(config_path)
    profile = OmegaConf.to_container(config_obj, resolve=False)
    if not isinstance(profile, dict):
        raise ValueError(f"Training config must be a mapping: {config_path}")

    apply_derived_train_profile_defaults(config_path, profile)

    unknown_top_level_keys = sorted(set(profile) - TOP_LEVEL_PROFILE_KEYS)
    if unknown_top_level_keys:
        raise ValueError(
            f"Unsupported top-level keys in {config_path}: {unknown_top_level_keys}. "
            f"Supported keys: {sorted(TOP_LEVEL_PROFILE_KEYS)}"
        )

    profile_name = profile.get("profile")
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise ValueError(f"`profile` must be a non-empty string in {config_path}.")

    default_env = profile.get("default_env")
    default_env_path = resolve_project_root_relative_path(config_path, default_env, "default_env")

    path_env_key = profile.get("path_env_key")
    if not isinstance(path_env_key, str) or not path_env_key.strip():
        raise ValueError(f"`path_env_key` must be a non-empty string in {config_path}.")

    shared = profile.get("shared", {})
    jobs = profile.get("jobs", {})
    groups = profile.get("groups", {})
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError(f"`jobs` must be a non-empty mapping in {config_path}.")
    if not isinstance(groups, dict):
        raise ValueError(f"`groups` must be a mapping in {config_path}.")

    validate_profile_section("shared", shared)
    for job_name, job_fields in jobs.items():
        if not isinstance(job_name, str) or not job_name.strip():
            raise ValueError(f"Invalid empty job name in {config_path}.")
        validate_profile_section(f"jobs.{job_name}", job_fields)

    for group_name, group_jobs in groups.items():
        if not isinstance(group_jobs, list) or not all(isinstance(job_name, str) for job_name in group_jobs):
            raise ValueError(f"`groups.{group_name}` must be a list of job names in {config_path}.")

    missing_group_jobs = {
        group_name: [job_name for job_name in group_jobs if job_name not in jobs]
        for group_name, group_jobs in groups.items()
        if any(job_name not in jobs for job_name in group_jobs)
    }
    if missing_group_jobs:
        raise ValueError(f"Training config references unknown jobs: {missing_group_jobs}")

    return {
        "path": config_path,
        "profile": profile_name,
        "default_env_path": default_env_path,
        "path_env_key": path_env_key,
        "shared": shared,
        "jobs": jobs,
        "groups": groups,
        "runtime_env_defaults": load_runtime_env_defaults(default_env_path, RUNTIME_DEFAULT_ENV_KEYS),
        "path_env_defaults": load_path_env_defaults(default_env_path, path_env_key, PATH_ENV_KEYS),
    }


def _append_seed_output_dir(output_dir: Any, seed: int) -> Any:
    if not isinstance(output_dir, str) or not output_dir:
        return output_dir
    seed_dir = f"seed_{seed}"
    if os.path.basename(os.path.normpath(output_dir)) == seed_dir:
        return output_dir
    return os.path.join(output_dir, seed_dir)


def _apply_seed_override_to_section(section: Any, seed: int) -> None:
    if not isinstance(section, dict):
        return
    reproducibility = section.get("reproducibility")
    if reproducibility is None:
        reproducibility = {}
        section["reproducibility"] = reproducibility
    if isinstance(reproducibility, dict):
        reproducibility["seed"] = seed

    runtime = section.get("runtime")
    if isinstance(runtime, dict) and "output_dir" in runtime:
        runtime["output_dir"] = _append_seed_output_dir(runtime["output_dir"], seed)


def apply_profile_seed_override(profile: dict[str, Any], seed: int | None) -> None:
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Profile seed override must be an integer.")

    _apply_seed_override_to_section(profile.get("shared"), seed)
    jobs = profile.get("jobs")
    if isinstance(jobs, dict):
        for job_section in jobs.values():
            _apply_seed_override_to_section(job_section, seed)


def _copy_known_fields(
    flat_args: dict[str, Any],
    block_name: str,
    block_fields: dict[str, Any],
    field_names: set[str],
) -> None:
    check_unknown_fields(block_name, block_fields, field_names)
    for field_name in field_names:
        if field_name in block_fields:
            flat_args[field_name] = copy.deepcopy(block_fields[field_name])


def _flatten_scheduler(block_fields: dict[str, Any], flat_args: dict[str, Any]) -> None:
    check_unknown_fields(
        "optimization",
        block_fields,
        {
            "num_epochs",
            "max_steps",
            "batch_size",
            "train_drop_last",
            "learning_rate",
            "weight_decay",
            "scheduler",
        },
    )
    for field_name in ("num_epochs", "max_steps", "batch_size", "train_drop_last", "learning_rate", "weight_decay"):
        if field_name in block_fields:
            flat_args[field_name] = copy.deepcopy(block_fields[field_name])

    if "scheduler" not in block_fields or block_fields["scheduler"] is None:
        return

    scheduler = assert_mapping(block_fields["scheduler"], "optimization.scheduler")
    check_unknown_fields("optimization.scheduler", scheduler, {"name", "step"})
    if "name" in scheduler:
        flat_args["lr_scheduler"] = scheduler["name"]
    if "step" in scheduler:
        step = assert_mapping(scheduler["step"], "optimization.scheduler.step")
        check_unknown_fields("optimization.scheduler.step", step, {"step_size", "gamma"})
        if "step_size" in step:
            flat_args["lr_scheduler_step_size"] = step["step_size"]
        if "gamma" in step:
            flat_args["lr_scheduler_gamma"] = step["gamma"]


def flatten_train_job_config(job_name: str, merged_config: dict[str, Any]) -> dict[str, Any]:
    del job_name
    flat_args: dict[str, Any] = {}

    runtime = merged_config.get("runtime", {})
    _copy_known_fields(flat_args, "runtime", runtime, {"device", "output_dir", "output_name", "save_weights"})

    optimization = merged_config.get("optimization", {})
    _flatten_scheduler(optimization, flat_args)

    dataset = merged_config.get("dataset", {})
    _copy_known_fields(
        flat_args,
        "dataset",
        dataset,
        {
            "train_subject_ids",
            "val_mode",
            "val_subject_ids",
            "val_split_ratio",
            "test_subject_ids",
            "train_data_average",
            "train_images_per_concept",
            "train_concept_count",
            "train_subject_assignment_file",
            "train_data_average_ratio",
            "train_data_average_count",
            "test_data_average",
            "test_data_average_ratio",
            "test_data_average_count",
            "data_random",
            "eeg_data_dir",
            "selected_channels",
            "time_window",
            "text_feature_dir",
        },
    )

    loss = merged_config.get("loss", {})
    _copy_known_fields(
        flat_args,
        "loss",
        loss,
        {"init_temperature", "t_learnable", "softplus", "alpha", "beta"},
    )

    eeg_augmentation = merged_config.get("eeg_augmentation", {})
    _copy_known_fields(
        flat_args,
        "eeg_augmentation",
        eeg_augmentation,
        {"eeg_aug", "eeg_aug_type", "eeg_test_aug", "frozen_eeg_prior"},
    )

    model = merged_config.get("model", {})
    check_unknown_fields(
        "model",
        model,
        {
            "eeg_encoder_type",
            "eeg_latent_dim",
            "feature_dim",
            "modality_adapters",
        },
    )
    for field_name in ("eeg_encoder_type", "eeg_latent_dim", "feature_dim"):
        if field_name in model:
            flat_args[field_name] = copy.deepcopy(model[field_name])

    evaluation = merged_config.get("evaluation", {})
    check_unknown_fields("evaluation", evaluation, {"metrics", "checkpoints", "early_stop"})
    if evaluation.get("metrics") is not None:
        metrics = assert_mapping(evaluation["metrics"], "evaluation.metrics")
        check_unknown_fields("evaluation.metrics", metrics, {"eval_metrics"})
        if "eval_metrics" in metrics:
            flat_args["eval_metrics"] = copy.deepcopy(metrics["eval_metrics"])
    if evaluation.get("checkpoints") is not None:
        checkpoints = assert_mapping(evaluation["checkpoints"], "evaluation.checkpoints")
        check_unknown_fields("evaluation.checkpoints", checkpoints, {"extra_checkpoints"})
        if "extra_checkpoints" in checkpoints:
            flat_args["extra_checkpoints"] = copy.deepcopy(checkpoints["extra_checkpoints"])
    if evaluation.get("early_stop") is not None:
        early_stop = assert_mapping(evaluation["early_stop"], "evaluation.early_stop")
        check_unknown_fields("evaluation.early_stop", early_stop, {"monitor", "patience", "min_delta"})
        if "monitor" in early_stop:
            flat_args["early_stop_monitor"] = early_stop["monitor"]
        if "patience" in early_stop:
            flat_args["early_stop_patience"] = early_stop["patience"]
        if "min_delta" in early_stop:
            flat_args["early_stop_min_delta"] = early_stop["min_delta"]

    reproducibility = merged_config.get("reproducibility", {})
    _copy_known_fields(flat_args, "reproducibility", reproducibility, {"seed"})
    return flat_args


def expand_path_fields(flat_args: dict[str, Any], env_defaults: dict[str, Any]) -> None:
    for field_name in PATH_FIELD_NAMES:
        if field_name not in flat_args or flat_args[field_name] is None:
            continue
        field_value = flat_args[field_name]
        if not isinstance(field_value, str):
            raise ValueError(f"`{field_name}` must be a string path.")
        flat_args[field_name] = expand_env_placeholders(
            field_value,
            env_defaults,
            config_label="training profile",
        )


def validate_required_fields(job_name: str, flat_args: dict[str, Any]) -> None:
    required_fields = ("output_dir", "train_subject_ids", "test_subject_ids")
    missing_fields = [
        field_name
        for field_name in required_fields
        if field_name not in flat_args or flat_args[field_name] in (None, "", [])
    ]
    if missing_fields:
        raise ValueError(f"Training job `{job_name}` is missing required fields {missing_fields}.")


def resolve_profile_job(
    profile: dict[str, Any],
    job_name: str,
    device_override: str | None = None,
    *,
    validate_feature_files: bool = False,
) -> ResolvedTrainJob:
    jobs = profile["jobs"]
    if job_name not in jobs:
        raise ValueError(f"Unknown training job `{job_name}` in {profile['path']}.")

    merged_config = merge_profile_sections(profile["shared"], jobs[job_name])
    flat_args = flatten_train_job_config(job_name, merged_config)
    expand_path_fields(flat_args, profile["path_env_defaults"])
    runtime_specs = resolve_runtime_specs(
        job_name,
        merged_config,
        flat_args,
        profile["path_env_defaults"],
        validate_feature_files=validate_feature_files,
    )
    validate_required_fields(job_name, flat_args)
    job_config = build_train_job_config(
        flat_args,
        runtime_specs,
        device_override=device_override,
    )
    output_dir = job_config.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, output_dir))
    return ResolvedTrainJob(
        job_name=job_name,
        merged_config=merged_config,
        flat_args=flat_args,
        runtime_specs=runtime_specs,
        job_config=job_config,
        output_dir=output_dir,
        config_device=None if flat_args.get("device") is None else normalize_device_spec(str(flat_args["device"])),
    )


def resolve_selected_jobs(profile: dict[str, Any], args: argparse.Namespace) -> tuple[list[str], str]:
    if args.job is not None:
        selected_jobs = [args.job]
        selection_mode = "job"
    elif args.jobs is not None:
        selected_jobs = parse_job_csv(args.jobs)
        selection_mode = "jobs"
    else:
        group_name = args.group
        if group_name is None:
            group_name = str(profile["runtime_env_defaults"]["GROUP"])
        groups = profile["groups"]
        if group_name not in groups:
            raise ValueError(f"Unknown training group `{group_name}` in {profile['path']}.")
        selected_jobs = list(groups[group_name])
        selection_mode = "group"

    missing_jobs = [job_name for job_name in selected_jobs if job_name not in profile["jobs"]]
    if missing_jobs:
        raise ValueError(f"Training config references unknown jobs: {missing_jobs}")
    return list(dict.fromkeys(selected_jobs)), selection_mode


def build_profile_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--job", type=str, default=None, help="single profile job name")
    selection_group.add_argument("--jobs", type=str, default=None, help="comma-separated profile job names")
    selection_group.add_argument("--group", type=str, default=None, help="profile group name")
    parser.add_argument("--config", required=True, type=str, help="training profile yaml path")
    parser.add_argument("--dry-run", action="store_true", help="print resolved commands without running them")
    parser.add_argument("--device", type=str, default=None, help="single device override, e.g. `cuda:0` or `0`")
    parser.add_argument("--devices", type=str, default=None, help="comma-separated devices for automatic scheduling")
    parser.add_argument("--parallel", type=int, default=None, help="max number of concurrent jobs in automatic mode")
    parser.add_argument(
        "--job-device-map",
        dest="job_device_map",
        type=str,
        default=None,
        help="explicit comma-separated `job:device` mappings",
    )
    parser.add_argument("--seed", type=int, default=None, help="override profile reproducibility seed")
    parser.add_argument("--fail-fast", action="store_true", help="stop scheduling remaining jobs after the first failure")
    parser.add_argument("--profile-child", action="store_true", help=argparse.SUPPRESS)
    return parser
