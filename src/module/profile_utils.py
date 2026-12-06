from __future__ import annotations

import copy
import math
from numbers import Real
import os
import re
from typing import Any

from omegaconf import OmegaConf
import torch
import yaml


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
STRICT_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
FALLBACK_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class FlowStyleList(list):
    pass


class ScientificFloat(float):
    pass


class MetadataDumper(yaml.SafeDumper):
    pass


def _represent_flow_style_list(dumper: yaml.Dumper, data: FlowStyleList):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


def format_scientific_float(value: float) -> str:
    if not math.isfinite(value):
        return repr(value)
    mantissa, exponent = f"{value:.15e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    if "." not in mantissa:
        mantissa = f"{mantissa}.0"
    exponent_sign = exponent[0]
    exponent_digits = exponent[1:].lstrip("0") or "0"
    return f"{mantissa}e{exponent_sign}{exponent_digits}"


def _represent_scientific_float(dumper: yaml.Dumper, data: ScientificFloat):
    return dumper.represent_scalar("tag:yaml.org,2002:float", format_scientific_float(float(data)))


MetadataDumper.add_representer(FlowStyleList, _represent_flow_style_list)
MetadataDumper.add_representer(ScientificFloat, _represent_scientific_float)


def flow_style_list(values):
    if values is None:
        return None
    return FlowStyleList(values)


def prune_none_values(value: Any) -> Any:
    if isinstance(value, dict):
        pruned_dict = {}
        for key, nested_value in value.items():
            pruned_value = prune_none_values(nested_value)
            if pruned_value is None:
                continue
            if isinstance(pruned_value, dict) and not pruned_value:
                continue
            pruned_dict[key] = pruned_value
        return pruned_dict

    if isinstance(value, list):
        pruned_list = [prune_none_values(item) for item in value]
        if isinstance(value, FlowStyleList):
            return FlowStyleList(pruned_list)
        return pruned_list

    return value


def prefer_inline_scalar_lists(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: prefer_inline_scalar_lists(nested_value) for key, nested_value in value.items()}
    if isinstance(value, list):
        converted_items = [prefer_inline_scalar_lists(item) for item in value]
        if isinstance(value, FlowStyleList):
            return FlowStyleList(converted_items)
        if all(not isinstance(item, (dict, list)) for item in converted_items):
            return FlowStyleList(converted_items)
        return converted_items
    return value


def prefer_scientific_optimization_scalars(value: Any) -> Any:
    if isinstance(value, dict):
        converted_dict = {}
        for key, nested_value in value.items():
            if (
                key in {"learning_rate", "weight_decay"}
                and isinstance(nested_value, Real)
                and not isinstance(nested_value, bool)
            ):
                converted_dict[key] = ScientificFloat(nested_value)
                continue
            converted_dict[key] = prefer_scientific_optimization_scalars(nested_value)
        return converted_dict
    if isinstance(value, list):
        converted_items = [prefer_scientific_optimization_scalars(item) for item in value]
        if isinstance(value, FlowStyleList):
            return FlowStyleList(converted_items)
        return converted_items
    return value


def write_yaml(path: str, data: dict[str, Any], *, format_training_scalars: bool = False) -> None:
    formatted_data = (
        prefer_inline_scalar_lists(prefer_scientific_optimization_scalars(data))
        if format_training_scalars
        else data
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            formatted_data,
            f,
            Dumper=MetadataDumper,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )


def load_yaml(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_root_relative_path(
    config_path: str,
    referenced_path: str,
    field_name: str,
    *,
    project_root: str = PROJECT_ROOT,
) -> str:
    if not isinstance(referenced_path, str) or not referenced_path.strip():
        raise ValueError(f"`{field_name}` must be a non-empty string in {config_path}.")
    if os.path.isabs(referenced_path):
        raise ValueError(
            f"`{field_name}` must be a project-root-relative path in {config_path}, got `{referenced_path}`."
        )
    return os.path.abspath(os.path.join(project_root, referenced_path))


def load_default_env_config(path: str) -> dict[str, Any]:
    try:
        config_obj = OmegaConf.load(path)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Default env config not found: {path}") from exc

    resolved = OmegaConf.to_container(config_obj, resolve=True)
    if not isinstance(resolved, dict):
        raise RuntimeError(f"Default env config must be a mapping: {path}")
    return resolved


def load_runtime_env_defaults(path: str, required_keys: tuple[str, ...]) -> dict[str, Any]:
    config = load_default_env_config(path)
    runtime_env = config.get("runtime_env")
    if not isinstance(runtime_env, dict):
        raise RuntimeError(f"`runtime_env` must be a mapping in {path}.")

    missing_keys = [key for key in required_keys if key not in runtime_env]
    if missing_keys:
        raise RuntimeError(f"Runtime default env config is missing keys {missing_keys}: {path}")
    return runtime_env


def load_path_env_defaults(path: str, path_env_key: str, required_keys: tuple[str, ...]) -> dict[str, Any]:
    config = load_default_env_config(path)
    path_env = config.get("path_env")
    if not isinstance(path_env, dict):
        raise RuntimeError(f"`path_env` must be a mapping in {path}.")

    defaults = path_env.get(path_env_key)
    if not isinstance(defaults, dict):
        raise RuntimeError(f"`path_env.{path_env_key}` must be a mapping in {path}.")

    missing_keys = [key for key in required_keys if key not in defaults]
    if missing_keys:
        raise RuntimeError(
            f"Path default env config is missing keys {missing_keys} for scope `{path_env_key}`: {path}"
        )
    return defaults


def expand_env_placeholders(
    value: str,
    env_defaults: dict[str, Any] | None,
    *,
    config_label: str = "profile",
    forbid_inline_fallback: bool = False,
) -> str:
    pattern = FALLBACK_ENV_PATTERN if forbid_inline_fallback else STRICT_ENV_PATTERN

    def replacer(match: re.Match[str]) -> str:
        env_name = match.group(1)
        if forbid_inline_fallback and match.group(2) is not None:
            raise ValueError(
                f"Inline fallback syntax is not supported for `{env_name}`. "
                "Declare defaults in the profile `default_env` file instead."
            )
        env_value = os.environ.get(env_name)
        if env_value not in (None, ""):
            return env_value
        if env_defaults is not None:
            default_value = env_defaults.get(env_name)
            if default_value not in (None, ""):
                return str(default_value)
        raise ValueError(f"Environment variable `{env_name}` is required by the {config_label}.")

    return pattern.sub(replacer, value)


def recursive_merge(shared_value: Any, job_value: Any) -> Any:
    if job_value is None:
        return None
    if isinstance(shared_value, dict) and isinstance(job_value, dict):
        merged = {key: copy.deepcopy(value) for key, value in shared_value.items()}
        for key, value in job_value.items():
            if key in merged:
                merged[key] = recursive_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(job_value)


def parse_job_csv(job_csv: str) -> list[str]:
    job_names = [job_name.strip() for job_name in job_csv.split(",") if job_name.strip()]
    if not job_names:
        raise ValueError("Expected at least one job name.")
    return job_names


def normalize_device_spec(device_spec: str) -> str:
    device_spec = device_spec.strip()
    if device_spec == "cpu":
        return "cpu"
    if device_spec.startswith("cuda:"):
        return device_spec if torch.cuda.is_available() else "cpu"
    if device_spec.isdigit():
        return f"cuda:{device_spec}" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported device spec `{device_spec}`. Use GPU ids like `0,1`, `cuda:0`, or `cpu`.")


def parse_devices(devices_arg: str, *, normalize: bool = True) -> list[str]:
    devices = [device.strip() for device in devices_arg.split(",") if device.strip()]
    if not devices:
        raise ValueError("`--devices` must contain at least one device.")
    if normalize:
        return [normalize_device_spec(device) for device in devices]
    for device in devices:
        normalize_device_spec(device)
    return devices


def parse_job_device_map(job_device_map: str, *, normalize: bool = True) -> dict[str, str]:
    mapping: dict[str, str] = {}
    entries = [entry.strip() for entry in job_device_map.split(",") if entry.strip()]
    if not entries:
        raise ValueError("`--job-device-map` must contain at least one `job:device` pair.")
    for entry in entries:
        if ":" not in entry:
            raise ValueError(f"Invalid job-device mapping `{entry}`. Expected `job:device`.")
        job_name, device = entry.split(":", 1)
        job_name = job_name.strip()
        device = device.strip()
        if not job_name or not device:
            raise ValueError(f"Invalid job-device mapping `{entry}`. Expected `job:device`.")
        normalized = normalize_device_spec(device)
        mapping[job_name] = normalized if normalize else device
    return mapping


def build_device_queues(
    selected_jobs: list[str],
    devices_arg: str,
    parallel: int,
    *,
    normalize: bool = True,
) -> list[tuple[str, list[str]]]:
    if parallel < 1:
        raise ValueError("`--parallel` must be greater than or equal to 1.")

    devices = parse_devices(devices_arg, normalize=normalize)
    slot_count = min(len(selected_jobs), parallel)
    if slot_count < 1:
        raise ValueError("No jobs are available for scheduling.")

    slot_queues: list[tuple[str, list[str]]] = [
        (devices[index % len(devices)], []) for index in range(slot_count)
    ]
    for index, job_name in enumerate(selected_jobs):
        slot_queues[index % slot_count][1].append(job_name)
    return slot_queues


def build_mapped_device_queues(
    selected_jobs: list[str],
    job_device_map: str,
    *,
    normalize: bool = True,
) -> list[tuple[str, list[str]]]:
    mapping = parse_job_device_map(job_device_map, normalize=normalize)
    missing_jobs = [job_name for job_name in selected_jobs if job_name not in mapping]
    extra_jobs = [job_name for job_name in mapping if job_name not in selected_jobs]
    if missing_jobs:
        raise ValueError(f"`--job-device-map` is missing selected jobs {missing_jobs}.")
    if extra_jobs:
        raise ValueError(f"`--job-device-map` contains jobs that were not selected: {extra_jobs}.")

    device_queues: dict[str, list[str]] = {}
    for job_name in selected_jobs:
        device = mapping[job_name]
        device_queues.setdefault(device, []).append(job_name)
    return list(device_queues.items())
