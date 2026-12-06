from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import Any

from omegaconf import OmegaConf

from module.profile_utils import (
    PROJECT_ROOT,
    SRC_ROOT,
    build_device_queues,
    build_mapped_device_queues,
    expand_env_placeholders,
    load_path_env_defaults,
    load_runtime_env_defaults,
    normalize_device_spec,
    parse_devices,
    parse_job_csv,
    resolve_project_root_relative_path,
)
from module.vision_backbone import resolve_model_cache_dir


DEFAULT_EXTRACT_ARGS = {
    "device": "cuda:0",
    "family": "clip",
    "backbone": "RN50",
    "pretrained": "auto",
    "repeat_times": 1,
    "batch_size": 1,
    "image_set_dir": None,
    "image_manifest": None,
    "output_dir": "./data/things_eeg/image_feature",
    "model_cache_dir": None,
    "aug_type": "None",
    "gaussian_blur_kernel_size": 15,
    "gaussian_blur_fluctuation_range": 0,
    "blur_kernel_size": 51,
    "system_g": 3.0,
    "curve_type": "exp",
    "num_images_per_object_train": None,
    "num_images_per_object_test": None,
    "feature_source": "final",
    "feature_layers": None,
    "feature_readout": "auto",
    "also_extract_final": False,
    "feature_candidate_name": None,
    "seed": None,
}

PROFILE_BLOCK_FIELD_NAMES = {
    "path": {"image_set_dir", "image_manifest", "output_root"},
    "model": {"family", "backbone", "pretrained"},
    "feature": {
        "feature_source",
        "feature_layers",
        "feature_readout",
        "also_extract_final",
        "feature_candidate_name",
    },
    "augmentation": {
        "aug_type",
        "repeat_times",
        "gaussian_blur_kernel_size",
        "gaussian_blur_fluctuation_range",
        "blur_kernel_size",
        "system_g",
        "curve_type",
    },
}
PROFILE_BLOCK_NAMES = tuple(PROFILE_BLOCK_FIELD_NAMES)
PATH_FIELD_NAMES = {"image_set_dir", "image_manifest", "output_root"}
TOP_LEVEL_PROFILE_KEYS = {"profile", "default_env", "path_env_key", "shared", "jobs", "groups"}
RUNTIME_DEFAULT_ENV_KEYS = ("GROUP", "DEVICES", "PARALLEL", "BATCH_SIZE", "SEED", "MODEL_CACHE_DIR")
PATH_DEFAULT_ENV_KEYS = ("IMAGE_SET_DIR", "IMAGE_FEATURE_ROOT")


def load_extract_runtime_env_defaults(path: str) -> dict[str, Any]:
    return load_runtime_env_defaults(path, RUNTIME_DEFAULT_ENV_KEYS)


def resolve_runtime_env_value(env_name: str, path: str) -> Any:
    env_value = os.environ.get(env_name)
    if env_value not in (None, ""):
        return env_value
    return load_extract_runtime_env_defaults(path).get(env_name)


def validate_profile_block_fields(section_name: str, block_name: str, block_fields: dict[str, Any]) -> None:
    if not isinstance(block_fields, dict):
        raise ValueError(f"`{section_name}.{block_name}` must be a mapping.")
    if "output_dir" in block_fields:
        raise ValueError(f"{section_name}.{block_name} uses `output_dir`; use `output_root` in extract configs.")

    runtime_only_fields = {"device", "batch_size", "seed", "model_cache_dir"} & set(block_fields)
    if runtime_only_fields:
        raise ValueError(
            f"{section_name}.{block_name} cannot define runtime-only fields {sorted(runtime_only_fields)}."
        )

    supported_fields = PROFILE_BLOCK_FIELD_NAMES[block_name]
    unknown_fields = sorted(set(block_fields) - supported_fields)
    if unknown_fields:
        raise ValueError(
            f"Unsupported fields in {section_name}.{block_name}: {unknown_fields}. "
            f"Supported fields: {sorted(supported_fields)}"
        )


def validate_profile_section(section_name: str, section: dict[str, Any]) -> None:
    unknown_blocks = sorted(set(section) - set(PROFILE_BLOCK_NAMES))
    if unknown_blocks:
        raise ValueError(
            f"Unsupported blocks in {section_name}: {unknown_blocks}. "
            f"Supported blocks: {sorted(PROFILE_BLOCK_NAMES)}"
        )
    for block_name, block_fields in section.items():
        validate_profile_block_fields(section_name, block_name, block_fields)


def merge_profile_sections(shared: dict[str, Any], job_fields: dict[str, Any]) -> dict[str, Any]:
    resolved = {}
    for block_name in PROFILE_BLOCK_NAMES:
        merged_block = {}
        shared_block = shared.get(block_name, {})
        job_block = job_fields.get(block_name, {})
        if shared_block:
            merged_block.update(shared_block)
        if job_block:
            merged_block.update(job_block)
        resolved.update(merged_block)
    return resolved


def load_extract_profile(config_path: str) -> dict[str, Any]:
    config_obj = OmegaConf.load(config_path)
    profile = OmegaConf.to_container(config_obj, resolve=False)
    if not isinstance(profile, dict):
        raise ValueError(f"Extract config must be a mapping: {config_path}")

    unknown_top_level_keys = sorted(set(profile) - TOP_LEVEL_PROFILE_KEYS)
    if unknown_top_level_keys:
        raise ValueError(
            f"Unsupported top-level keys in {config_path}: {unknown_top_level_keys}. "
            f"Supported keys: {sorted(TOP_LEVEL_PROFILE_KEYS)}"
        )

    default_env = profile.get("default_env")
    default_env_path = resolve_project_root_relative_path(
        config_path,
        default_env,
        "default_env",
        project_root=PROJECT_ROOT,
    )
    path_env_key = profile.get("path_env_key")
    if not isinstance(path_env_key, str) or not path_env_key.strip():
        raise ValueError(f"`path_env_key` must be a non-empty string in {config_path}.")

    shared = profile.get("shared", {})
    jobs = profile.get("jobs", {})
    groups = profile.get("groups", {})
    if not isinstance(shared, dict):
        raise ValueError(f"`shared` must be a mapping in {config_path}.")
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError(f"`jobs` must be a non-empty mapping in {config_path}.")
    if not isinstance(groups, dict):
        raise ValueError(f"`groups` must be a mapping in {config_path}.")

    validate_profile_section("shared", shared)
    for job_name, job_fields in jobs.items():
        if not isinstance(job_fields, dict):
            raise ValueError(f"`jobs.{job_name}` must be a mapping in {config_path}.")
        validate_profile_section(f"jobs.{job_name}", job_fields)

    for group_name, group_jobs in groups.items():
        if not isinstance(group_jobs, list) or not all(isinstance(job_name, str) for job_name in group_jobs):
            raise ValueError(f"`groups.{group_name}` must be a list of job names in {config_path}.")

    return {
        "path": config_path,
        "profile": profile.get("profile"),
        "default_env": default_env,
        "default_env_path": default_env_path,
        "path_env_key": path_env_key,
        "shared": shared,
        "jobs": jobs,
        "groups": groups,
        "path_env_defaults": load_path_env_defaults(default_env_path, path_env_key, PATH_DEFAULT_ENV_KEYS),
    }


def resolve_profile_job(profile: dict[str, Any], job_name: str) -> dict[str, Any]:
    jobs = profile["jobs"]
    if job_name not in jobs:
        raise ValueError(f"Unknown extract job `{job_name}` in {profile['path']}.")

    resolved = merge_profile_sections(profile["shared"], jobs[job_name])
    required_fields = [
        "output_root",
        "family",
        "backbone",
        "pretrained",
        "feature_source",
        "aug_type",
    ]
    missing_fields = [field for field in required_fields if field not in resolved]
    if missing_fields:
        raise ValueError(f"Extract job `{job_name}` in {profile['path']} is missing required fields {missing_fields}.")

    if ("image_set_dir" in resolved) == ("image_manifest" in resolved):
        raise ValueError(
            f"Extract job `{job_name}` in {profile['path']} must define exactly one of `image_set_dir` and `image_manifest`."
        )

    for field_name in PATH_FIELD_NAMES:
        if field_name in resolved and isinstance(resolved[field_name], str):
            resolved[field_name] = expand_env_placeholders(
                resolved[field_name],
                env_defaults=profile.get("path_env_defaults"),
                config_label="extract config",
                forbid_inline_fallback=True,
            )

    return resolved


def build_runtime_metadata(
    *,
    group: str | None = None,
    jobs: str | None = None,
    devices: str | None = None,
    parallel: int | None = None,
    job_device_map: str | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    runtime_metadata = {
        "group": group,
        "jobs": jobs,
        "devices": devices,
        "parallel": parallel,
        "job_device_map": job_device_map,
        "device": device,
        "batch_size": batch_size,
        "seed": seed,
    }
    return {key: value for key, value in runtime_metadata.items() if value is not None}


def update_runtime_seed(args, seed: int) -> None:
    args.seed = seed
    runtime_metadata = dict(getattr(args, "runtime_metadata", {}))
    runtime_metadata["seed"] = seed
    args.runtime_metadata = runtime_metadata


def resolve_selected_jobs(profile: dict[str, Any], jobs_arg: str | None, group_arg: str | None) -> list[str]:
    if jobs_arg and group_arg:
        raise ValueError("`--jobs` and `--group` are mutually exclusive.")

    if jobs_arg:
        selected_jobs = parse_job_csv(jobs_arg)
    else:
        if not group_arg:
            raise ValueError("`--group` must be provided when `--jobs` is omitted.")
        groups = profile["groups"]
        if group_arg == "all" and "all" not in groups:
            selected_jobs = list(profile["jobs"].keys())
        else:
            if group_arg not in groups:
                raise ValueError(f"Unknown extract group `{group_arg}` in {profile['path']}.")
            selected_jobs = list(groups[group_arg])

    missing_jobs = [job_name for job_name in selected_jobs if job_name not in profile["jobs"]]
    if missing_jobs:
        raise ValueError(f"Extract config references unknown jobs: {missing_jobs}")

    return list(dict.fromkeys(selected_jobs))


def build_extract_args(
    profile: dict[str, Any],
    job_name: str,
    device_spec: str,
    batch_size: int,
    seed: int | None = None,
    runtime_metadata: dict[str, Any] | None = None,
) -> argparse.Namespace:
    config_path = profile["path"]
    job_config = resolve_profile_job(profile, job_name)

    args_dict = dict(DEFAULT_EXTRACT_ARGS)
    for key, value in job_config.items():
        if key == "output_root":
            args_dict["output_dir"] = value
        else:
            args_dict[key] = value

    args_dict["device"] = normalize_device_spec(device_spec)
    args_dict["batch_size"] = batch_size
    args_dict["seed"] = seed
    args_dict["model_cache_dir"] = resolve_model_cache_dir(
        resolve_runtime_env_value("MODEL_CACHE_DIR", profile["default_env_path"])
    )
    args = argparse.Namespace(**args_dict)
    args.source_config_path = config_path
    args.source_job_name = job_name
    args.source_default_env_path = profile["default_env_path"]
    args.source_path_env_key = profile["path_env_key"]
    args.runtime_metadata = runtime_metadata or {}
    return args


def build_config_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str, help="extract profile yaml path")
    parser.add_argument("--job", type=str, default=None, help="single job name to execute")
    parser.add_argument("--group", type=str, default=None, help="job group name to execute")
    parser.add_argument("--jobs", type=str, default=None, help="comma-separated job names to execute")
    parser.add_argument("--device", type=str, default=None, help="single device for `--job`, e.g. `0` or `cpu`")
    parser.add_argument("--devices", type=str, default=None, help="comma-separated devices for automatic scheduling")
    parser.add_argument("--parallel", type=int, default=None, help="max number of concurrent jobs in automatic mode")
    parser.add_argument("--job-device-map", dest="job_device_map", type=str, default=None, help="explicit `job:device` mappings")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None, help="runtime batch size")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible image extraction")
    parser.add_argument("--runtime-group", dest="runtime_group", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--runtime-jobs", dest="runtime_jobs", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--runtime-devices", dest="runtime_devices", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--runtime-parallel", dest="runtime_parallel", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--runtime-job-device-map", dest="runtime_job_device_map", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def launch_job_process(
    script_path: str,
    config_path: str,
    job_name: str,
    device_spec: str,
    batch_size: int,
    seed: int | None = None,
    runtime_metadata: dict[str, Any] | None = None,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        script_path,
        "--config",
        config_path,
        "--job",
        job_name,
        "--device",
        device_spec,
        "--batch-size",
        str(batch_size),
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    runtime_metadata = runtime_metadata or {}
    if "group" in runtime_metadata:
        cmd.extend(["--runtime-group", str(runtime_metadata["group"])])
    if "jobs" in runtime_metadata:
        cmd.extend(["--runtime-jobs", str(runtime_metadata["jobs"])])
    if "devices" in runtime_metadata:
        cmd.extend(["--runtime-devices", str(runtime_metadata["devices"])])
    if "parallel" in runtime_metadata:
        cmd.extend(["--runtime-parallel", str(runtime_metadata["parallel"])])
    if "job_device_map" in runtime_metadata:
        cmd.extend(["--runtime-job-device-map", str(runtime_metadata["job_device_map"])])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}:{existing_py}" if existing_py else SRC_ROOT
    return subprocess.Popen(cmd, cwd=os.getcwd(), env=env)


def run_extract_scheduler(
    args,
    profile: dict[str, Any],
    runtime_defaults: dict[str, Any],
    *,
    script_path: str,
    run_extraction_fn,
) -> int:
    config_path = profile["path"]
    effective_group = args.group if args.jobs is None else None
    if effective_group is None and args.jobs is None:
        effective_group = str(runtime_defaults["GROUP"])

    selected_jobs = resolve_selected_jobs(profile, args.jobs, effective_group)

    if len(selected_jobs) == 1:
        if args.job_device_map:
            device_queues = build_mapped_device_queues(selected_jobs, args.job_device_map, normalize=False)
            device_spec = device_queues[0][0]
        else:
            device_spec = parse_devices(args.devices, normalize=False)[0]
        runtime_metadata = build_runtime_metadata(
            group=effective_group,
            jobs=args.jobs,
            devices=None if args.job_device_map else args.devices,
            parallel=None if args.job_device_map else args.parallel,
            job_device_map=args.job_device_map,
            device=normalize_device_spec(device_spec),
            batch_size=args.batch_size,
            seed=args.seed,
        )
        return run_extraction_fn(
            build_extract_args(
                profile,
                selected_jobs[0],
                device_spec,
                args.batch_size,
                seed=args.seed,
                runtime_metadata=runtime_metadata,
            )
        )

    if args.job_device_map:
        device_queues = build_mapped_device_queues(selected_jobs, args.job_device_map, normalize=False)
    else:
        device_queues = build_device_queues(selected_jobs, args.devices, args.parallel, normalize=False)

    print(f"Config: {config_path}")
    print(f"Selected jobs: {', '.join(selected_jobs)}")
    print("Execution queues:")
    for device, queued_jobs in device_queues:
        print(f"  {device}: {', '.join(queued_jobs)}")

    pending = [(device, list(queued_jobs)) for device, queued_jobs in device_queues]
    running: dict[int, tuple[str, str, subprocess.Popen]] = {}
    overall_return_code = 0

    while any(queued_jobs for _, queued_jobs in pending) or running:
        for slot, (device, queued_jobs) in enumerate(pending):
            if slot in running or not queued_jobs:
                continue
            job_name = queued_jobs.pop(0)
            print(f"[launch] job={job_name} device={device}")
            runtime_metadata = build_runtime_metadata(
                group=effective_group,
                jobs=args.jobs,
                devices=None if args.job_device_map else args.devices,
                parallel=None if args.job_device_map else args.parallel,
                job_device_map=args.job_device_map,
                device=normalize_device_spec(device),
                batch_size=args.batch_size,
                seed=args.seed,
            )
            running[slot] = (
                job_name,
                device,
                launch_job_process(
                    script_path=script_path,
                    config_path=config_path,
                    job_name=job_name,
                    device_spec=device,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    runtime_metadata=runtime_metadata,
                ),
            )

        completed_slot = None
        completed_device = None
        completed_job = None
        completed_return_code = None
        while completed_slot is None:
            for slot, (job_name, device, process) in list(running.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                completed_slot = slot
                completed_device = device
                completed_job = job_name
                completed_return_code = return_code
                break
            if completed_slot is None:
                time.sleep(0.2)

        assert completed_slot is not None and completed_job is not None and completed_return_code is not None
        del running[completed_slot]
        if completed_return_code != 0:
            if overall_return_code == 0:
                overall_return_code = completed_return_code
            print(
                f"[failed] job={completed_job} device={completed_device} exit_code={completed_return_code}",
                file=sys.stderr,
            )
            continue

        print(f"[done] job={completed_job} device={completed_device}")

    return overall_return_code
