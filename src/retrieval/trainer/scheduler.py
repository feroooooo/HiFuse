from __future__ import annotations

from datetime import datetime
import os
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

from module.profile_utils import (
    PROJECT_ROOT,
    SRC_ROOT,
    build_device_queues,
    build_mapped_device_queues,
    load_yaml,
    normalize_device_spec,
)
from retrieval.train_config import (
    apply_profile_seed_override,
    build_profile_parser,
    load_train_profile,
    resolve_extra_checkpoints,
    resolve_profile_job,
    resolve_selected_jobs,
)

from .metadata import (
    METADATA_FILE_NAME,
    RESULT_FILE_NAME,
    build_training_match_spec,
    extract_training_match_spec,
)
from .runner import run_training


ARCHIVE_ROOT_DIR_NAME = "_archived"
DEFAULT_TRAIN_SCRIPT = os.path.join(SRC_ROOT, "retrieval", "train.py")


def format_command(cmd) -> str:
    return shlex.join(str(part) for part in cmd)


def is_candidate_run_dir(run_dir_name: str, output_name: str | None) -> bool:
    if not isinstance(run_dir_name, str) or run_dir_name.startswith("_"):
        return False
    timestamp_len = len("YYYYMMDD-HHMMSS")
    if len(run_dir_name) < timestamp_len:
        return False
    timestamp = run_dir_name[:timestamp_len]
    if not (
        len(timestamp) == timestamp_len
        and timestamp[:8].isdigit()
        and timestamp[8] == "-"
        and timestamp[9:].isdigit()
    ):
        return False
    suffix = run_dir_name[timestamp_len:]
    if output_name in (None, ""):
        return suffix == ""
    return suffix == f"-{output_name}"


def collect_run_records(output_dir: str, output_name: str | None) -> list[dict[str, Any]]:
    if not os.path.isdir(output_dir):
        return []

    records = []
    for run_dir_name in sorted(os.listdir(output_dir)):
        if not is_candidate_run_dir(run_dir_name, output_name):
            continue

        run_path = os.path.join(output_dir, run_dir_name)
        if not os.path.isdir(run_path):
            continue

        metadata_path = os.path.join(run_path, METADATA_FILE_NAME)
        result_path = os.path.join(run_path, RESULT_FILE_NAME)
        record: dict[str, Any] = {
            "run_dir_name": run_dir_name,
            "run_path": run_path,
            "metadata_path": metadata_path,
            "has_result": os.path.isfile(result_path),
            "match_spec": None,
            "metadata_error": None,
        }
        if not os.path.isfile(metadata_path):
            record["metadata_error"] = f"missing {METADATA_FILE_NAME}"
            records.append(record)
            continue

        try:
            metadata = load_yaml(metadata_path)
        except Exception as exc:
            record["metadata_error"] = str(exc)
            records.append(record)
            continue

        if not isinstance(metadata, dict):
            record["metadata_error"] = f"{METADATA_FILE_NAME} must contain a mapping"
            records.append(record)
            continue

        metadata_output_name = metadata.get("runtime", {}).get("output_name")
        if metadata_output_name != output_name:
            record["metadata_error"] = f"runtime.output_name={metadata_output_name!r} does not match {output_name!r}"
            records.append(record)
            continue

        try:
            record["match_spec"] = extract_training_match_spec(metadata)
        except Exception as exc:
            record["metadata_error"] = str(exc)
        records.append(record)

    return records


def sort_run_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(records, key=lambda record: record["run_dir_name"])


def plan_job_history(job_name: str, resolved_job) -> dict[str, Any]:
    cfg = resolved_job.job_config
    _, resolved_extra_checkpoints = resolve_extra_checkpoints(cfg.extra_checkpoints, cfg.val_mode)
    expected_match_spec = build_training_match_spec(
        cfg=cfg,
        resolved_extra_checkpoints=resolved_extra_checkpoints,
    )

    incomplete_records = []
    completed_records = []
    for record in collect_run_records(resolved_job.output_dir, cfg.output_name):
        if record["has_result"]:
            completed_records.append(record)
        else:
            incomplete_records.append(record)

    incomplete_records = sort_run_records(incomplete_records)
    if incomplete_records:
        return {
            "job_name": job_name,
            "decision": "skip_incomplete",
            "skip_record": None,
            "skipped_records": incomplete_records,
            "actions": [],
        }

    completed_matched_records = []
    mismatched_records = []
    for record in completed_records:
        if record["match_spec"] == expected_match_spec:
            completed_matched_records.append(record)
        else:
            mismatched_records.append(record)

    completed_matched_records = sort_run_records(completed_matched_records)
    mismatched_records = sort_run_records(mismatched_records)

    actions = [
        {
            "type": "archive-mismatch",
            "category": "mismatch",
            "record": record,
        }
        for record in mismatched_records
    ]

    latest_completed_match = None
    if completed_matched_records:
        latest_completed_match = completed_matched_records[-1]
        for record in completed_matched_records[:-1]:
            actions.append(
                {
                    "type": "archive-older-match",
                    "category": "older_match",
                    "record": record,
                }
            )

    decision = "skip" if latest_completed_match is not None else "launch"
    return {
        "job_name": job_name,
        "decision": decision,
        "skip_record": latest_completed_match,
        "skipped_records": incomplete_records,
        "actions": actions,
    }


def build_archive_destination(
    output_dir: str,
    job_name: str,
    category: str,
    run_dir_name: str,
    *,
    create_parent: bool,
) -> str:
    archive_root = os.path.join(output_dir, ARCHIVE_ROOT_DIR_NAME, job_name, category)
    if create_parent:
        os.makedirs(archive_root, exist_ok=True)
    archive_base_name = f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}__{run_dir_name}"
    archive_path = os.path.join(archive_root, archive_base_name)
    suffix = 1
    while os.path.exists(archive_path):
        archive_path = os.path.join(archive_root, f"{archive_base_name}__{suffix}")
        suffix += 1
    return archive_path


def maybe_archive_history_action(job_name: str, resolved_job, action: dict[str, Any], *, dry_run: bool) -> None:
    record = action["record"]
    destination_path = build_archive_destination(
        resolved_job.output_dir,
        job_name,
        action["category"],
        record["run_dir_name"],
        create_parent=not dry_run,
    )
    tag = action["type"] if not dry_run else f"{action['type']}-dry-run"
    message = f"[{tag}] job={job_name} from={record['run_path']} to={destination_path}"
    if record["metadata_error"] is not None:
        message += f" reason={record['metadata_error']}"
    print(message)
    if not dry_run:
        shutil.move(record["run_path"], destination_path)


def build_profile_child_env(*, profile, job_name: str, selection_mode: str, selection_value: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}:{existing_py}" if existing_py else SRC_ROOT
    env["TRAIN_PROFILE_CONFIG"] = profile["path"]
    env["TRAIN_PROFILE_NAME"] = profile["profile"]
    env["TRAIN_PROFILE_JOB"] = job_name
    env["TRAIN_PROFILE_SELECTION_MODE"] = selection_mode
    env["TRAIN_PROFILE_SELECTION_VALUE"] = selection_value
    return env


def build_child_command(
    *,
    script_path: str,
    config_path: str,
    job_name: str,
    device: str | None,
    seed: int | None,
    profile_child: bool = True,
) -> list[str]:
    cmd = [sys.executable, script_path, "--config", config_path, "--job", job_name]
    if profile_child:
        cmd.append("--profile-child")
    if device is not None:
        cmd.extend(["--device", device])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    return cmd


def launch_training_process(*, script_path: str, config_path: str, job_name: str, device: str | None, seed: int | None, env):
    cmd = build_child_command(
        script_path=script_path,
        config_path=config_path,
        job_name=job_name,
        device=device,
        seed=seed,
        profile_child=True,
    )
    process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env)
    return cmd, process


def terminate_running_processes(running_processes) -> None:
    for _, _, process in running_processes.values():
        if process.poll() is None:
            process.terminate()
    for _, _, process in running_processes.values():
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_aggregation(output_dir: str, *, job_name: str, dry_run: bool = False) -> int:
    cmd = [sys.executable, "-m", "analysis.compute_avg_results", "--result_dir", output_dir]
    tag = "aggregate-dry-run" if dry_run else "aggregate"
    print(f"[{tag}] job={job_name} {format_command(cmd)}")
    if dry_run:
        return 0
    agg_env = os.environ.copy()
    existing_py = agg_env.get("PYTHONPATH", "")
    agg_env["PYTHONPATH"] = f"{SRC_ROOT}:{existing_py}" if existing_py else SRC_ROOT
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, env=agg_env)
    return completed.returncode


def print_skipped_incomplete_records(job_name: str, records: list[dict[str, Any]], *, dry_run: bool) -> None:
    for record in records:
        skip_incomplete_tag = (
            "skip-incomplete-match" if record.get("match_spec") is not None else "skip-incomplete-run"
        )
        if dry_run:
            skip_incomplete_tag = f"{skip_incomplete_tag}-dry-run"
        message = (
            f"[{skip_incomplete_tag}] job={job_name} "
            f"run={record['run_path']} reason=missing {RESULT_FILE_NAME}"
        )
        if record.get("metadata_error") is not None:
            message += f" metadata={record['metadata_error']}"
        print(message)


def print_skipped_incomplete_jobs(job_names: list[str]) -> None:
    if job_names:
        print(f"Skipped jobs with incomplete runs: {', '.join(job_names)}")


def handle_history_plan(job_name: str, resolved_job, history_plan: dict[str, Any], *, dry_run: bool) -> int:
    for action in history_plan["actions"]:
        maybe_archive_history_action(job_name, resolved_job, action, dry_run=dry_run)
    print_skipped_incomplete_records(job_name, history_plan.get("skipped_records", []), dry_run=dry_run)
    if history_plan["decision"] == "skip_incomplete":
        return 0
    if history_plan["decision"] == "skip":
        skip_record = history_plan["skip_record"]
        skip_tag = "skip-completed" if not dry_run else "skip-completed-dry-run"
        print(f"[{skip_tag}] job={job_name} run={skip_record['run_path']}")
        return run_aggregation(resolved_job.output_dir, job_name=job_name, dry_run=dry_run)
    if dry_run:
        return run_aggregation(resolved_job.output_dir, job_name=job_name, dry_run=True)
    return 0


def run_profile_child_mode(args, parser) -> int:
    if args.jobs is not None or args.group is not None:
        parser.error("`--profile-child` requires exactly one `--job`.")
    if args.devices is not None or args.parallel is not None or args.job_device_map is not None:
        parser.error("`--profile-child` does not support scheduling options.")
    if args.dry_run or args.fail_fast:
        parser.error("`--profile-child` does not support execution-control flags.")

    try:
        profile = load_train_profile(args.config)
        apply_profile_seed_override(profile, args.seed)
        selected_jobs, _ = resolve_selected_jobs(profile, args)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if len(selected_jobs) != 1:
        parser.error("`--profile-child` requires exactly one selected job.")

    try:
        resolved_job = resolve_profile_job(
            profile,
            selected_jobs[0],
            device_override=args.device,
            validate_feature_files=True,
        )
    except ValueError as exc:
        parser.error(str(exc))

    return run_training(resolved_job.job_config)


def run_profile_mode(argv=None, *, script_path: str = DEFAULT_TRAIN_SCRIPT) -> int:
    parser = build_profile_parser()
    args = parser.parse_args(argv)
    args.config = os.path.abspath(args.config)

    if args.profile_child:
        return run_profile_child_mode(args, parser)

    if args.job_device_map and (args.device is not None or args.devices is not None or args.parallel is not None):
        parser.error("`--job-device-map` cannot be combined with `--device`, `--devices`, or `--parallel`.")
    if args.job is not None and (args.devices is not None or args.parallel is not None or args.job_device_map is not None):
        parser.error("`--job` cannot be combined with `--devices`, `--parallel`, or `--job-device-map`.")
    if args.parallel is not None and args.parallel < 1:
        parser.error("`--parallel` must be greater than or equal to 1.")

    try:
        profile = load_train_profile(args.config)
        apply_profile_seed_override(profile, args.seed)
        selected_jobs, selection_mode = resolve_selected_jobs(profile, args)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if args.job is not None:
        selection_value = args.job
    elif args.jobs is not None:
        selection_value = args.jobs
    elif args.group is not None:
        selection_value = args.group
    else:
        selection_value = str(profile["runtime_env_defaults"]["GROUP"])

    resolved_jobs = {}
    for job_name in selected_jobs:
        try:
            resolved_jobs[job_name] = resolve_profile_job(profile, job_name)
        except ValueError as exc:
            parser.error(str(exc))

    if args.job_device_map:
        try:
            device_queues = build_mapped_device_queues(selected_jobs, args.job_device_map)
        except ValueError as exc:
            parser.error(str(exc))
    elif selection_mode == "job":
        default_device = resolved_jobs[selected_jobs[0]].config_device
        if default_device is None:
            default_devices = str(profile["runtime_env_defaults"]["DEVICES"])
            try:
                default_device = normalize_device_spec(default_devices.split(",")[0].strip())
            except ValueError as exc:
                parser.error(str(exc))
        target_device = default_device if args.device is None else args.device
        try:
            normalized_device = normalize_device_spec(target_device)
        except ValueError as exc:
            parser.error(str(exc))
        device_queues = [(normalized_device, list(selected_jobs))]
    else:
        effective_devices = args.device if args.device is not None else args.devices
        if effective_devices is None:
            effective_devices = str(profile["runtime_env_defaults"]["DEVICES"])
        effective_parallel = args.parallel
        if effective_parallel is None:
            effective_parallel = int(profile["runtime_env_defaults"]["PARALLEL"])
        try:
            device_queues = build_device_queues(selected_jobs, effective_devices, effective_parallel)
        except ValueError as exc:
            parser.error(str(exc))

    queued_resolved_jobs = {}
    for device, queued_jobs in device_queues:
        for job_name in queued_jobs:
            try:
                queued_resolved_jobs[job_name] = resolve_profile_job(
                    profile,
                    job_name,
                    device_override=device,
                    validate_feature_files=True,
                )
            except ValueError as exc:
                parser.error(str(exc))

    history_plans = {
        job_name: plan_job_history(job_name, queued_resolved_jobs[job_name])
        for job_name in selected_jobs
    }
    launch_device_queues = []
    for device, queued_jobs in device_queues:
        launch_jobs = [job_name for job_name in queued_jobs if history_plans[job_name]["decision"] == "launch"]
        if launch_jobs:
            launch_device_queues.append((device, launch_jobs))

    print(f"Profile: {profile['profile']}")
    print(f"Config: {profile['path']}")
    print(f"Selected jobs: {', '.join(selected_jobs)}")
    print("Aggregation: recompute avg_results.csv after each successful or reused job")
    print("Execution queues:")
    if launch_device_queues:
        for device, queued_jobs in launch_device_queues:
            print(f"  {device}: {', '.join(queued_jobs)}")
    else:
        print("  <none>")

    overall_return_code = 0
    for job_name in selected_jobs:
        resolved_cmd = build_child_command(
            script_path=script_path,
            config_path=profile["path"],
            job_name=job_name,
            device=queued_resolved_jobs[job_name].job_config.device,
            seed=args.seed,
            profile_child=False,
        )
        print(f"[resolved] job={job_name} {format_command(resolved_cmd)}")
        try:
            history_return_code = handle_history_plan(
                job_name,
                queued_resolved_jobs[job_name],
                history_plans[job_name],
                dry_run=args.dry_run,
            )
        except Exception as exc:
            print(f"[history-action-failed] job={job_name} error={exc}", file=sys.stderr)
            return 1
        if history_return_code != 0 and overall_return_code == 0:
            print(f"[aggregate-failed] job={job_name} exit_code={history_return_code}", file=sys.stderr)
            overall_return_code = history_return_code

    skipped_incomplete_jobs = [
        job_name for job_name in selected_jobs if history_plans[job_name]["decision"] == "skip_incomplete"
    ]

    if args.dry_run:
        print_skipped_incomplete_jobs(skipped_incomplete_jobs)
        return overall_return_code

    pending = [(device, list(queued_jobs)) for device, queued_jobs in launch_device_queues]
    running = {}
    fail_fast_triggered = False

    while any(queued_jobs for _, queued_jobs in pending) or running:
        for slot, (device, queued_jobs) in enumerate(pending):
            if slot in running or not queued_jobs or fail_fast_triggered:
                continue
            job_name = queued_jobs.pop(0)
            env = build_profile_child_env(
                profile=profile,
                job_name=job_name,
                selection_mode=selection_mode,
                selection_value=selection_value,
            )
            _, process = launch_training_process(
                script_path=script_path,
                config_path=profile["path"],
                job_name=job_name,
                device=queued_resolved_jobs[job_name].job_config.device,
                seed=args.seed,
                env=env,
            )
            print(f"[launch] job={job_name} device={device}")
            running[slot] = (job_name, device, process)

        completed_slot = None
        completed_device = None
        completed_job_name = None
        completed_return_code = None
        while completed_slot is None and running:
            for slot, (job_name, device, process) in list(running.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                completed_slot = slot
                completed_device = device
                completed_job_name = job_name
                completed_return_code = return_code
                break
            if completed_slot is None:
                time.sleep(0.2)

        if completed_slot is None:
            break

        del running[completed_slot]
        if completed_return_code != 0:
            if overall_return_code == 0:
                overall_return_code = completed_return_code
            print(
                f"[failed] job={completed_job_name} device={completed_device} exit_code={completed_return_code}",
                file=sys.stderr,
            )
            if args.fail_fast:
                fail_fast_triggered = True
                terminate_running_processes(running)
                running.clear()
                break
            continue

        print(f"[done] job={completed_job_name} device={completed_device}")
        aggregate_return_code = run_aggregation(
            queued_resolved_jobs[completed_job_name].output_dir,
            job_name=completed_job_name,
        )
        if aggregate_return_code != 0:
            print(
                f"[aggregate-failed] job={completed_job_name} exit_code={aggregate_return_code}",
                file=sys.stderr,
            )
            if overall_return_code == 0:
                overall_return_code = aggregate_return_code

    print_skipped_incomplete_jobs(skipped_incomplete_jobs)
    return overall_return_code
