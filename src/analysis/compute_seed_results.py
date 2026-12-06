#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


AVG_RESULTS_FILE_NAME = "avg_results.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate per-seed avg_results.csv files for a train config tree.",
    )
    parser.add_argument(
        "--config-root",
        required=True,
        type=Path,
        help="Root directory containing train profile YAML files.",
    )
    parser.add_argument(
        "--result-root",
        required=True,
        type=Path,
        help="Root directory whose relative layout mirrors --config-root outputs.",
    )
    parser.add_argument(
        "--seeds",
        required=True,
        nargs="+",
        type=int,
        help="Seed values to aggregate, for example: 2026 2027 2028 2029 2030.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip missing seed result files instead of failing.",
    )
    return parser.parse_args()


def iter_config_paths(config_root: Path) -> list[Path]:
    if not config_root.is_dir():
        raise FileNotFoundError(f"config root does not exist: {config_root}")
    return sorted(
        p for p in [*config_root.rglob("*.yaml"), *config_root.rglob("*.yml")]
        if p.name != "extract.yaml" and "templates" not in p.relative_to(config_root).parts
    )


def config_relative_stem(config_path: Path, config_root: Path) -> Path:
    return config_path.relative_to(config_root).with_suffix("")


def seed_avg_results_path(result_root: Path, relative_stem: Path, seed: int) -> Path:
    return result_root / relative_stem / f"seed_{seed}" / AVG_RESULTS_FILE_NAME


def read_seed_rows(avg_results_path: Path, *, config_id: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(avg_results_path)
    if "sub" not in df.columns:
        raise ValueError(f"`sub` column is missing: {avg_results_path}")

    sub_values = df["sub"].astype(str)
    average_rows = df[sub_values == "Average"]
    if average_rows.empty:
        raise ValueError(f"`Average` row is missing: {avg_results_path}")

    subject_rows = df[sub_values != "Average"].copy()
    # Recompute legacy Average rows that were rounded before being saved.
    average_row = average_rows.tail(1).copy()
    metric_columns = [c for c in df if c != "sub" and not c.endswith(" epoch")]
    average_row[metric_columns] = subject_rows[metric_columns].apply(pd.to_numeric).mean().to_numpy()
    average_row.insert(0, "seed", seed)
    average_row.insert(0, "config", config_id)

    subject_rows.insert(0, "seed", seed)
    subject_rows.insert(0, "config", config_id)
    return average_row, subject_rows


def numeric_metric_columns(df: pd.DataFrame, id_columns: set[str]) -> list[str]:
    metric_columns = []
    for column in df.columns:
        if column in id_columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.notna().any():
            df[column] = numeric
            metric_columns.append(column)
    return metric_columns


def summarize_metrics(df: pd.DataFrame, *, group_columns: list[str], id_columns: set[str]) -> pd.DataFrame:
    summary_input = df.copy()
    metric_columns = numeric_metric_columns(summary_input, id_columns)
    if not metric_columns:
        return summary_input[group_columns].drop_duplicates().reset_index(drop=True)

    summary = summary_input.groupby(group_columns, sort=False)[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric} {stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def main() -> int:
    args = parse_args()
    config_root = args.config_root
    result_root = args.result_root
    seeds = list(dict.fromkeys(args.seeds))

    config_paths = iter_config_paths(config_root)
    if not config_paths:
        print(f"No YAML configs found under {config_root}", file=sys.stderr)
        return 1

    average_rows = []
    subject_rows = []
    missing_paths = []
    for config_path in config_paths:
        relative_stem = config_relative_stem(config_path, config_root)
        config_id = relative_stem.as_posix()
        for seed in seeds:
            avg_path = seed_avg_results_path(result_root, relative_stem, seed)
            if not avg_path.is_file():
                missing_paths.append(avg_path)
                if args.allow_missing:
                    continue
                continue
            average_row, current_subject_rows = read_seed_rows(avg_path, config_id=config_id, seed=seed)
            average_rows.append(average_row)
            subject_rows.append(current_subject_rows)

    if missing_paths:
        for path in missing_paths:
            print(f"missing seed result: {path}", file=sys.stderr)
        if not args.allow_missing:
            print(
                f"seed aggregation failed: missing {len(missing_paths)} result file(s)",
                file=sys.stderr,
            )
            return 1

    if not average_rows:
        print("No seed Average rows were found.", file=sys.stderr)
        return 1

    result_root.mkdir(parents=True, exist_ok=True)

    long_df = pd.concat(average_rows, ignore_index=True)
    subject_long_df = pd.concat(subject_rows, ignore_index=True) if subject_rows else pd.DataFrame()

    summary_df = summarize_metrics(
        long_df,
        group_columns=["config"],
        id_columns={"config", "seed", "sub"},
    )
    subject_summary_df = summarize_metrics(
        subject_long_df,
        group_columns=["config", "sub"],
        id_columns={"config", "seed", "sub"},
    ) if not subject_long_df.empty else pd.DataFrame(columns=["config", "sub"])

    long_path = result_root / "seed_results_long.csv"
    summary_path = result_root / "seed_summary.csv"
    subject_summary_path = result_root / "seed_subject_summary.csv"

    long_df.to_csv(long_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    subject_summary_df.to_csv(subject_summary_path, index=False)

    print(f"configs: {len(config_paths)}")
    print(f"seeds requested: {', '.join(str(seed) for seed in seeds)}")
    print(f"seed rows: {len(long_df)}")
    print(f"wrote: {long_path}")
    print(f"wrote: {summary_path}")
    print(f"wrote: {subject_summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
