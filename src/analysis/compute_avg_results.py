import os
import argparse

import pandas as pd
import yaml

from module.util import ResultTable

METADATA_FILE_NAME = "metadata.yaml"


def load_run_label(run_dir: str) -> str:
    run_label = os.path.basename(run_dir)
    metadata_path = os.path.join(run_dir, METADATA_FILE_NAME)
    if not os.path.isfile(metadata_path):
        return run_label

    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = yaml.safe_load(f) or {}

    eeg_input = ((metadata.get('input') or {}).get('eeg') or {})
    subject_groups = eeg_input.get('subjects') or {}
    test_subject_ids = subject_groups.get('test')
    if isinstance(test_subject_ids, int):
        return f"sub-{test_subject_ids:02d}"
    if isinstance(test_subject_ids, list) and test_subject_ids:
        return 'sub-' + '-'.join(f"{int(subject_id):02d}" for subject_id in test_subject_ids)

    runtime = metadata.get('runtime') or {}
    output_name = runtime.get('output_name')
    if isinstance(output_name, str) and output_name:
        return output_name

    return run_label



def main() -> None:
    # Get input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', default="", type=str)

    args = parser.parse_args()

    if not os.path.exists(args.result_dir):
        raise Exception("wrong dir")

    df_list = []
    expected_metric_columns = None
    for run in sorted(os.listdir(args.result_dir)):
        run_dir = os.path.join(args.result_dir, run)
        if not os.path.isdir(run_dir):
            continue

        file = os.path.join(run_dir, "result.csv")
        if not os.path.isfile(file):
            continue

        df = pd.read_csv(file)
        metric_columns = [col for col in df.columns]
        if expected_metric_columns is None:
            expected_metric_columns = metric_columns
        elif metric_columns != expected_metric_columns:
            raise ValueError(
                "Inconsistent `result.csv` columns detected across runs. "
                f"Expected {expected_metric_columns}, got {metric_columns} for `{run}`."
            )

        run_label = load_run_label(run_dir)

        df['sub'] = run_label
        cols = ['sub'] + [col for col in df.columns if col != 'sub']
        df = df[cols]
        df_list.append(df)

    if not df_list:
        raise ValueError(f"No run directories with `result.csv` were found under `{args.result_dir}`.")

    # Concatenate all DataFrames
    all_data = pd.concat(df_list, ignore_index=True)

    # Extract numeric columns (excluding `sub` and all epoch columns)
    epoch_cols = [col for col in all_data.columns if col != 'sub' and ResultTable.is_epoch_column(col)]
    numeric_cols = [col for col in all_data.columns if col not in ['sub', *epoch_cols]]

    # Keep numeric values for aggregation before formatting.
    for col in numeric_cols:
        all_data[col] = pd.to_numeric(all_data[col], errors='coerce')
    for col in epoch_cols:
        all_data[col] = pd.to_numeric(all_data[col], errors='coerce')

    # Calculate average values before formatting output.
    avg_values = all_data[numeric_cols].mean() if numeric_cols else {}
    avg_row = {col: avg_values[col] for col in numeric_cols}
    for col in epoch_cols:
        avg_row[col] = pd.NA
    avg_row['sub'] = 'Average'

    # Add average row
    all_data = pd.concat([all_data, pd.DataFrame([avg_row])], ignore_index=True)

    # Sort by sub (numeric), keep 'Average' at bottom
    def extract_sub_num(x):
        if x == "Average":
            return float('inf')
        digits = ''.join(filter(str.isdigit, x))
        if digits:
            return int(digits)
        return float('inf') - 1

    all_data = all_data.sort_values(by="sub", key=lambda col: col.map(extract_sub_num))

    # Preserve numeric precision for downstream seed aggregation.
    all_data.to_csv(os.path.join(args.result_dir, 'avg_results.csv'), index=False)

    print(ResultTable.format_dataframe(all_data))


if __name__ == '__main__':
    main()
