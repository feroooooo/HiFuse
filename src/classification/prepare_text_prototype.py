"""Build the class-name manifest for THINGS-EEG text-prototype classification.

Class names are derived from the `train_images/` (1654 classes) and `test_images/`
(200 classes) directory names: the numeric prefix and any trailing digit suffix are
removed and underscores become spaces. Every class uses the same prompt template,
so concepts that share a name after removing the suffix (for example `bat1` and
`bat2`) share one prompt and are only flagged in the `ambiguous` column. Within
each split, `class_index` follows the sorted directory order, i.e. the object axis
of the preprocessed EEG.
"""

import argparse
import collections
import csv
import os
import re

import numpy as np


RELEASE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_IMAGE_SET_DIR = os.path.join("data", "things_eeg", "image_set")
DEFAULT_EEG_DATA_DIR = os.path.join("data", "things_eeg", "preprocessed_eeg")
DEFAULT_OUTPUT_PATH = os.path.join("data", "things_eeg", "classification", "text_prototype", "text_prototype.csv")
DEFAULT_TEMPLATE = "a photo of a {object_name}"
SPLIT_DIRS = (("train", "train_images"), ("test", "test_images"))
MANIFEST_FIELDS = ("split", "class_index", "object_id", "object_name", "prompt", "ambiguous")
OBJECT_ID_PATTERN = re.compile(r"^(\d+)_(.+)$")
NAME_SUFFIX_PATTERN = re.compile(r"\d+$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--image-set-dir",
        default=DEFAULT_IMAGE_SET_DIR,
        help="THINGS-EEG image_set directory containing `train_images/` and `test_images/` "
        f"(relative paths resolve against the release root; default: {DEFAULT_IMAGE_SET_DIR}).",
    )
    parser.add_argument(
        "--eeg-data-dir",
        default=DEFAULT_EEG_DATA_DIR,
        help="Preprocessed EEG directory used to verify that the object counts match the manifest. "
        "Pass an empty string to skip the check.",
    )
    parser.add_argument(
        "--eeg-check-subject",
        type=int,
        default=1,
        help="Subject whose `train.npy`/`test.npy` shapes are checked against the manifest (default: 1).",
    )
    parser.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE,
        help=f"Prompt template containing `{{object_name}}` (default: `{DEFAULT_TEMPLATE}`).",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help=f"Manifest CSV path (default: {DEFAULT_OUTPUT_PATH}).")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing manifest.")
    return parser.parse_args()


def resolve_path(path):
    if path == "":
        return ""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(RELEASE_ROOT, path))


def relative_to_release(path):
    return os.path.relpath(path, RELEASE_ROOT).replace(os.sep, "/")



def object_name_from_id(object_id):
    match = OBJECT_ID_PATTERN.match(object_id)
    if match is None:
        raise ValueError(f"Unexpected class directory name `{object_id}`; expected `<index>_<object_name>`.")
    raw_name = match.group(2)
    return NAME_SUFFIX_PATTERN.sub("", raw_name).replace("_", " "), raw_name != NAME_SUFFIX_PATTERN.sub("", raw_name)


def collect_classes(image_set_dir, template):
    rows = []
    for split, dir_name in SPLIT_DIRS:
        split_dir = os.path.join(image_set_dir, dir_name)
        class_dirs = sorted(entry for entry in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, entry)))
        if not class_dirs:
            raise ValueError(f"No class directories found under {split_dir}.")
        for class_index, object_id in enumerate(class_dirs):
            if int(OBJECT_ID_PATTERN.match(object_id).group(1)) != class_index + 1:
                raise ValueError(f"Class directory `{object_id}` is out of order: expected index {class_index + 1:05d}.")
            object_name, has_suffix = object_name_from_id(object_id)
            if not object_name:
                raise ValueError(f"Class directory `{object_id}` yields an empty object name.")
            rows.append(
                {
                    "split": split,
                    "class_index": class_index,
                    "object_id": object_id,
                    "object_name": object_name,
                    "prompt": template.format(object_name=object_name),
                    "has_suffix": has_suffix,
                }
            )

    name_counts = collections.Counter(row["object_name"] for row in rows)
    for row in rows:
        row["ambiguous"] = int(name_counts[row["object_name"]] > 1)
        if row["ambiguous"] != int(row.pop("has_suffix")):
            raise ValueError(
                f"`{row['object_id']}`: a trailing digit suffix must appear exactly when the object name is shared."
            )
    return rows


def verify_against_eeg(eeg_data_dir, subject_id, rows):
    counts = collections.Counter(row["split"] for row in rows)
    checks = {}
    for split in counts:
        path = os.path.join(eeg_data_dir, f"sub-{subject_id:02d}", f"{split}.npy")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"EEG file not found for the manifest check: {path}")
        shape = tuple(int(dim) for dim in np.load(path, mmap_mode="r").shape)
        if shape[0] != counts[split]:
            raise ValueError(f"Manifest has {counts[split]} {split} classes but {relative_to_release(path)} has {shape[0]} objects.")
        checks[split] = {"path": relative_to_release(path), "shape": list(shape)}
    return checks


def write_manifest(rows, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if "{object_name}" not in args.template:
        raise ValueError("--template must contain `{object_name}`.")
    image_set_dir = resolve_path(args.image_set_dir)
    output_path = resolve_path(args.output)
    for _, dir_name in SPLIT_DIRS:
        if not os.path.isdir(os.path.join(image_set_dir, dir_name)):
            raise FileNotFoundError(f"Required image directory not found: {os.path.join(image_set_dir, dir_name)}")
    if os.path.exists(output_path) and not args.force:
        raise FileExistsError(f"Manifest already exists: {output_path}. Use --force to overwrite.")

    rows = collect_classes(image_set_dir, args.template)
    if args.eeg_data_dir:
        for split, check in verify_against_eeg(resolve_path(args.eeg_data_dir), args.eeg_check_subject, rows).items():
            print(f"EEG check passed: {check['path']} has shape {tuple(check['shape'])}.")

    write_manifest(rows, output_path)
    counts = collections.Counter(row["split"] for row in rows)
    ambiguous = collections.Counter(row["split"] for row in rows if row["ambiguous"])
    print(
        f"Wrote {len(rows)} classes ({counts['train']} train, {counts['test']} test) to {relative_to_release(output_path)}; "
        f"{sum(ambiguous.values())} share a name with another class ({ambiguous['train']} train, {ambiguous['test']} test)."
    )


if __name__ == "__main__":
    main()
