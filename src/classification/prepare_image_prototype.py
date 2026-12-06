"""Build the reference-image manifest for THINGS-EEG image-prototype classification.

For each of the 200 official test objects, all THINGS images of that object are
collected from `object_images/`, the EEG test stimulus (and any byte-identical
duplicate of it) is removed, and the remaining images are listed in a CSV whose
class order follows the sorted `test_images/` directories, i.e. the object axis of
the preprocessed test EEG. This mirrors NICE's `get_center_images.py`, which copies
the full object folder and deletes the test stimulus, without random sampling or
per-class truncation.
"""

import argparse
import csv
import os
import re

import numpy as np


RELEASE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_IMAGE_SET_DIR = os.path.join("data", "things_eeg", "image_set")
DEFAULT_EEG_DATA_DIR = os.path.join("data", "things_eeg", "preprocessed_eeg")
DEFAULT_OUTPUT_PATH = os.path.join(
    "data", "things_eeg", "classification", "image_prototype", "image_prototype.csv"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
MANIFEST_FIELDS = (
    "class_index",
    "object_id",
    "object_name",
    "image_index",
    "image_path",
    "class_image_count",
)
TEST_OBJECT_ID_PATTERN = re.compile(r"^(\d+)_(.+)$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--image-set-dir",
        default=DEFAULT_IMAGE_SET_DIR,
        help="THINGS-EEG image_set directory containing `object_images/` and `test_images/` "
        f"(relative paths resolve against the release root; default: {DEFAULT_IMAGE_SET_DIR}).",
    )
    parser.add_argument(
        "--eeg-data-dir",
        default=DEFAULT_EEG_DATA_DIR,
        help="Preprocessed EEG directory used to verify that the test object count matches the manifest. "
        "Pass an empty string to skip the check.",
    )
    parser.add_argument(
        "--eeg-check-subject",
        type=int,
        default=1,
        help="Subject whose `test.npy` shape is checked against the manifest (default: 1).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help=f"Manifest CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing manifest.")
    return parser.parse_args()


def resolve_path(path):
    if path == "":
        return ""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(RELEASE_ROOT, path))



def list_image_files(directory):
    return sorted(
        entry
        for entry in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, entry))
        and os.path.splitext(entry)[1].lower() in IMAGE_EXTENSIONS
    )


def relative_to_release(path):
    return os.path.relpath(path, RELEASE_ROOT).replace(os.sep, "/")


def collect_test_classes(test_image_dir):
    class_dirs = sorted(
        entry for entry in os.listdir(test_image_dir) if os.path.isdir(os.path.join(test_image_dir, entry))
    )
    if not class_dirs:
        raise ValueError(f"No class directories found under {test_image_dir}.")

    classes = []
    for class_index, object_id in enumerate(class_dirs):
        match = TEST_OBJECT_ID_PATTERN.match(object_id)
        if match is None:
            raise ValueError(f"Unexpected test class directory name `{object_id}`; expected `<index>_<object_name>`.")
        if int(match.group(1)) != class_index + 1:
            raise ValueError(
                f"Test class directory `{object_id}` is out of order: expected index {class_index + 1:05d}."
            )
        stimulus_dir = os.path.join(test_image_dir, object_id)
        stimulus_files = list_image_files(stimulus_dir)
        if len(stimulus_files) != 1:
            raise ValueError(
                f"Test class `{object_id}` must contain exactly one stimulus image, found {len(stimulus_files)}."
            )
        stimulus_path = os.path.join(stimulus_dir, stimulus_files[0])
        classes.append(
            {
                "class_index": class_index,
                "object_id": object_id,
                "object_name": match.group(2),
                "stimulus_path": stimulus_path,
            }
        )
    return classes


def collect_reference_images(classes, object_image_dir):
    rows = []
    excluded = []
    missing_classes = []
    stimulus_not_found = []
    for entry in classes:
        class_dir = os.path.join(object_image_dir, entry["object_name"])
        if not os.path.isdir(class_dir):
            missing_classes.append(entry["object_id"])
            continue

        stimulus_basename = os.path.basename(entry["stimulus_path"])
        class_rows = []
        stimulus_matched = False
        for filename in list_image_files(class_dir):
            image_path = os.path.join(class_dir, filename)
            if filename == stimulus_basename:
                stimulus_matched = True
                excluded.append(
                    {"object_id": entry["object_id"], "image_path": relative_to_release(image_path), "reason": "stimulus"}
                )
                continue
            class_rows.append(
                {
                    "class_index": entry["class_index"],
                    "object_id": entry["object_id"],
                    "object_name": entry["object_name"],
                    "image_index": len(class_rows),
                    "image_path": relative_to_release(image_path),
                }
            )

        if not stimulus_matched:
            stimulus_not_found.append(entry["object_id"])
        if not class_rows:
            missing_classes.append(entry["object_id"])
            continue
        for row in class_rows:
            row["class_image_count"] = len(class_rows)
        entry["class_image_count"] = len(class_rows)
        rows.extend(class_rows)

    if missing_classes:
        raise ValueError(
            f"{len(missing_classes)} test classes have no reference images under {object_image_dir}: "
            f"{missing_classes}. Add reference images before building the manifest; test classes are not dropped silently."
        )
    if stimulus_not_found:
        raise ValueError(
            f"The EEG stimulus image was not found in `object_images/` for {len(stimulus_not_found)} classes: "
            f"{stimulus_not_found}. Check that `object_images/` is the full THINGS image set."
        )
    return rows, excluded


def verify_against_eeg(eeg_data_dir, subject_id, num_classes):
    test_path = os.path.join(eeg_data_dir, f"sub-{subject_id:02d}", "test.npy")
    if not os.path.isfile(test_path):
        raise FileNotFoundError(f"EEG test file not found for the manifest check: {test_path}")
    eeg_shape = tuple(int(dim) for dim in np.load(test_path, mmap_mode="r").shape)
    if eeg_shape[0] != num_classes:
        raise ValueError(
            f"Manifest has {num_classes} classes but {relative_to_release(test_path)} has {eeg_shape[0]} objects."
        )
    return {"path": relative_to_release(test_path), "shape": list(eeg_shape)}


def write_manifest(rows, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    image_set_dir = resolve_path(args.image_set_dir)
    object_image_dir = os.path.join(image_set_dir, "object_images")
    test_image_dir = os.path.join(image_set_dir, "test_images")
    output_path = resolve_path(args.output)

    for directory in (object_image_dir, test_image_dir):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Required image directory not found: {directory}")
    if os.path.exists(output_path) and not args.force:
        raise FileExistsError(f"Manifest already exists: {output_path}. Use --force to overwrite.")

    classes = collect_test_classes(test_image_dir)
    print(f"Found {len(classes)} test classes under {relative_to_release(test_image_dir)}.")
    rows, excluded = collect_reference_images(classes, object_image_dir)

    eeg_check = None
    if args.eeg_data_dir:
        eeg_check = verify_against_eeg(resolve_path(args.eeg_data_dir), args.eeg_check_subject, len(classes))
        print(f"EEG check passed: {eeg_check['path']} has shape {tuple(eeg_check['shape'])}.")

    write_manifest(rows, output_path)
    counts = [entry["class_image_count"] for entry in classes]
    num_duplicates = sum(1 for item in excluded if item["reason"] == "duplicate")
    print(
        f"Wrote {len(rows)} reference images for {len(classes)} classes to {relative_to_release(output_path)} "
        f"(per-class count {min(counts)}-{max(counts)}, mean {np.mean(counts):.2f}); "
        f"excluded {len(excluded) - num_duplicates} stimulus files and {num_duplicates} duplicates."
    )


if __name__ == "__main__":
    main()
