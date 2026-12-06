"""Build the cross-concept distractor manifest for enlarged-gallery retrieval.

Lists every THINGS image of the 1,654 training objects that is absent from
`train_images/`, i.e. images of training concepts never shown to subjects.
Same-concept distractors reuse the image-prototype manifest of the 200 test objects.
"""

import argparse
import csv
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_set_dir", default="data/things_eeg/image_set")
    parser.add_argument("--output", default="data/things_eeg/large_gallery/cross_concept.csv")
    args = parser.parse_args()

    train_dir = os.path.join(args.image_set_dir, "train_images")
    rows = []
    for class_index, object_id in enumerate(sorted(os.listdir(train_dir))):
        object_name = object_id.split("_", 1)[1]
        shown = set(os.listdir(os.path.join(train_dir, object_id)))
        object_dir = os.path.join(args.image_set_dir, "object_images", object_name)
        for filename in sorted(os.listdir(object_dir)):
            if filename not in shown:
                rows.append(dict(class_index=class_index, object_id=object_id, object_name=object_name,
                                 image_path=os.path.join(object_dir, filename)))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} cross-concept images to {args.output}")


if __name__ == "__main__":
    main()
