"""Evaluate frozen score-mode retrieval models on enlarged galleries.

Gallery columns are the 200 test stimuli, the same-concept distractors (other THINGS images of
the test objects) and the cross-concept distractors (unseen images of training objects). One
score matrix is computed per run; every gallery setting is a column subset of it:
- test: 200 stimuli
- mixed: 200 + distractors sampled from both pools, for each size in `gallery_sizes` and the full pool
- same: 200 + all same-concept distractors
- cross: 200 + cross-concept distractors, sampled to the same-concept count
Draws use `draw_seed + draw`, so every run sees identical distractor subsets.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from classification.evaluate_image_prototype import evaluate_eeg
from retrieval.checkpoint import load_metadata, load_models_from_metadata, resolve_configured_jobs, runtime_specs_from_metadata
from module.util import seed_everything


def read_class_indices(path):
    with Path(path).open() as handle:
        return np.array([int(row["class_index"]) for row in csv.DictReader(handle)])


def load_gallery_features(metadata, config, num_same, num_cross):
    """Per source: [200 + num_same + num_cross, dim] in gallery column order."""
    image_features = runtime_specs_from_metadata(metadata)["image_features"]
    sources = sorted(image_features["sources"], key=lambda source: source["candidate_index"])
    arrays = []
    for source in sources:
        target = Path(*(source[k] for k in ("family", "backbone", "layer", "prior")))
        test = np.load(source["test_path"], mmap_mode="r")[0, :, 0]
        same = np.load(Path(config["same_concept_feature_root"]) / target / "image_prototype.npy", mmap_mode="r")[0]
        cross = np.load(Path(config["cross_concept_feature_root"]) / target / "image_prototype.npy", mmap_mode="r")[0]
        if len(test) != 200 or len(same) != num_same or len(cross) != num_cross:
            raise ValueError(f"Unexpected feature counts for {target}: {len(test)}, {len(same)}, {len(cross)}")
        arrays.append(np.concatenate([test, same, cross]).astype(np.float32))
    return arrays, bool(image_features.get("source_feature_l2norm", False))


@torch.inference_mode()
def encode_gallery(fusion, features, *, source_l2norm, batch_size, device):
    encoded = []
    for start in range(0, len(features[0]), batch_size):
        parts = [torch.tensor(x[start:start + batch_size], device=device) for x in features]
        if source_l2norm:
            parts = [F.normalize(x, dim=-1) for x in parts]
        encoded.append(fusion.encode_image(parts))
    return [torch.cat(branch) for branch in zip(*encoded)]


def rank_metrics(scores, targets, columns, column_concepts):
    """Image- and concept-level top-1 and top-5 (%) and MRR over a column subset containing all test columns."""
    sub = scores[:, columns]
    order = np.argsort(-sub, axis=1)
    hit_image = columns[order] == targets[:, None]
    hit_concept = column_concepts[columns][order] == targets[:, None]
    out = {}
    for criterion, hit in (("image", hit_image), ("concept", hit_concept)):
        rank = hit.argmax(axis=1) + 1
        out[criterion] = dict(top1=float(np.mean(rank == 1) * 100), top5=float(np.mean(rank <= 5) * 100),
                              mrr=float(np.mean(1.0 / rank)))
    return out


def gallery_settings(config, num_same, num_cross):
    test = np.arange(200)
    same = 200 + np.arange(num_same)
    cross = 200 + num_same + np.arange(num_cross)
    pool = np.concatenate([same, cross])
    settings = [("test", 0, test, ("image",)), ("same", 0, np.concatenate([test, same]), ("image", "concept"))]
    for draw in range(config["num_draws"]):
        rng = np.random.default_rng(config["draw_seed"] + draw)
        for size in config["gallery_sizes"]:
            settings.append(("mixed", draw, np.concatenate([test, rng.choice(pool, size - 200, replace=False)]),
                             ("image", "concept")))
        settings.append(("cross", draw, np.concatenate([test, rng.choice(cross, num_same, replace=False)]),
                         ("image",)))
    settings.append(("mixed", 0, np.concatenate([test, pool]), ("image", "concept")))
    return settings


def evaluate_run(config, job, args):
    run = Path(job["run_dir"])
    metadata = load_metadata(None, str(run / "checkpoint_last.pth"))
    seed = metadata["runtime"]["seed"]
    seed_everything(seed)
    with (run / "checkpoint_summary.json").open() as handle:
        summary = json.load(handle)
    policy = config.get("checkpoint", "auto")
    if policy == "auto":
        policy = "val_best" if summary["policies"]["val_best"]["enabled"] else "last"
    checkpoint = run / summary["policies"][policy]["checkpoint_path"]
    model, fusion = load_models_from_metadata(metadata, str(checkpoint), device=args.device)
    if fusion.mode != "score":
        raise ValueError("Large-gallery evaluation requires score-mode fusion.")

    same_classes = read_class_indices(config["same_concept_manifest"])
    cross_classes = read_class_indices(config["cross_concept_manifest"])
    features, source_l2norm = load_gallery_features(metadata, config, len(same_classes), len(cross_classes))
    gallery = encode_gallery(fusion, features, source_l2norm=source_l2norm,
                             batch_size=args.batch_size, device=args.device)
    scores, targets, _ = evaluate_eeg(model, fusion, gallery, metadata, args.batch_size, args.device)
    # Test objects keep their class index; training objects are offset past the 200 test classes.
    column_concepts = np.concatenate([np.arange(200), same_classes, 200 + cross_classes])

    subject = f"sub-{metadata['input']['eeg']['subjects']['test'][0]:02d}"
    rows = []
    for gallery_name, draw, columns, criteria in gallery_settings(config, len(same_classes), len(cross_classes)):
        metrics = rank_metrics(scores, targets, columns, column_concepts)
        for criterion in criteria:
            rows.append(dict(method=config["method"], subject=subject, seed=seed, draw=draw, gallery=gallery_name,
                             n_candidates=len(columns), criterion=criterion, **metrics[criterion]))

    output = Path(config["output_root"]) / f"seed_{seed}" / run.name
    output.mkdir(parents=True, exist_ok=True)
    with (output / "large_gallery.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "metadata.yaml").open("w") as handle:
        yaml.safe_dump(dict(source_run=str(run), checkpoint=str(checkpoint), checkpoint_policy=policy,
                            config={k: v for k, v in config.items() if k != "jobs"}), handle, sort_keys=False)
    test_top1 = next(r["top1"] for r in rows if r["gallery"] == "test")
    full_top1 = next(r["top1"] for r in rows if r["gallery"] == "mixed" and r["n_candidates"] == len(column_concepts))
    print(f"{run.name} seed {seed}: 200-way top1={test_top1:.1f}, full top1={full_top1:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--jobs", nargs="+", help="job names; default: all configured jobs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    jobs = resolve_configured_jobs(config)
    for name in args.jobs or jobs:
        evaluate_run(config, jobs[name], args)

    rows = []
    for path in sorted(Path(config["output_root"]).glob("seed_*/*/large_gallery.csv")):
        with path.open() as handle:
            rows.extend(csv.DictReader(handle))
    with (Path(config["output_root"]) / "large_gallery_long.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
