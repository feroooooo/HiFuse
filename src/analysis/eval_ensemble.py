"""Evaluate test-time score ensembles of independently trained Single models on enlarged galleries.

For each seed and subject, every member's latest finished run under `<root>/seed_<seed>/` is
restored and scored against the enlarged gallery of `eval_large_gallery` (200 test stimuli plus
same- and cross-concept distractors, identical draws). The ensemble averages the members' raw
score matrices. `extra_members` are evaluated individually and stay out of the ensemble. Only the
`test` and `mixed` galleries are reported, with image-level top-1 and top-5 (%) and MRR.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from analysis.eval_large_gallery import (encode_gallery, gallery_settings, load_gallery_features, rank_metrics,
                                         read_class_indices)
from classification.evaluate_image_prototype import evaluate_eeg
from retrieval.checkpoint import load_metadata, load_models_from_metadata
from module.util import seed_everything


def find_run(root, seed, subject):
    runs = sorted(p.parent for p in Path(root, f"seed_{seed}").glob(f"*-sub-{subject:02d}/result.csv"))
    if not runs:
        raise FileNotFoundError(f"No finished run for sub-{subject:02d} under {root}/seed_{seed}")
    return runs[-1]


def member_scores(run, config, num_same, num_cross, args):
    """Scores [200, 200 + num_same + num_cross] in gallery column order, and query targets."""
    metadata = load_metadata(None, str(run / "checkpoint_last.pth"))
    seed_everything(metadata["runtime"]["seed"])
    with (run / "checkpoint_summary.json").open() as handle:
        summary = json.load(handle)
    policy = config.get("checkpoint", "auto")
    if policy == "auto":
        policy = "val_best" if summary["policies"]["val_best"]["enabled"] else "last"
    model, fusion = load_models_from_metadata(metadata, str(run / summary["policies"][policy]["checkpoint_path"]),
                                              device=args.device)
    features, source_l2norm = load_gallery_features(metadata, config, num_same, num_cross)
    gallery = encode_gallery(fusion, features, source_l2norm=source_l2norm,
                             batch_size=args.batch_size, device=args.device)
    scores, targets, _ = evaluate_eeg(model, fusion, gallery, metadata, args.batch_size, args.device)
    return scores, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with args.config.open() as handle:
        config = yaml.safe_load(handle)

    same_classes = read_class_indices(config["same_concept_manifest"])
    cross_classes = read_class_indices(config["cross_concept_manifest"])
    num_same, num_cross = len(same_classes), len(cross_classes)
    column_concepts = np.concatenate([np.arange(200), same_classes, 200 + cross_classes])
    settings = [s for s in gallery_settings(config, num_same, num_cross) if s[0] in ("test", "mixed")]

    rows = []

    def record(method, seed, subject, scores, targets):
        for gallery_name, draw, columns, _ in settings:
            metrics = rank_metrics(scores, targets, columns, column_concepts)["image"]
            rows.append(dict(method=method, seed=seed, subject=subject, draw=draw, gallery=gallery_name,
                             n_candidates=len(columns), **metrics))

    for seed in args.seeds:
        for subject in config["subjects"]:
            ensemble = []
            for name, root in {**config["members"], **config.get("extra_members", {})}.items():
                scores, targets = member_scores(find_run(root, seed, subject), config, num_same, num_cross, args)
                record(name, seed, subject, scores, targets)
                if name in config["members"]:
                    ensemble.append(scores)
            record("ensemble", seed, subject, np.mean(ensemble, axis=0), targets)
            subject_rows = [r for r in rows if r["method"] == "ensemble" and r["subject"] == subject
                            and r["seed"] == seed]
            print(f"seed {seed} sub-{subject:02d}: ensemble 200-way top1={subject_rows[0]['top1']:.1f}, "
                  f"full top1={subject_rows[-1]['top1']:.1f}", flush=True)

    output = Path(config["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    long = pd.DataFrame(rows)
    long.to_csv(output / "ensemble_long.csv", index=False)
    keys = ["method", "gallery", "n_candidates"]
    per_seed = long.groupby([*keys, "seed"])[["top1", "top5", "mrr"]].mean()
    summary = per_seed.groupby(keys).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "num_seeds", per_seed.groupby(keys).size())
    summary.round(4).to_csv(output / "ensemble_summary.csv")
    print(summary["top1_mean"].droplevel("gallery").unstack("n_candidates").round(2).to_string())


if __name__ == "__main__":
    main()
