"""Evaluate retrieval against the number of averaged test repetitions.

For each subject, the raw test EEG `[200, 1, 80, C, T]` is read once. For every repetition count,
`draws` subsets are sampled without replacement per object (one subset when the count equals all
repetitions); the same averaged EEG is shared by all methods and seeds, so method differences are
paired. Each method's latest finished run under `<root>/seed_<seed>/` is restored and scored on
every averaged copy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from module.dataset import _select_channels_and_time_window
from retrieval.checkpoint import load_metadata, load_models_from_metadata, runtime_specs_from_metadata
from module.util import seed_everything


def find_run(root, seed, subject):
    runs = sorted(p.parent for p in Path(root, f"seed_{seed}").glob(f"*-sub-{subject:02d}/result.csv"))
    if not runs:
        raise FileNotFoundError(f"No finished run for sub-{subject:02d} under {root}/seed_{seed}")
    return runs[-1]


def averaged_copies(raw, subject, counts, draws):
    total = raw.shape[2]
    copies = []
    for count in counts:
        for draw in range(1 if count == total else draws):
            rng = np.random.default_rng([subject, count, draw])
            index = np.stack([rng.choice(total, size=count, replace=False) for _ in range(raw.shape[0])])
            subset = np.take_along_axis(raw[:, 0], index[:, :, None, None], axis=1)
            copies.append((count, draw, subset.astype(np.float32).mean(axis=1)))
    return copies


@torch.inference_mode()
def run_scores(run, copies, all_channels, policy, args):
    metadata = load_metadata(None, str(run / "checkpoint_last.pth"))
    seed_everything(metadata["runtime"]["seed"])
    with (run / "checkpoint_summary.json").open() as handle:
        summary = json.load(handle)
    if policy == "auto":
        policy = "val_best" if summary["policies"]["val_best"]["enabled"] else "last"
    model, fusion = load_models_from_metadata(metadata, str(run / summary["policies"][policy]["checkpoint_path"]),
                                              device=args.device)
    image_features = runtime_specs_from_metadata(metadata)["image_features"]
    sources = sorted(image_features["sources"], key=lambda source: source["candidate_index"])
    parts = [torch.tensor(np.load(s["test_path"], mmap_mode="r")[0, :, 0], dtype=torch.float32, device=args.device)
             for s in sources]
    if image_features.get("source_feature_l2norm", False):
        parts = [F.normalize(x, dim=-1) for x in parts]
    gallery = fusion.encode_image(parts)
    eeg_config = metadata["input"]["eeg"]
    targets = np.arange(200)
    for count, draw, eeg in copies:
        eeg = _select_channels_and_time_window(eeg, all_channels=all_channels,
                                               selected_channels=eeg_config["selected_channels"],
                                               time_window=eeg_config["time_window"])
        batch = torch.tensor(eeg, dtype=torch.float32, device=args.device)
        subjects = torch.full((len(batch),), eeg_config["subjects"]["test"][0], dtype=torch.long, device=args.device)
        latent = model(batch, subjects) if metadata["model"]["eeg_encoder"]["type"] == "ATM" else model(batch)
        scores = fusion.compute_score_matrix_from_embeddings(latent, gallery).cpu().numpy()
        order = np.argsort(-scores, axis=1)[:, :5]
        hit = order == targets[:, None]
        yield count, draw, float(hit[:, 0].mean() * 100), float(hit.any(axis=1).mean() * 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    policy = config.get("checkpoint", "auto")
    with open(Path(config["eeg_data_dir"], "info.json")) as handle:
        all_channels = json.load(handle)["ch_names"]

    output = Path(config["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in config["subjects"]:
        raw = np.load(Path(config["eeg_data_dir"], f"sub-{subject:02d}", "test.npy"))
        copies = averaged_copies(raw, subject, config["counts"], config["draws"])
        del raw
        for seed in args.seeds:
            for name, root in config["methods"].items():
                for count, draw, top1, top5 in run_scores(find_run(root, seed, subject), copies, all_channels,
                                                          policy, args):
                    rows.append(dict(method=name, seed=seed, subject=subject, count=count, draw=draw,
                                     top1=top1, top5=top5))
        pd.DataFrame(rows).to_csv(output / "trial_average_long.csv", index=False)
        print(f"sub-{subject:02d} done", flush=True)

    long = pd.DataFrame(rows)
    per_seed = long.groupby(["method", "seed", "count"])[["top1", "top5"]].mean().reset_index()
    wide = per_seed.pivot(index=["seed", "count"], columns="method", values=["top1", "top5"])
    first, second = config["difference"]
    diff = pd.DataFrame({metric: wide[(metric, first)] - wide[(metric, second)] for metric in ("top1", "top5")})
    diff = diff.reset_index().assign(method=f"{first}-{second}")
    per_seed = pd.concat([per_seed, diff], ignore_index=True)
    summary = per_seed.groupby(["method", "count"])[["top1", "top5"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.round(2).to_csv(output / "trial_average_summary.csv")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
