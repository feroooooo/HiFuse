"""Encode the text-prototype manifest with a frozen open_clip text encoder.

Prompts are read from the manifest in row order, encoded, L2-normalized and saved
as a single `text_prototype.npy` of shape `[num_classes, dim]` together with a
`metadata.yaml` describing the encoder, template and manifest. The prototypes do
not depend on any EEG checkpoint, so one extraction is shared by every subject
and seed.
"""

import argparse
import csv
import os

import numpy as np
import open_clip
import torch
import yaml


RELEASE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MANIFEST = os.path.join("data", "things_eeg", "classification", "text_prototype", "text_prototype.csv")
DEFAULT_OUTPUT_ROOT = os.path.join("data", "things_eeg", "classification", "text_prototype", "text_prototype_feature")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help=f"Manifest CSV with a `prompt` column (default: {DEFAULT_MANIFEST}).")
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Features are written to `<output-root>/clip/<backbone>/` (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument("--backbone", default="ViT-H-14", help="open_clip model name (default: ViT-H-14).")
    parser.add_argument(
        "--pretrained",
        default="laion2b_s32b_b79k",
        help="open_clip pretrained tag; the default resolves to laion/CLIP-ViT-H-14-laion2B-s32B-b79K.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--model-cache-dir",
        default=os.environ.get("MODEL_CACHE_DIR") or None,
        help="open_clip download cache; defaults to $MODEL_CACHE_DIR or the Hugging Face cache.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing features.")
    return parser.parse_args()


def resolve_path(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(RELEASE_ROOT, path))


def relative_to_release(path):
    return os.path.relpath(path, RELEASE_ROOT).replace(os.sep, "/")



def read_prompts(manifest_path):
    with open(manifest_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "prompt" not in rows[0]:
        raise ValueError(f"Manifest must contain a `prompt` column: {manifest_path}")
    return rows


@torch.inference_mode()
def encode_prompts(model, tokenizer, prompts, *, batch_size, device):
    # Encode each distinct prompt once so classes sharing a prompt get identical vectors.
    unique_prompts = sorted(set(prompts))
    features = []
    for start in range(0, len(unique_prompts), batch_size):
        tokens = tokenizer(unique_prompts[start : start + batch_size]).to(device)
        embedding = model.encode_text(tokens).float()
        features.append(torch.nn.functional.normalize(embedding, dim=-1).cpu().numpy())
    unique_features = np.concatenate(features).astype(np.float32)
    index = {prompt: i for i, prompt in enumerate(unique_prompts)}
    return unique_features[[index[prompt] for prompt in prompts]]


def main():
    args = parse_args()
    manifest_path = resolve_path(args.manifest)
    output_dir = os.path.join(resolve_path(args.output_root), "clip", args.backbone)
    feature_path = os.path.join(output_dir, "text_prototype.npy")
    if os.path.exists(feature_path) and not args.force:
        raise FileExistsError(f"Features already exist: {feature_path}. Use --force to overwrite.")

    rows = read_prompts(manifest_path)
    prompts = [row["prompt"] for row in rows]
    templates = sorted({row["prompt"].replace(row["object_name"], "{object_name}", 1) for row in rows if "object_name" in row})

    device = torch.device(args.device)
    model, _, _ = open_clip.create_model_and_transforms(
        args.backbone, pretrained=args.pretrained, precision="fp32", device=device, cache_dir=args.model_cache_dir
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.backbone)
    features = encode_prompts(model, tokenizer, prompts, batch_size=args.batch_size, device=device)

    os.makedirs(output_dir, exist_ok=True)
    np.save(feature_path, features)
    pretrained_cfg = open_clip.get_pretrained_cfg(args.backbone, args.pretrained) or {}
    metadata = {
        "provenance": {"script": relative_to_release(os.path.abspath(__file__))},
        "input": {
            "manifest": relative_to_release(manifest_path),
            "num_prompts": len(prompts),
            "templates": templates,
            "splits": {split: sum(1 for row in rows if row.get("split") == split) for split in ("train", "test")},
        },
        "model": {
            "family": "clip",
            "backend": "open_clip",
            "backbone": args.backbone,
            "pretrained": args.pretrained,
            "hf_hub": pretrained_cfg.get("hf_hub", ""),
            "component": "text_encoder",
            "context_length": int(getattr(tokenizer, "context_length", 0)),
            "precision": "fp32",
        },
        "artifact": {"feature_dim": int(features.shape[1]), "l2norm": True, "shapes": {"text_prototype": list(features.shape)}},
        "runtime": {"device": str(device), "batch_size": args.batch_size},
    }
    with open(os.path.join(output_dir, "metadata.yaml"), "w") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False)
    print(f"Wrote {features.shape} text prototypes to {relative_to_release(feature_path)}")


if __name__ == "__main__":
    main()
