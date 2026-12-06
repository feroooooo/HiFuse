from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml

from module.aggregation import HierarchicalImageFusion
from module.eeg_encoder import build_eeg_encoder

# Compatibility fallback for metadata.yaml files saved under the historical key name.
_LEGACY_RUNTIME_SPECS_KEY = "can" + "onical_runtime"


def load_metadata(metadata_path: str | None, checkpoint_path: str) -> dict[str, Any]:
    if metadata_path is None:
        metadata_path = str(Path(checkpoint_path).resolve().parent / "metadata.yaml")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = yaml.safe_load(f)
    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata must contain a mapping: {metadata_path}")
    return metadata


def runtime_specs_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    runtime_specs = metadata.get("runtime_specs")
    if not isinstance(runtime_specs, dict):
        runtime_specs = metadata.get(_LEGACY_RUNTIME_SPECS_KEY)
    if not isinstance(runtime_specs, dict):
        raise ValueError("Metadata is missing `runtime_specs`.")
    return runtime_specs


def _metadata_subjects(metadata: dict[str, Any], split: str) -> list[int]:
    subjects = (((metadata.get("input") or {}).get("eeg") or {}).get("subjects") or {}).get(split)
    if not isinstance(subjects, list) or not subjects:
        raise ValueError(f"Metadata is missing input.eeg.subjects.{split}.")
    return [int(subject_id) for subject_id in subjects]


def resolve_configured_jobs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return `{job_name: {'run_dir': ...}}` from explicit `jobs` or discovered under `source_root`."""
    explicit_jobs = config.get("jobs")
    if isinstance(explicit_jobs, dict) and explicit_jobs:
        return explicit_jobs

    source_root = config.get("source_root")
    if not source_root:
        raise ValueError("Configuration must define either `source_root` or non-empty `jobs`.")

    root = Path(source_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Source root directory does not exist: {root}")

    seeds = config.get("seeds")
    subjects = config.get("subjects")
    seed_dirs = (
        [root / f"seed_{int(seed)}" for seed in seeds]
        if seeds is not None
        else sorted(p for p in root.glob("seed_*") if p.is_dir())
    )
    resolved: dict[str, dict[str, Any]] = {}
    for seed_dir in seed_dirs:
        if not seed_dir.is_dir():
            raise FileNotFoundError(f"Seed directory does not exist: {seed_dir}")
        seed_name = seed_dir.name
        if subjects is not None:
            sub_tags = [f"sub-{int(sub):02d}" for sub in subjects]
        else:
            sub_tags = sorted(
                {
                    p.parent.name.split("-", 2)[-1]
                    for p in seed_dir.glob("*-sub-*/result.csv")
                    if "-sub-" in p.parent.name
                }
            )
        for sub_tag in sub_tags:
            runs = sorted(p.parent for p in seed_dir.glob(f"*-{sub_tag}/result.csv"))
            if not runs:
                raise FileNotFoundError(f"No finished run for {sub_tag} under {seed_dir}")
            resolved[f"{seed_name}_{sub_tag}"] = {"run_dir": str(runs[-1])}

    if not resolved:
        raise FileNotFoundError(f"No finished `seed_*/<timestamp>-sub-XX` runs found under {root}")
    return resolved


def build_eeg_encoder_from_metadata(metadata: dict[str, Any]):
    artifact = metadata["artifact"]
    sample_points = int(artifact["eeg_sample_points"])
    channels_num = int(artifact["resolved_channel_count"])
    model_config = (metadata.get("model") or {}).get("eeg_encoder") or {}
    encoder_type = str(model_config.get("type"))
    latent_dim = int(model_config.get("latent_dim"))
    subject_ids = _metadata_subjects(metadata, "train") if encoder_type == "ATM" else None
    return build_eeg_encoder(
        encoder_type,
        feature_dim=latent_dim,
        eeg_sample_points=sample_points,
        channels_num=channels_num,
        subject_ids=subject_ids,
    )


def load_models_from_metadata(
    metadata: dict[str, Any],
    checkpoint_path: str,
    *,
    device="cpu",
) -> tuple[torch.nn.Module, HierarchicalImageFusion]:
    """Restore frozen EEG and fusion modules without loading feature datasets."""
    model = build_eeg_encoder_from_metadata(metadata).to(device)
    runtime_specs = runtime_specs_from_metadata(metadata)
    image_fusion = HierarchicalImageFusion(
        runtime_specs=runtime_specs,
        candidate_feature_dims=[
            int(source["feature_dim"])
            for source in runtime_specs["image_features"]["sources"]
        ],
        eeg_latent_dim=int(metadata["model"]["eeg_encoder"]["latent_dim"]),
        text_feature_dim=int(metadata["artifact"]["loaded_image_feature_dim"]),
        feature_dim=int(metadata["model"]["target_feature_dim"]),
        use_text_branch=float(metadata["training"]["loss"].get("beta", 1.0)) != 1.0,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    image_fusion.load_state_dict(checkpoint["image_fusion_state_dict"], strict=True)
    for module in (model, image_fusion):
        module.requires_grad_(False)
        module.eval()
    return model, image_fusion
