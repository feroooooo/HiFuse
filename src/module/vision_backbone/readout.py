from __future__ import annotations

import torch


CNN_READOUTS = {"gap", "gmp", "gem_p3"}
VIT_READOUTS = {"cls", "mean_patch", "mean_all"}


def apply_cnn_readout(feature_map: torch.Tensor, readout: str) -> torch.Tensor:
    if feature_map.ndim != 4:
        raise ValueError(f"CNN readout expects a 4D feature map, got shape {tuple(feature_map.shape)}.")

    if readout == "gap":
        return feature_map.mean(dim=(-2, -1))
    if readout == "gmp":
        return feature_map.amax(dim=(-2, -1))
    if readout == "gem_p3":
        pooled = feature_map.clamp_min(1e-6).pow(3.0).mean(dim=(-2, -1))
        return pooled.pow(1.0 / 3.0)

    raise ValueError(f"Unsupported CNN readout: {readout}")


def apply_vit_readout(tokens: torch.Tensor, readout: str) -> torch.Tensor:
    if tokens.ndim != 3:
        raise ValueError(f"ViT readout expects a 3D token tensor, got shape {tuple(tokens.shape)}.")

    if readout == "cls":
        return tokens[:, 0, :]
    if readout == "mean_patch":
        if tokens.shape[1] < 2:
            raise ValueError("`mean_patch` requires at least one patch token in addition to CLS.")
        return tokens[:, 1:, :].mean(dim=1)
    if readout == "mean_all":
        return tokens.mean(dim=1)

    raise ValueError(f"Unsupported ViT readout: {readout}")


def resolve_readout(readout: str, backbone_family: str) -> str:
    if readout == "auto":
        return "gap" if backbone_family == "cnn" else "cls"
    return readout


def validate_readout(readout: str, backbone_family: str) -> None:
    valid = CNN_READOUTS if backbone_family == "cnn" else VIT_READOUTS
    if readout not in valid:
        valid_text = ", ".join(sorted(valid))
        raise ValueError(f"Backbone family `{backbone_family}` only supports readout in {{{valid_text}}}, got `{readout}`.")


__all__ = [
    "CNN_READOUTS",
    "VIT_READOUTS",
    "apply_cnn_readout",
    "apply_vit_readout",
    "resolve_readout",
    "validate_readout",
]
