from __future__ import annotations


FAMILY = "internvit"
BACKEND = "hf_remote_code"

BACKBONES = {
    "InternViT-6B-224px",
    "InternViT-6B-448px-V1-0",
    "InternViT-6B-448px-V1-2",
    "InternViT-6B-448px-V1-5",
    "InternViT-6B-448px-V2_5",
    "InternViT-300M-448px",
    "InternViT-300M-448px-V2_5",
}

DEFAULT_PRETRAINED = {backbone: f"OpenGVLab/{backbone}" for backbone in BACKBONES}


def validate_backbone(backbone: str) -> None:
    if backbone not in BACKBONES:
        supported = ", ".join(sorted(BACKBONES))
        raise ValueError(f"Unsupported InternViT backbone `{backbone}`. Supported values: {supported}.")


def resolve_pretrained(backbone: str, pretrained: str) -> str:
    validate_backbone(backbone)
    return DEFAULT_PRETRAINED[backbone] if pretrained == "auto" else pretrained


def infer_architecture(backbone: str) -> str:
    validate_backbone(backbone)
    return "vit"


__all__ = [
    "BACKBONES",
    "BACKEND",
    "DEFAULT_PRETRAINED",
    "FAMILY",
    "infer_architecture",
    "resolve_pretrained",
    "validate_backbone",
]
