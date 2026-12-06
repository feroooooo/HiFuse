from __future__ import annotations


FAMILY = "clip"
BACKEND = "open_clip"

BACKBONES = {
    "RN50",
    "RN101",
    "ViT-B-16",
    "ViT-B-32",
    "ViT-L-14",
    "ViT-H-14",
    "ViT-g-14",
    "ViT-bigG-14",
}

CNN_BACKBONES = {"RN50", "RN101"}

DEFAULT_PRETRAINED = {
    "ViT-B-16": "laion2b_s34b_b88k",
    "ViT-B-32": "laion2b_s34b_b79k",
    "ViT-L-14": "laion2b_s32b_b82k",
    "ViT-H-14": "laion2b_s32b_b79k",
    "ViT-g-14": "laion2b_s34b_b88k",
    "ViT-bigG-14": "laion2b_s39b_b160k",
    "RN50": "openai",
    "RN101": "openai",
}


def validate_backbone(backbone: str) -> None:
    if backbone not in BACKBONES:
        supported = ", ".join(sorted(BACKBONES))
        raise ValueError(f"Unsupported CLIP backbone `{backbone}`. Supported values: {supported}.")


def resolve_pretrained(backbone: str, pretrained: str) -> str:
    validate_backbone(backbone)
    return DEFAULT_PRETRAINED[backbone] if pretrained == "auto" else pretrained


def infer_architecture(backbone: str) -> str:
    validate_backbone(backbone)
    return "cnn" if backbone in CNN_BACKBONES else "vit"


__all__ = [
    "BACKBONES",
    "BACKEND",
    "CNN_BACKBONES",
    "DEFAULT_PRETRAINED",
    "FAMILY",
    "infer_architecture",
    "resolve_pretrained",
    "validate_backbone",
]
