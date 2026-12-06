from __future__ import annotations


FAMILY = "dinov2"
BACKEND = "hf_auto"

BACKBONES = {
    "dinov2-small",
    "dinov2-base",
    "dinov2-large",
    "dinov2-giant",
    "dinov2-with-registers-small",
    "dinov2-with-registers-base",
    "dinov2-with-registers-large",
    "dinov2-with-registers-giant",
}

DEFAULT_PRETRAINED = {backbone: f"facebook/{backbone}" for backbone in BACKBONES}


def validate_backbone(backbone: str) -> None:
    if backbone not in BACKBONES:
        supported = ", ".join(sorted(BACKBONES))
        raise ValueError(f"Unsupported DINOv2 backbone `{backbone}`. Supported values: {supported}.")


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
