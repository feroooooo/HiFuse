from __future__ import annotations


FAMILY = "eva02"
BACKEND = "open_clip"

BACKBONES = {
    "EVA02-B-16",
    "EVA02-L-14",
    "EVA02-L-14-336",
    "EVA02-E-14",
    "EVA02-E-14-plus",
}

DEFAULT_PRETRAINED = {
    "EVA02-B-16": "merged2b_s8b_b131k",
    "EVA02-L-14": "merged2b_s4b_b131k",
    "EVA02-L-14-336": "merged2b_s6b_b61k",
    "EVA02-E-14": "laion2b_s4b_b115k",
    "EVA02-E-14-plus": "laion2b_s9b_b144k",
}


def validate_backbone(backbone: str) -> None:
    if backbone not in BACKBONES:
        supported = ", ".join(sorted(BACKBONES))
        raise ValueError(f"Unsupported EVA02 backbone `{backbone}`. Supported values: {supported}.")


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
