from . import clip, dinov2, eva02, internvit

FAMILY_MODULES = {
    "clip": clip,
    "eva02": eva02,
    "dinov2": dinov2,
    "internvit": internvit,
}

__all__ = ["FAMILY_MODULES", "clip", "dinov2", "eva02", "internvit"]
