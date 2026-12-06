from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

from .adapter_specs import (
    AdapterSpec,
    ModalityAdapterSpec,
    _resolve_modality_adapter_specs,
    _resolve_source_adapter_specs,
)
from .source_specs import (
    ImageFeatureSourceSpec,
    _build_source_tree,
    _parse_target_image_sources,
    assert_mapping,
    check_unknown_fields,
)


RUNTIME_SPECS_VERSION = 1
SUPPORTED_FUSION_MODES = {"feature", "score"}
SUPPORTED_PRIOR_FUSION_TYPES = {
    "fixed",
    "random",
    "mean",
    "sum",
    "scalar_weight",
    "element_wise_weight",
    "confidence_interval",
}
SUPPORTED_LAYER_FUSION_TYPES = {
    "fixed",
    "random",
    "mean",
    "sum",
    "scalar_weight",
    "element_wise_weight",
    "layer_attention",
}
SUPPORTED_FEATURE_MODEL_FUSION_TYPES = {
    "fixed",
    "random",
    "mean",
    "sum",
    "scalar_weight",
    "element_wise_weight",
    "flat_concat",
    "flat_scalar_weight",
}
SUPPORTED_SCORE_MODEL_FUSION_TYPES = {"score_mean", "score_scalar"}
SUPPORTED_AUXILIARY_LOSS_TYPES = {"mean", "scalar_weight"}

@dataclass(frozen=True)
class ImageFusionSpec:
    mode: str
    train: dict[str, Any]
    eval: dict[str, Any]
    source_adapters: dict[str, Any]

def _validate_auxiliary_loss_config(config: Any) -> None:
    if config is None:
        return
    mapping = assert_mapping(config, "image_features.fusion.train.model_level.auxiliary_loss")
    check_unknown_fields(
        "image_features.fusion.train.model_level.auxiliary_loss",
        mapping,
        {"enabled", "weight", "type"},
    )
    enabled = mapping.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("`image_features.fusion.train.model_level.auxiliary_loss.enabled` must be a boolean.")
    weight = mapping.get("weight", 0.0)
    if not isinstance(weight, (int, float)) or isinstance(weight, bool) or float(weight) < 0:
        raise ValueError("`image_features.fusion.train.model_level.auxiliary_loss.weight` must be a non-negative number.")
    loss_type = mapping.get("type", "scalar_weight")
    if not isinstance(loss_type, str) or loss_type not in SUPPORTED_AUXILIARY_LOSS_TYPES:
        supported = ", ".join(sorted(SUPPORTED_AUXILIARY_LOSS_TYPES))
        raise ValueError(
            f"`image_features.fusion.train.model_level.auxiliary_loss.type` must be one of: {supported}."
        )


def _validate_fusion_type(config: Any, supported_types: set[str], field_name: str) -> None:
    mapping = assert_mapping(config, field_name)
    fusion_type = mapping.get("type", "mean")
    if fusion_type not in supported_types:
        supported = ", ".join(sorted(supported_types))
        raise ValueError(f"`{field_name}.type` must be one of: {supported}.")


def _validate_default_tokens_config(config: Any) -> None:
    if config is None:
        return
    mapping = assert_mapping(config, "image_features.fusion.train.default_tokens")
    check_unknown_fields(
        "image_features.fusion.train.default_tokens",
        mapping,
        {"enabled", "count", "dim"},
    )
    enabled = mapping.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("`image_features.fusion.train.default_tokens.enabled` must be a boolean.")
    count = mapping.get("count", 0)
    if not isinstance(count, int) or isinstance(count, bool):
        raise ValueError("`image_features.fusion.train.default_tokens.count` must be an integer.")
    if enabled and count <= 0:
        raise ValueError("`image_features.fusion.train.default_tokens.count` must be greater than 0 when enabled.")
    if not enabled and count < 0:
        raise ValueError("`image_features.fusion.train.default_tokens.count` must be non-negative.")
    dim = mapping.get("dim")
    if dim is not None and (not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0):
        raise ValueError("`image_features.fusion.train.default_tokens.dim` must be null or a positive integer.")


def _target_train_fusion_config(image_features: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fusion = assert_mapping(image_features.get("fusion"), "image_features.fusion")
    check_unknown_fields("image_features.fusion", fusion, {"train", "eval"})
    train = assert_mapping(fusion.get("train"), "image_features.fusion.train")
    train = copy.deepcopy(train)
    check_unknown_fields(
        "image_features.fusion.train",
        train,
        {"prior_level", "layer_level", "model_level", "default_tokens", "adapters"},
    )
    _validate_default_tokens_config(train.get("default_tokens"))
    adapters = train.pop("adapters", {})
    for level_name in ("prior_level", "layer_level", "model_level"):
        if level_name not in train:
            raise ValueError(f"`image_features.fusion.train.{level_name}` is required.")
    _validate_fusion_type(
        train["prior_level"],
        SUPPORTED_PRIOR_FUSION_TYPES,
        "image_features.fusion.train.prior_level",
    )
    _validate_fusion_type(
        train["layer_level"],
        SUPPORTED_LAYER_FUSION_TYPES,
        "image_features.fusion.train.layer_level",
    )
    model_level = assert_mapping(train["model_level"], "image_features.fusion.train.model_level")
    check_unknown_fields(
        "image_features.fusion.train.model_level",
        model_level,
        {"mode", "type", "fixed", "l2norm", "auxiliary_loss"},
    )
    mode = model_level.get("mode", "feature")
    if mode not in SUPPORTED_FUSION_MODES:
        raise ValueError("`image_features.fusion.train.model_level.mode` must be `feature` or `score`.")
    _validate_auxiliary_loss_config(model_level.get("auxiliary_loss"))
    _validate_fusion_type(
        model_level,
        SUPPORTED_SCORE_MODEL_FUSION_TYPES if mode == "score" else SUPPORTED_FEATURE_MODEL_FUSION_TYPES,
        "image_features.fusion.train.model_level",
    )
    return train, assert_mapping(adapters, "image_features.fusion.train.adapters") if adapters is not None else {}


def _target_eval_fusion_config(image_features: dict[str, Any]) -> dict[str, Any]:
    fusion = assert_mapping(image_features.get("fusion"), "image_features.fusion")
    eval_config = fusion.get("eval", {"inherit_train": True})
    eval_mapping = assert_mapping(eval_config, "image_features.fusion.eval")
    check_unknown_fields(
        "image_features.fusion.eval",
        eval_mapping,
        {"inherit_train", "prior_level", "layer_level", "model_level"},
    )
    return copy.deepcopy(eval_mapping)

def resolve_runtime_specs(
    job_name: str,
    merged_config: dict[str, Any],
    flat_args: dict[str, Any],
    env_defaults: dict[str, Any],
    *,
    validate_feature_files: bool = False,
) -> dict[str, Any]:
    del job_name
    errors: list[str] = []
    image_features = merged_config.get("image_features")
    image_features_mapping = assert_mapping(image_features, "image_features")
    sources, source_path, source_feature_l2norm = _parse_target_image_sources(
        image_features_mapping,
        env_defaults,
        validate_feature_files=validate_feature_files,
        errors=errors,
    )
    train_fusion, adapter_configs = _target_train_fusion_config(image_features_mapping)
    eval_fusion = _target_eval_fusion_config(image_features_mapping)

    if errors:
        raise ValueError("\n".join(errors))

    model_level = assert_mapping(train_fusion.get("model_level"), "image_features.fusion.train.model_level")
    fusion_mode = model_level.get("mode", "feature")
    if fusion_mode not in SUPPORTED_FUSION_MODES:
        raise ValueError("`image_features.fusion.train.model_level.mode` must be `feature` or `score`.")
    if fusion_mode == "score":
        alpha = 1.0 if flat_args.get("alpha") is None else float(flat_args["alpha"])
        beta = 1.0 if flat_args.get("beta") is None else float(flat_args["beta"])
        if alpha != 1.0 or beta != 1.0:
            raise ValueError("Score-mode training requires `loss.alpha=1.0` and `loss.beta=1.0`.")

    source_adapters, feature_image_dim, per_model_image_dims = _resolve_source_adapter_specs(
        sources,
        adapter_configs,
        fusion_mode=fusion_mode,
        train_fusion=train_fusion,
    )
    model_ids = {source.model_id for source in sources}
    modality_adapters = _resolve_modality_adapter_specs(
        merged_config,
        flat_args,
        fusion_mode=fusion_mode,
        model_ids=model_ids,
        feature_image_dim=feature_image_dim,
        per_model_image_dims=per_model_image_dims,
    )
    fusion_spec = ImageFusionSpec(
        mode=fusion_mode,
        train=train_fusion,
        eval=eval_fusion,
        source_adapters=source_adapters,
    )

    return {
        "version": RUNTIME_SPECS_VERSION,
        "image_features": {
            "source_path": source_path,
            "source_feature_l2norm": source_feature_l2norm,
            "source_tree": _build_source_tree(sources),
            "sources": [asdict(source) for source in sources],
        },
        "fusion": asdict(fusion_spec),
        "modality_adapters": {
            modality: asdict(adapter_spec)
            for modality, adapter_spec in modality_adapters.items()
        },
    }
