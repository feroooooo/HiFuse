from __future__ import annotations

import copy
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .source_specs import (
    ImageFeatureSourceSpec,
    _group_layers_by_model,
    _group_sources_by_layer,
    _resolve_known_fusion_output_dim,
    _unique_known_dim,
    assert_mapping,
    check_unknown_fields,
)


SUPPORTED_ADAPTER_TYPES = {"direct", "linear", "mlp", "bottleneck"}
SUPPORTED_ADAPTER_ACTIVATIONS = {"identity", "relu", "gelu", "silu", "elu"}
SUPPORTED_ADAPTER_NORMS = {None, "none", "layer_norm"}
SUPPORTED_ADAPTER_RATIOS = {1.0, 0.5, 0.25}

@dataclass(frozen=True)
class AdapterSpec:
    scope: str
    target_id: str
    type: str
    input_dim: int | None
    output_dim: int | None
    resolved_output_dim: int | None
    output_ratio: float | None
    hidden_dim: int | None
    resolved_hidden_dim: int | None
    hidden_ratio: float | None
    rank: int | None
    activation: str
    dropout: float
    norm: str | None
    residual: bool
    zero_init_last: bool
    input_l2norm: bool | None = None
    output_l2norm: bool | None = None

@dataclass(frozen=True)
class ModalityAdapterSpec:
    modality: str
    default: AdapterSpec
    overrides: dict[str, AdapterSpec]
    resolved: dict[str, AdapterSpec]

def _copy_adapter_config(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    mapping = assert_mapping(config, "adapter")
    supported_fields = {
        "type",
        "output_dim",
        "output_ratio",
        "hidden_dim",
        "hidden_ratio",
        "rank",
        "activation",
        "dropout",
        "norm",
        "residual",
        "zero_init_last",
        "input_l2norm",
        "output_l2norm",
    }
    check_unknown_fields("adapter", mapping, supported_fields)
    return copy.deepcopy(mapping)


def _merge_adapter_override(default_config: dict[str, Any], override_config: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(default_config)
    merged.update(copy.deepcopy(override_config))
    return merged


def _validate_optional_positive_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be an integer.")
    if value <= 0:
        raise ValueError(f"`{field_name}` must be greater than 0.")
    return int(value)


def _validate_optional_ratio(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be a number.")
    value = float(value)
    if value not in SUPPORTED_ADAPTER_RATIOS:
        supported = ", ".join(str(ratio) for ratio in sorted(SUPPORTED_ADAPTER_RATIOS))
        raise ValueError(f"`{field_name}` must be one of: {supported}.")
    return value


def _ratio_fraction(ratio: float, field_name: str) -> Fraction:
    ratio = _validate_optional_ratio(ratio, field_name)
    if ratio == 1.0:
        return Fraction(1, 1)
    if ratio == 0.5:
        return Fraction(1, 2)
    if ratio == 0.25:
        return Fraction(1, 4)
    raise ValueError(f"Unsupported ratio for `{field_name}`.")


def _mean_known_dim(values: list[int | None]) -> Fraction | None:
    if not values or any(value is None for value in values):
        return None
    known_values = [int(value) for value in values]
    return Fraction(sum(known_values), len(known_values))


def _format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _resolve_ratio_dim(
    reference_dim: int | Fraction | None,
    ratio: float | None,
    field_name: str,
) -> int | None:
    if ratio is None or reference_dim is None:
        return None
    reference_fraction = (
        reference_dim if isinstance(reference_dim, Fraction) else Fraction(int(reference_dim), 1)
    )
    resolved = reference_fraction * _ratio_fraction(ratio, field_name)
    if resolved.denominator != 1:
        raise ValueError(
            f"`{field_name}` with average input dim {_format_fraction(reference_fraction)} "
            f"must resolve to an integer dimension, got {_format_fraction(resolved)}."
        )
    if resolved.numerator <= 0:
        raise ValueError(f"`{field_name}` resolves to a non-positive output dim.")
    return int(resolved.numerator)


def _resolve_output_dim(
    *,
    input_dim: int | None,
    output_dim: int | None,
    output_ratio: float | None,
    output_ratio_reference_dim: int | Fraction | None,
    default_output_dim: int | None,
    field_name: str,
) -> int | None:
    if output_dim is not None and output_ratio is not None:
        raise ValueError(f"`{field_name}` cannot set both `output_dim` and `output_ratio`.")
    if output_dim is not None:
        return output_dim
    if output_ratio is not None:
        return _resolve_ratio_dim(
            output_ratio_reference_dim if output_ratio_reference_dim is not None else input_dim,
            output_ratio,
            f"{field_name}.output_ratio",
        )
    if default_output_dim is not None:
        return default_output_dim
    return input_dim


def _resolve_adapter_spec(
    *,
    scope: str,
    target_id: str,
    config: dict[str, Any] | None,
    input_dim: int | None,
    default_output_dim: int | None,
    output_ratio_reference_dim: int | Fraction | None,
    hidden_ratio_reference_dim: int | Fraction | None,
    validate_direct_dim: bool,
    field_name: str,
) -> AdapterSpec:
    config = _copy_adapter_config(config)
    adapter_type = str(config.get("type", "direct"))
    if adapter_type not in SUPPORTED_ADAPTER_TYPES:
        supported = ", ".join(sorted(SUPPORTED_ADAPTER_TYPES))
        raise ValueError(f"`{field_name}.type` must be one of: {supported}.")

    input_dim = _validate_optional_positive_int(input_dim, f"{field_name}.input_dim")
    output_dim = _validate_optional_positive_int(config.get("output_dim"), f"{field_name}.output_dim")
    output_ratio = _validate_optional_ratio(config.get("output_ratio"), f"{field_name}.output_ratio")
    hidden_dim = _validate_optional_positive_int(config.get("hidden_dim"), f"{field_name}.hidden_dim")
    hidden_ratio = _validate_optional_ratio(config.get("hidden_ratio"), f"{field_name}.hidden_ratio")
    rank = _validate_optional_positive_int(config.get("rank"), f"{field_name}.rank")
    activation = str(config.get("activation", "identity"))
    if activation not in SUPPORTED_ADAPTER_ACTIVATIONS:
        supported = ", ".join(sorted(SUPPORTED_ADAPTER_ACTIVATIONS))
        raise ValueError(f"`{field_name}.activation` must be one of: {supported}.")
    dropout = config.get("dropout", 0.0)
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
        raise ValueError(f"`{field_name}.dropout` must be a number.")
    dropout = float(dropout)
    if not 0 <= dropout < 1:
        raise ValueError(f"`{field_name}.dropout` must be in [0, 1).")
    norm = config.get("norm")
    if norm == "none":
        norm = None
    if norm not in SUPPORTED_ADAPTER_NORMS:
        raise ValueError(f"`{field_name}.norm` must be null, `none`, or `layer_norm`.")

    resolved_output_dim = _resolve_output_dim(
        input_dim=input_dim,
        output_dim=output_dim,
        output_ratio=output_ratio,
        output_ratio_reference_dim=output_ratio_reference_dim,
        default_output_dim=default_output_dim,
        field_name=field_name,
    )
    resolved_hidden_dim = hidden_dim
    if resolved_hidden_dim is None and hidden_ratio is not None:
        resolved_hidden_dim = _resolve_ratio_dim(
            hidden_ratio_reference_dim if hidden_ratio_reference_dim is not None else input_dim,
            hidden_ratio,
            f"{field_name}.hidden_ratio",
        )
    if validate_direct_dim and adapter_type == "direct" and input_dim is not None and resolved_output_dim is not None:
        if resolved_output_dim != input_dim:
            raise ValueError(
                f"`{field_name}` uses `type: direct`, but input dim {input_dim} "
                f"does not match resolved output dim {resolved_output_dim}."
            )

    return AdapterSpec(
        scope=scope,
        target_id=target_id,
        type=adapter_type,
        input_dim=input_dim,
        output_dim=output_dim,
        resolved_output_dim=resolved_output_dim,
        output_ratio=output_ratio,
        hidden_dim=hidden_dim,
        resolved_hidden_dim=resolved_hidden_dim,
        hidden_ratio=hidden_ratio,
        rank=rank,
        activation=activation,
        dropout=dropout,
        norm=norm,
        residual=bool(config.get("residual", False)),
        zero_init_last=bool(config.get("zero_init_last", False)),
        input_l2norm=bool(config.get("input_l2norm", False)) if "input_l2norm" in config else None,
        output_l2norm=bool(config.get("output_l2norm", False)) if "output_l2norm" in config else None,
    )


def _resolve_adapter_group(
    *,
    level: str,
    group_config: dict[str, Any] | None,
    valid_target_ids: set[str],
    input_dims: dict[str, int | None],
    ratio_reference_dims: dict[str, int | Fraction | None] | None = None,
    field_name: str,
) -> dict[str, Any]:
    group_mapping = assert_mapping(group_config or {}, field_name)
    check_unknown_fields(field_name, group_mapping, {"shared", "default", "overrides"})
    shared = bool(group_mapping.get("shared", False))
    default_config = _copy_adapter_config(group_mapping.get("default")) or {"type": "direct"}
    overrides_value = group_mapping.get("overrides") or {}
    overrides_mapping = assert_mapping(overrides_value, f"{field_name}.overrides")
    unknown_override_ids = sorted(set(str(target_id) for target_id in overrides_mapping) - valid_target_ids)
    if unknown_override_ids:
        raise ValueError(f"`{field_name}.overrides` contains unknown IDs: {unknown_override_ids}.")
    ratio_reference_dims = ratio_reference_dims or {}

    default_spec = _resolve_adapter_spec(
        scope=level,
        target_id="default",
        config=default_config,
        input_dim=None,
        default_output_dim=None,
        output_ratio_reference_dim=None,
        hidden_ratio_reference_dim=None,
        validate_direct_dim=False,
        field_name=f"{field_name}.default",
    )
    override_specs = {
        str(target_id): _resolve_adapter_spec(
            scope=level,
            target_id=str(target_id),
            config=_merge_adapter_override(default_config, _copy_adapter_config(override_config)),
            input_dim=input_dims.get(str(target_id)),
            default_output_dim=input_dims.get(str(target_id)),
            output_ratio_reference_dim=ratio_reference_dims.get(str(target_id)),
            hidden_ratio_reference_dim=ratio_reference_dims.get(str(target_id)),
            validate_direct_dim=False,
            field_name=f"{field_name}.overrides.{target_id}",
        )
        for target_id, override_config in overrides_mapping.items()
    }
    resolved_specs = {
        target_id: _resolve_adapter_spec(
            scope=level,
            target_id=target_id,
            config=_merge_adapter_override(default_config, _copy_adapter_config(overrides_mapping.get(target_id))),
            input_dim=input_dims.get(target_id),
            default_output_dim=input_dims.get(target_id),
            output_ratio_reference_dim=ratio_reference_dims.get(target_id),
            hidden_ratio_reference_dim=ratio_reference_dims.get(target_id),
            validate_direct_dim=False,
            field_name=f"{field_name}.resolved.{target_id}",
        )
        for target_id in sorted(valid_target_ids)
    }
    return {
        "shared": shared,
        "default": default_spec,
        "overrides": override_specs,
        "resolved": resolved_specs,
    }


def _source_ratio_reference_dims_by_layer(
    sources_by_layer: dict[str, list[ImageFeatureSourceSpec]],
) -> dict[str, Fraction | None]:
    reference_dims: dict[str, Fraction | None] = {}
    for _layer_id, layer_sources in sources_by_layer.items():
        reference_dim = _mean_known_dim([source.feature_dim for source in layer_sources])
        for source in layer_sources:
            reference_dims[source.prior_id] = reference_dim
    return reference_dims


def _layer_ratio_reference_dims_by_model(
    layers_by_model: dict[str, list[str]],
    layer_input_dims: dict[str, int | None],
) -> dict[str, Fraction | None]:
    reference_dims: dict[str, Fraction | None] = {}
    for _model_id, layer_ids in layers_by_model.items():
        reference_dim = _mean_known_dim([layer_input_dims[layer_id] for layer_id in layer_ids])
        for layer_id in layer_ids:
            reference_dims[layer_id] = reference_dim
    return reference_dims


def _model_ratio_reference_dims(
    model_input_dims: dict[str, int | None],
) -> dict[str, Fraction | None]:
    reference_dim = _mean_known_dim([model_input_dims[model_id] for model_id in sorted(model_input_dims)])
    return {model_id: reference_dim for model_id in model_input_dims}


def _resolve_source_adapter_specs(
    sources: list[ImageFeatureSourceSpec],
    adapter_configs: dict[str, Any],
    *,
    fusion_mode: str,
    train_fusion: dict[str, Any],
) -> tuple[dict[str, Any], int | None, dict[str, int | None]]:
    sources_by_layer = _group_sources_by_layer(sources)
    layers_by_model = _group_layers_by_model(sources)
    prior_level = assert_mapping(train_fusion.get("prior_level"), "image_features.fusion.train.prior_level")
    layer_level = assert_mapping(train_fusion.get("layer_level"), "image_features.fusion.train.layer_level")
    model_level = assert_mapping(train_fusion.get("model_level"), "image_features.fusion.train.model_level")

    prior_ids = {source.prior_id for source in sources}
    prior_input_dims = {source.prior_id: source.feature_dim for source in sources}
    prior_group = _resolve_adapter_group(
        level="prior",
        group_config=adapter_configs.get("prior"),
        valid_target_ids=prior_ids,
        input_dims=prior_input_dims,
        ratio_reference_dims=_source_ratio_reference_dims_by_layer(sources_by_layer),
        field_name="image_features.fusion.train.adapters.prior",
    )
    prior_output_dims = {
        source.prior_id: prior_group["resolved"][source.prior_id].resolved_output_dim
        for source in sources
    }
    default_tokens = train_fusion.get("default_tokens") if isinstance(train_fusion.get("default_tokens"), dict) else {}
    default_tokens_enabled = bool(default_tokens.get("enabled", False))
    default_token_count = int(default_tokens.get("count", 0)) if default_tokens_enabled else 0
    default_token_dim = default_tokens.get("dim")
    layer_input_dims = {}
    for layer_id, layer_sources in sources_by_layer.items():
        prior_dims = [prior_output_dims[source.prior_id] for source in layer_sources]
        token_dims = []
        if default_tokens_enabled:
            token_dim = default_token_dim
            if token_dim is None:
                token_dim = _unique_known_dim(prior_dims, f"default tokens for `{layer_id}`")
            token_dims = [token_dim] * default_token_count
        layer_input_dims[layer_id] = _resolve_known_fusion_output_dim(
            prior_level,
            [*prior_dims, *token_dims],
            context=f"prior fusion inputs for `{layer_id}`",
            field_name="image_features.fusion.train.prior_level",
        )

    layer_ids = set(layer_input_dims)
    layer_group = _resolve_adapter_group(
        level="layer",
        group_config=adapter_configs.get("layer"),
        valid_target_ids=layer_ids,
        input_dims=layer_input_dims,
        ratio_reference_dims=_layer_ratio_reference_dims_by_model(layers_by_model, layer_input_dims),
        field_name="image_features.fusion.train.adapters.layer",
    )
    layer_output_dims = {
        layer_id: layer_group["resolved"][layer_id].resolved_output_dim for layer_id in layer_ids
    }
    model_input_dims = {
        model_id: _resolve_known_fusion_output_dim(
            layer_level,
            [layer_output_dims[layer_id] for layer_id in layer_ids_for_model],
            context=f"layer fusion inputs for `{model_id}`",
            field_name="image_features.fusion.train.layer_level",
        )
        for model_id, layer_ids_for_model in layers_by_model.items()
    }

    model_ids = set(model_input_dims)
    model_group = _resolve_adapter_group(
        level="model",
        group_config=adapter_configs.get("model"),
        valid_target_ids=model_ids,
        input_dims=model_input_dims if fusion_mode == "feature" else {},
        ratio_reference_dims=_model_ratio_reference_dims(model_input_dims) if fusion_mode == "feature" else {},
        field_name="image_features.fusion.train.adapters.model",
    )
    if fusion_mode == "feature":
        model_output_dims = {
            model_id: model_group["resolved"][model_id].resolved_output_dim for model_id in model_ids
        }
        if model_level.get("type") == "flat_concat":
            known_dims = [dim for dim in prior_output_dims.values() if dim is not None]
            image_feature_dim = sum(known_dims) if len(known_dims) == len(prior_output_dims) else None
        else:
            image_feature_dim = _resolve_known_fusion_output_dim(
                model_level,
                [model_output_dims[model_id] for model_id in sorted(model_ids)],
                context="model feature fusion inputs",
                field_name="image_features.fusion.train.model_level",
            )
        per_model_image_dims = model_output_dims
    else:
        image_feature_dim = None
        per_model_image_dims = model_input_dims

    return (
        {
            "prior": prior_group,
            "layer": layer_group,
            "model": model_group,
        },
        image_feature_dim,
        per_model_image_dims,
    )


def _parse_modality_adapter_config(
    modality_config: dict[str, Any] | None,
    *,
    modality: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if modality_config is None:
        return {"type": "direct"}, {}
    mapping = assert_mapping(modality_config, f"model.modality_adapters.{modality}")
    if modality in {"eeg", "image"}:
        check_unknown_fields(f"model.modality_adapters.{modality}", mapping, {"default", "overrides"})
        default_config = _copy_adapter_config(mapping.get("default")) or {"type": "direct"}
        overrides_value = mapping.get("overrides") or {}
        overrides_mapping = assert_mapping(overrides_value, f"model.modality_adapters.{modality}.overrides")
        overrides = {
            str(model_id): assert_mapping(override, f"model.modality_adapters.{modality}.overrides.{model_id}")
            for model_id, override in overrides_mapping.items()
        }
        return default_config, overrides
    check_unknown_fields(
        "model.modality_adapters.text",
        mapping,
        {
            "type",
            "output_dim",
            "output_ratio",
            "hidden_dim",
            "hidden_ratio",
            "rank",
            "activation",
            "dropout",
            "norm",
            "residual",
            "zero_init_last",
            "output_l2norm",
        },
    )
    return copy.deepcopy(mapping), {}


def _build_modality_adapter_spec(
    *,
    modality: str,
    default_config: dict[str, Any],
    overrides: dict[str, dict[str, Any]],
    target_ids: set[str],
    input_dims: dict[str, int | None],
    default_output_dims: dict[str, int | None],
    validate_direct_dim: bool,
) -> ModalityAdapterSpec:
    unknown_override_ids = sorted(set(overrides) - target_ids)
    if unknown_override_ids:
        raise ValueError(
            f"`model.modality_adapters.{modality}.overrides` contains unknown model IDs: {unknown_override_ids}."
        )
    default_adapter = _resolve_adapter_spec(
        scope=f"modality.{modality}",
        target_id="default",
        config=default_config,
        input_dim=None,
        default_output_dim=None,
        output_ratio_reference_dim=None,
        hidden_ratio_reference_dim=None,
        validate_direct_dim=False,
        field_name=f"model.modality_adapters.{modality}.default",
    )
    override_specs = {
        target_id: _resolve_adapter_spec(
            scope=f"modality.{modality}",
            target_id=target_id,
            config=_merge_adapter_override(default_config, override_config),
            input_dim=input_dims.get(target_id),
            default_output_dim=default_output_dims.get(target_id),
            output_ratio_reference_dim=input_dims.get(target_id),
            hidden_ratio_reference_dim=input_dims.get(target_id),
            validate_direct_dim=validate_direct_dim,
            field_name=f"model.modality_adapters.{modality}.overrides.{target_id}",
        )
        for target_id, override_config in overrides.items()
    }
    resolved = {
        target_id: _resolve_adapter_spec(
            scope=f"modality.{modality}",
            target_id=target_id,
            config=_merge_adapter_override(default_config, overrides.get(target_id, {})),
            input_dim=input_dims.get(target_id),
            default_output_dim=default_output_dims.get(target_id),
            output_ratio_reference_dim=input_dims.get(target_id),
            hidden_ratio_reference_dim=input_dims.get(target_id),
            validate_direct_dim=validate_direct_dim,
            field_name=f"model.modality_adapters.{modality}.resolved.{target_id}",
        )
        for target_id in sorted(target_ids)
    }
    return ModalityAdapterSpec(
        modality=modality,
        default=default_adapter,
        overrides=override_specs,
        resolved=resolved,
    )


def _resolve_modality_adapter_specs(
    merged_config: dict[str, Any],
    flat_args: dict[str, Any],
    *,
    fusion_mode: str,
    model_ids: set[str],
    feature_image_dim: int | None,
    per_model_image_dims: dict[str, int | None],
) -> dict[str, ModalityAdapterSpec]:
    feature_dim = flat_args.get("feature_dim")
    eeg_latent_dim = flat_args.get("eeg_latent_dim")
    model_config = merged_config.get("model", {})
    modality_config = model_config.get("modality_adapters") if isinstance(model_config, dict) else None
    modality_mapping = assert_mapping(modality_config, "model.modality_adapters")
    check_unknown_fields("model.modality_adapters", modality_mapping, {"eeg", "image", "text"})
    eeg_default, eeg_overrides = _parse_modality_adapter_config(modality_mapping.get("eeg"), modality="eeg")
    image_default, image_overrides = _parse_modality_adapter_config(modality_mapping.get("image"), modality="image")
    text_default, _ = _parse_modality_adapter_config(modality_mapping.get("text"), modality="text")

    if fusion_mode == "feature":
        if eeg_overrides or image_overrides:
            raise ValueError("Feature-mode modality adapters do not support per-model overrides.")
        global_ids = {"global"}
        eeg_input_dims = {"global": eeg_latent_dim}
        image_input_dims = {"global": feature_image_dim}
        eeg_default_outputs = {"global": feature_dim}
        image_default_outputs = {"global": feature_dim}
    else:
        global_ids = model_ids
        eeg_input_dims = {model_id: eeg_latent_dim for model_id in model_ids}
        image_input_dims = per_model_image_dims
        image_default_outputs = per_model_image_dims
        eeg_default_outputs = per_model_image_dims

    eeg_spec = _build_modality_adapter_spec(
        modality="eeg",
        default_config=eeg_default,
        overrides=eeg_overrides,
        target_ids=global_ids,
        input_dims=eeg_input_dims,
        default_output_dims=eeg_default_outputs,
        validate_direct_dim=True,
    )
    image_spec = _build_modality_adapter_spec(
        modality="image",
        default_config=image_default,
        overrides=image_overrides,
        target_ids=global_ids,
        input_dims=image_input_dims,
        default_output_dims=image_default_outputs,
        validate_direct_dim=True,
    )
    if fusion_mode == "score":
        for model_id in sorted(model_ids):
            eeg_dim = eeg_spec.resolved[model_id].resolved_output_dim
            image_dim = image_spec.resolved[model_id].resolved_output_dim
            if eeg_dim is not None and image_dim is not None and eeg_dim != image_dim:
                raise ValueError(
                    "Score-mode modality adapter output dims must match for each model: "
                    f"{model_id} has eeg={eeg_dim}, image={image_dim}."
                )

    text_spec = _build_modality_adapter_spec(
        modality="text",
        default_config=text_default,
        overrides={},
        target_ids={"global"},
        input_dims={"global": None},
        default_output_dims={"global": feature_dim},
        validate_direct_dim=False,
    )
    return {"eeg": eeg_spec, "image": image_spec, "text": text_spec}
