from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

import numpy as np

from module.profile_utils import expand_env_placeholders


SUPPORTED_SOURCE_PLACEHOLDERS = {"family", "backbone", "layer", "prior"}

@dataclass(frozen=True)
class ImageFeatureSourceSpec:
    candidate_index: int
    model_index: int
    layer_index: int
    prior_index: int
    family: str
    backbone: str
    layer: str
    prior: str
    model_id: str
    layer_id: str
    prior_id: str
    path: str
    train_path: str
    test_path: str
    feature_dim: int | None

def assert_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"`{field_name}` must be a mapping.")
    return value


def check_unknown_fields(field_name: str, value: dict[str, Any], supported_fields: set[str]) -> None:
    unknown_fields = sorted(set(value) - supported_fields)
    if unknown_fields:
        raise ValueError(
            f"Unsupported fields in `{field_name}`: {unknown_fields}. "
            f"Supported fields: {sorted(supported_fields)}"
        )


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{field_name}` must be a non-empty string.")
    return value


def _assert_non_empty_list(value: Any, field_name: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"`{field_name}` must be a non-empty list.")
    return value


def _validate_feature_dir(dir_path: str, expected_files: list[str], arg_name: str, errors: list[str]) -> None:
    if not dir_path:
        return
    if not os.path.isdir(dir_path):
        errors.append(f"`{arg_name}` points to a missing directory: {dir_path}")
        return
    missing_files = [
        filename for filename in expected_files if not os.path.isfile(os.path.join(dir_path, filename))
    ]
    if missing_files:
        errors.append(f"`{arg_name}` is missing required files {missing_files} in {dir_path}")


def _load_feature_dim(file_path: str, arg_name: str, errors: list[str]) -> int | None:
    try:
        feature_array = np.load(file_path, mmap_mode="r")
    except Exception as exc:
        errors.append(f"Failed to read `{arg_name}` from {file_path}: {exc}")
        return None
    if feature_array.ndim < 1:
        errors.append(f"`{arg_name}` at {file_path} must be at least 1D.")
        return None
    feature_dim = int(feature_array.shape[-1])
    del feature_array
    return feature_dim


def _load_dir_feature_dim(dir_path: str, expected_files: list[str], arg_name: str, errors: list[str]) -> int | None:
    if not dir_path or not os.path.isdir(dir_path):
        return None
    file_paths = {filename: os.path.join(dir_path, filename) for filename in expected_files}
    if any(not os.path.isfile(path) for path in file_paths.values()):
        return None
    feature_dims = {}
    for filename, path in file_paths.items():
        feature_dim = _load_feature_dim(path, f"{arg_name}/{filename}", errors)
        if feature_dim is not None:
            feature_dims[filename] = feature_dim
    if not feature_dims:
        return None
    unique_dims = set(feature_dims.values())
    if len(unique_dims) != 1:
        dims_str = ", ".join(f"{filename}={dim}" for filename, dim in feature_dims.items())
        errors.append(f"`{arg_name}` has inconsistent feature dimensions across files: {dims_str}")
        return None
    return next(iter(unique_dims))


def _source_id(*parts: str) -> str:
    return "/".join(parts)


def _make_image_source_spec(
    *,
    candidate_index: int,
    model_index: int,
    layer_index: int,
    prior_index: int,
    family: str,
    backbone: str,
    layer: str,
    prior: str,
    path: str,
    validate_feature_files: bool,
    errors: list[str],
    field_name: str,
) -> ImageFeatureSourceSpec:
    model_id = _source_id(family, backbone)
    layer_id = _source_id(family, backbone, layer)
    prior_id = _source_id(family, backbone, layer, prior)
    feature_dim = None
    if validate_feature_files:
        feature_dim = _load_dir_feature_dim(path, ["train.npy", "test.npy"], field_name, errors)
        if feature_dim is None:
            _validate_feature_dir(path, ["train.npy", "test.npy"], field_name, errors)

    return ImageFeatureSourceSpec(
        candidate_index=candidate_index,
        model_index=model_index,
        layer_index=layer_index,
        prior_index=prior_index,
        family=family,
        backbone=backbone,
        layer=layer,
        prior=prior,
        model_id=model_id,
        layer_id=layer_id,
        prior_id=prior_id,
        path=path,
        train_path=os.path.join(path, "train.npy"),
        test_path=os.path.join(path, "test.npy"),
        feature_dim=feature_dim,
    )


def _validate_unique_source_ids(sources: list[ImageFeatureSourceSpec]) -> None:
    seen_layer_ids: set[str] = set()
    seen_prior_ids: set[str] = set()
    for source in sources:
        if source.layer_id in seen_layer_ids and source.prior_index == 0:
            raise ValueError(f"Duplicate layer ID in image sources: `{source.layer_id}`.")
        seen_layer_ids.add(source.layer_id)
        if source.prior_id in seen_prior_ids:
            raise ValueError(f"Duplicate prior ID in image sources: `{source.prior_id}`.")
        seen_prior_ids.add(source.prior_id)


def _build_source_tree(sources: list[ImageFeatureSourceSpec]) -> dict[str, Any]:
    tree: dict[str, Any] = {"models": []}
    model_map: dict[str, dict[str, Any]] = {}
    layer_map: dict[str, dict[str, Any]] = {}
    for source in sources:
        model_entry = model_map.get(source.model_id)
        if model_entry is None:
            model_entry = {
                "family": source.family,
                "backbone": source.backbone,
                "model_id": source.model_id,
                "model_index": source.model_index,
                "layers": [],
            }
            model_map[source.model_id] = model_entry
            tree["models"].append(model_entry)

        layer_entry = layer_map.get(source.layer_id)
        if layer_entry is None:
            layer_entry = {
                "layer": source.layer,
                "layer_id": source.layer_id,
                "layer_index": source.layer_index,
                "priors": [],
            }
            layer_map[source.layer_id] = layer_entry
            model_entry["layers"].append(layer_entry)

        layer_entry["priors"].append(
            {
                "prior": source.prior,
                "prior_id": source.prior_id,
                "prior_index": source.prior_index,
                "candidate_index": source.candidate_index,
            }
        )
    return tree


def _parse_target_image_sources(
    image_features: dict[str, Any],
    env_defaults: dict[str, Any],
    *,
    validate_feature_files: bool,
    errors: list[str],
) -> tuple[list[ImageFeatureSourceSpec], dict[str, Any], bool]:
    check_unknown_fields(
        "image_features",
        image_features,
        {"source_path", "source_feature_l2norm", "sources", "fusion"},
    )
    source_path = assert_mapping(image_features.get("source_path"), "image_features.source_path")
    check_unknown_fields("image_features.source_path", source_path, {"root", "template"})
    root = _require_non_empty_string(source_path.get("root"), "image_features.source_path.root")
    root = expand_env_placeholders(root, env_defaults, config_label="training profile")
    template = source_path.get("template", "{family}/{backbone}/{layer}/{prior}")
    template = _require_non_empty_string(template, "image_features.source_path.template")
    placeholders = set(re.findall(r"\{([^{}]+)\}", template))
    unsupported_placeholders = sorted(placeholders - SUPPORTED_SOURCE_PLACEHOLDERS)
    if unsupported_placeholders:
        raise ValueError(
            "`image_features.source_path.template` contains unsupported placeholders: "
            f"{unsupported_placeholders}."
        )

    source_root = assert_mapping(image_features.get("sources"), "image_features.sources")
    check_unknown_fields("image_features.sources", source_root, {"models"})
    model_specs = _assert_non_empty_list(source_root.get("models"), "image_features.sources.models")

    sources: list[ImageFeatureSourceSpec] = []
    seen_model_ids: set[str] = set()
    seen_layer_ids: set[str] = set()
    for model_index, model in enumerate(model_specs):
        model_field = f"image_features.sources.models[{model_index}]"
        model_mapping = assert_mapping(model, model_field)
        check_unknown_fields(model_field, model_mapping, {"family", "backbone", "layers"})
        family = _require_non_empty_string(model_mapping.get("family"), f"{model_field}.family")
        backbone = _require_non_empty_string(model_mapping.get("backbone"), f"{model_field}.backbone")
        model_id = _source_id(family, backbone)
        if model_id in seen_model_ids:
            raise ValueError(f"Duplicate model ID in image sources: `{model_id}`.")
        seen_model_ids.add(model_id)

        layer_specs = _assert_non_empty_list(model_mapping.get("layers"), f"{model_field}.layers")
        for layer_index, layer_spec in enumerate(layer_specs):
            layer_field = f"{model_field}.layers[{layer_index}]"
            layer_mapping = assert_mapping(layer_spec, layer_field)
            check_unknown_fields(layer_field, layer_mapping, {"layer", "priors"})
            layer = _require_non_empty_string(layer_mapping.get("layer"), f"{layer_field}.layer")
            layer_id = _source_id(family, backbone, layer)
            if layer_id in seen_layer_ids:
                raise ValueError(f"Duplicate layer ID in image sources: `{layer_id}`.")
            seen_layer_ids.add(layer_id)

            priors = _assert_non_empty_list(layer_mapping.get("priors"), f"{layer_field}.priors")
            for prior_index, prior_spec in enumerate(priors):
                prior_field = f"{layer_field}.priors[{prior_index}]"
                explicit_path = None
                if isinstance(prior_spec, str):
                    prior = _require_non_empty_string(prior_spec, prior_field)
                else:
                    prior_mapping = assert_mapping(prior_spec, prior_field)
                    check_unknown_fields(prior_field, prior_mapping, {"prior", "path"})
                    prior = _require_non_empty_string(prior_mapping.get("prior"), f"{prior_field}.prior")
                    if prior_mapping.get("path") not in (None, ""):
                        explicit_path = expand_env_placeholders(
                            _require_non_empty_string(prior_mapping.get("path"), f"{prior_field}.path"),
                            env_defaults,
                            config_label="training profile",
                        )
                path = explicit_path or os.path.join(
                    root,
                    template.format(family=family, backbone=backbone, layer=layer, prior=prior),
                )
                sources.append(
                    _make_image_source_spec(
                        candidate_index=len(sources),
                        model_index=model_index,
                        layer_index=layer_index,
                        prior_index=prior_index,
                        family=family,
                        backbone=backbone,
                        layer=layer,
                        prior=prior,
                        path=path,
                        validate_feature_files=validate_feature_files,
                        errors=errors,
                        field_name=prior_field,
                    )
                )

    source_feature_l2norm = image_features.get("source_feature_l2norm", False)
    if not isinstance(source_feature_l2norm, bool):
        raise ValueError("`image_features.source_feature_l2norm` must be a boolean.")

    _validate_unique_source_ids(sources)
    return sources, {"root": root, "template": template}, source_feature_l2norm

def _group_sources_by_layer(sources: list[ImageFeatureSourceSpec]) -> dict[str, list[ImageFeatureSourceSpec]]:
    grouped: dict[str, list[ImageFeatureSourceSpec]] = {}
    for source in sources:
        grouped.setdefault(source.layer_id, []).append(source)
    return grouped


def _group_layers_by_model(sources: list[ImageFeatureSourceSpec]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for source in sources:
        layer_ids = grouped.setdefault(source.model_id, [])
        if source.layer_id not in layer_ids:
            layer_ids.append(source.layer_id)
    return grouped


def _unique_known_dim(values: list[int | None], context: str) -> int | None:
    known_values = [int(value) for value in values if value is not None]
    if not known_values:
        return None
    unique_values = sorted(set(known_values))
    if len(unique_values) != 1:
        raise ValueError(f"`{context}` requires matching feature dims, got {values}.")
    return unique_values[0]


def _resolve_fixed_fusion_index(config: dict[str, Any], item_count: int, field_name: str) -> int:
    fixed = config.get("fixed") if isinstance(config.get("fixed"), dict) else {}
    index = fixed.get("index", 0)
    if not isinstance(index, int) or isinstance(index, bool):
        raise ValueError(f"`{field_name}.fixed.index` must be an integer.")
    if index < 0 or index >= item_count:
        raise ValueError(f"`{field_name}.fixed.index` {index} is out of range for {item_count} items.")
    return int(index)


def _resolve_known_fusion_output_dim(
    fusion_config: dict[str, Any],
    item_dims: list[int | None],
    *,
    context: str,
    field_name: str,
) -> int | None:
    fusion_type = fusion_config.get("type", "mean")
    if fusion_type == "fixed":
        return item_dims[_resolve_fixed_fusion_index(fusion_config, len(item_dims), field_name)]
    return _unique_known_dim(item_dims, context)
