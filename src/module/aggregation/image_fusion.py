from __future__ import annotations

from numbers import Integral
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter import build_adapter_set, resolve_adapter_output_dim

from .fusion_level import (
    _FusionLevel,
    _module_key,
    _resolve_fixed_index,
    _split_image_candidates,
    _stack_same_dim,
    _unique_dim,
    _validate_positive_int,
)


class HierarchicalImageFusion(nn.Module):
    def __init__(
        self,
        *,
        runtime_specs: dict[str, Any],
        candidate_feature_dims: list[int],
        eeg_latent_dim: int,
        text_feature_dim: int,
        feature_dim: int,
        use_text_branch: bool = True,
    ):
        super().__init__()
        if not isinstance(runtime_specs, dict):
            raise ValueError("`runtime_specs` must be a mapping.")
        self.runtime_specs = runtime_specs
        self.image_feature_spec = runtime_specs.get("image_features") or {}
        self.fusion_spec = runtime_specs.get("fusion") or {}
        self.modality_adapter_spec = runtime_specs.get("modality_adapters") or {}
        self.train_config = self.fusion_spec.get("train") or {}
        self.mode = (self.train_config.get("model_level") or {}).get("mode", self.fusion_spec.get("mode", "feature"))
        if self.mode not in {"feature", "score"}:
            raise ValueError("Hierarchical image fusion mode must be `feature` or `score`.")
        self.eeg_latent_dim = _validate_positive_int(eeg_latent_dim, "eeg_latent_dim")
        self.feature_dim = _validate_positive_int(feature_dim, "feature_dim")
        self.use_text_branch = bool(use_text_branch)
        self.text_feature_dim = (
            _validate_positive_int(text_feature_dim, "text_feature_dim")
            if self.use_text_branch
            else None
        )

        self.sources = sorted(
            list(self.image_feature_spec.get("sources") or []),
            key=lambda source: source["candidate_index"],
        )
        if not self.sources:
            raise ValueError("Hierarchical image fusion requires at least one image source.")
        if len(candidate_feature_dims) != len(self.sources):
            raise ValueError(
                "Candidate feature dims must match source count: "
                f"expected {len(self.sources)}, got {len(candidate_feature_dims)}."
            )
        self.candidate_feature_dims = [int(dim) for dim in candidate_feature_dims]
        self.source_by_prior_id = {source["prior_id"]: source for source in self.sources}
        self.source_by_candidate_index = {source["candidate_index"]: source for source in self.sources}

        self.models = self._build_tree_models()
        self.layers = [layer for model in self.models for layer in model["layers"]]
        self.layer_by_id = {layer["layer_id"]: layer for layer in self.layers}
        self.model_by_id = {model["model_id"]: model for model in self.models}
        self.model_ids = [model["model_id"] for model in self.models]
        auxiliary_loss_config = self._parse_auxiliary_loss_config()
        self.auxiliary_loss_enabled = auxiliary_loss_config["enabled"]
        self.auxiliary_loss_weight = auxiliary_loss_config["weight"]
        self.auxiliary_loss_type = auxiliary_loss_config["type"]
        if self.auxiliary_loss_enabled and self.auxiliary_loss_type == "scalar_weight":
            self.auxiliary_loss_logits = nn.Parameter(torch.zeros(len(self.model_ids)), requires_grad=True)
        else:
            self.auxiliary_loss_logits = None

        self.prior_adapters, prior_output_dims = self._build_source_adapters(
            level="prior",
            input_dims={
                source["prior_id"]: self.candidate_feature_dims[source["candidate_index"]]
                for source in self.sources
            },
            default_output_dims={},
            shared_key_fn=lambda prior_id: self.source_by_prior_id[prior_id]["layer_id"],
        )
        self.default_token_parameter_keys = {}
        self.default_token_ids_by_layer = {}
        self.default_token_dims_by_layer = {}
        default_token_parameters = {}
        default_token_config = self._default_token_config()
        if default_token_config["enabled"]:
            token_count = default_token_config["count"]
            token_dim_override = default_token_config["dim"]
            for layer_idx, layer in enumerate(self.layers):
                layer_id = layer["layer_id"]
                prior_dims = [prior_output_dims[prior["prior_id"]] for prior in layer["priors"]]
                token_dim = token_dim_override or _unique_dim(
                    prior_dims,
                    context=f"default tokens for `{layer_id}`",
                )
                parameter_key = f"layer_{layer_idx}_{_module_key(layer_id)}"
                parameter = nn.Parameter(torch.empty(token_count, token_dim))
                nn.init.normal_(parameter, mean=0.0, std=0.02)
                default_token_parameters[parameter_key] = parameter
                self.default_token_parameter_keys[layer_id] = parameter_key
                self.default_token_ids_by_layer[layer_id] = [
                    f"{layer_id}/default_token_{token_idx}"
                    for token_idx in range(token_count)
                ]
                self.default_token_dims_by_layer[layer_id] = [token_dim] * token_count
        self.default_tokens = nn.ParameterDict(default_token_parameters)

        layer_input_dims = {}
        for layer in self.layers:
            layer_id = layer["layer_id"]
            prior_item_dims = [
                prior_output_dims[prior["prior_id"]]
                for prior in layer["priors"]
            ] + self.default_token_dims_by_layer.get(layer_id, [])
            layer_input_dims[layer_id] = self._resolve_fusion_output_dim(
                self.train_config.get("prior_level") or {"type": "mean"},
                prior_item_dims,
            )
        self.prior_fusions = nn.ModuleDict(
            {
                layer["layer_id"]: _FusionLevel(
                    level_name="prior",
                    target_id=layer["layer_id"],
                    fusion_config=self.train_config.get("prior_level") or {"type": "mean"},
                    item_ids=[
                        prior["prior_id"]
                        for prior in layer["priors"]
                    ] + self.default_token_ids_by_layer.get(layer["layer_id"], []),
                    item_dims=[
                        prior_output_dims[prior["prior_id"]]
                        for prior in layer["priors"]
                    ] + self.default_token_dims_by_layer.get(layer["layer_id"], []),
                )
                for layer in self.layers
            }
        )

        self.layer_adapters, layer_adapter_output_dims = self._build_source_adapters(
            level="layer",
            input_dims=layer_input_dims,
            default_output_dims={},
            shared_key_fn=lambda layer_id: self.layer_by_id[layer_id]["model_id"],
        )
        model_input_dims = {
            model["model_id"]: self._resolve_fusion_output_dim(
                self.train_config.get("layer_level") or {"type": "mean"},
                [
                    layer_adapter_output_dims[layer["layer_id"]]
                    for layer in model["layers"]
                ],
            )
            for model in self.models
        }
        self.layer_fusions = nn.ModuleDict(
            {
                model["model_id"]: _FusionLevel(
                    level_name="layer",
                    target_id=model["model_id"],
                    fusion_config=self.train_config.get("layer_level") or {"type": "mean"},
                    item_ids=[layer["layer_id"] for layer in model["layers"]],
                    item_dims=[
                        layer_adapter_output_dims[layer["layer_id"]]
                        for layer in model["layers"]
                    ],
                )
                for model in self.models
            }
        )

        self.model_input_dims = model_input_dims
        self.flat_concat = (self.train_config.get("model_level") or {}).get("type") == "flat_concat"
        self.flat_scalar_weight = (self.train_config.get("model_level") or {}).get("type") == "flat_scalar_weight"
        if self.mode == "feature":
            self.model_adapters, model_adapter_output_dims = self._build_source_adapters(
                level="model",
                input_dims=model_input_dims,
                default_output_dims={},
                shared_key_fn=lambda _model_id: "all_models",
            )
            if self.auxiliary_loss_enabled:
                _unique_dim(
                    [model_adapter_output_dims[model_id] for model_id in self.model_ids],
                    context="model auxiliary loss inputs",
                )
            if self.flat_concat:
                self.model_fusion = None
                image_input_dim = sum(prior_output_dims.values())
            elif self.flat_scalar_weight:
                self.model_fusion = _FusionLevel(
                    level_name="model",
                    target_id="global",
                    fusion_config={"type": "scalar_weight"},
                    item_ids=[source["prior_id"] for source in self.sources],
                    item_dims=[prior_output_dims[source["prior_id"]] for source in self.sources],
                )
                image_input_dim = self.model_fusion.output_dim
            else:
                self.model_fusion = _FusionLevel(
                    level_name="model",
                    target_id="global",
                    fusion_config=self.train_config.get("model_level") or {"type": "mean"},
                    item_ids=self.model_ids,
                    item_dims=[model_adapter_output_dims[model_id] for model_id in self.model_ids],
                )
                image_input_dim = self.model_fusion.output_dim
            self.image_modality_adapters, self.image_output_dims = self._build_modality_adapters(
                modality="image",
                target_input_dims={"global": image_input_dim},
                default_output_dims={"global": self.feature_dim},
            )
            self.eeg_modality_adapters, self.eeg_output_dims = self._build_modality_adapters(
                modality="eeg",
                target_input_dims={"global": self.eeg_latent_dim},
                default_output_dims={"global": self.feature_dim},
            )
        else:
            self.model_adapters = None
            self.model_fusion = None
            self.image_modality_adapters, self.image_output_dims = self._build_modality_adapters(
                modality="image",
                target_input_dims=model_input_dims,
                default_output_dims=model_input_dims,
            )
            self.eeg_modality_adapters, self.eeg_output_dims = self._build_modality_adapters(
                modality="eeg",
                target_input_dims={model_id: self.eeg_latent_dim for model_id in self.model_ids},
                default_output_dims=self.image_output_dims,
            )
            for model_id in self.model_ids:
                if self.eeg_output_dims[model_id] != self.image_output_dims[model_id]:
                    raise ValueError(
                        "Score-mode EEG and image modality adapter dims must match: "
                        f"{model_id} has eeg={self.eeg_output_dims[model_id]}, "
                        f"image={self.image_output_dims[model_id]}."
                    )
            self._build_score_model_fusion()

        if self.use_text_branch:
            self.text_modality_adapters, self.text_output_dims = self._build_modality_adapters(
                modality="text",
                target_input_dims={"global": self.text_feature_dim},
                default_output_dims={"global": self.feature_dim},
            )
        else:
            self.text_modality_adapters = None
            self.text_output_dims = {}

    def _parse_auxiliary_loss_config(self) -> dict[str, Any]:
        raw_model_level = self.train_config.get("model_level")
        model_level = raw_model_level if isinstance(raw_model_level, dict) else {}
        config = model_level.get("auxiliary_loss")
        if config is None:
            return {"enabled": False, "weight": 0.0, "type": "scalar_weight"}
        if not isinstance(config, dict):
            raise ValueError("`model_level.auxiliary_loss` must be a mapping.")
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("`model_level.auxiliary_loss.enabled` must be a boolean.")
        weight = config.get("weight", 0.0)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or float(weight) < 0:
            raise ValueError("`model_level.auxiliary_loss.weight` must be a non-negative number.")
        loss_type = config.get("type", "scalar_weight")
        if not isinstance(loss_type, str) or loss_type not in {"mean", "scalar_weight"}:
            raise ValueError("`model_level.auxiliary_loss.type` must be `mean` or `scalar_weight`.")
        return {"enabled": bool(enabled), "weight": float(weight), "type": loss_type}

    def _default_token_config(self) -> dict[str, Any]:
        config = self.train_config.get("default_tokens")
        if config is None:
            return {"enabled": False, "count": 0, "dim": None}
        if not isinstance(config, dict):
            raise ValueError("`default_tokens` must be a mapping.")
        enabled = bool(config.get("enabled", False))
        count = config.get("count", 0)
        dim = config.get("dim")
        if not enabled:
            return {"enabled": False, "count": 0, "dim": None}
        token_count = _validate_positive_int(count, "default_tokens.count")
        token_dim = None if dim is None else _validate_positive_int(dim, "default_tokens.dim")
        return {"enabled": True, "count": token_count, "dim": token_dim}

    def trainable_parameter_counts_by_group(self) -> dict[str, int]:
        counts = {
            "source_adapter": 0,
            "fusion": 0,
            "modality_adapter": 0,
        }
        for parameter_name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter_name.startswith(("prior_adapters.", "layer_adapters.", "model_adapters.")):
                counts["source_adapter"] += parameter.numel()
            elif parameter_name.startswith(
                ("image_modality_adapters.", "eeg_modality_adapters.", "text_modality_adapters.")
            ):
                counts["modality_adapter"] += parameter.numel()
            else:
                counts["fusion"] += parameter.numel()
        return counts

    def uses_auxiliary_loss(self) -> bool:
        return bool(self.auxiliary_loss_enabled)

    def auxiliary_loss_weights(self, *, device=None, dtype=None) -> torch.Tensor:
        if not self.uses_auxiliary_loss():
            raise ValueError("Model auxiliary loss is not enabled.")
        if self.auxiliary_loss_type == "mean":
            return torch.full(
                (len(self.model_ids),),
                1.0 / len(self.model_ids),
                device=device,
                dtype=torch.float32 if dtype is None else dtype,
            )
        if self.auxiliary_loss_logits is None:
            raise ValueError("Scalar-weight model auxiliary loss is missing trainable logits.")
        logits = self.auxiliary_loss_logits
        if device is not None or dtype is not None:
            logits = logits.to(device=device, dtype=dtype)
        return torch.softmax(logits, dim=0)

    def _build_tree_models(self) -> list[dict[str, Any]]:
        tree = self.image_feature_spec.get("source_tree") or {}
        raw_models = tree.get("models") if isinstance(tree, dict) else None
        if not isinstance(raw_models, list) or not raw_models:
            raise ValueError("Image source tree must contain non-empty `models`.")
        models = []
        seen_candidates = []
        for model_idx, raw_model in enumerate(raw_models):
            model_id = raw_model.get("model_id") or raw_model.get("name")
            if not isinstance(model_id, str) or not model_id:
                raise ValueError(f"Image source model {model_idx} is missing `model_id`.")
            raw_layers = raw_model.get("layers")
            if not isinstance(raw_layers, list) or not raw_layers:
                raise ValueError(f"Image source model `{model_id}` must contain layers.")
            model = {"model_id": model_id, "layers": []}
            for layer_idx, raw_layer in enumerate(raw_layers):
                layer_id = raw_layer.get("layer_id") or raw_layer.get("name")
                if not isinstance(layer_id, str) or not layer_id:
                    raise ValueError(f"Image source model `{model_id}` layer {layer_idx} is missing `layer_id`.")
                raw_priors = raw_layer.get("priors")
                if not isinstance(raw_priors, list) or not raw_priors:
                    raise ValueError(f"Image source layer `{layer_id}` must contain priors.")
                layer = {"model_id": model_id, "layer_id": layer_id, "priors": []}
                for prior_idx, raw_prior in enumerate(raw_priors):
                    prior_id = raw_prior.get("prior_id") or raw_prior.get("name")
                    candidate_index = raw_prior.get("candidate_index")
                    if not isinstance(prior_id, str) or not prior_id:
                        raise ValueError(f"Image source layer `{layer_id}` prior {prior_idx} is missing `prior_id`.")
                    if not isinstance(candidate_index, Integral) or isinstance(candidate_index, bool):
                        raise ValueError(f"Image source prior `{prior_id}` is missing integer `candidate_index`.")
                    candidate_index = int(candidate_index)
                    if prior_id not in self.source_by_prior_id:
                        raise ValueError(f"Image source tree references unknown prior `{prior_id}`.")
                    seen_candidates.append(candidate_index)
                    layer["priors"].append({"prior_id": prior_id, "candidate_index": candidate_index})
                model["layers"].append(layer)
            models.append(model)
        expected = list(range(len(self.sources)))
        if sorted(seen_candidates) != expected:
            raise ValueError(
                "Image source tree candidate indices must cover all sources exactly once: "
                f"expected {expected}, got {sorted(seen_candidates)}."
            )
        return models

    def _resolve_fusion_output_dim(self, fusion_config: dict[str, Any], item_dims: list[int]) -> int:
        fusion_type = fusion_config.get("type", "mean")
        if fusion_type == "fixed":
            return item_dims[_resolve_fixed_index(fusion_config, len(item_dims))]
        return _unique_dim(item_dims, context=f"{fusion_type} fusion")

    def _source_adapter_group(self, level: str) -> dict[str, Any]:
        source_adapters = self.fusion_spec.get("source_adapters") or {}
        group = source_adapters.get(level) or {}
        if not isinstance(group, dict):
            raise ValueError(f"`fusion.source_adapters.{level}` must be a mapping.")
        return group

    def _concrete_adapter_spec(
        self,
        raw_spec: dict[str, Any],
        *,
        input_dim: int,
        default_output_dim: int | None,
    ) -> tuple[dict[str, Any], int]:
        spec = dict(raw_spec)
        spec["input_dim"] = input_dim
        resolved_output_dim = spec.get("resolved_output_dim")
        use_default_output_dim = (
            default_output_dim is not None
            and spec.get("output_dim") is None
            and spec.get("output_ratio") is None
            and (spec.get("type") != "direct" or resolved_output_dim is not None)
        )
        if resolved_output_dim is None or use_default_output_dim:
            spec["resolved_output_dim"] = resolve_adapter_output_dim(
                input_dim,
                output_dim=spec.get("output_dim"),
                output_ratio=spec.get("output_ratio"),
                default_output_dim=default_output_dim if use_default_output_dim else None,
            )
        output_dim = _validate_positive_int(spec["resolved_output_dim"], "resolved_output_dim")
        return spec, output_dim

    def _build_source_adapters(
        self,
        *,
        level: str,
        input_dims: dict[str, int],
        default_output_dims: dict[str, int | None],
        shared_key_fn,
    ):
        group = self._source_adapter_group(level)
        resolved = group.get("resolved") or {}
        if not isinstance(resolved, dict):
            raise ValueError(f"`fusion.source_adapters.{level}.resolved` must be a mapping.")
        missing_ids = sorted(set(input_dims) - set(resolved))
        if missing_ids:
            raise ValueError(f"Missing resolved {level} adapter specs for: {missing_ids}.")
        concrete_specs = {}
        output_dims = {}
        for target_id, input_dim in input_dims.items():
            spec, output_dim = self._concrete_adapter_spec(
                resolved[target_id],
                input_dim=input_dim,
                default_output_dim=default_output_dims.get(target_id),
            )
            concrete_specs[target_id] = spec
            output_dims[target_id] = output_dim
        adapters = build_adapter_set(
            concrete_specs,
            shared=bool(group.get("shared", False)),
            shared_key_fn=shared_key_fn,
        )
        return adapters, output_dims

    def _modality_group(self, modality: str) -> dict[str, Any]:
        group = self.modality_adapter_spec.get(modality) or {}
        if not isinstance(group, dict):
            raise ValueError(f"`modality_adapters.{modality}` must be a mapping.")
        return group

    def _build_modality_adapters(
        self,
        *,
        modality: str,
        target_input_dims: dict[str, int],
        default_output_dims: dict[str, int | None],
    ):
        group = self._modality_group(modality)
        resolved = group.get("resolved") or {}
        if not isinstance(resolved, dict):
            raise ValueError(f"`modality_adapters.{modality}.resolved` must be a mapping.")
        missing_ids = sorted(set(target_input_dims) - set(resolved))
        if missing_ids:
            raise ValueError(f"Missing resolved {modality} modality adapter specs for: {missing_ids}.")
        concrete_specs = {}
        output_dims = {}
        for target_id, input_dim in target_input_dims.items():
            spec, output_dim = self._concrete_adapter_spec(
                resolved[target_id],
                input_dim=input_dim,
                default_output_dim=default_output_dims.get(target_id),
            )
            concrete_specs[target_id] = spec
            output_dims[target_id] = output_dim
        return build_adapter_set(concrete_specs, shared=False), output_dims

    def _build_score_model_fusion(self) -> None:
        model_level = self.train_config.get("model_level") or {}
        model_type = model_level.get("type", "score_scalar")
        if model_type not in {"score_mean", "score_scalar"}:
            raise ValueError("Score mode `model_level.type` must be `score_mean` or `score_scalar`.")
        residual = model_level.get("residual")
        if isinstance(residual, dict):
            eeg_enabled = isinstance(residual.get("eeg"), dict) and residual["eeg"].get("enabled") is True
            subject_enabled = isinstance(residual.get("subject"), dict) and residual["subject"].get("enabled") is True
            if eeg_enabled or subject_enabled:
                raise ValueError("`model_level.residual` is no longer supported.")
        self.score_model_level = model_type
        if model_type == "score_scalar":
            self.score_model_logits = nn.Parameter(torch.zeros(len(self.model_ids)), requires_grad=True)
        else:
            self.register_buffer("score_model_logits", torch.zeros(len(self.model_ids)))
        self._last_score_model_weights = None

    def _default_token_features(self, layer_id: str, reference: torch.Tensor) -> list[torch.Tensor]:
        parameter_key = self.default_token_parameter_keys.get(layer_id)
        if parameter_key is None:
            return []
        tokens = self.default_tokens[parameter_key].to(device=reference.device, dtype=reference.dtype)
        batch_size = reference.shape[0]
        return [
            tokens[token_idx].view(1, -1).expand(batch_size, -1)
            for token_idx in range(tokens.shape[0])
        ]

    def _compute_source_model_embeddings(self, imgs_feature, *, sample_indices=None) -> list[torch.Tensor]:
        input_candidates = _split_image_candidates(imgs_feature)
        if len(input_candidates) != len(self.sources):
            raise ValueError(
                f"Hierarchical image fusion expected {len(self.sources)} candidates, got {len(input_candidates)}."
            )
        prior_features = {}
        for source in self.sources:
            candidate = input_candidates[source["candidate_index"]]
            expected_dim = self.candidate_feature_dims[source["candidate_index"]]
            if candidate.shape[-1] != expected_dim:
                raise ValueError(
                    f"Candidate `{source['prior_id']}` expected dim {expected_dim}, "
                    f"got {candidate.shape[-1]}."
                )
            prior_features[source["prior_id"]] = self.prior_adapters(source["prior_id"], candidate)

        prior_level = self.train_config.get("prior_level") or {}
        layer_features = {}
        for layer in self.layers:
            items = [prior_features[prior["prior_id"]] for prior in layer["priors"]]
            items.extend(self._default_token_features(layer["layer_id"], items[0]))
            if prior_level.get("l2norm", False):
                items = [F.normalize(item, p=2, dim=-1) for item in items]
            layer_feature = self.prior_fusions[layer["layer_id"]](items, sample_indices=sample_indices)
            layer_features[layer["layer_id"]] = self.layer_adapters(layer["layer_id"], layer_feature)

        layer_level = self.train_config.get("layer_level") or {}
        model_features = {}
        for model in self.models:
            items = [layer_features[layer["layer_id"]] for layer in model["layers"]]
            if layer_level.get("l2norm", False):
                items = [F.normalize(item, p=2, dim=-1) for item in items]
            model_features[model["model_id"]] = self.layer_fusions[model["model_id"]](items)
        return [model_features[model_id] for model_id in self.model_ids]

    def encode_feature(self, imgs_feature, *, sample_indices=None) -> torch.Tensor:
        return self.compute_feature_training_outputs(
            imgs_feature,
            sample_indices=sample_indices,
            include_model_features=False,
        )["image_feature"]

    def compute_feature_training_outputs(
        self,
        imgs_feature,
        *,
        sample_indices=None,
        include_model_features: bool = True,
    ) -> dict[str, Any]:
        if self.mode != "feature":
            raise ValueError("Feature training outputs are only available in feature mode.")
        if self.flat_concat:
            candidates = _split_image_candidates(imgs_feature)
            image_feature = torch.cat(
                [
                    self.prior_adapters(source["prior_id"], candidates[source["candidate_index"]])
                    for source in self.sources
                ],
                dim=-1,
            )
            return {"image_feature": self.image_modality_adapters("global", image_feature)}
        if self.flat_scalar_weight:
            candidates = _split_image_candidates(imgs_feature)
            image_feature = self.model_fusion(
                [
                    self.prior_adapters(source["prior_id"], candidates[source["candidate_index"]])
                    for source in self.sources
                ]
            )
            return {"image_feature": self.image_modality_adapters("global", image_feature)}
        model_features = self._compute_source_model_embeddings(imgs_feature, sample_indices=sample_indices)
        model_level = self.train_config.get("model_level") or {}
        model_items = [
            self.model_adapters(model_id, model_feature)
            for model_id, model_feature in zip(self.model_ids, model_features)
        ]
        if model_level.get("l2norm", False):
            model_items = [F.normalize(item, p=2, dim=-1) for item in model_items]
        image_feature = self.model_fusion(model_items)
        outputs = {"image_feature": self.image_modality_adapters("global", image_feature)}
        if include_model_features:
            outputs["model_image_features"] = [
                self.image_modality_adapters("global", model_item)
                for model_item in model_items
            ]
        return outputs

    def encode_image(self, imgs_feature, *, sample_indices=None):
        if self.mode == "feature":
            return self.encode_feature(imgs_feature, sample_indices=sample_indices)
        model_features = self._compute_source_model_embeddings(imgs_feature, sample_indices=sample_indices)
        return [
            self.image_modality_adapters(model_id, model_feature)
            for model_id, model_feature in zip(self.model_ids, model_features)
        ]

    def encode_eeg(self, eeg_feature: torch.Tensor):
        if eeg_feature.ndim != 2 or eeg_feature.shape[-1] != self.eeg_latent_dim:
            raise ValueError(
                f"`eeg_feature` must have shape [B, {self.eeg_latent_dim}], "
                f"got {tuple(eeg_feature.shape)}."
            )
        if self.mode == "feature":
            return self.eeg_modality_adapters("global", eeg_feature)
        return [
            self.eeg_modality_adapters(model_id, eeg_feature)
            for model_id in self.model_ids
        ]

    def encode_text(self, text_feature: torch.Tensor) -> torch.Tensor:
        if not self.use_text_branch:
            return text_feature
        if text_feature.ndim != 2:
            raise ValueError(f"`text_feature` must have shape [B, D], got {tuple(text_feature.shape)}.")
        return self.text_modality_adapters("global", text_feature)

    def compute_model_weights(self, eeg_feature: torch.Tensor) -> torch.Tensor:
        if self.mode != "score":
            raise ValueError("Model score weights are only available in score mode.")
        batch_size = eeg_feature.shape[0]
        logits = self.score_model_logits.to(device=eeg_feature.device, dtype=eeg_feature.dtype).view(1, -1)
        weights = torch.softmax(logits.expand(batch_size, -1), dim=1)
        self._last_score_model_weights = weights.detach()
        return weights

    def compute_score_matrix_from_embeddings(
        self,
        eeg_feature: torch.Tensor,
        model_image_embeddings: list[torch.Tensor],
        *,
        logit_scale=None,
        return_model_scores: bool = False,
    ) -> torch.Tensor:
        if self.mode != "score":
            raise ValueError("Score matrix computation is only available in score mode.")
        if len(model_image_embeddings) != len(self.model_ids):
            raise ValueError(
                f"Expected {len(self.model_ids)} model image embeddings, got {len(model_image_embeddings)}."
            )
        eeg_embeddings = self.encode_eeg(eeg_feature)
        model_weights = self.compute_model_weights(eeg_feature)
        final_score = None
        model_scores = []
        for model_idx, (model_id, eeg_embedding, image_embedding) in enumerate(
            zip(self.model_ids, eeg_embeddings, model_image_embeddings)
        ):
            image_embedding = image_embedding.to(device=eeg_feature.device, dtype=eeg_feature.dtype)
            if image_embedding.ndim != 2:
                raise ValueError(
                    f"Image embedding for `{model_id}` must have shape [B, D], "
                    f"got {tuple(image_embedding.shape)}."
                )
            if image_embedding.shape[-1] != eeg_embedding.shape[-1]:
                raise ValueError(
                    f"Score embedding dims for `{model_id}` must match: "
                    f"eeg={eeg_embedding.shape[-1]}, image={image_embedding.shape[-1]}."
                )
            model_score = torch.matmul(eeg_embedding, image_embedding.T)
            if return_model_scores:
                model_scores.append(model_score * logit_scale if logit_scale is not None else model_score)
            if self.score_model_level == "score_mean":
                weighted_score = model_score / len(self.model_ids)
            else:
                weighted_score = model_score * model_weights[:, model_idx].unsqueeze(1)
            final_score = weighted_score if final_score is None else final_score + weighted_score
        if logit_scale is not None:
            final_score = final_score * logit_scale
        if return_model_scores:
            return final_score, model_scores
        return final_score

    def compute_score_matrix(
        self,
        eeg_feature: torch.Tensor,
        imgs_feature,
        *,
        logit_scale=None,
        sample_indices=None,
    ) -> torch.Tensor:
        model_image_embeddings = self.encode_image(imgs_feature, sample_indices=sample_indices)
        return self.compute_score_matrix_from_embeddings(
            eeg_feature,
            model_image_embeddings,
            logit_scale=logit_scale,
        )

    def compute_score_training_outputs(
        self,
        eeg_feature: torch.Tensor,
        imgs_feature,
        *,
        logit_scale=None,
        sample_indices=None,
        include_model_scores: bool = True,
    ) -> dict[str, Any]:
        model_image_embeddings = self.encode_image(imgs_feature, sample_indices=sample_indices)
        score_output = self.compute_score_matrix_from_embeddings(
            eeg_feature,
            model_image_embeddings,
            logit_scale=logit_scale,
            return_model_scores=include_model_scores,
        )
        if include_model_scores:
            score_matrix, model_score_matrices = score_output
            return {"score_matrix": score_matrix, "model_score_matrices": model_score_matrices}
        return {"score_matrix": score_output}

    def forward(self, imgs_feature, eeg_feature=None, *, logit_scale=None, sample_indices=None):
        if eeg_feature is None:
            return self.encode_image(imgs_feature, sample_indices=sample_indices)
        if self.mode == "feature":
            return self.encode_feature(imgs_feature, sample_indices=sample_indices)
        return self.compute_score_matrix(
            eeg_feature,
            imgs_feature,
            logit_scale=logit_scale,
            sample_indices=sample_indices,
        )

    def uses_confidence_interval(self) -> bool:
        return any(fusion.type == "confidence_interval" for fusion in self.prior_fusions.values())

    def bind_confidence_interval_state(self, state) -> None:
        for fusion in self.prior_fusions.values():
            if fusion.type == "confidence_interval":
                fusion.set_confidence_interval_state(state)
