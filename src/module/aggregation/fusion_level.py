from __future__ import annotations

import re
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F



DEFAULT_LAYER_ATTENTION_HIDDEN_DIM = 256
DEFAULT_LAYER_ATTENTION_DROPOUT = 0.0
DEFAULT_LAYER_ATTENTION_TEMPERATURE = 1.0


def _module_key(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_")
    return value or "unknown"


def _validate_positive_int(value: Any, field_name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be an integer.")
    if int(value) <= 0:
        raise ValueError(f"`{field_name}` must be greater than 0.")
    return int(value)


def _validate_dropout(value: Any, field_name: str) -> float:
    if value is None:
        value = 0.0
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be a number.")
    value = float(value)
    if not 0 <= value < 1:
        raise ValueError(f"`{field_name}` must be in [0, 1).")
    return value


def _split_image_candidates(imgs_feature) -> list[torch.Tensor]:
    if isinstance(imgs_feature, (list, tuple)):
        if not imgs_feature:
            raise ValueError("Expected at least one image feature candidate.")
        candidates = list(imgs_feature)
        batch_size = None
        for candidate_idx, candidate in enumerate(candidates):
            if not torch.is_tensor(candidate):
                raise ValueError(
                    f"Image candidate {candidate_idx} must be a torch.Tensor, "
                    f"got {type(candidate).__name__}."
                )
            if candidate.ndim != 2:
                raise ValueError(
                    f"Image candidate {candidate_idx} must have shape [B, D], "
                    f"got {tuple(candidate.shape)}."
                )
            if batch_size is None:
                batch_size = candidate.shape[0]
            elif candidate.shape[0] != batch_size:
                raise ValueError("All image candidates must share the same batch size.")
        return candidates

    if not torch.is_tensor(imgs_feature):
        raise ValueError(
            "`imgs_feature` must be a tensor with shape [B, N, D] or a list of [B, D] tensors."
        )
    if imgs_feature.ndim == 2:
        return [imgs_feature]
    if imgs_feature.ndim != 3:
        raise ValueError(f"`imgs_feature` must have shape [B, N, D], got {tuple(imgs_feature.shape)}.")
    return [imgs_feature[:, candidate_idx, :] for candidate_idx in range(imgs_feature.shape[1])]


def _stack_same_dim(items: list[torch.Tensor], *, context: str) -> torch.Tensor:
    if not items:
        raise ValueError(f"`{context}` received no features.")
    dims = [int(item.shape[-1]) for item in items]
    if len(set(dims)) != 1:
        raise ValueError(f"`{context}` requires matching feature dims, got {dims}.")
    return torch.stack(items, dim=1)


def _unique_dim(dims: list[int], *, context: str) -> int:
    unique_dims = sorted(set(int(dim) for dim in dims))
    if len(unique_dims) != 1:
        raise ValueError(f"`{context}` requires matching feature dims, got {dims}.")
    return unique_dims[0]


def _resolve_fixed_index(config: dict[str, Any], item_count: int) -> int:
    fixed = config.get("fixed")
    index = fixed.get("index", 0) if isinstance(fixed, dict) else 0
    if not isinstance(index, Integral) or isinstance(index, bool):
        raise ValueError("`fixed.index` must be an integer.")
    index = int(index)
    if index < 0 or index >= item_count:
        raise ValueError(f"`fixed.index` {index} is out of range for {item_count} items.")
    return index


class _LayerAttentionScorer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, item_stack: torch.Tensor) -> torch.Tensor:
        return self.net(item_stack).squeeze(-1)


class _FusionLevel(nn.Module):
    SUPPORTED_TYPES = {
        "fixed",
        "random",
        "mean",
        "sum",
        "scalar_weight",
        "element_wise_weight",
        "confidence_interval",
        "layer_attention",
    }

    def __init__(
        self,
        *,
        level_name: str,
        target_id: str,
        fusion_config: dict[str, Any],
        item_ids: list[str],
        item_dims: list[int],
    ):
        super().__init__()
        if not item_ids:
            raise ValueError(f"`{level_name}` fusion for `{target_id}` requires at least one item.")
        self.level_name = level_name
        self.target_id = target_id
        self.item_ids = list(item_ids)
        self.item_count = len(self.item_ids)
        self.item_dims = [int(dim) for dim in item_dims]
        self.type = fusion_config.get("type", "mean")
        if self.type not in self.SUPPORTED_TYPES:
            supported = ", ".join(sorted(self.SUPPORTED_TYPES))
            raise ValueError(f"`{level_name}` fusion type must be one of: {supported}.")

        self.fixed_index = _resolve_fixed_index(fusion_config, self.item_count) if self.type == "fixed" else None
        if self.type == "fixed":
            self.output_dim = self.item_dims[self.fixed_index]
        else:
            self.output_dim = _unique_dim(
                self.item_dims,
                context=f"{level_name} fusion `{target_id}`",
            )

        self.confidence_interval_state = None
        self.confidence_interval_default_index = None
        self.logits = None
        self.element_logits = None
        self.attention = None

        if self.type == "scalar_weight":
            self.logits = nn.Parameter(torch.zeros(self.item_count), requires_grad=True)
        elif self.type == "element_wise_weight":
            self.element_logits = nn.Parameter(
                torch.rand(1, self.item_count, self.output_dim),
                requires_grad=True,
            )
        elif self.type == "layer_attention":
            self.logits = nn.Parameter(torch.zeros(self.item_count), requires_grad=True)
            attention_config = (
                fusion_config.get("layer_attention")
                if isinstance(fusion_config.get("layer_attention"), dict)
                else {}
            )
            hidden_dim = attention_config.get("hidden_dim") or DEFAULT_LAYER_ATTENTION_HIDDEN_DIM
            dropout = attention_config.get("dropout")
            temperature = attention_config.get("temperature", DEFAULT_LAYER_ATTENTION_TEMPERATURE)
            hidden_dim = _validate_positive_int(hidden_dim, "layer_attention.hidden_dim")
            dropout = _validate_dropout(dropout, "layer_attention.dropout")
            self.temperature = float(temperature)
            if self.temperature <= 0:
                raise ValueError("`layer_attention.temperature` must be greater than 0.")
            self.attention = _LayerAttentionScorer(self.output_dim, hidden_dim, dropout)
        elif self.type == "confidence_interval":
            confidence_interval = (
                fusion_config.get("confidence_interval")
                if isinstance(fusion_config.get("confidence_interval"), dict)
                else {}
            )
            routes = (
                confidence_interval.get("routes")
                if isinstance(confidence_interval.get("routes"), dict)
                else {}
            )
            route_indices = {
                "low": int(routes.get("low", 0)),
                "medium": int(routes.get("medium", 1)),
                "high": int(routes.get("high", 2)),
            }
            if len(set(route_indices.values())) != 3:
                raise ValueError("`confidence_interval.routes` values must be distinct.")
            invalid_routes = {
                route_name: route_index
                for route_name, route_index in route_indices.items()
                if route_index < 0 or route_index >= self.item_count
            }
            if invalid_routes:
                raise ValueError(
                    "`confidence_interval.routes` values must point to valid prior indices: "
                    f"{invalid_routes}."
                )
            self.confidence_interval_default_index = route_indices["medium"]

        self._last_weights = None

    def set_confidence_interval_state(self, state) -> None:
        self.confidence_interval_state = state

    def forward(self, items: list[torch.Tensor], *, sample_indices=None) -> torch.Tensor:
        if len(items) != self.item_count:
            raise ValueError(
                f"`{self.level_name}` fusion for `{self.target_id}` expected "
                f"{self.item_count} items, got {len(items)}."
            )
        if self.type == "fixed":
            return items[self.fixed_index]

        stack = _stack_same_dim(items, context=f"{self.level_name} fusion `{self.target_id}`")
        if self.type == "random":
            indices = torch.randint(
                low=0,
                high=self.item_count,
                size=(stack.shape[0],),
                device=stack.device,
            )
            gathered = stack[torch.arange(stack.shape[0], device=stack.device), indices]
            self._last_weights = F.one_hot(indices, num_classes=self.item_count).to(dtype=stack.dtype)
            return gathered
        if self.type == "mean":
            return torch.mean(stack, dim=1)
        if self.type == "sum":
            return torch.sum(stack, dim=1)
        if self.type == "confidence_interval":
            if sample_indices is None or self.confidence_interval_state is None:
                selected_indices = torch.full(
                    (stack.shape[0],),
                    int(self.confidence_interval_default_index),
                    device=stack.device,
                    dtype=torch.long,
                )
            else:
                if torch.is_tensor(sample_indices):
                    sample_indices_cpu = sample_indices.detach().cpu().numpy()
                else:
                    sample_indices_cpu = sample_indices
                candidate_indices = self.confidence_interval_state.get_candidate_indices()[sample_indices_cpu]
                selected_indices = torch.as_tensor(candidate_indices, device=stack.device, dtype=torch.long)
                if selected_indices.ndim != 1 or selected_indices.shape[0] != stack.shape[0]:
                    raise ValueError(
                        "`confidence_interval` sample indices must resolve to one candidate index per batch item."
                    )
                if torch.any((selected_indices < 0) | (selected_indices >= self.item_count)):
                    raise ValueError("`confidence_interval` selected candidate index is out of range.")
            self._last_weights = F.one_hot(selected_indices, num_classes=self.item_count).to(dtype=stack.dtype)
            return stack[torch.arange(stack.shape[0], device=stack.device), selected_indices]
        if self.type == "scalar_weight":
            weights = torch.softmax(self.logits.to(device=stack.device, dtype=stack.dtype), dim=0)
            self._last_weights = weights.detach()
            return torch.sum(stack * weights.view(1, -1, 1), dim=1)
        if self.type == "element_wise_weight":
            weights = torch.softmax(self.element_logits.to(device=stack.device, dtype=stack.dtype), dim=1)
            self._last_weights = weights.detach()
            return torch.sum(stack * weights, dim=1)
        if self.type == "layer_attention":
            prior_logits = self.logits.to(device=stack.device, dtype=stack.dtype).view(1, -1)
            residual_logits = self.attention(stack)
            weights = torch.softmax((prior_logits + residual_logits) / self.temperature, dim=1)
            self._last_weights = weights.detach()
            return torch.sum(stack * weights.unsqueeze(-1), dim=1)
        raise AssertionError(f"Unhandled fusion type: {self.type}")
