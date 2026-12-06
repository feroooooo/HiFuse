from __future__ import annotations

from dataclasses import asdict, is_dataclass
from numbers import Integral, Real
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


ADAPTER_TYPES = ("direct", "linear", "mlp", "bottleneck")
ADAPTER_ACTIVATIONS = ("identity", "relu", "gelu", "silu", "elu")
ADAPTER_NORMS = (None, "none", "layer_norm")
ADAPTER_RATIOS = (1.0, 0.5, 0.25)


def _spec_to_dict(spec: Any) -> dict[str, Any]:
    if spec is None:
        return {}
    if isinstance(spec, dict):
        return dict(spec)
    if is_dataclass(spec):
        return asdict(spec)
    if hasattr(spec, "__dict__"):
        return dict(vars(spec))
    raise ValueError("Adapter spec must be a mapping or dataclass instance.")


def _validate_positive_int(value: Any, field_name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be an integer.")
    if int(value) <= 0:
        raise ValueError(f"`{field_name}` must be greater than 0.")
    return int(value)


def _validate_ratio(value: Any, field_name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be a float.")
    value = float(value)
    if value not in ADAPTER_RATIOS:
        supported = ", ".join(str(ratio) for ratio in ADAPTER_RATIOS)
        raise ValueError(f"`{field_name}` must be one of: {supported}.")
    return value


def _validate_dropout(value: Any, field_name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"`{field_name}` must be a float.")
    value = float(value)
    if not 0 <= value < 1:
        raise ValueError(f"`{field_name}` must be greater than or equal to 0 and less than 1.")
    return value


def _resolve_dim_from_ratio(input_dim: int, ratio: float, field_name: str) -> int:
    input_dim = _validate_positive_int(input_dim, "input_dim")
    ratio = _validate_ratio(ratio, field_name)
    divisor = int(round(1 / ratio))
    if input_dim % divisor != 0:
        raise ValueError(f"`input_dim` must be divisible by {divisor} when `{field_name}` is {ratio}.")
    return input_dim // divisor


def resolve_adapter_output_dim(
    input_dim: int | None,
    *,
    output_dim: int | None = None,
    output_ratio: float | None = None,
    default_output_dim: int | None = None,
) -> int:
    if output_dim is not None:
        return _validate_positive_int(output_dim, "output_dim")
    if output_ratio is not None:
        if input_dim is None:
            raise ValueError("`input_dim` is required when `output_ratio` is set.")
        return _resolve_dim_from_ratio(input_dim, output_ratio, "output_ratio")
    if default_output_dim is not None:
        return _validate_positive_int(default_output_dim, "default_output_dim")
    if input_dim is None:
        raise ValueError("Adapter output dim cannot be resolved without `input_dim` or `output_dim`.")
    return _validate_positive_int(input_dim, "input_dim")


def _resolve_hidden_dim(spec: dict[str, Any], input_dim: int) -> int:
    resolved_hidden_dim = spec.get("resolved_hidden_dim")
    if resolved_hidden_dim is not None:
        return _validate_positive_int(resolved_hidden_dim, "resolved_hidden_dim")
    hidden_dim = spec.get("hidden_dim")
    if hidden_dim is not None:
        return _validate_positive_int(hidden_dim, "hidden_dim")
    hidden_ratio = spec.get("hidden_ratio")
    if hidden_ratio is not None:
        return _resolve_dim_from_ratio(input_dim, hidden_ratio, "hidden_ratio")
    return input_dim


def _resolve_bottleneck_rank(spec: dict[str, Any], input_dim: int) -> int:
    rank = spec.get("rank")
    if rank is not None:
        return _validate_positive_int(rank, "rank")
    resolved_hidden_dim = spec.get("resolved_hidden_dim")
    if resolved_hidden_dim is not None:
        return _validate_positive_int(resolved_hidden_dim, "resolved_hidden_dim")
    hidden_dim = spec.get("hidden_dim")
    if hidden_dim is not None:
        return _validate_positive_int(hidden_dim, "hidden_dim")
    hidden_ratio = spec.get("hidden_ratio")
    if hidden_ratio is not None:
        return _resolve_dim_from_ratio(input_dim, hidden_ratio, "hidden_ratio")
    return max(1, input_dim // 4)


def _build_activation(name: str) -> nn.Module:
    if name not in ADAPTER_ACTIVATIONS:
        supported = ", ".join(ADAPTER_ACTIVATIONS)
        raise ValueError(f"`activation` must be one of: {supported}.")
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    return nn.Identity()


def _build_norm(name: str | None, output_dim: int) -> nn.Module:
    if name == "none":
        name = None
    if name not in ADAPTER_NORMS:
        raise ValueError("`norm` must be null, `none`, or `layer_norm`.")
    if name == "layer_norm":
        return nn.LayerNorm(output_dim)
    return nn.Identity()


class DirectAdapter(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class LinearAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, *, activation: str, dropout: float, norm: str | None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            _build_activation(activation),
            nn.Dropout(dropout),
            _build_norm(norm, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int,
        activation: str,
        dropout: float,
        norm: str | None,
        zero_init_last: bool,
    ):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.activation = _build_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.norm = _build_norm(norm, output_dim)
        if zero_init_last:
            nn.init.zeros_(self.linear2.weight)
            nn.init.zeros_(self.linear2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return self.norm(x)


class BottleneckAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        rank: int,
        activation: str,
        dropout: float,
        norm: str | None,
        residual: bool,
        zero_init_last: bool,
    ):
        super().__init__()
        if residual and input_dim != output_dim:
            raise ValueError("Residual bottleneck adapter requires input_dim == output_dim.")
        self.residual = bool(residual)
        self.down = nn.Linear(input_dim, rank)
        self.activation = _build_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, output_dim)
        self.norm = _build_norm(norm, output_dim)
        if zero_init_last:
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.down(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up(x)
        if self.residual:
            x = x + residual
        return self.norm(x)


class AdapterWithNorm(nn.Module):
    def __init__(self, core: nn.Module, *, input_l2norm: bool = False, output_l2norm: bool = False):
        super().__init__()
        self.core = core
        self.input_l2norm = bool(input_l2norm)
        self.output_l2norm = bool(output_l2norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_l2norm:
            x = F.normalize(x, p=2, dim=-1)
        x = self.core(x)
        if self.output_l2norm:
            x = F.normalize(x, p=2, dim=-1)
        return x


def build_adapter(
    spec: Any,
    *,
    input_dim: int | None = None,
    default_output_dim: int | None = None,
) -> nn.Module:
    spec = _spec_to_dict(spec)
    adapter_type = spec.get("type", "direct")
    if adapter_type not in ADAPTER_TYPES:
        supported = ", ".join(ADAPTER_TYPES)
        raise ValueError(f"`type` must be one of: {supported}.")

    if input_dim is None:
        input_dim = spec.get("input_dim")
    if input_dim is not None:
        input_dim = _validate_positive_int(input_dim, "input_dim")

    activation = spec.get("activation", "identity")
    dropout = _validate_dropout(spec.get("dropout", 0.0), "dropout")
    norm = spec.get("norm")
    residual = bool(spec.get("residual", False))
    zero_init_last = bool(spec.get("zero_init_last", False))

    if adapter_type == "direct":
        output_dim = spec.get("resolved_output_dim", spec.get("output_dim", default_output_dim))
        if output_dim is None and spec.get("output_ratio") is not None:
            output_dim = resolve_adapter_output_dim(input_dim, output_ratio=spec.get("output_ratio"))
        if output_dim is not None:
            output_dim = _validate_positive_int(output_dim, "output_dim")
        if input_dim is not None and output_dim is not None and output_dim != input_dim:
            raise ValueError("Direct adapter requires resolved output_dim to match input_dim.")
        core = DirectAdapter()
    else:
        if input_dim is None:
            raise ValueError(f"`input_dim` is required for `{adapter_type}` adapter.")
        output_dim = spec.get("resolved_output_dim")
        if output_dim is None:
            output_dim = resolve_adapter_output_dim(
                input_dim,
                output_dim=spec.get("output_dim"),
                output_ratio=spec.get("output_ratio"),
                default_output_dim=default_output_dim,
            )
        else:
            output_dim = _validate_positive_int(output_dim, "resolved_output_dim")
        if adapter_type == "linear":
            core = LinearAdapter(input_dim, output_dim, activation=activation, dropout=dropout, norm=norm)
        elif adapter_type == "mlp":
            hidden_dim = _resolve_hidden_dim(spec, input_dim)
            core = MLPAdapter(
                input_dim,
                output_dim,
                hidden_dim=hidden_dim,
                activation=activation,
                dropout=dropout,
                norm=norm,
                zero_init_last=zero_init_last,
            )
        else:
            rank = _resolve_bottleneck_rank(spec, input_dim)
            core = BottleneckAdapter(
                input_dim,
                output_dim,
                rank=rank,
                activation=activation,
                dropout=dropout,
                norm=norm,
                residual=residual,
                zero_init_last=zero_init_last,
            )

    return AdapterWithNorm(
        core,
        input_l2norm=bool(spec.get("input_l2norm", False)),
        output_l2norm=bool(spec.get("output_l2norm", False)),
    )


class AdapterSet(nn.Module):
    def __init__(self, adapters: dict[str, nn.Module], target_to_adapter_key: dict[str, str]):
        super().__init__()
        self.adapters = nn.ModuleDict(adapters)
        self.target_to_adapter_key = dict(target_to_adapter_key)

    def get_adapter(self, target_id: str) -> nn.Module:
        if target_id not in self.target_to_adapter_key:
            raise KeyError(f"Unknown adapter target ID: {target_id}")
        return self.adapters[self.target_to_adapter_key[target_id]]

    def forward(self, target_id: str, x: torch.Tensor) -> torch.Tensor:
        return self.get_adapter(target_id)(x)


def build_adapter_set(
    specs: dict[str, Any],
    *,
    shared: bool = False,
    shared_key_fn: Callable[[str], str] | None = None,
) -> AdapterSet:
    if not isinstance(specs, dict) or not specs:
        raise ValueError("`specs` must be a non-empty mapping.")

    adapters: dict[str, nn.Module] = {}
    target_to_adapter_key: dict[str, str] = {}
    shared_specs: dict[str, dict[str, Any]] = {}
    for target_idx, (target_id, raw_spec) in enumerate(specs.items()):
        spec = _spec_to_dict(raw_spec)
        if shared:
            shared_key = shared_key_fn(target_id) if shared_key_fn is not None else "shared"
        else:
            shared_key = f"target_{target_idx}"

        if shared_key in shared_specs:
            baseline = dict(shared_specs[shared_key]["spec"])
            baseline.pop("target_id", None)
            current = dict(spec)
            current.pop("target_id", None)
            if baseline != current:
                raise ValueError(f"Shared adapter group `{shared_key}` has inconsistent adapter specs.")
            target_to_adapter_key[target_id] = shared_specs[shared_key]["adapter_key"]
            continue

        adapter_key = f"adapter_{len(adapters)}"
        adapters[adapter_key] = build_adapter(spec)
        target_to_adapter_key[target_id] = adapter_key
        shared_specs[shared_key] = {"adapter_key": adapter_key, "spec": spec}

    return AdapterSet(adapters, target_to_adapter_key)

