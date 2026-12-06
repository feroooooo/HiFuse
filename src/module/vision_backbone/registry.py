from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import importlib
import os
import sys
import types
from typing import Callable

import open_clip
from open_clip.pretrained import (
    HF_WEIGHTS_NAME,
    _get_safe_alternatives,
    _has_safetensors,
    get_pretrained_cfg,
)
import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModel, CLIPImageProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - dependency availability is environment-specific.
    hf_hub_download = None

from .models import FAMILY_MODULES


MODEL_CACHE_ENV_VAR = "MODEL_CACHE_DIR"


@dataclass(frozen=True)
class ResolvedBackboneConfig:
    family: str
    backbone: str
    architecture: str
    backend: str
    pretrained: str


def normalize_image_size(image_size) -> tuple[int, int] | None:
    if image_size is None:
        return None
    if isinstance(image_size, int):
        return (image_size, image_size)
    if isinstance(image_size, (tuple, list)):
        if len(image_size) == 1:
            return (int(image_size[0]), int(image_size[0]))
        if len(image_size) >= 2:
            return (int(image_size[0]), int(image_size[1]))
    return None


def get_family_module(family: str):
    if family not in FAMILY_MODULES:
        supported = ", ".join(sorted(FAMILY_MODULES))
        raise ValueError(f"Unsupported vision backbone family `{family}`. Supported values: {supported}.")
    return FAMILY_MODULES[family]


def _is_hf_connectivity_error(exc: Exception) -> bool:
    network_error_markers = (
        "Connection refused",
        "Cannot send a request",
        "Temporary failure in name resolution",
        "Network is unreachable",
        "No route to host",
        "Name or service not known",
        "ConnectTimeout",
        "ReadTimeout",
        "timed out",
        "503 Service Unavailable",
        "502 Bad Gateway",
        "504 Gateway Timeout",
        "Max retries exceeded",
        "Failed to establish a new connection",
        "Connection aborted",
        "Connection reset",
    )

    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        message = str(current)
        if any(marker in message for marker in network_error_markers):
            return True
        current = current.__cause__ or current.__context__
    return False


def _load_from_pretrained(loader, pretrained: str, **kwargs):
    load_fn = loader.from_pretrained if hasattr(loader, "from_pretrained") else loader
    return load_fn(pretrained, **kwargs)


def _load_from_pretrained_with_local_fallback(loader, pretrained: str, **kwargs):
    try:
        return _load_from_pretrained(loader, pretrained, **kwargs)
    except Exception as exc:
        if kwargs.get("local_files_only") or not _is_hf_connectivity_error(exc):
            raise

        fallback_kwargs = dict(kwargs)
        fallback_kwargs["local_files_only"] = True
        print(
            "Hugging Face connectivity failed; retrying with local cache only. "
            f"repo: {pretrained}; reason: {exc}"
        )
        return _load_from_pretrained(loader, pretrained, **fallback_kwargs)


def resolve_model_cache_dir(model_cache_dir: str | None = None) -> str | None:
    candidate = model_cache_dir if model_cache_dir is not None else os.environ.get(MODEL_CACHE_ENV_VAR)
    if candidate in (None, ""):
        return None

    normalized = os.path.abspath(os.path.expanduser(os.fspath(candidate)))
    os.makedirs(normalized, exist_ok=True)
    return normalized


def _load_from_pretrained_with_model_cache(loader, pretrained: str, model_cache_dir: str | None = None, **kwargs):
    effective_model_cache_dir = resolve_model_cache_dir(model_cache_dir)
    if effective_model_cache_dir is None:
        return _load_from_pretrained_with_local_fallback(loader, pretrained, **kwargs)

    local_default_kwargs = dict(kwargs)
    local_default_kwargs.pop("cache_dir", None)
    local_default_kwargs["local_files_only"] = True
    try:
        return _load_from_pretrained(loader, pretrained, **local_default_kwargs)
    except Exception:
        pass

    local_custom_kwargs = dict(kwargs)
    local_custom_kwargs["cache_dir"] = effective_model_cache_dir
    local_custom_kwargs["local_files_only"] = True
    try:
        return _load_from_pretrained(loader, pretrained, **local_custom_kwargs)
    except Exception:
        pass

    download_kwargs = dict(kwargs)
    download_kwargs["cache_dir"] = effective_model_cache_dir
    return _load_from_pretrained(loader, pretrained, **download_kwargs)


def _get_class_from_dynamic_module_with_model_cache(
    class_reference: str,
    pretrained: str,
    model_cache_dir: str | None = None,
):
    effective_model_cache_dir = resolve_model_cache_dir(model_cache_dir)
    if effective_model_cache_dir is None:
        return get_class_from_dynamic_module(class_reference, pretrained)

    try:
        return get_class_from_dynamic_module(class_reference, pretrained, local_files_only=True)
    except Exception:
        pass

    try:
        return get_class_from_dynamic_module(
            class_reference,
            pretrained,
            cache_dir=effective_model_cache_dir,
            local_files_only=True,
        )
    except Exception:
        pass

    return get_class_from_dynamic_module(
        class_reference,
        pretrained,
        cache_dir=effective_model_cache_dir,
    )


def _is_hf_repo_file_cached(model_id: str, filename: str | None = None, cache_dir: str | None = None) -> bool:
    if hf_hub_download is None:
        return False

    resolved_filename = filename or HF_WEIGHTS_NAME
    candidate_filenames = list(_get_safe_alternatives(resolved_filename)) if _has_safetensors else []
    candidate_filenames.append(resolved_filename)

    for candidate_filename in candidate_filenames:
        try:
            hf_hub_download(
                repo_id=model_id,
                filename=candidate_filename,
                cache_dir=cache_dir,
                local_files_only=True,
            )
            return True
        except Exception:
            continue
    return False


def _resolve_open_clip_cache_dir(
    backbone: str,
    pretrained: str,
    model_cache_dir: str | None = None,
) -> str | None:
    effective_model_cache_dir = resolve_model_cache_dir(model_cache_dir)
    if effective_model_cache_dir is None or os.path.exists(pretrained):
        return None

    pretrained_cfg = get_pretrained_cfg(backbone, pretrained)
    if pretrained_cfg is None:
        return None

    hf_hub_entry = pretrained_cfg.get("hf_hub", "")
    if not hf_hub_entry:
        return effective_model_cache_dir

    model_id, filename = os.path.split(hf_hub_entry)
    if _is_hf_repo_file_cached(model_id=model_id, filename=filename or None):
        return None
    return effective_model_cache_dir


def resolve_large_model_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _flash_attn_varlen_qkvpacked_fallback(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_s: int,
    dropout_p: float,
    softmax_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    del max_s, dropout_p

    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError("Expected qkv with shape [total_tokens, 3, num_heads, head_dim] for flash_attn fallback.")

    q, k, v = qkv.unbind(dim=1)
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    outputs: list[torch.Tensor] = []

    batch_size = cu_seqlens.numel() - 1
    for batch_idx in range(batch_size):
        start = int(cu_seqlens[batch_idx].item())
        end = int(cu_seqlens[batch_idx + 1].item())
        if end <= start:
            continue

        q_seq = q[start:end].transpose(0, 1)
        k_seq = k[start:end].transpose(0, 1)
        v_seq = v[start:end].transpose(0, 1)

        attn_scores = torch.matmul(q_seq * scale, k_seq.transpose(-2, -1))
        if causal:
            seq_len = end - start
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=attn_scores.device, dtype=torch.bool),
                diagonal=1,
            )
            attn_scores = attn_scores.masked_fill(causal_mask, torch.finfo(attn_scores.dtype).min)

        attn_probs = attn_scores.softmax(dim=-1)
        outputs.append(torch.matmul(attn_probs, v_seq).transpose(0, 1))

    if not outputs:
        return q.new_empty((0, q.shape[-2], q.shape[-1]))

    return torch.cat(outputs, dim=0)


def _flash_attn_unpad_input_fallback(x: torch.Tensor, attention_mask: torch.Tensor):
    if attention_mask.ndim != 2:
        raise ValueError("Expected attention_mask with shape [batch_size, seq_len] in flash_attn fallback.")

    mask = attention_mask.to(torch.bool)
    batch_size, seq_len = mask.shape
    flat_mask = mask.reshape(-1)
    indices = torch.nonzero(flat_mask, as_tuple=False).flatten()
    x_unpad = x.reshape(batch_size * seq_len, *x.shape[2:])[indices]

    seqlens = mask.sum(dim=-1, dtype=torch.int32)
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=x.device)
    cu_seqlens[1:] = torch.cumsum(seqlens, dim=0)
    max_s = int(seqlens.max().item()) if seqlens.numel() > 0 else 0
    return x_unpad, indices, cu_seqlens, max_s


def _flash_attn_pad_input_fallback(x_unpad: torch.Tensor, indices: torch.Tensor, batch_size: int, seq_len: int):
    padded = x_unpad.new_zeros((batch_size * seq_len, *x_unpad.shape[1:]))
    padded[indices] = x_unpad
    return padded.view(batch_size, seq_len, *x_unpad.shape[1:])


def _install_flash_attn_shim() -> None:
    if "flash_attn" in sys.modules:
        return

    flash_attn_pkg = types.ModuleType("flash_attn")
    flash_attn_pkg.__path__ = []

    interface_module = types.ModuleType("flash_attn.flash_attn_interface")
    interface_module.flash_attn_unpadded_qkvpacked_func = _flash_attn_varlen_qkvpacked_fallback
    interface_module.flash_attn_varlen_qkvpacked_func = _flash_attn_varlen_qkvpacked_fallback

    bert_padding_module = types.ModuleType("flash_attn.bert_padding")
    bert_padding_module.unpad_input = _flash_attn_unpad_input_fallback
    bert_padding_module.pad_input = _flash_attn_pad_input_fallback

    flash_attn_pkg.flash_attn_interface = interface_module
    flash_attn_pkg.bert_padding = bert_padding_module

    sys.modules["flash_attn"] = flash_attn_pkg
    sys.modules["flash_attn.flash_attn_interface"] = interface_module
    sys.modules["flash_attn.bert_padding"] = bert_padding_module


def _probe_flash_attn_import() -> tuple[bool, str | None]:
    try:
        importlib.import_module("flash_attn")
        importlib.import_module("flash_attn.flash_attn_interface")
        importlib.import_module("flash_attn.bert_padding")
    except Exception as exc:  # pragma: no cover
        return False, str(exc)
    return True, None


def _prepare_hf_remote_code_config(pretrained: str, model_cache_dir: str | None = None):
    remote_config = _load_from_pretrained_with_model_cache(
        AutoConfig,
        pretrained,
        model_cache_dir=model_cache_dir,
        trust_remote_code=True,
    )
    if not getattr(remote_config, "use_flash_attn", False):
        return remote_config

    flash_attn_available, flash_attn_error = _probe_flash_attn_import()
    if flash_attn_available:
        return remote_config

    _install_flash_attn_shim()
    remote_config.use_flash_attn = False
    print(f"flash_attn import failed; falling back to standard attention. reason: {flash_attn_error}")
    return remote_config


def _patch_hf_remote_code_post_init(pretrained: str, remote_config, model_cache_dir: str | None = None) -> None:
    auto_map = getattr(remote_config, "auto_map", None)
    if not isinstance(auto_map, dict):
        return

    class_reference = auto_map.get("AutoModel")
    if not class_reference:
        return

    model_class = _get_class_from_dynamic_module_with_model_cache(
        class_reference,
        pretrained,
        model_cache_dir=model_cache_dir,
    )
    if getattr(model_class, "_post_init_compat_patched", False):
        return

    original_init = model_class.__init__

    @wraps(original_init)
    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if hasattr(self, "all_tied_weights_keys"):
            return
        self.post_init()

    model_class.__init__ = patched_init
    model_class._post_init_compat_patched = True


def resolve_backbone_config(family: str, backbone: str, pretrained: str) -> ResolvedBackboneConfig:
    family_module = get_family_module(family)
    family_module.validate_backbone(backbone)
    backend = (
        family_module.resolve_backend(backbone)
        if hasattr(family_module, "resolve_backend")
        else family_module.BACKEND
    )
    return ResolvedBackboneConfig(
        family=family_module.FAMILY,
        backbone=backbone,
        architecture=family_module.infer_architecture(backbone),
        backend=backend,
        pretrained=family_module.resolve_pretrained(backbone, pretrained),
    )


def load_model_and_processor(
    family: str,
    backbone: str,
    pretrained: str,
    device: torch.device,
    model_cache_dir: str | None = None,
):
    config = resolve_backbone_config(family, backbone, pretrained)

    if config.backend == "open_clip":
        precision = "fp32"
        if config.family == "eva02" and device.type == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        open_clip_cache_dir = _resolve_open_clip_cache_dir(
            config.backbone,
            config.pretrained,
            model_cache_dir=model_cache_dir,
        )
        model, _, processor = open_clip.create_model_and_transforms(
            config.backbone,
            pretrained=config.pretrained,
            precision=precision,
            device=device,
            cache_dir=open_clip_cache_dir,
        )
    elif config.backend == "hf_auto":
        processor = _load_from_pretrained_with_model_cache(
            AutoImageProcessor,
            config.pretrained,
            model_cache_dir=model_cache_dir,
        )
        model = _load_from_pretrained_with_model_cache(
            AutoModel,
            config.pretrained,
            model_cache_dir=model_cache_dir,
        ).to(device)
    elif config.backend == "hf_remote_code":
        processor = _load_from_pretrained_with_model_cache(
            CLIPImageProcessor,
            config.pretrained,
            model_cache_dir=model_cache_dir,
        )
        remote_config = _prepare_hf_remote_code_config(config.pretrained, model_cache_dir=model_cache_dir)
        _patch_hf_remote_code_post_init(config.pretrained, remote_config, model_cache_dir=model_cache_dir)
        model = _load_from_pretrained_with_model_cache(
            AutoModel,
            config.pretrained,
            model_cache_dir=model_cache_dir,
            config=remote_config,
            dtype=resolve_large_model_dtype(device),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(device)
    else:
        raise ValueError(f"Unsupported vision backbone backend: {config.backend}")

    model.eval()
    return model, processor
