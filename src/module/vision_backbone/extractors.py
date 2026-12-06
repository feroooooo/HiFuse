from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from .readout import apply_cnn_readout, apply_vit_readout, resolve_readout, validate_readout
from .registry import normalize_image_size, resolve_backbone_config


def _unwrap_module_output(output: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def format_feature_target_name(feature_source: str, layer_idx: int | None = None, readout: str | None = None) -> str:
    if feature_source == "final":
        return "final"
    if layer_idx is None or readout is None:
        raise ValueError("Intermediate features require both `layer_idx` and `readout`.")
    return f"layer-{layer_idx:02d}_{readout}"


@dataclass
class VisionFeatureExtractor:
    family: str
    backbone: str
    architecture: str
    model: object
    processor: object
    device: torch.device

    def resolve_readout(self, readout: str) -> str:
        resolved = resolve_readout(readout, self.architecture)
        validate_readout(resolved, self.architecture)
        return resolved

    def input_image_size(self) -> tuple[int, int]:
        if (visual := getattr(self.model, "visual", None)) is not None:
            if (image_size := normalize_image_size(getattr(visual, "image_size", None))) is not None:
                return image_size

        if (processor_size := getattr(self.processor, "size", None)) is not None:
            if isinstance(processor_size, dict):
                width = processor_size.get("width")
                height = processor_size.get("height")
                shortest_edge = processor_size.get("shortest_edge")
                if width is not None and height is not None:
                    return (int(width), int(height))
                if shortest_edge is not None:
                    edge = int(shortest_edge)
                    return (edge, edge)
            elif (image_size := normalize_image_size(processor_size)) is not None:
                return image_size

        return (224, 224)

    def model_input_dtype(self) -> torch.dtype:
        try:
            dtype = next(self.model.parameters()).dtype
        except StopIteration:
            return torch.float32
        if dtype.is_floating_point:
            return dtype
        return torch.float32

    def image_encoder_parameter_count(self) -> int:
        raise NotImplementedError

    def max_layer_index(self) -> int:
        raise NotImplementedError

    def extract_targets_batch(
        self,
        images: list,
        layer_indices: list[int],
        readout: str | None,
        include_final: bool,
        augmentation: Callable | None,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def _prepare_images(self, images: list, augmentation: Callable | None) -> list:
        if not images:
            raise ValueError("Expected at least one image for feature extraction.")
        if augmentation is None:
            return list(images)
        return [augmentation(image) for image in images]

    def _prepare_open_clip_images(self, images: list, augmentation: Callable | None) -> torch.Tensor:
        processed_images = self._prepare_images(images, augmentation)
        image_tensor = torch.stack([self.processor(image) for image in processed_images], dim=0)
        return image_tensor.to(self.device, dtype=self.model_input_dtype())

    def _prepare_hf_inputs(self, images: list, augmentation: Callable | None):
        processed_images = self._prepare_images(images, augmentation)
        inputs = self.processor(images=processed_images, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].to(self.device, dtype=self.model_input_dtype())
        return inputs

    def _capture_requested_outputs(
        self,
        modules_by_layer: dict[int, torch.nn.Module],
        forward_fn: Callable[[], object],
        readout_fn: Callable[[torch.Tensor, str], torch.Tensor],
        readout: str | None,
        include_final: bool,
        final_output_fn: Callable[[object], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                captured[layer_idx] = _unwrap_module_output(output)

            return hook

        for layer_idx, module in modules_by_layer.items():
            handles.append(module.register_forward_hook(make_hook(layer_idx)))

        try:
            with torch.no_grad():
                forward_output = forward_fn()
        finally:
            for handle in handles:
                handle.remove()

        extracted: dict[str, torch.Tensor] = {}
        if include_final:
            extracted[format_feature_target_name("final")] = final_output_fn(forward_output)

        if not modules_by_layer:
            return extracted

        missing_layers = sorted(set(modules_by_layer) - set(captured))
        if missing_layers:
            raise RuntimeError(f"Failed to capture intermediate outputs for layers: {missing_layers}")

        if readout is None:
            raise ValueError("Intermediate feature extraction requires a resolved `readout`.")

        extracted.update(
            {
                format_feature_target_name("intermediate", layer_idx, readout): readout_fn(captured[layer_idx], readout)
                for layer_idx in modules_by_layer
            }
        )
        return extracted


class CLIPLikeFeatureExtractor(VisionFeatureExtractor):
    def image_encoder_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.visual.parameters())

    def _vit_blocks(self):
        if hasattr(self.model.visual, "transformer") and hasattr(self.model.visual.transformer, "resblocks"):
            return self.model.visual.transformer.resblocks
        if hasattr(self.model.visual, "trunk") and hasattr(self.model.visual.trunk, "blocks"):
            return self.model.visual.trunk.blocks
        raise ValueError(f"Unsupported CLIP-style ViT visual tower for backbone `{self.backbone}`.")

    def max_layer_index(self) -> int:
        if self.architecture == "cnn":
            return 4
        return len(self._vit_blocks())

    def extract_targets_batch(
        self,
        images: list,
        layer_indices: list[int],
        readout: str | None,
        include_final: bool,
        augmentation: Callable | None,
    ) -> dict[str, torch.Tensor]:
        image_tensor = self._prepare_open_clip_images(images, augmentation)

        if self.architecture == "cnn":
            modules = {
                1: self.model.visual.layer1,
                2: self.model.visual.layer2,
                3: self.model.visual.layer3,
                4: self.model.visual.layer4,
            }
            return self._capture_requested_outputs(
                modules_by_layer={layer_idx: modules[layer_idx] for layer_idx in layer_indices},
                forward_fn=lambda: self.model.visual(image_tensor),
                readout_fn=apply_cnn_readout,
                readout=readout,
                include_final=include_final,
                final_output_fn=lambda output: output,
            )

        vit_blocks = self._vit_blocks()
        return self._capture_requested_outputs(
            modules_by_layer={layer_idx: vit_blocks[layer_idx - 1] for layer_idx in layer_indices},
            forward_fn=lambda: self.model.visual(image_tensor),
            readout_fn=apply_vit_readout,
            readout=readout,
            include_final=include_final,
            final_output_fn=lambda output: output,
        )


class DINOv2FeatureExtractor(VisionFeatureExtractor):
    def image_encoder_parameter_count(self) -> int:
        modules = (self.model.embeddings, self.model.encoder, self.model.layernorm)
        return sum(parameter.numel() for module in modules for parameter in module.parameters())

    def max_layer_index(self) -> int:
        return len(self.model.encoder.layer)

    def _num_register_tokens(self) -> int:
        return int(getattr(self.model.config, "num_register_tokens", 0) or 0)

    def _apply_dinov2_readout(self, tokens: torch.Tensor, readout: str) -> torch.Tensor:
        if readout != "mean_patch":
            return apply_vit_readout(tokens, readout)

        start_idx = 1 + self._num_register_tokens()
        if tokens.shape[1] <= start_idx:
            raise ValueError(
                f"`mean_patch` requires at least one patch token after CLS/register tokens, got shape {tuple(tokens.shape)}."
            )
        return tokens[:, start_idx:, :].mean(dim=1)

    def extract_targets_batch(
        self,
        images: list,
        layer_indices: list[int],
        readout: str | None,
        include_final: bool,
        augmentation: Callable | None,
    ) -> dict[str, torch.Tensor]:
        inputs = self._prepare_hf_inputs(images, augmentation)
        return self._capture_requested_outputs(
            modules_by_layer={layer_idx: self.model.encoder.layer[layer_idx - 1] for layer_idx in layer_indices},
            forward_fn=lambda: self.model(pixel_values=inputs["pixel_values"], return_dict=True),
            readout_fn=self._apply_dinov2_readout,
            readout=readout,
            include_final=include_final,
            final_output_fn=lambda output: output.pooler_output,
        )


class InternViTFeatureExtractor(VisionFeatureExtractor):
    def image_encoder_parameter_count(self) -> int:
        modules = (self.model.embeddings, self.model.encoder)
        return sum(parameter.numel() for module in modules for parameter in module.parameters())

    def max_layer_index(self) -> int:
        return len(self.model.encoder.layers)

    def extract_targets_batch(
        self,
        images: list,
        layer_indices: list[int],
        readout: str | None,
        include_final: bool,
        augmentation: Callable | None,
    ) -> dict[str, torch.Tensor]:
        inputs = self._prepare_hf_inputs(images, augmentation)
        return self._capture_requested_outputs(
            modules_by_layer={layer_idx: self.model.encoder.layers[layer_idx - 1] for layer_idx in layer_indices},
            forward_fn=lambda: self.model(pixel_values=inputs["pixel_values"], return_dict=True),
            readout_fn=apply_vit_readout,
            readout=readout,
            include_final=include_final,
            final_output_fn=lambda output: output.pooler_output,
        )


def build_vision_feature_extractor(
    family: str,
    backbone: str,
    model,
    processor,
    device: torch.device,
) -> VisionFeatureExtractor:
    config = resolve_backbone_config(family, backbone, pretrained="auto")

    extractor_classes = {
        "clip": CLIPLikeFeatureExtractor,
        "eva02": CLIPLikeFeatureExtractor,
        "dinov2": DINOv2FeatureExtractor,
        "internvit": InternViTFeatureExtractor,
    }
    extractor_cls = extractor_classes.get(config.family)
    if extractor_cls is None:
        raise ValueError(f"Unsupported vision backbone family `{family}`.")
    return extractor_cls(
        family=config.family,
        backbone=config.backbone,
        architecture=config.architecture,
        model=model,
        processor=processor,
        device=device,
    )
