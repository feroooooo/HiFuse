import csv
import os
from typing import Any

# Huge-page madvise on large arrays stalls in kernel compaction on fragmented hosts
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from extract.config import (
    DEFAULT_EXTRACT_ARGS,
    build_config_parser,
    build_extract_args,
    build_runtime_metadata,
    load_extract_profile,
    load_extract_runtime_env_defaults,
    run_extract_scheduler,
    update_runtime_seed,
)
from extract.image_augmentation import (
    ColorJitter,
    FoveaBlur,
    GaussianBlur,
    GaussianNoise,
    GrayScale,
    LowResolution,
    Mosaic,
    RandomCrop,
)
from module.profile_utils import (
    PROJECT_ROOT,
    FlowStyleList,
    normalize_device_spec,
    prune_none_values,
    write_yaml,
)
from module.util import relativize_project_root_paths, seed_everything
from module.vision_backbone import (
    build_vision_feature_extractor,
    format_feature_target_name,
    load_model_and_processor,
    resolve_backbone_config,
)


METADATA_FILE_NAME = "metadata.yaml"
MANIFEST_SPLIT_NAME = "image_prototype"


def collect_class_image_paths(image_dir: str) -> list[list[str]]:
    try:
        image_classes = sorted(
            entry for entry in os.listdir(image_dir) if os.path.isdir(os.path.join(image_dir, entry))
        )
    except FileNotFoundError as exc:
        raise ValueError(f"Image split directory not found: {image_dir}") from exc

    if not image_classes:
        raise ValueError(f"No class directories found in image split: {image_dir}")

    class_image_paths = []
    for image_class in image_classes:
        image_class_path = os.path.join(image_dir, image_class)
        image_files = sorted(
            entry for entry in os.listdir(image_class_path) if os.path.isfile(os.path.join(image_class_path, entry))
        )
        if not image_files:
            raise ValueError(f"No image files found in class directory: {image_class_path}")
        class_image_paths.append([os.path.join(image_class_path, image_file) for image_file in image_files])
    return class_image_paths


def collect_image_paths(image_dir: str) -> list[str]:
    image_list = []
    for class_image_paths in collect_class_image_paths(image_dir):
        image_list.extend(class_image_paths)
    return image_list


def infer_num_images_per_object(image_dir: str) -> int:
    class_image_paths = collect_class_image_paths(image_dir)
    image_counts = sorted({len(image_paths) for image_paths in class_image_paths})
    if len(image_counts) != 1:
        raise ValueError(
            f"Inconsistent number of images per object under {image_dir}: {image_counts}. "
            "Each class directory must contain the same number of images."
        )
    return image_counts[0]


def resolve_num_images_per_object(image_dir: str, configured_value: int | None, split_name: str) -> int:
    inferred_value = infer_num_images_per_object(image_dir)
    if configured_value is not None and configured_value != inferred_value:
        raise ValueError(
            f"`num_images_per_object_{split_name}`={configured_value} does not match "
            f"the inferred count {inferred_value} from {image_dir}."
        )
    return inferred_value


def load_manifest_image_paths(manifest_path: str) -> list[str]:
    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "image_path" not in rows[0]:
        raise ValueError(f"Image manifest must be a non-empty CSV with an `image_path` column: {manifest_path}")
    return [row["image_path"] for row in rows]


def load_image(image_path: str, image_size: tuple[int, int] | None = None) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    if image_size is None:
        return image
    return image.resize(image_size, Image.BICUBIC)


def validate_positive_odd_integer(option_name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{option_name} must be greater than or equal to 1.")
    if value % 2 == 0:
        raise ValueError(f"{option_name} must be an odd integer for Gaussian blur.")


def validate_feature_args(args, feature_extractor) -> tuple[list[int], str | None, bool]:
    if args.feature_source == "final":
        if args.feature_layers:
            raise ValueError("`feature_layers` is only valid when `feature_source=intermediate`.")
        if args.also_extract_final:
            raise ValueError("`also_extract_final` is only valid when `feature_source=intermediate`.")
        return [], None, True

    if not args.feature_layers:
        raise ValueError("`feature_layers` is required when `feature_source=intermediate`.")

    layer_indices = list(dict.fromkeys(args.feature_layers))
    if min(layer_indices) < 1:
        raise ValueError("`feature_layers` must be 1-based positive integers.")

    max_layer = feature_extractor.max_layer_index()
    if max_layer < 1:
        raise ValueError("The current backbone does not expose intermediate layers for extraction.")
    invalid_layers = [layer_idx for layer_idx in layer_indices if layer_idx > max_layer]
    if invalid_layers:
        raise ValueError(
            f"`feature_layers` contains invalid indices {invalid_layers}. "
            f"Supported range for the current backbone is [1, {max_layer}]."
        )

    resolved_readout = feature_extractor.resolve_readout(args.feature_readout)
    return layer_indices, resolved_readout, args.also_extract_final


def resolve_output_targets(
    output_dir: str,
    layer_indices: list[int],
    readout: str | None,
    include_final: bool,
) -> dict[str, str]:
    target_names = []
    if include_final:
        target_names.append(format_feature_target_name("final"))
    target_names.extend(format_feature_target_name("intermediate", layer_idx, readout) for layer_idx in layer_indices)
    if not target_names:
        raise ValueError("At least one feature target must be resolved for extraction.")
    return {target_name: f"{output_dir}/{target_name}" for target_name in target_names}


def build_augmentation(args, image_size: tuple[int, int]):
    if args.aug_type == "GaussianBlur":
        return GaussianBlur(
            blur_kernel_size=args.gaussian_blur_kernel_size,
            fluctuation_range=args.gaussian_blur_fluctuation_range,
        )
    if args.aug_type == "GaussianNoise":
        return GaussianNoise(mean=0.0, std=25.0, fluctuation_range=0)
    if args.aug_type == "Mosaic":
        return Mosaic(mosaic_level=5)
    if args.aug_type == "RandomCrop":
        return RandomCrop(size=image_size)
    if args.aug_type == "LowResolution":
        return LowResolution(scale=0.1)
    if args.aug_type == "ColorJitter":
        return ColorJitter(s=0.5, p=1.0)
    if args.aug_type == "GrayScale":
        return GrayScale(p=1.0)
    if args.aug_type == "FoveaBlur":
        return FoveaBlur(
            h=image_size[1],
            w=image_size[0],
            blur_kernel_size=args.blur_kernel_size,
            curve_type=args.curve_type,
            system_g=args.system_g,
        )
    return None


def resolve_feature_candidate_name(args, augmentation) -> str:
    if augmentation is None:
        if args.feature_candidate_name is not None:
            raise ValueError("`feature_candidate_name` is only valid when `aug_type` is not None.")
        return "raw"

    candidate_name = args.feature_candidate_name or args.aug_type
    if candidate_name.lower() == "raw":
        raise ValueError("`raw` is reserved for unaugmented image features.")
    if os.path.basename(candidate_name) != candidate_name:
        raise ValueError("`feature_candidate_name` must be a single directory name, not a path.")
    return candidate_name.lower()


def resolve_target_metadata(
    layer_indices: list[int],
    readout: str | None,
    include_final: bool,
) -> dict[str, dict[str, str | int | None]]:
    target_metadata = {}
    if include_final:
        target_metadata[format_feature_target_name("final")] = {
            "feature_source": "final",
            "current_layer": None,
            "feature_readout": None,
        }
    for layer_idx in layer_indices:
        target_name = format_feature_target_name("intermediate", layer_idx, readout)
        target_metadata[target_name] = {
            "feature_source": "intermediate",
            "current_layer": layer_idx,
            "feature_readout": readout,
        }
    return target_metadata


def build_augmentation_metadata(args) -> dict[str, Any]:
    augmentation_params: dict[str, str | int | float] = {}
    if args.aug_type == "GaussianBlur":
        augmentation_params["gaussian_blur_kernel_size"] = args.gaussian_blur_kernel_size
        augmentation_params["gaussian_blur_fluctuation_range"] = args.gaussian_blur_fluctuation_range
    elif args.aug_type == "FoveaBlur":
        augmentation_params["blur_kernel_size"] = args.blur_kernel_size
        augmentation_params["system_g"] = args.system_g
        augmentation_params["curve_type"] = args.curve_type

    return prune_none_values(
        {
            "type": args.aug_type,
            "repeat_times": args.repeat_times,
            "params": augmentation_params or None,
        }
    )


def get_split_filename(split_name: str) -> str:
    return f"{split_name}.npy"


def load_saved_feature_shapes(
    target_dirs: dict[str, str],
    candidate_name: str,
    split_name: str,
) -> dict[str, list[int]]:
    split_shapes = {}
    file_name = get_split_filename(split_name)
    for target_name, target_dir in target_dirs.items():
        feature_path = os.path.join(target_dir, candidate_name, file_name)
        feature_array = np.load(feature_path, mmap_mode="r")
        split_shapes[target_name] = list(feature_array.shape)
        del feature_array
    return split_shapes


def build_scheduler_runtime_metadata(args) -> dict[str, Any] | None:
    runtime_metadata = dict(getattr(args, "runtime_metadata", {}))
    scheduler_keys = ("group", "jobs", "devices", "parallel", "job_device_map")
    scheduler_metadata = {
        key: runtime_metadata.get(key) for key in scheduler_keys if runtime_metadata.get(key) is not None
    }
    return scheduler_metadata or None


def build_feature_metadata_dict(
    args,
    resolved_backbone_config,
    feature_extractor,
    model_parameter_count: int,
    target_name: str,
    target_metadata: dict[str, str | int | None],
    candidate_name: str,
    input_metadata: dict[str, Any],
    shapes: dict[str, list[int]],
) -> dict[str, Any]:
    metadata_dict = {
        "provenance": {
            "config": args.source_config_path,
            "job": args.source_job_name,
        },
        "input": input_metadata,
        "model": {
            "family": resolved_backbone_config.family,
            "backbone": resolved_backbone_config.backbone,
            "backend": resolved_backbone_config.backend,
            "pretrained": resolved_backbone_config.pretrained,
            "architecture": resolved_backbone_config.architecture,
            "parameter_count": model_parameter_count,
            "parameter_count_m": round(model_parameter_count / 1e6, 2),
            "parameter_count_b": round(model_parameter_count / 1e9, 4),
            "input_image_size": FlowStyleList(feature_extractor.input_image_size()),
            "total_intermediate_layers": feature_extractor.max_layer_index(),
        },
        "feature": {
            "target_name": target_name,
            "current_layer": target_metadata["current_layer"],
            "readout": target_metadata["feature_readout"],
            "candidate_name": candidate_name,
            "also_extract_final": bool(args.also_extract_final),
        },
        "augmentation": build_augmentation_metadata(args),
        "artifact": {
            "feature_dim": next(iter(shapes.values()))[-1],
            "shapes": {split_name: FlowStyleList(shape) for split_name, shape in shapes.items()},
        },
        "runtime": {
            "device": args.device,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "model_cache_dir": args.model_cache_dir,
            "scheduler": build_scheduler_runtime_metadata(args),
        },
    }
    return relativize_project_root_paths(prune_none_values(metadata_dict), PROJECT_ROOT)


def write_feature_metadata(
    args,
    resolved_backbone_config,
    feature_extractor,
    model_parameter_count: int,
    target_dirs: dict[str, str],
    target_metadata: dict[str, dict[str, str | int | None]],
    candidate_name: str,
    input_metadata: dict[str, Any],
    shapes: dict[str, dict[str, list[int]]],
) -> None:
    for target_name, target_dir in target_dirs.items():
        candidate_dir = os.path.join(target_dir, candidate_name)
        metadata_dict = build_feature_metadata_dict(
            args=args,
            resolved_backbone_config=resolved_backbone_config,
            feature_extractor=feature_extractor,
            model_parameter_count=model_parameter_count,
            target_name=target_name,
            target_metadata=target_metadata[target_name],
            candidate_name=candidate_name,
            input_metadata=input_metadata,
            shapes={split_name: split_shapes[target_name] for split_name, split_shapes in shapes.items()},
        )
        write_yaml(os.path.join(candidate_dir, METADATA_FILE_NAME), metadata_dict)


def extract_image_features(
    image_list: list[str],
    num_images_per_object: int | None,
    batch_size: int,
    feature_extractor,
    feature_layers: list[int],
    feature_readout: str | None,
    include_final: bool,
    augmentation,
):
    all_features = None
    image_size = feature_extractor.input_image_size()

    with tqdm(total=len(image_list)) as progress_bar:
        for start_idx in range(0, len(image_list), batch_size):
            batch_image_paths = image_list[start_idx : start_idx + batch_size]
            batch_images = [load_image(image_path, image_size) for image_path in batch_image_paths]
            extracted = feature_extractor.extract_targets_batch(
                images=batch_images,
                layer_indices=feature_layers,
                readout=feature_readout,
                include_final=include_final,
                augmentation=augmentation,
            )

            if all_features is None:
                all_features = {target_name: [] for target_name in extracted}

            for target_name, feature_tensor in extracted.items():
                all_features[target_name].append(feature_tensor.detach().float().cpu().numpy())

            progress_bar.update(len(batch_image_paths))

    assert all_features is not None

    reshaped_features = {}
    for target_name, feature_list in all_features.items():
        feature_array = np.concatenate(feature_list, axis=0)
        print(f"{target_name:>16} {feature_array.shape}")
        if num_images_per_object is None:
            reshaped_features[target_name] = feature_array
            continue
        assert feature_array.shape[0] % num_images_per_object == 0
        reshaped_features[target_name] = feature_array.reshape(-1, num_images_per_object, feature_array.shape[-1])

    return reshaped_features


def extract_repeated_image_features(
    image_list: list[str],
    num_images_per_object: int | None,
    batch_size: int,
    feature_extractor,
    feature_layers: list[int],
    feature_readout: str | None,
    include_final: bool,
    augmentation,
    repeat_times: int,
):
    repeated_features = None
    for _ in range(repeat_times):
        extracted = extract_image_features(
            image_list=image_list,
            num_images_per_object=num_images_per_object,
            batch_size=batch_size,
            feature_extractor=feature_extractor,
            feature_layers=feature_layers,
            feature_readout=feature_readout,
            include_final=include_final,
            augmentation=augmentation,
        )
        if repeated_features is None:
            repeated_features = {target_name: [] for target_name in extracted}
        for target_name, feature_array in extracted.items():
            repeated_features[target_name].append(feature_array)

    assert repeated_features is not None
    return {target_name: np.stack(feature_list, axis=0) for target_name, feature_list in repeated_features.items()}


def maybe_skip_existing_outputs(target_dirs: dict[str, str], candidate_name: str, split_names: list[str]) -> bool:
    expected_paths = []
    for target_dir in target_dirs.values():
        candidate_dir = os.path.join(target_dir, candidate_name)
        expected_paths.extend(os.path.join(candidate_dir, get_split_filename(name)) for name in split_names)

    if expected_paths and all(os.path.exists(path) for path in expected_paths):
        print("All target feature files already exist, skipping feature extraction...")
        return True
    return False


def save_feature_dict(
    feature_dict: dict[str, np.ndarray],
    target_dirs: dict[str, str],
    split_name: str,
    candidate_name: str,
) -> dict[str, list[int]]:
    file_name = get_split_filename(split_name)
    saved_shapes = {}
    for target_name, feature_array in feature_dict.items():
        target_dir = os.path.join(target_dirs[target_name], candidate_name)
        os.makedirs(target_dir, exist_ok=True)
        save_path = os.path.join(target_dir, file_name)
        print(f"Saving {target_name} {split_name} features to {save_path}")
        np.save(save_path, feature_array)
        saved_shapes[target_name] = list(feature_array.shape)
    return saved_shapes


def print_input_args(args) -> None:
    print("Input arguments:")
    if getattr(args, "source_config_path", None) is not None:
        print(f"{'config':22} {args.source_config_path}")
    if getattr(args, "source_job_name", None) is not None:
        print(f"{'job':22} {args.source_job_name}")
    if getattr(args, "source_default_env_path", None) is not None:
        print(f"{'default_env':22} {args.source_default_env_path}")
    if getattr(args, "source_path_env_key", None) is not None:
        print(f"{'path_env_key':22} {args.source_path_env_key}")

    for key in DEFAULT_EXTRACT_ARGS:
        print(f"{key:22} {getattr(args, key)}")

    runtime_metadata = dict(getattr(args, "runtime_metadata", {}))
    if runtime_metadata:
        print(f"{'runtime':22} {runtime_metadata}")


def run_extraction(args) -> int:
    if args.aug_type == "GaussianBlur":
        validate_positive_odd_integer("gaussian_blur_kernel_size", args.gaussian_blur_kernel_size)
        if args.gaussian_blur_fluctuation_range < 0:
            raise ValueError("`gaussian_blur_fluctuation_range` must be greater than or equal to 0.")
    elif args.aug_type == "FoveaBlur":
        validate_positive_odd_integer("blur_kernel_size", args.blur_kernel_size)

    if args.batch_size < 1:
        raise ValueError("`batch_size` must be greater than or equal to 1.")

    actual_seed = seed_everything(args.seed)
    update_runtime_seed(args, actual_seed)
    image_splits: dict[str, tuple[list[str], int | None]] = {}
    if args.image_manifest is not None:
        image_list = load_manifest_image_paths(args.image_manifest)
        image_splits[MANIFEST_SPLIT_NAME] = (image_list, None)
        input_metadata = {"image_manifest": args.image_manifest, "num_images": len(image_list)}
    else:
        train_image_dir = os.path.join(args.image_set_dir, "train_images")
        test_image_dir = os.path.join(args.image_set_dir, "test_images")
        args.num_images_per_object_train = resolve_num_images_per_object(
            image_dir=train_image_dir,
            configured_value=args.num_images_per_object_train,
            split_name="train",
        )
        args.num_images_per_object_test = resolve_num_images_per_object(
            image_dir=test_image_dir,
            configured_value=args.num_images_per_object_test,
            split_name="test",
        )
        image_splits["train"] = (collect_image_paths(train_image_dir), args.num_images_per_object_train)
        image_splits["test"] = (collect_image_paths(test_image_dir), args.num_images_per_object_test)
        input_metadata = {
            "image_set_dir": args.image_set_dir,
            "num_images_per_object": {
                "train": args.num_images_per_object_train,
                "test": args.num_images_per_object_test,
            },
        }

    print_input_args(args)

    resolved_backbone_config = resolve_backbone_config(args.family, args.backbone, args.pretrained)
    backbone_output_dir = os.path.join(args.output_dir, args.family, args.backbone)
    model_device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    args.device = str(model_device)
    model, processor = load_model_and_processor(
        args.family,
        args.backbone,
        args.pretrained,
        model_device,
        model_cache_dir=args.model_cache_dir,
    )
    feature_extractor = build_vision_feature_extractor(args.family, args.backbone, model, processor, model_device)
    model_parameter_count = feature_extractor.image_encoder_parameter_count()
    feature_layers, feature_readout, include_final = validate_feature_args(args, feature_extractor)
    augmentation = build_augmentation(args, feature_extractor.input_image_size())
    candidate_name = resolve_feature_candidate_name(args, augmentation)

    target_dirs = resolve_output_targets(
        output_dir=backbone_output_dir,
        layer_indices=feature_layers,
        readout=feature_readout,
        include_final=include_final,
    )
    target_metadata = resolve_target_metadata(feature_layers, feature_readout, include_final)
    print("Feature targets:")
    for target_name, target_dir in target_dirs.items():
        print(f"{target_name:22} {target_dir}/{candidate_name}")

    split_names = list(image_splits)
    if maybe_skip_existing_outputs(target_dirs, candidate_name, split_names):
        shapes = {name: load_saved_feature_shapes(target_dirs, candidate_name, name) for name in split_names}
    else:
        shapes = {}
        for split_name, (image_list, num_images_per_object) in image_splits.items():
            feature_dict = extract_repeated_image_features(
                image_list=image_list,
                num_images_per_object=num_images_per_object,
                batch_size=args.batch_size,
                feature_extractor=feature_extractor,
                feature_layers=feature_layers,
                feature_readout=feature_readout,
                include_final=include_final,
                augmentation=augmentation,
                repeat_times=1 if augmentation is None else args.repeat_times,
            )
            shapes[split_name] = save_feature_dict(feature_dict, target_dirs, split_name, candidate_name)

    write_feature_metadata(
        args=args,
        resolved_backbone_config=resolved_backbone_config,
        feature_extractor=feature_extractor,
        model_parameter_count=model_parameter_count,
        target_dirs=target_dirs,
        target_metadata=target_metadata,
        candidate_name=candidate_name,
        input_metadata=input_metadata,
        shapes=shapes,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_config_parser()
    args = parser.parse_args(argv)
    args.config = os.path.abspath(args.config)

    try:
        profile = load_extract_profile(args.config)
        runtime_defaults = load_extract_runtime_env_defaults(profile["default_env_path"])
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.devices is None:
        args.devices = str(runtime_defaults["DEVICES"])
    if args.parallel is None:
        args.parallel = int(runtime_defaults["PARALLEL"])
    if args.batch_size is None:
        args.batch_size = int(runtime_defaults["BATCH_SIZE"])
    if args.seed is None and runtime_defaults["SEED"] is not None:
        args.seed = int(runtime_defaults["SEED"])

    if args.batch_size < 1:
        parser.error("`--batch-size` must be greater than or equal to 1.")

    if args.job is not None:
        if args.device is None:
            parser.error("`--job` requires `--device`.")
        if args.jobs is not None or args.group is not None or args.job_device_map is not None:
            parser.error("`--job` cannot be combined with `--jobs`, `--group`, or `--job-device-map`.")
        extract_args = build_extract_args(
            profile=profile,
            job_name=args.job,
            device_spec=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
            runtime_metadata=build_runtime_metadata(
                group=args.runtime_group,
                jobs=args.runtime_jobs,
                devices=args.runtime_devices,
                parallel=args.runtime_parallel,
                job_device_map=args.runtime_job_device_map,
                device=normalize_device_spec(args.device),
                batch_size=args.batch_size,
                seed=args.seed,
            ),
        )
        try:
            return run_extraction(extract_args)
        except ValueError as exc:
            parser.error(str(exc))

    if args.device is not None:
        parser.error("`--device` is only valid together with `--job`.")

    try:
        return run_extract_scheduler(
            args,
            profile,
            runtime_defaults,
            script_path=os.path.abspath(__file__),
            run_extraction_fn=run_extraction,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 1


if __name__ == "__main__":
    main()
