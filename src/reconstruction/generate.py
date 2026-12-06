"""Generate images from CLIP ViT-H-14 image features (and optional coarse init images) with SDXL-Turbo and IP-Adapter."""

import argparse
import csv
from fnmatch import fnmatch
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageFilter
import torch
from tqdm import tqdm
import yaml

from extract.extract_feature import collect_image_paths

GENERATION_DEFAULTS = dict(
    model='stabilityai/sdxl-turbo', variant='fp16', ip_adapter='h94/IP-Adapter', ip_adapter_subfolder='sdxl_models',
    ip_adapter_weight='ip-adapter_sdxl_vit-h.safetensors', ip_adapter_scale=1.0, num_inference_steps=4,
    guidance_scale=0.0, strength=None, init_blur_sigma=0.0, seeds=list(range(10)), jpeg_quality=75,
)
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}


def load_pipelines(settings, device, need_img2img=False):
    from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
    txt2img = AutoPipelineForText2Image.from_pretrained(settings['model'], variant=settings['variant'],
                                                        torch_dtype=torch.float16)
    txt2img.load_ip_adapter(settings['ip_adapter'], subfolder=settings['ip_adapter_subfolder'],
                            weight_name=settings['ip_adapter_weight'], image_encoder_folder=None)
    txt2img.set_ip_adapter_scale(settings['ip_adapter_scale'])
    txt2img.vae.enable_slicing()  # decode latents one at a time; the batched fp32 decode of 10 images needs >10 GB
    txt2img.set_progress_bar_config(disable=True)
    txt2img = txt2img.to(device)
    img2img = None
    if need_img2img:
        img2img = AutoPipelineForImage2Image.from_pipe(txt2img)
        img2img.set_progress_bar_config(disable=True)
    return txt2img, img2img


def load_features(path, num_stimuli, embed_dim=1024):
    """Return [num_stimuli, embed_dim] conditioning features from a cache/prediction file, or zeros if omitted."""
    if path is None:
        return np.zeros((num_stimuli, embed_dim), dtype=np.float32)
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path) as data:
            features = data['test_predicted']
    else:
        features = np.load(path)
    return features.reshape(-1, features.shape[-1]).astype(np.float32)


def load_init_images(path, num_stimuli, image_size, blur_sigma=0.0):
    """Load coarse initial images from a directory or .npy/.npz array and resize to (image_size, image_size)."""
    path = Path(path)
    images = []
    if path.is_dir():
        direct_files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        file_paths = [str(p) for p in direct_files] if direct_files else collect_image_paths(str(path))
        for file_path in file_paths:
            with Image.open(file_path) as img:
                images.append(img.convert('RGB'))
    else:
        if path.suffix == '.npz':
            with np.load(path) as data:
                key = 'test_predicted' if 'test_predicted' in data.files else data.files[0]
                array = data[key]
        else:
            array = np.load(path)
        if array.ndim != 4:
            raise ValueError(f'{path}: expected 4D image array, got shape {array.shape}.')
        if array.shape[1] == 3 and array.shape[-1] != 3:
            array = np.transpose(array, (0, 2, 3, 1))
        if np.issubdtype(array.dtype, np.floating):
            array = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
        images = [Image.fromarray(frame, mode='RGB') for frame in array]
    if len(images) != num_stimuli:
        raise ValueError(f'{path}: {len(images)} init images for {num_stimuli} test stimuli.')
    processed = []
    for img in images:
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        if blur_sigma and blur_sigma > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(blur_sigma)))
        processed.append(img)
    return processed


def expand_target_specs(config):
    """Yield (name, feature_path, output_dir, init_path, settings) for all configured targets."""
    base_settings = {**GENERATION_DEFAULTS, **(config.get('generation') or {})}
    for name, target in config['targets'].items():
        settings = {**base_settings, **(target.get('generation') or {})}
        if 'head_root' in target:
            init_root = Path(target['init_root']) if target.get('init_root') is not None else None
            init_filename = target.get('init_filename', 'predicted_coarse.npz')
            shared_init = Path(target['init_images']) if target.get('init_images') is not None else None
            out_root = Path(target['output_root']) if target.get('output_root') is not None else None
            for prediction in sorted(Path(target['head_root']).glob('seed_*/*/predicted_features.npz')):
                seed_name, run_name = prediction.parent.parent.name, prediction.parent.name
                out_dir = (out_root / seed_name / run_name) if out_root is not None else prediction.parent
                init_path = (init_root / seed_name / run_name / init_filename) if init_root is not None else shared_init
                yield f'{name}/{seed_name}/{run_name}', prediction, out_dir, init_path, settings
        else:
            feature_path = Path(target['features']) if target.get('features') is not None else None
            init_path = Path(target['init_images']) if target.get('init_images') is not None else None
            yield name, feature_path, Path(target['output_dir']), init_path, settings


def expand_targets(config):
    """Yield (name, feature path, output dir) for explicit targets and for every head run under head_root."""
    for name, feature_path, output_dir, _, _ in expand_target_specs(config):
        yield name, feature_path, output_dir


@torch.inference_mode()
def generate_target(txt2img_pipe, img2img_pipe, name, feature_path, init_path, output_dir, settings, image_paths, args):
    if feature_path is None and float(settings['ip_adapter_scale']) != 0.0:
        raise ValueError(f'{name}: features may only be omitted when ip_adapter_scale is 0.0.')
    features = load_features(feature_path, len(image_paths))
    if len(features) != len(image_paths):
        raise ValueError(f'{feature_path}: {len(features)} features for {len(image_paths)} test images.')
    image_size = txt2img_pipe.unet.config.sample_size * txt2img_pipe.vae_scale_factor
    use_img2img = init_path is not None
    init_images, eff_timesteps = None, None
    if use_img2img:
        strength = settings.get('strength')
        if strength is None or not (0.0 < float(strength) <= 1.0):
            raise ValueError(f'{name}: img2img requires strength in (0, 1], got {strength}.')
        strength = float(strength)
        img2img_pipe.scheduler.set_timesteps(settings['num_inference_steps'], device=args.device)
        eff_timesteps, _ = img2img_pipe.get_timesteps(settings['num_inference_steps'], strength, args.device)
        if len(eff_timesteps) < 1:
            raise ValueError(
                f'{name}: num_inference_steps={settings["num_inference_steps"]} and strength={strength} '
                'yield 0 denoising steps.'
            )
        init_images = load_init_images(init_path, len(image_paths), image_size, settings.get('init_blur_sigma', 0.0))
        img2img_pipe.set_ip_adapter_scale(settings['ip_adapter_scale'])
    else:
        txt2img_pipe.set_ip_adapter_scale(settings['ip_adapter_scale'])

    images_dir = output_dir / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    seeds = settings['seeds']
    rows, start, generated = [], time.time(), 0
    for index, feature in enumerate(tqdm(features, desc=name, unit='stimulus')):
        # File names count stimuli and samples from 1; class_index and sample_index in samples.csv stay 0-based.
        targets = [(k, seed, images_dir / f'{index + 1:03d}_{k + 1:02d}.jpg') for k, seed in enumerate(seeds)]
        # All seeds of a stimulus are generated in one batch; batch size changes fp16 numerics, so a
        # partially generated stimulus is redone in full rather than filled in.
        if args.force or not all(path.exists() for _, _, path in targets):
            embeds = torch.as_tensor(feature, device=args.device, dtype=torch.float16).view(1, 1, -1)
            generators = [torch.Generator(device=args.device).manual_seed(seed) for _, seed, _ in targets]
            if use_img2img:
                images = img2img_pipe(
                    prompt='', image=init_images[index], strength=strength, ip_adapter_image_embeds=[embeds],
                    num_images_per_prompt=len(targets), num_inference_steps=settings['num_inference_steps'],
                    guidance_scale=settings['guidance_scale'], generator=generators,
                ).images
            else:
                images = txt2img_pipe(
                    prompt='', ip_adapter_image_embeds=[embeds], num_images_per_prompt=len(targets),
                    num_inference_steps=settings['num_inference_steps'],
                    guidance_scale=settings['guidance_scale'], generator=generators,
                ).images
            for image, (_, _, path) in zip(images, targets):
                image.save(path, format='JPEG', quality=settings['jpeg_quality'], optimize=True, progressive=True)
            generated += len(targets)
        rows.extend(dict(class_index=index, sample_index=k, seed=seed, gt_image_path=image_paths[index],
                         image_path=str(path.relative_to(output_dir))) for k, seed, path in targets)
    seconds = time.time() - start
    with (output_dir / 'samples.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    norms = np.linalg.norm(features, axis=1)
    provenance = dict(config=str(args.config), target=name,
                      features=str(feature_path) if feature_path is not None else None)
    if use_img2img:
        provenance['init_images'] = str(init_path)
    gen_meta = dict(**settings, mode='img2img' if use_img2img else 'txt2img', prompt='', image_encoder=None,
                    unet_dtype='float16', vae_dtype='float32', image_size=[image_size, image_size],
                    num_samples=len(seeds), num_images=len(rows))
    if use_img2img:
        gen_meta['effective_num_steps'] = int(len(eff_timesteps))
        gen_meta['effective_timesteps'] = [int(round(float(t))) for t in eff_timesteps.detach().cpu().tolist()]
    record = dict(
        provenance=provenance,
        input=dict(num_stimuli=len(features), feature_dim=features.shape[1],
                   feature_norm_mean=float(norms.mean()), feature_norm_std=float(norms.std()),
                   image_order='sorted class directories, then sorted image files under image_set_dir/test_images'),
        generation=gen_meta,
        runtime=dict(device=args.device, images_generated=generated, generate_seconds=seconds),
    )
    with (output_dir / 'metadata.yaml').open('w') as handle:
        yaml.safe_dump(record, handle, sort_keys=False)
    print(f'{name}: {generated} images generated ({len(rows)} total) in {seconds:.0f}s -> {output_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path,
                        help='Generation YAML with image_set_dir, generation settings and targets.')
    parser.add_argument('--targets', nargs='+', help='Target names; default: all configured targets.')
    parser.add_argument('--runs', nargs='+', help='Glob patterns matching expanded target names.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--force', action='store_true', help='Regenerate existing images.')
    args = parser.parse_args()
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    base_settings = {**GENERATION_DEFAULTS, **(config.get('generation') or {})}
    image_paths = collect_image_paths(str(Path(config['image_set_dir']) / 'test_images'))
    selected = []
    for spec in expand_target_specs(config):
        name = spec[0]
        if args.targets and name.split('/')[0] not in args.targets:
            continue
        if args.runs and not any(fnmatch(name, pattern) for pattern in args.runs):
            continue
        selected.append(spec)
    if not selected:
        parser.error('No generation targets matched the selection.')
    need_img2img = any(spec[3] is not None for spec in selected)
    txt2img_pipe, img2img_pipe = load_pipelines(base_settings, args.device, need_img2img=need_img2img)
    for name, feature_path, output_dir, init_path, target_settings in selected:
        generate_target(txt2img_pipe, img2img_pipe, name, feature_path, init_path, output_dir,
                        target_settings, image_paths, args)


if __name__ == '__main__':
    main()
