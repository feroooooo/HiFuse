"""Evaluate reconstruction samples and summarize paired seed results."""

import argparse
from fnmatch import fnmatch
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms as T
from torchvision.models import alexnet, AlexNet_Weights, inception_v3, Inception_V3_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity
from tqdm import tqdm
import yaml

from reconstruction.generate import expand_target_specs, expand_targets, GENERATION_DEFAULTS

METRICS = ['PixCorr', 'SSIM', 'AlexNet(2)', 'AlexNet(5)', 'Inception', 'CLIP', 'SwAV']
PROTOCOL = 'enigma-seven-corrected-two-way-v1'


def centered_unit(features):
    features = np.asarray(features, dtype=np.float64)
    features = features - features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Pearson correlation is undefined for a constant image or feature vector.')
    return features / norms


def two_way_identification(real, predicted):
    """For each prediction, compare its true stimulus against every other stimulus."""
    n = len(real)
    if n < 2 or n != len(predicted):
        raise ValueError('Two-way identification requires matching sets with at least two stimuli.')
    correlations = centered_unit(real) @ centered_unit(predicted).T
    wins = correlations < np.diag(correlations)[None, :]
    np.fill_diagonal(wins, False)
    return wins.sum(axis=0) / (n - 1)


def read_images(paths, generated=False):
    images = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert('RGB')
            # ENIGMA reloads generated JPEGs through PIL's default bicubic resize;
            # ground truth uses torchvision's bilinear tensor resize.
            if generated:
                image = image.resize((224, 224), Image.Resampling.BICUBIC)
            tensor = T.functional.to_tensor(image)
            images.append(T.functional.resize(tensor, [224, 224], antialias=True))
    return torch.stack(images)


class Evaluator:
    def __init__(self, device, batch_size):
        import open_clip

        self.device, self.batch_size = device, batch_size
        alex = create_feature_extractor(alexnet(weights=AlexNet_Weights.IMAGENET1K_V1),
                                        return_nodes={'features.4': 'AlexNet(2)', 'features.11': 'AlexNet(5)'})
        inception = create_feature_extractor(inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1),
                                             return_nodes={'avgpool': 'Inception'})
        clip = open_clip.create_model('ViT-L-14', pretrained='openai', force_quick_gelu=True)
        swav = create_feature_extractor(torch.hub.load('facebookresearch/swav:main', 'resnet50', trust_repo=True),
                                       return_nodes={'avgpool': 'SwAV'})
        self.models = [(alex, 256, False), (inception, 342, False),
                       (clip, 224, True), (swav, 224, False)]
        for model, _, _ in self.models:
            model.eval().requires_grad_(False).to(device)
        self.gt_cache = {}

    @torch.inference_mode()
    def features(self, images):
        features = {}
        for model, size, is_clip in self.models:
            mean = [0.48145466, 0.4578275, 0.40821073] if is_clip else [0.485, 0.456, 0.406]
            std = [0.26862954, 0.26130258, 0.27577711] if is_clip else [0.229, 0.224, 0.225]
            parts = {}
            for batch in images.split(self.batch_size):
                batch = T.functional.resize(batch.to(self.device), [size, size], antialias=True)
                batch = T.functional.normalize(batch, mean, std)
                outputs = {'CLIP': model.encode_image(batch)} if is_clip else model(batch)
                for name, value in outputs.items():
                    parts.setdefault(name, []).append(value.flatten(1).float().cpu().numpy())
            features.update({name: np.concatenate(values) for name, values in parts.items()})
        return features

    def ground_truth(self, paths):
        key = tuple(map(str, paths))
        if key not in self.gt_cache:
            images = read_images(paths)
            self.gt_cache[key] = (images, self.features(images))
        return self.gt_cache[key]

    def scores(self, real_images, real_features, predicted_images):
        scores = {'PixCorr': [], 'SSIM': []}
        for real, predicted in zip(real_images, predicted_images):
            real, predicted = [T.functional.resize(x, [512, 512], antialias=True).numpy()
                               for x in (real, predicted)]
            scores['PixCorr'].append(np.corrcoef(real.ravel(), predicted.ravel())[0, 1])
            scores['SSIM'].append(structural_similarity(
                rgb2gray(real.transpose(1, 2, 0)), rgb2gray(predicted.transpose(1, 2, 0)),
                gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0))
        predicted_features = self.features(predicted_images)
        for name in METRICS[2:-1]:
            scores[name] = two_way_identification(real_features[name], predicted_features[name])
        scores['SwAV'] = 1 - (centered_unit(real_features['SwAV']) *
                              centered_unit(predicted_features['SwAV'])).sum(axis=1)
        result = pd.DataFrame(scores)
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError('Non-finite reconstruction metrics.')
        return result


def load_samples(output_dir, seeds):
    samples = pd.read_csv(output_dir / 'samples.csv')
    metadata = yaml.safe_load((output_dir / 'metadata.yaml').read_text())
    n = metadata['input']['num_stimuli']
    expected = pd.MultiIndex.from_product([range(n), range(len(seeds))])
    actual = pd.MultiIndex.from_frame(samples[['class_index', 'sample_index']])
    if actual.has_duplicates or len(actual) != len(expected) or len(expected.difference(actual)):
        raise ValueError(f'{output_dir}: incomplete or duplicate stimulus/sample pairs.')
    for index, group in samples.groupby('sample_index'):
        if not (group['seed'] == seeds[index]).all():
            raise ValueError(f'{output_dir}: sampling seeds differ from generation config.')
    if (samples.groupby('class_index').gt_image_path.nunique() != 1).any():
        raise ValueError(f'{output_dir}: inconsistent ground truth paths.')
    return samples.sort_values(['sample_index', 'class_index'])


def evaluate_run(evaluator, name, output_dir, seeds, config_path):
    start = time.monotonic()
    samples = load_samples(output_dir, seeds)
    rows = []
    for index, group in tqdm(samples.groupby('sample_index'), desc=name, total=len(seeds)):
        real, features = evaluator.ground_truth(group.gt_image_path.tolist())
        predicted = read_images([output_dir / p for p in group.image_path], generated=True)
        scores = evaluator.scores(real, features, predicted)
        rows.append(pd.concat([group.reset_index(drop=True), scores], axis=1))
    detailed = pd.concat(rows, ignore_index=True)
    per_sample = detailed.groupby(['sample_index', 'seed'], as_index=False)[METRICS].mean()
    result = per_sample[METRICS].mean().to_frame().T
    detailed.to_csv(output_dir / 'image_metrics.csv', index=False)
    per_sample.to_csv(output_dir / 'sample_metrics.csv', index=False)
    record = dict(protocol=PROTOCOL, target=name, config=str(config_path),
                  num_stimuli=int(samples.class_index.nunique()), sampling_seeds=seeds,
                  device=evaluator.device, batch_size=evaluator.batch_size,
                  evaluate_seconds=time.monotonic() - start, torch_version=str(torch.__version__),
                  aggregation='mean over stimuli per sample, then mean over samples',
                  two_way='strict Pearson comparison against N-1 other stimuli; ties count as failures',
                  preprocessing='GT tensor bilinear / JPEG PIL bicubic to 224; metric tensor bilinear antialias',
                  weights=dict(alexnet='IMAGENET1K_V1', inception='IMAGENET1K_V1',
                               clip='open_clip ViT-L-14 openai QuickGELU', swav='facebookresearch/swav:main resnet50'))
    (output_dir / 'evaluation.json').write_text(json.dumps(record, indent=2) + '\n')
    result.to_csv(output_dir / 'result.csv', index=False)
    print(f'{name}: {result.iloc[0].to_dict()}', flush=True)


def summarize(config, output_dir):
    """Only summarize complete methods; GT is never replicated across subjects or seeds."""
    records = []
    for method, target in config['targets'].items():
        if 'head_root' not in target:
            continue
        runs = list(expand_targets({'targets': {method: target}}))
        if not runs or not all((path / 'result.csv').exists() for _, _, path in runs):
            print(f'Summary: {method} incomplete; omitted.', flush=True)
            continue
        for _, _, path in runs:
            metadata = json.loads((path / 'evaluation.json').read_text())
            if metadata['protocol'] != PROTOCOL:
                raise ValueError(f'{path}: incompatible evaluation protocol.')
            result = pd.read_csv(path / 'result.csv').iloc[0]
            records.append(dict(method=method, seed=int(path.parent.name.removeprefix('seed_')),
                                subject=path.name.rsplit('sub-', 1)[-1], **result[METRICS].to_dict()))
    if not records:
        return
    frame = pd.DataFrame(records)
    if frame.duplicated(['method', 'seed', 'subject']).any():
        raise ValueError('Multiple reconstruction runs for the same method/seed/subject.')
    subject_sets = frame.groupby(['method', 'seed']).subject.agg(lambda x: tuple(sorted(x)))
    if len(set(subject_sets)) != 1:
        raise ValueError('Seed summaries require the same subjects across methods and seeds.')
    per_seed = frame.groupby(['method', 'seed'])[METRICS].mean().reset_index()
    long = per_seed.melt(['method', 'seed'], value_vars=METRICS, var_name='metric', value_name='value')
    summary = long.groupby(['method', 'metric']).value.agg(['mean', 'std', 'count']).reset_index()
    summary = summary.rename(columns={'count': 'num_seeds'})
    output_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(output_dir / 'seed_results_long.csv', index=False)
    summary.to_csv(output_dir / 'seed_summary.csv', index=False)
    if {'single', 'hifuse'} <= set(long.method):
        paired = long.pivot(index=['seed', 'metric'], columns='method', values='value')
        if paired[['single', 'hifuse']].isna().any().any():
            raise ValueError('Single and HiFuse have different seed sets.')
        paired['hifuse_minus_single'] = paired['hifuse'] - paired['single']
        paired.reset_index().to_csv(output_dir / 'fusion_gain_by_seed.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path, help='Existing generation YAML.')
    parser.add_argument('--targets', nargs='+', help='Target names; default: all.')
    parser.add_argument('--runs', nargs='+', help='Glob patterns matching expanded target names.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--summary-dir', type=Path, help='Write seed summaries here after evaluation.')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if args.summary_only and args.summary_dir is None:
        parser.error('--summary-only requires --summary-dir')
    config = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(args.threads)
    evaluator = None
    matched = 0
    if not args.summary_only:
        for name, _, output_dir, _, target_settings in expand_target_specs(config):
            if args.targets and name.split('/')[0] not in args.targets:
                continue
            if args.runs and not any(fnmatch(name, pattern) for pattern in args.runs):
                continue
            seeds = target_settings['seeds']
            matched += 1
            if not args.force and (output_dir / 'result.csv').exists():
                record = json.loads((output_dir / 'evaluation.json').read_text())
                if record['protocol'] != PROTOCOL or record['sampling_seeds'] != seeds:
                    raise ValueError(f'{output_dir}: evaluation settings changed; rerun with --force.')
                print(f'{name}: already evaluated; skipped.', flush=True)
                continue
            load_samples(output_dir, seeds)
            if evaluator is None:
                evaluator = Evaluator(args.device, args.batch_size)
            evaluate_run(evaluator, name, output_dir, seeds, args.config)
        if not matched:
            parser.error('No reconstruction runs matched the selection.')
    if args.summary_dir:
        summarize(config, args.summary_dir)


if __name__ == '__main__':
    main()
