"""Evaluate frozen score-mode retrieval models against class image prototypes."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from module.dataset import load_subject_eeg
from retrieval.checkpoint import load_metadata, load_models_from_metadata, resolve_configured_jobs, runtime_specs_from_metadata
from module.util import compute_retrieval_metrics_from_similarity, seed_everything


def read_manifest(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    labels = np.array([int(row['class_index']) for row in rows])
    if set(labels) != set(range(200)):
        raise ValueError('The manifest must cover exactly classes 0..199.')
    classes = [next(row for row in rows if int(row['class_index']) == i)
               for i in range(200)]
    return labels, classes


def load_reference_features(metadata, root, count):
    arrays, configs = [], []
    sources = sorted(runtime_specs_from_metadata(metadata)['image_features']['sources'],
                     key=lambda source: source['candidate_index'])
    for source in sources:
        directory = Path(root).joinpath(*(source[k] for k in ('family', 'backbone', 'layer', 'prior')))
        feature = np.load(directory / 'image_prototype.npy', mmap_mode='r')
        if feature.shape != (1, count, source['feature_dim']):
            raise ValueError(f'Expected [1, {count}, {source["feature_dim"]}]: {directory}, {feature.shape}')
        arrays.append(feature[0])
        with (directory / 'metadata.yaml').open() as handle:
            configs.append(dict(path=str(directory), metadata=yaml.safe_load(handle)))
    return arrays, configs


@torch.inference_mode()
def build_prototypes(fusion, features, labels, *, batch_size, device, source_l2norm=False):
    counts = torch.as_tensor(np.bincount(labels, minlength=200), device=device).float()
    sums = None
    for start in range(0, len(labels), batch_size):
        parts = [torch.tensor(np.array(x[start:start + batch_size]), device=device, dtype=torch.float32)
                 for x in features]
        if source_l2norm:
            parts = [F.normalize(x, dim=-1) for x in parts]
        encoded = fusion.encode_image(parts)
        if sums is None:
            sums = [x.new_zeros((200, x.shape[-1])) for x in encoded]
        index = torch.as_tensor(labels[start:start + batch_size], device=device)
        for total, vectors in zip(sums, encoded):
            total.index_add_(0, index, vectors)
    return [F.normalize(total / counts[:, None], dim=-1) for total in sums]


@torch.inference_mode()
def evaluate_eeg(model, fusion, prototypes, metadata, batch_size, device):
    eeg_config = metadata['input']['eeg']
    average = eeg_config['data_average']
    scores, labels, sample_ids = [], [], []
    for subject in eeg_config['subjects']['test']:
        eeg = load_subject_eeg(
            subject, eeg_config['data_dir'], selected_channels=eeg_config['selected_channels'],
            time_window=eeg_config['time_window'], average=average['test'],
            data_average_count=average.get('test_count'), data_average_ratio=average.get('test_ratio'),
            random_seed=metadata['runtime']['seed'],
        )
        if eeg.shape[0] != 200:
            raise ValueError(f'Expected 200 test classes, got {eeg.shape[0]}.')
        shape = eeg.shape[:-2]
        indices = list(np.ndindex(shape))
        labels.extend(index[0] for index in indices)
        sample_ids.extend((subject, index[1], index[2] if len(index) == 3 else -1) for index in indices)
        eeg = eeg.reshape(-1, *eeg.shape[-2:])
        for start in range(0, len(eeg), batch_size):
            batch = torch.tensor(eeg[start:start + batch_size], dtype=torch.float32, device=device)
            subjects = torch.full((len(batch),), subject, dtype=torch.long, device=device)
            latent = model(batch, subjects) if metadata['model']['eeg_encoder']['type'] == 'ATM' else model(batch)
            scores.append(fusion.compute_score_matrix_from_embeddings(
                latent, prototypes).cpu().numpy())
    return np.concatenate(scores), np.array(labels), sample_ids


def evaluate_run(config, job, args):
    run = Path(job['run_dir'])
    metadata = load_metadata(None, str(run / 'checkpoint_last.pth'))
    seed = metadata['runtime']['seed']
    seed_everything(seed)
    with (run / 'checkpoint_summary.json').open() as handle:
        summary = json.load(handle)
    policy = config.get('checkpoint', 'auto')
    if policy == 'auto':
        policy = 'val_best' if summary['policies']['val_best']['enabled'] else 'last'
    if policy not in ('last', 'val_best'):
        raise ValueError('checkpoint must be auto, last, or val_best.')
    selected = summary['policies'][policy]
    checkpoint = run / selected['checkpoint_path']
    output = Path(config['output_root']) / f'seed_{seed}' / run.name
    output.mkdir(parents=True, exist_ok=True)
    model, fusion = load_models_from_metadata(metadata, str(checkpoint), device=args.device)
    if fusion.mode != 'score':
        raise ValueError('Image prototype evaluation requires score-mode fusion.')
    labels, classes = read_manifest(config['image_manifest'])
    features, feature_configs = load_reference_features(metadata, config['feature_root'], len(labels))
    cache = output / 'class_prototype.npz'
    if args.reuse_prototypes:
        with np.load(cache) as stored:
            if stored['model_ids'].tolist() != fusion.model_ids:
                raise ValueError(f'Prototype branch order differs: {cache}')
            prototypes = [torch.tensor(stored[f'branch_{i}'], device=args.device)
                          for i in range(len(fusion.model_ids))]
    else:
        prototypes = build_prototypes(
            fusion, features, labels, batch_size=args.batch_size, device=args.device,
            source_l2norm=runtime_specs_from_metadata(metadata)['image_features'].get('source_feature_l2norm', False),
        )
        np.savez(cache, model_ids=np.array(fusion.model_ids), class_indices=np.arange(200),
                 **{f'branch_{i}': x.cpu().numpy() for i, x in enumerate(prototypes)})
    scores, targets, sample_ids = evaluate_eeg(model, fusion, prototypes, metadata, args.batch_size, args.device)
    metrics = compute_retrieval_metrics_from_similarity(scores, targets)
    ranked = np.argsort(-scores, axis=1)[:, :5]
    with (output / 'predictions.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sample_index', 'subject', 'image_index', 'repetition_index', 'class_index',
                         'object_id', *[f'top{i}_class' for i in range(1, 6)],
                         *[f'top{i}_score' for i in range(1, 6)]])
        for i, (target, identifiers, top) in enumerate(zip(targets, sample_ids, ranked)):
            writer.writerow([i, *identifiers, target, classes[target]['object_id'], *top, *scores[i, top]])
    with (output / 'result.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['test top1', 'test top5'])
        writer.writeheader()
        writer.writerow({'test top1': metrics['top1'], 'test top5': metrics['top5']})
    record = dict(
        provenance=dict(config=str(args.config), source_run=str(run), checkpoint=str(checkpoint),
                        checkpoint_policy=policy, checkpoint_epoch=selected['selected_epoch']),
        input=dict(eeg=metadata['input']['eeg'], image_manifest=config['image_manifest'],
                   classes=[{k: row[k] for k in ('class_index', 'object_id', 'object_name', 'class_image_count')}
                            for row in classes],
                   sources=runtime_specs_from_metadata(metadata)['image_features']['sources'],
                   feature_configs=feature_configs),
        model=dict(model_ids=fusion.model_ids, runtime_specs=runtime_specs_from_metadata(metadata)),
        evaluation=dict(protocol='independent_same_class_images', num_classes=200,
                        prototype='encode each image, class mean, L2 normalize',
                        num_reference_images=len(labels), metrics=metrics),
        runtime=dict(seed=seed, device=args.device, batch_size=args.batch_size,
                     reused_prototypes=args.reuse_prototypes, output_name=run.name),
    )
    with (output / 'metadata.yaml').open('w') as handle:
        yaml.safe_dump(record, handle, sort_keys=False)
    print(f'{run.name}: top1={metrics["top1"]:.2f}, top5={metrics["top5"]:.2f}', flush=True)
    return output.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--jobs', nargs='+', help='Job names; default: all configured jobs.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--reuse-prototypes', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    jobs = resolve_configured_jobs(config)
    result_dirs = set()
    for name in args.jobs or jobs:
        result_dirs.add(evaluate_run(config, jobs[name], args))
    for directory in sorted(result_dirs):
        subprocess.run([sys.executable, '-m', 'analysis.compute_avg_results', '--result_dir', str(directory)], check=True)


if __name__ == '__main__':
    main()
