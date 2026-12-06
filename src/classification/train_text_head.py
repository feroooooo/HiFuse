"""Train and evaluate a linear text head on cached frozen EEG latents."""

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
from retrieval.checkpoint import load_metadata, load_models_from_metadata, resolve_configured_jobs
from module.util import compute_retrieval_metrics_from_similarity, seed_everything

HEAD_DEFAULTS = dict(temperature=0.07, epochs=100, batch_size=1024, lr=1e-3, weight_decay=1e-2)


@torch.inference_mode()
def encode_split(model, metadata, split, *, device, batch_size):
    """Flatten subject/object/image/repetition order without applying adapters."""
    config = metadata['input']['eeg']
    average = config['data_average']
    chunks, sample_indices = [], []
    for subject in config['subjects'][split]:
        eeg = load_subject_eeg(
            subject, config['data_dir'], train=split == 'train',
            selected_channels=config['selected_channels'], time_window=config['time_window'],
            average=average[split], data_average_count=average.get(f'{split}_count'),
            data_average_ratio=average.get(f'{split}_ratio'), random_seed=metadata['runtime']['seed'],
        )
        indices = np.array(list(np.ndindex(eeg.shape[:-2])), dtype=np.int64)
        if indices.shape[1] == 2:
            indices = np.column_stack((indices, np.full(len(indices), -1)))
        sample_indices.append(np.column_stack((np.full(len(indices), subject), indices)))
        eeg = eeg.reshape(-1, *eeg.shape[-2:])
        for start in range(0, len(eeg), batch_size):
            batch = torch.as_tensor(eeg[start:start + batch_size], dtype=torch.float32, device=device)
            if metadata['model']['eeg_encoder']['type'] == 'ATM':
                subjects = torch.full((len(batch),), subject, dtype=torch.long, device=device)
                latent = model(batch, subjects)
            else:
                latent = model(batch)
            chunks.append(latent.cpu().numpy())
    indices = np.concatenate(sample_indices)
    return {
        f'{split}_latent': np.concatenate(chunks),
        f'{split}_labels': indices[:, 1],
        f'{split}_sample_indices': indices,
    }


def cache_run(run_dir, *, checkpoint='auto', device='cpu', batch_size=256, force=False):
    run = Path(run_dir)
    metadata = load_metadata(str(run / 'metadata.yaml'), str(run / 'checkpoint_last.pth'))
    with (run / 'checkpoint_summary.json').open() as handle:
        summary = json.load(handle)
    policy = checkpoint
    if policy == 'auto':
        policy = 'val_best' if summary['policies']['val_best']['enabled'] else 'last'
    if policy not in ('val_best', 'last'):
        raise ValueError('checkpoint must be auto, val_best, or last.')
    selected = summary['policies'][policy]
    checkpoint_path = run / selected['checkpoint_path']
    seed = metadata['runtime']['seed']
    output = run / 'eeg_latent.npz'
    if output.exists() and not force:
        print(f'Reusing {output}', flush=True)
        return output
    seed_everything(seed)
    model, fusion = load_models_from_metadata(metadata, str(checkpoint_path), device=device)
    del fusion
    arrays = {}
    for split in ('train', 'test'):
        arrays.update(encode_split(model, metadata, split, device=device, batch_size=batch_size))
        print(f'{run.name}: {split} latent {arrays[f"{split}_latent"].shape}', flush=True)
    np.savez(
        output, **arrays, checkpoint=str(checkpoint_path), checkpoint_policy=policy,
        checkpoint_epoch=selected['selected_epoch'], seed=seed,
        eeg_config_yaml=yaml.safe_dump(metadata['input']['eeg'], sort_keys=False),
        latent_layer='eeg_encoder_output_before_modality_adapters',
        sample_index_columns=np.array(['subject', 'class_index', 'image_index', 'repetition_index']),
    )
    print(f'Wrote {output}', flush=True)
    return output


def read_text_prototypes(manifest_path, feature_path):
    """Return (train, test) prototypes ordered by split class index plus the manifest rows."""
    with Path(manifest_path).open() as handle:
        rows = list(csv.DictReader(handle))
    feature = np.load(feature_path)
    if feature.shape[0] != len(rows):
        raise ValueError(f'Prototype rows {feature.shape[0]} differ from manifest rows {len(rows)}.')
    prototypes, classes = {}, {}
    for split in ('train', 'test'):
        index = [i for i, row in enumerate(rows) if row['split'] == split]
        if [int(rows[i]['class_index']) for i in index] != list(range(len(index))):
            raise ValueError(f'{split} class_index must be contiguous from 0 in manifest order.')
        prototypes[split] = torch.as_tensor(feature[index], dtype=torch.float32)
        classes[split] = [rows[i] for i in index]
    return prototypes, classes


def train_head(train_latent, train_labels, prototypes, head_config, *, seed, device):
    seed_everything(seed)
    head = torch.nn.Linear(train_latent.shape[1], prototypes.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=head_config['lr'],
                                  weight_decay=head_config['weight_decay'])
    latent = torch.as_tensor(train_latent, device=device)
    labels = torch.as_tensor(train_labels, device=device)
    prototypes = prototypes.to(device)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    losses = []
    for _ in range(head_config['epochs']):
        head.train()
        order = torch.randperm(len(latent), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(order), head_config['batch_size']):
            batch = order[start:start + head_config['batch_size']]
            embedded = F.normalize(head(latent[batch]), dim=-1)
            loss = F.cross_entropy(embedded @ prototypes.T / head_config['temperature'], labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(latent))
    head.eval()
    return head, losses


@torch.inference_mode()
def predict(head, latent, prototypes, device):
    embedded = F.normalize(head(torch.as_tensor(latent, device=device)), dim=-1)
    return (embedded @ prototypes.to(device).T).cpu().numpy()


def run_job(config, job, args):
    cache_path = cache_run(job['run_dir'], checkpoint=config.get('checkpoint', 'auto'),
                           device=args.device, batch_size=args.batch_size, force=args.force)
    if args.cache_only:
        return None
    head_config = {**HEAD_DEFAULTS, **(config.get('head') or {})}
    with np.load(cache_path) as cache:
        arrays = {key: cache[key] for key in cache.files}
    seed = int(arrays['seed'])
    output = Path(config['output_root']) / f'seed_{seed}' / Path(job['run_dir']).name
    output.mkdir(parents=True, exist_ok=True)
    prototypes, classes = read_text_prototypes(config['text_manifest'], config['text_prototype'])
    if int(arrays['train_labels'].max()) + 1 != len(classes['train']) or int(arrays['test_labels'].max()) + 1 != len(classes['test']):
        raise ValueError('Cached label range does not match the manifest class counts.')
    head, losses = train_head(arrays['train_latent'], arrays['train_labels'], prototypes['train'],
                              head_config, seed=seed, device=args.device)
    torch.save(dict(state_dict=head.state_dict(), in_features=head.in_features,
                    out_features=head.out_features, temperature=head_config['temperature'],
                    epoch=head_config['epochs']), output / 'head_last.pth')
    with (output / 'head_summary.json').open('w') as handle:
        json.dump(dict(epochs_completed=head_config['epochs'], saved='last', loss=losses,
                       num_train_classes=len(classes['train']), num_train_samples=len(arrays['train_labels']),
                       head_parameters=sum(p.numel() for p in head.parameters()),
                       source_checkpoint=str(arrays['checkpoint']), checkpoint_policy=str(arrays['checkpoint_policy']),
                       checkpoint_epoch=int(arrays['checkpoint_epoch']), config=head_config), handle, indent=2)
    scores = predict(head, arrays['test_latent'], prototypes['test'], args.device)
    targets = arrays['test_labels']
    metrics = compute_retrieval_metrics_from_similarity(scores, targets)
    ranked = np.argsort(-scores, axis=1)[:, :5]
    with (output / 'predictions.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sample_index', 'subject', 'image_index', 'repetition_index', 'class_index',
                         'object_id', *[f'top{i}_class' for i in range(1, 6)],
                         *[f'top{i}_score' for i in range(1, 6)]])
        for i, (target, index, top) in enumerate(zip(targets, arrays['test_sample_indices'], ranked)):
            writer.writerow([i, index[0], index[2], index[3], target, classes['test'][target]['object_id'],
                             *top, *scores[i, top]])
    with (output / 'result.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['test top1', 'test top5'])
        writer.writeheader()
        writer.writerow({'test top1': metrics['top1'], 'test top5': metrics['top5']})
    with Path(config['text_prototype']).with_name('metadata.yaml').open() as handle:
        prototype_metadata = yaml.safe_load(handle)
    record = dict(
        provenance=dict(config=str(args.config), source_run=str(job['run_dir']), checkpoint=str(arrays['checkpoint']),
                        checkpoint_policy=str(arrays['checkpoint_policy']), checkpoint_epoch=int(arrays['checkpoint_epoch']),
                        latent_cache=str(cache_path)),
        input=dict(eeg=yaml.safe_load(str(arrays['eeg_config_yaml'])), latent_layer=str(arrays['latent_layer']),
                   text_manifest=config['text_manifest'],
                   text_prototype=config['text_prototype'], text_prototype_metadata=prototype_metadata,
                   test_classes=[{k: row[k] for k in ('class_index', 'object_id', 'object_name', 'prompt', 'ambiguous')}
                                 for row in classes['test']]),
        model=dict(head='Linear', in_features=head.in_features, out_features=head.out_features,
                   output_l2norm=True, parameters=sum(p.numel() for p in head.parameters())),
        training=dict(**head_config, optimizer='AdamW', loss='cross_entropy over all train class prototypes',
                      num_train_classes=len(classes['train']), num_train_samples=len(arrays['train_labels']),
                      final_loss=losses[-1], saved='last'),
        evaluation=dict(protocol='text_prototype_zero_shot_classes', num_classes=len(classes['test']),
                        score='cosine similarity to test text prototypes', metrics=metrics),
        runtime=dict(seed=seed, device=args.device, output_name=output.name),
    )
    with (output / 'metadata.yaml').open('w') as handle:
        yaml.safe_dump(record, handle, sort_keys=False)
    print(f'{output.name}: final loss={losses[-1]:.4f}, top1={metrics["top1"]:.2f}, top5={metrics["top5"]:.2f}', flush=True)
    return output.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path,
                        help='Text-head YAML with jobs, checkpoint policy, prototypes, head settings and output_root.')
    parser.add_argument('--jobs', nargs='+', help='Job names; default: all configured jobs.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size for EEG latent caching.')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cache-only', action='store_true', help='Only build latent caches.')
    parser.add_argument('--force', action='store_true', help='Rebuild existing latent caches.')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    jobs = resolve_configured_jobs(config)
    result_dirs = set()
    for name in args.jobs or jobs:
        directory = run_job(config, jobs[name], args)
        if directory is not None:
            result_dirs.add(directory)
    for directory in sorted(result_dirs):
        subprocess.run([sys.executable, '-m', 'analysis.compute_avg_results', '--result_dir', str(directory)], check=True)


if __name__ == '__main__':
    main()
