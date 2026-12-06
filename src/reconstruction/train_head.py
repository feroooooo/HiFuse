"""Train a linear regression head from cached frozen EEG latents to CLIP image features."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from classification.train_text_head import cache_run
from extract.extract_feature import collect_image_paths
from retrieval.checkpoint import resolve_configured_jobs
from module.util import seed_everything

HEAD_DEFAULTS = dict(epochs=100, batch_size=1024, lr=1e-3, weight_decay=1e-2,
                     infonce_weight=0.5, temperature=0.07)
LOSS_COLUMNS = ['total', 'mse', 'infonce']


def build_head(in_features, out_features):
    return torch.nn.Linear(in_features, out_features)


def load_image_features(feature_dir):
    """Flatten [1, classes, images, dim] caches to [classes * images, dim], keeping the raw norm."""
    features = {}
    for split in ('train', 'test'):
        array = np.load(Path(feature_dir) / f'{split}.npy')
        features[split] = array.reshape(-1, array.shape[-1]).astype(np.float32)
    with (Path(feature_dir) / 'metadata.yaml').open() as handle:
        metadata = yaml.safe_load(handle)
    return features, metadata


def check_alignment(sample_indices, images_per_class, num_samples):
    """Cached latents must follow the class-major, image-minor order used by the feature caches."""
    flat = sample_indices[:, 1] * images_per_class + sample_indices[:, 2]
    if len(flat) != num_samples or not np.array_equal(flat, np.arange(num_samples)):
        raise ValueError('Latent cache order does not match the image feature order.')


def symmetric_infonce(pred, target, temperature):
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    labels = torch.arange(len(pred), device=pred.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def train_head(train_latent, train_target, head_config, *, seed, device):
    seed_everything(seed)
    head = build_head(train_latent.shape[1], train_target.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=head_config['lr'],
                                  weight_decay=head_config['weight_decay'])
    latent = torch.as_tensor(train_latent, device=device)
    target = torch.as_tensor(train_target, device=device)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    losses = []
    for _ in range(head_config['epochs']):
        head.train()
        order = torch.randperm(len(latent), generator=generator).to(device)
        total = np.zeros(len(LOSS_COLUMNS))
        for start in range(0, len(order), head_config['batch_size']):
            batch = order[start:start + head_config['batch_size']]
            pred = head(latent[batch])
            mse = F.mse_loss(pred, target[batch])
            infonce = symmetric_infonce(pred, target[batch], head_config['temperature'])
            loss = mse + head_config['infonce_weight'] * infonce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += np.array([loss.item(), mse.item(), infonce.item()]) * len(batch)
        losses.append((total / len(latent)).tolist())
    head.eval()
    return head, losses


@torch.inference_mode()
def predict(head, latent, device):
    return head(torch.as_tensor(latent, device=device)).cpu().numpy()


def test_diagnostics(pred, target):
    """Sanity metrics on the 200 test stimuli: MSE, cosine similarity and 200-way retrieval top-1."""
    pred_t, target_t = torch.as_tensor(pred), torch.as_tensor(target)
    cosine = F.normalize(pred_t, dim=-1) @ F.normalize(target_t, dim=-1).T
    return dict(mse=F.mse_loss(pred_t, target_t).item(),
                cosine_mean=cosine.diag().mean().item(),
                top1=(cosine.argmax(dim=1) == torch.arange(len(pred_t))).float().mean().item() * 100,
                pred_norm_mean=pred_t.norm(dim=-1).mean().item(),
                target_norm_mean=target_t.norm(dim=-1).mean().item())


def run_job(config, job, args):
    head_config = {**HEAD_DEFAULTS, **(config.get('head') or {})}
    run_dir = Path(job['run_dir'])
    cache_path = run_dir / 'eeg_latent.npz'
    if not cache_path.exists():
        cache_run(run_dir, checkpoint=config.get('checkpoint', 'auto'), device=args.device)
    with np.load(cache_path) as cache:
        arrays = {key: cache[key] for key in cache.files}
    seed = int(arrays['seed'])
    output = Path(config['output_root']) / f'seed_{seed}' / run_dir.name
    output.mkdir(parents=True, exist_ok=True)
    features, feature_metadata = load_image_features(config['image_feature_dir'])
    images_per_class = feature_metadata['input']['num_images_per_object']
    for split in ('train', 'test'):
        check_alignment(arrays[f'{split}_sample_indices'], images_per_class[split], len(features[split]))
    image_set_dir = Path(config['image_set_dir'])
    test_image_paths = collect_image_paths(str(image_set_dir / 'test_images'))
    if len(test_image_paths) != len(features['test']):
        raise ValueError('Test image count does not match the test feature count.')

    start = time.time()
    head, losses = train_head(arrays['train_latent'], features['train'], head_config, seed=seed, device=args.device)
    train_seconds = time.time() - start
    test_pred = predict(head, arrays['test_latent'], args.device)
    diagnostics = test_diagnostics(test_pred, features['test'])

    in_features, out_features = arrays['train_latent'].shape[1], features['train'].shape[1]
    parameters = sum(p.numel() for p in head.parameters())
    torch.save(dict(state_dict=head.state_dict(), in_features=in_features, out_features=out_features,
                    epoch=head_config['epochs']), output / 'head_last.pth')
    with (output / 'head_summary.json').open('w') as handle:
        json.dump(dict(epochs_completed=head_config['epochs'], saved='last', loss=losses, loss_columns=LOSS_COLUMNS,
                       num_train_samples=len(arrays['train_latent']), head_parameters=parameters,
                       train_seconds=train_seconds, test_diagnostics=diagnostics,
                       source_checkpoint=str(arrays['checkpoint']), checkpoint_policy=str(arrays['checkpoint_policy']),
                       checkpoint_epoch=int(arrays['checkpoint_epoch']), config=head_config), handle, indent=2)
    np.savez(output / 'predicted_features.npz', test_predicted=test_pred,
             test_sample_indices=arrays['test_sample_indices'], sample_index_columns=arrays['sample_index_columns'],
             test_image_paths=np.array(test_image_paths), feature_dim=out_features)
    record = dict(
        provenance=dict(config=str(args.config), source_run=str(run_dir), checkpoint=str(arrays['checkpoint']),
                        checkpoint_policy=str(arrays['checkpoint_policy']), checkpoint_epoch=int(arrays['checkpoint_epoch']),
                        latent_cache=str(cache_path)),
        input=dict(eeg=yaml.safe_load(str(arrays['eeg_config_yaml'])), latent_layer=str(arrays['latent_layer']),
                   image_feature_dir=config['image_feature_dir'], image_feature_metadata=feature_metadata,
                   image_set_dir=str(image_set_dir),
                   image_order='sorted class directories, then sorted image files; matches sample_indices (class_index, image_index)',
                   train_samples=len(arrays['train_latent']), test_samples=len(arrays['test_latent'])),
        model=dict(head='Linear', in_features=in_features, out_features=out_features,
                   output_l2norm=False, parameters=parameters),
        training=dict(**head_config, optimizer='AdamW',
                      loss='mse(raw pred, raw target) + infonce_weight * symmetric InfoNCE(normalized pred, normalized target)',
                      final_loss=dict(zip(LOSS_COLUMNS, losses[-1])), saved='last', train_seconds=train_seconds),
        evaluation=dict(test_diagnostics=diagnostics),
        runtime=dict(seed=seed, device=args.device, output_name=output.name),
    )
    with (output / 'metadata.yaml').open('w') as handle:
        yaml.safe_dump(record, handle, sort_keys=False)
    print(f'{output.name}: loss={losses[-1][0]:.4f} (mse {losses[-1][1]:.4f}, infonce {losses[-1][2]:.4f}), '
          f'test cos={diagnostics["cosine_mean"]:.4f}, top1={diagnostics["top1"]:.1f}, {train_seconds:.0f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path,
                        help='Regression-head YAML with jobs, image feature dir, head settings and output_root.')
    parser.add_argument('--jobs', nargs='+', help='Job names; default: all configured jobs.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    jobs = resolve_configured_jobs(config)
    for name in args.jobs or jobs:
        run_job(config, jobs[name], args)


if __name__ == '__main__':
    main()
