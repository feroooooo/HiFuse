"""Decompose HiFuse test retrieval scores into fusion-branch contributions.

Score-mode HiFuse scores a query q against candidate c as
    S[q, c] = sum_m w_m * e_m[q] . normalize(v_m[c]),   v_m[c] = sum_l w_l[c] * u_{m,l}[c],
where u_{m,l} is the unit-norm layer feature after the layer adapter and w_l is either static
(`scalar_weight`) or per candidate (`layer_attention`). The (model, layer) terms
    T_{m,l}[q, c] = w_m * w_l[c] * (e_m[q] . u_{m,l}[c]) / ||v_m[c]||
sum exactly to S. For every query, a term's share is Cov(T, total) / Var(total) over the 200 test
candidates, averaged over queries; shares of the terms of one total sum to 1.
- model rows: share of the model score S_m in the final score S
- layer rows: `cov_share` against the model score S_m, `total_share` against the final score S;
  `weight` and `weight_sd` are the mean and SD of the layer weight over test candidates
- prior rows: the prior level precedes the non-linear layer adapter and is not decomposed;
  `effective` is the learned weight times the mean feature norm, normalised within the node
Writes one CSV with a row per (run, level, item).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from module.dataset import load_subject_eeg
from retrieval.checkpoint import load_metadata, load_models_from_metadata, runtime_specs_from_metadata


def cov_share(term, total):
    term = term - term.mean(1, keepdim=True)
    total = total - total.mean(1, keepdim=True)
    return ((term * total).mean(1) / (total * total).mean(1)).mean().item()


def load_test_eeg(metadata, cache):
    """Test EEG of the held-out or own subject; reused across seeds when trials are fully averaged."""
    eeg = metadata["input"]["eeg"]
    average = eeg["data_average"]
    subject = eeg["subjects"]["test"][0]
    seed = metadata["runtime"]["seed"]
    key = (subject, seed if average.get("test_count") or average.get("test_ratio") else None)
    if key not in cache:
        cache.clear()
        cache[key] = load_subject_eeg(
            subject, eeg["data_dir"], selected_channels=eeg["selected_channels"], time_window=eeg["time_window"],
            average=average["test"], data_average_count=average.get("test_count"),
            data_average_ratio=average.get("test_ratio"), random_seed=seed)
    return subject, cache[key]


@torch.inference_mode()
def decompose(run_dir, device, eeg_cache):
    checkpoint = str(run_dir / "checkpoint_last.pth")
    metadata = load_metadata(None, checkpoint)
    model, fusion = load_models_from_metadata(metadata, checkpoint, device=device)
    model.eval()
    fusion.eval()

    captured = {}
    for key, module in [*fusion.prior_fusions.items(), *fusion.layer_fusions.items()]:
        module.register_forward_hook(
            lambda m, args, out, key=key: captured.__setitem__(key, (args[0], out, m._last_weights)))
    sources = sorted(runtime_specs_from_metadata(metadata)["image_features"]["sources"], key=lambda s: s["candidate_index"])
    features = [torch.tensor(np.load(s["test_path"], mmap_mode="r")[0, :, 0].astype(np.float32), device=device)
                for s in sources]
    gallery = fusion.encode_image(features)

    subject, eeg = load_test_eeg(metadata, eeg_cache)
    eeg = torch.tensor(eeg.reshape(-1, *eeg.shape[-2:]), dtype=torch.float32, device=device)
    latent = model(eeg)
    eeg_embeddings = fusion.encode_eeg(latent)
    model_weights = fusion.compute_model_weights(latent)
    reference = fusion.compute_score_matrix_from_embeddings(latent, gallery)

    base = dict(seed=metadata["runtime"]["seed"], subject=f"sub-{subject:02d}")
    rows, model_scores, layer_terms = [], {}, {}
    for mi, (model_id, model_def) in enumerate(zip(fusion.model_ids, fusion.models)):
        items, fused, layer_weights = captured[model_id]
        layer_weights = layer_weights if layer_weights.ndim == 2 else layer_weights[None]
        norm = fused.norm(dim=-1)
        model_scores[model_id] = 0
        for li, layer in enumerate(model_def["layers"]):
            term = (model_weights[:, mi:mi + 1] * layer_weights[:, li][None]
                    * (eeg_embeddings[mi] @ items[li].T) / norm[None])
            layer_terms[(model_id, layer["layer_id"])] = (term, layer_weights[:, li])
            model_scores[model_id] = model_scores[model_id] + term
            prior_items, _, prior_weights = captured[layer["layer_id"]]
            prior_norms = torch.stack([x.norm(dim=-1).mean() for x in prior_items])
            effective = prior_weights * prior_norms / (prior_weights * prior_norms).sum()
            for prior, w, eff, n in zip(layer["priors"], prior_weights, effective, prior_norms):
                rows.append(dict(base, level="prior", model=model_id, layer=layer["layer_id"], item=prior["prior_id"],
                                 weight=w.item(), effective=eff.item(), norm=n.item()))
    total = sum(model_scores.values())
    error = (total - reference).abs().max().item()
    if error > 1e-4 * reference.abs().max().item():
        raise RuntimeError(f"{run_dir}: decomposition differs from the model score by {error:.2e}")

    for mi, model_id in enumerate(fusion.model_ids):
        rows.append(dict(base, level="model", model=model_id, item=model_id, weight=model_weights[0, mi].item(),
                         cov_share=cov_share(model_scores[model_id], total)))
    for (model_id, layer_id), (term, weight) in layer_terms.items():
        rows.append(dict(base, level="layer", model=model_id, layer=layer_id, item=layer_id,
                         weight=weight.mean().item(), weight_sd=weight.std(unbiased=False).item(),
                         cov_share=cov_share(term, model_scores[model_id]), total_share=cov_share(term, total)))
    print(f"{run_dir.parent.name}/{run_dir.name}: max reconstruction error {error:.2e}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="HiFuse result directory containing seed_*/<run>/checkpoint_last.pth")
    parser.add_argument("--output", default=None, help="output CSV, default <runs>/fusion_contribution.csv")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    runs_root = Path(args.runs)
    runs = sorted((p.parent for p in runs_root.glob("seed_*/*/checkpoint_last.pth")),
                  key=lambda d: (d.name.split("-sub-")[-1], d.parent.name))
    eeg_cache = {}
    rows = [row for run in runs for row in decompose(run, args.device, eeg_cache)]
    output = Path(args.output) if args.output else runs_root / "fusion_contribution.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"wrote {len(rows)} rows from {len(runs)} runs to {output}")


if __name__ == "__main__":
    main()
