from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from module.aggregation import CandidateIndexState
from retrieval.train_config import TrainJobConfig
from module.util import compute_retrieval_metrics, compute_retrieval_metrics_from_similarity


SCORE_FUSION_QUERY_CHUNK_SIZE = 200


def move_image_feature_to_device(image_feature_batch, device):
    if isinstance(image_feature_batch, (list, tuple)):
        return [candidate_feature.to(device) for candidate_feature in image_feature_batch]
    return image_feature_batch.to(device)


def split_image_candidate_batch(image_feature_batch):
    if isinstance(image_feature_batch, (list, tuple)):
        return list(image_feature_batch)
    if not torch.is_tensor(image_feature_batch):
        raise ValueError("`image_feature_batch` must be a tensor or a list/tuple of tensors.")
    if image_feature_batch.ndim == 3:
        return [image_feature_batch[:, candidate_idx, :] for candidate_idx in range(image_feature_batch.shape[1])]
    if image_feature_batch.ndim == 2:
        return [image_feature_batch]
    raise ValueError(
        "`image_feature_batch` must have shape [B, N, D], [B, D], or a list of [B, D_i] tensors, "
        f"got {tuple(image_feature_batch.shape)}."
    )


def encode_eeg_batch(model, eeg_batch: torch.Tensor, subject_id_batch: torch.Tensor, encoder_type: str) -> torch.Tensor:
    if encoder_type == "ATM":
        return model(eeg_batch, subject_id_batch)
    return model(eeg_batch)


def split_loss_and_similarity_matrix(criterion_output):
    if isinstance(criterion_output, (tuple, list)) and len(criterion_output) == 2:
        return criterion_output[0], criterion_output[1]
    return criterion_output, None


def uses_text_contrastive_loss(cfg: TrainJobConfig) -> bool:
    return float(cfg.beta) != 1.0


def prepare_text_feature_batch(batch, *, device, cfg: TrainJobConfig, image_fusion=None):
    if not uses_text_contrastive_loss(cfg):
        return None
    text_feature_batch = batch[2].to(device)
    if image_fusion is not None:
        text_feature_batch = image_fusion.encode_text(text_feature_batch)
    return text_feature_batch


def get_confidence_interval_config(runtime_specs: dict[str, Any]) -> dict[str, Any] | None:
    train_fusion = (runtime_specs.get("fusion") or {}).get("train") or {}
    prior_level = train_fusion.get("prior_level") if isinstance(train_fusion.get("prior_level"), dict) else {}
    if prior_level.get("type") != "confidence_interval":
        return None
    confidence_interval = (
        prior_level.get("confidence_interval")
        if isinstance(prior_level.get("confidence_interval"), dict)
        else {}
    )
    routes = (
        confidence_interval.get("routes")
        if isinstance(confidence_interval.get("routes"), dict)
        else {}
    )
    return {
        "alpha": float(confidence_interval.get("alpha", 0.05)),
        "gamma": float(confidence_interval.get("gamma", 0.3)),
        "low_index": int(routes.get("low", 0)),
        "medium_index": int(routes.get("medium", 1)),
        "high_index": int(routes.get("high", 2)),
    }


def symmetric_cross_entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError(
            f"Symmetric cross-entropy expects a square batch score matrix, got {tuple(logits.shape)}."
        )
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_eeg_to_image = F.cross_entropy(logits, labels)
    loss_image_to_eeg = F.cross_entropy(logits.T, labels)
    return (loss_eeg_to_image + loss_image_to_eeg) / 2


def compute_weighted_model_auxiliary_loss(per_model_losses: list[torch.Tensor], image_fusion) -> torch.Tensor:
    if len(per_model_losses) != len(image_fusion.model_ids):
        raise ValueError(
            "Model auxiliary loss count must match model count: "
            f"expected {len(image_fusion.model_ids)}, got {len(per_model_losses)}."
        )
    loss_tensor = torch.stack(per_model_losses)
    weights = image_fusion.auxiliary_loss_weights(device=loss_tensor.device, dtype=loss_tensor.dtype)
    return torch.sum(weights * loss_tensor)


def compute_feature_auxiliary_training_loss(*, eeg_feature, model_image_features, criterion, image_fusion):
    per_model_losses = [
        criterion.compute_image_contrastive_loss(eeg_feature, image_feature)
        for image_feature in model_image_features
    ]
    return compute_weighted_model_auxiliary_loss(per_model_losses, image_fusion)


def compute_score_auxiliary_training_loss(*, model_score_matrices, image_fusion):
    per_model_losses = [
        symmetric_cross_entropy_loss(model_score_matrix)
        for model_score_matrix in model_score_matrices
    ]
    return compute_weighted_model_auxiliary_loss(per_model_losses, image_fusion)


def compute_score_fusion_training_loss(*, query_eeg_latent, candidate_image_features, criterion, image_fusion):
    if image_fusion.uses_auxiliary_loss():
        outputs = image_fusion.compute_score_training_outputs(
            query_eeg_latent,
            candidate_image_features,
            logit_scale=criterion.current_logit_scale(),
            include_model_scores=True,
        )
        logits = outputs["score_matrix"]
        fused_loss = symmetric_cross_entropy_loss(logits)
        aux_loss = compute_score_auxiliary_training_loss(
            model_score_matrices=outputs["model_score_matrices"],
            image_fusion=image_fusion,
        )
        loss = fused_loss + image_fusion.auxiliary_loss_weight * aux_loss
        return loss, logits, fused_loss, aux_loss

    logits = image_fusion.compute_score_matrix(
        query_eeg_latent,
        candidate_image_features,
        logit_scale=criterion.current_logit_scale(),
    )
    fused_loss = symmetric_cross_entropy_loss(logits)
    return fused_loss, logits, fused_loss, None


def collect_score_fusion_eval_inputs(dataloader, *, device, model, cfg: TrainJobConfig) -> dict[str, Any]:
    query_eeg_latent_list = []
    target_indices = []
    label_to_target_idx: dict[tuple[int, int], int] = {}
    candidate_feature_groups = None

    with torch.no_grad():
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            subject_id_batch = batch[3].to(device)
            raw_candidate_parts = [
                candidate_part.detach().cpu() for candidate_part in split_image_candidate_batch(batch[1])
            ]
            eeg_latent_batch = encode_eeg_batch(model, eeg_batch, subject_id_batch, cfg.eeg_encoder_type)
            query_eeg_latent_list.append(eeg_latent_batch.detach().cpu())

            if candidate_feature_groups is None:
                candidate_feature_groups = [[] for _ in raw_candidate_parts]

            object_indices = batch[4].detach().cpu().numpy()
            image_indices = batch[5].detach().cpu().numpy()
            for local_idx, (object_idx, image_idx) in enumerate(zip(object_indices, image_indices)):
                label = (int(object_idx), int(image_idx))
                if label not in label_to_target_idx:
                    label_to_target_idx[label] = len(label_to_target_idx)
                    for candidate_groups in candidate_feature_groups:
                        candidate_groups.append([])
                target_idx = label_to_target_idx[label]
                for candidate_idx, candidate_part in enumerate(raw_candidate_parts):
                    candidate_feature_groups[candidate_idx][target_idx].append(candidate_part[local_idx].clone())
                target_indices.append(target_idx)

    if not query_eeg_latent_list:
        raise ValueError("Score-fusion evaluation received an empty dataloader.")
    if candidate_feature_groups is None:
        raise ValueError("Score-fusion evaluation did not collect any image candidates.")

    candidate_image_features = [
        torch.stack(
            [torch.stack(candidate_group, dim=0).mean(dim=0) for candidate_group in candidate_groups],
            dim=0,
        )
        for candidate_groups in candidate_feature_groups
    ]
    return {
        "query_eeg_latent": torch.cat(query_eeg_latent_list, dim=0),
        "candidate_image_features": candidate_image_features,
        "target_indices": np.asarray(target_indices, dtype=np.int64),
    }


def compute_score_fusion_similarity_and_loss(
    *,
    query_eeg_latent: torch.Tensor,
    candidate_image_features: list[torch.Tensor],
    target_indices: np.ndarray,
    device,
    criterion,
    image_fusion,
    query_chunk_size: int = SCORE_FUSION_QUERY_CHUNK_SIZE,
) -> tuple[np.ndarray, float]:
    num_queries = int(query_eeg_latent.shape[0])
    if target_indices.shape != (num_queries,):
        raise ValueError(f"Expected target index shape {(num_queries,)}, got {target_indices.shape}.")
    candidate_parts = [candidate_part.to(device) for candidate_part in split_image_candidate_batch(candidate_image_features)]
    with torch.no_grad():
        model_image_embeddings = image_fusion.encode_image(candidate_parts)
    num_candidates = int(model_image_embeddings[0].shape[0])
    if num_queries <= 0 or num_candidates <= 0:
        raise ValueError("Score-fusion evaluation requires non-empty queries and candidates.")

    similarity_matrix = np.empty((num_queries, num_candidates), dtype=np.float32)
    total_loss = 0.0
    logit_scale = criterion.current_logit_scale().detach()

    with torch.no_grad():
        for query_start in range(0, num_queries, query_chunk_size):
            query_end = min(query_start + query_chunk_size, num_queries)
            query_count = query_end - query_start
            query_latent_chunk = query_eeg_latent[query_start:query_end].to(device)
            score_chunk = image_fusion.compute_score_matrix_from_embeddings(
                query_latent_chunk,
                model_image_embeddings,
            )
            logits_chunk = score_chunk * logit_scale
            similarity_matrix[query_start:query_end] = score_chunk.detach().cpu().numpy()

            labels = torch.as_tensor(target_indices[query_start:query_end], dtype=torch.long, device=device)
            chunk_loss = F.cross_entropy(logits_chunk, labels)
            total_loss += float(chunk_loss.item()) * query_count

    return similarity_matrix, total_loss / num_queries


def finalize_split_evaluation(
    *,
    split_name: str,
    retrieval_metrics: dict[str, float],
    avg_loss: float,
    writer,
    epoch: int,
    log,
) -> dict[str, float]:
    writer.add_scalar(f"Loss/{split_name}", avg_loss, epoch)
    if "top1" in retrieval_metrics:
        writer.add_scalar(f"Accuracy/{split_name}_top1", retrieval_metrics["top1"], epoch)
    if "top3" in retrieval_metrics:
        writer.add_scalar(f"Accuracy/{split_name}_top3", retrieval_metrics["top3"], epoch)
    if "top5" in retrieval_metrics:
        writer.add_scalar(f"Accuracy/{split_name}_top5", retrieval_metrics["top5"], epoch)
    if "mrr" in retrieval_metrics:
        writer.add_scalar(f"Metrics/{split_name}_mrr", retrieval_metrics["mrr"], epoch)
    if "similarity" in retrieval_metrics:
        writer.add_scalar(f"Metrics/{split_name}_similarity", retrieval_metrics["similarity"], epoch)

    log_parts = [f"{split_name.capitalize()} Loss: {avg_loss:.4f}"]
    topk_log_parts = []
    if "top5" in retrieval_metrics:
        topk_log_parts.append(f"top5 {retrieval_metrics['top5']:.2f}%")
    if "top3" in retrieval_metrics:
        topk_log_parts.append(f"top3 {retrieval_metrics['top3']:.2f}%")
    if "top1" in retrieval_metrics:
        topk_log_parts.append(f"top1 {retrieval_metrics['top1']:.2f}%")
    log_parts = topk_log_parts + log_parts
    if "mrr" in retrieval_metrics:
        log_parts.append(f"MRR {retrieval_metrics['mrr']:.4f}")
    if "similarity" in retrieval_metrics:
        log_parts.append(f"similarity {retrieval_metrics['similarity']:.4f}")
    log(f"{split_name.capitalize()} " + "\t".join(log_parts))

    retrieval_metrics["loss"] = avg_loss
    return retrieval_metrics


def evaluate_split_score_fusion(
    split_name: str,
    dataloader,
    *,
    device,
    model,
    criterion,
    cfg: TrainJobConfig,
    writer,
    epoch: int,
    log,
    image_fusion,
):
    eval_inputs = collect_score_fusion_eval_inputs(dataloader, device=device, model=model, cfg=cfg)
    query_count = int(eval_inputs["query_eeg_latent"].shape[0])
    candidate_count = int(eval_inputs["candidate_image_features"][0].shape[0])
    log(
        f"{split_name.capitalize()} score-mode image fusion evaluation enabled: "
        f"queries={query_count}, candidates={candidate_count}, "
        f"query_chunk_size={SCORE_FUSION_QUERY_CHUNK_SIZE}"
    )

    similarity_matrix, avg_loss = compute_score_fusion_similarity_and_loss(
        query_eeg_latent=eval_inputs["query_eeg_latent"],
        candidate_image_features=eval_inputs["candidate_image_features"],
        target_indices=eval_inputs["target_indices"],
        device=device,
        criterion=criterion,
        image_fusion=image_fusion,
    )
    retrieval_metrics = compute_retrieval_metrics_from_similarity(
        similarity_matrix,
        eval_inputs["target_indices"],
        eval_metrics=cfg.eval_metrics,
    )
    return finalize_split_evaluation(
        split_name=split_name,
        retrieval_metrics=retrieval_metrics,
        avg_loss=avg_loss,
        writer=writer,
        epoch=epoch,
        log=log,
    )


def _eval_inherits_train(runtime_specs: dict[str, Any]) -> bool:
    eval_fusion = (runtime_specs.get("fusion") or {}).get("eval") or {}
    return bool(eval_fusion.get("inherit_train", True))


def _eval_fixed_prior_index(runtime_specs: dict[str, Any], default_index: int) -> int:
    eval_fusion = (runtime_specs.get("fusion") or {}).get("eval") or {}
    if eval_fusion.get("inherit_train", True):
        return int(default_index)
    prior_level = eval_fusion.get("prior_level") if isinstance(eval_fusion.get("prior_level"), dict) else {}
    if prior_level.get("type") != "fixed":
        return int(default_index)
    fixed = prior_level.get("fixed") if isinstance(prior_level.get("fixed"), dict) else {}
    return int(fixed.get("index", default_index))


def assign_confidence_interval_indices(
    dataloader,
    *,
    device,
    model,
    criterion,
    cfg: TrainJobConfig,
    image_fusion,
    confidence_interval_aggregation,
) -> dict[str, int]:
    eval_state = confidence_interval_aggregation.get_eval_state()
    if eval_state is None:
        raise ValueError("`confidence_interval` evaluation requires finalized train routing state.")

    medium_index = int(eval_state["medium_index"])
    low_index = int(eval_state["low_index"])
    high_index = int(eval_state["high_index"])
    lower_bound = float(eval_state["lower_bound"])
    upper_bound = float(eval_state["upper_bound"])

    routed_candidate_indices = np.full(len(dataloader.dataset), medium_index, dtype=np.int64)
    eval_candidate_state = CandidateIndexState(
        len(dataloader.dataset),
        candidate_indices=routed_candidate_indices,
    )
    image_fusion.bind_confidence_interval_state(eval_candidate_state)

    with torch.no_grad():
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            subject_id_batch = batch[3].to(device)
            image_feature_batch = move_image_feature_to_device(batch[1], device)
            dataset_index_batch = batch[7].cpu().numpy()

            eeg_latent_batch = encode_eeg_batch(model, eeg_batch, subject_id_batch, cfg.eeg_encoder_type)
            image_feature_batch = image_fusion.encode_feature(
                image_feature_batch,
                sample_indices=dataset_index_batch,
            )
            eeg_feature_batch = image_fusion.encode_eeg(eeg_latent_batch)
            text_feature_batch = prepare_text_feature_batch(
                batch,
                device=device,
                cfg=cfg,
                image_fusion=image_fusion,
            )
            _, similarity_matrix = split_loss_and_similarity_matrix(
                criterion(
                    eeg_feature_batch,
                    image_feature_batch,
                    text_feature_batch,
                    return_similarity_matrix=True,
                )
            )
            diagonal_elements = torch.diagonal(similarity_matrix).detach().cpu().numpy()
            batch_candidate_indices = np.full(diagonal_elements.shape, medium_index, dtype=np.int64)
            batch_candidate_indices[diagonal_elements > upper_bound] = low_index
            batch_candidate_indices[diagonal_elements < lower_bound] = high_index
            routed_candidate_indices[dataset_index_batch] = batch_candidate_indices

    eval_candidate_state.set_candidate_indices(routed_candidate_indices)
    image_fusion.bind_confidence_interval_state(eval_candidate_state)
    return {
        "low": int(np.sum(routed_candidate_indices == low_index)),
        "medium": int(np.sum(routed_candidate_indices == medium_index)),
        "high": int(np.sum(routed_candidate_indices == high_index)),
    }


def evaluate_split(
    split_name: str,
    dataloader,
    *,
    device,
    model,
    criterion,
    cfg: TrainJobConfig,
    writer,
    epoch: int,
    log,
    image_fusion,
    confidence_interval_aggregation=None,
):
    if dataloader is None:
        return None

    model.eval()
    image_fusion.eval()

    if confidence_interval_aggregation is not None and image_fusion.uses_confidence_interval():
        if _eval_inherits_train(cfg.runtime_specs):
            routing_counts = assign_confidence_interval_indices(
                dataloader,
                device=device,
                model=model,
                criterion=criterion,
                cfg=cfg,
                image_fusion=image_fusion,
                confidence_interval_aggregation=confidence_interval_aggregation,
            )
            writer.add_scalar(f"ConfidenceInterval/{split_name}_low", routing_counts["low"], epoch)
            writer.add_scalar(f"ConfidenceInterval/{split_name}_medium", routing_counts["medium"], epoch)
            writer.add_scalar(f"ConfidenceInterval/{split_name}_high", routing_counts["high"], epoch)
            log(
                f"{split_name.capitalize()} confidence_interval labels: "
                f"low={routing_counts['low']}, medium={routing_counts['medium']}, high={routing_counts['high']}"
            )
        else:
            ci_config = get_confidence_interval_config(cfg.runtime_specs) or {}
            default_index = _eval_fixed_prior_index(
                cfg.runtime_specs,
                ci_config.get("medium_index", 1),
            )
            eval_candidate_state = CandidateIndexState(len(dataloader.dataset), default_index=default_index)
            image_fusion.bind_confidence_interval_state(eval_candidate_state)

    if image_fusion.mode == "score":
        return evaluate_split_score_fusion(
            split_name,
            dataloader,
            device=device,
            model=model,
            criterion=criterion,
            cfg=cfg,
            writer=writer,
            epoch=epoch,
            log=log,
            image_fusion=image_fusion,
        )

    total_loss = 0.0
    eeg_feature_list = []
    image_feature_list = []
    object_index_list = []
    image_index_list = []

    with torch.no_grad():
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            subject_id_batch = batch[3].to(device)
            image_feature_batch = move_image_feature_to_device(batch[1], device)
            dataset_index_batch = batch[7].cpu().numpy()

            eeg_latent_batch = encode_eeg_batch(model, eeg_batch, subject_id_batch, cfg.eeg_encoder_type)
            image_feature_batch = image_fusion.encode_feature(
                image_feature_batch,
                sample_indices=dataset_index_batch,
            )
            eeg_feature_batch = image_fusion.encode_eeg(eeg_latent_batch)
            text_feature_batch = prepare_text_feature_batch(
                batch,
                device=device,
                cfg=cfg,
                image_fusion=image_fusion,
            )

            criterion_output = criterion(
                eeg_feature_batch,
                image_feature_batch,
                text_feature_batch,
                return_similarity_matrix=True,
            )
            loss, _ = split_loss_and_similarity_matrix(criterion_output)
            total_loss += loss.item()

            eeg_feature_list.append(eeg_feature_batch.cpu().numpy())
            image_feature_list.append(image_feature_batch.cpu().numpy())
            object_index_list.append(batch[4].cpu().numpy())
            image_index_list.append(batch[5].cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    eeg_feature_all = np.concatenate(eeg_feature_list, axis=0)
    image_feature_all = np.concatenate(image_feature_list, axis=0)
    object_index_all = np.concatenate(object_index_list, axis=0)
    image_index_all = np.concatenate(image_index_list, axis=0)
    retrieval_metrics = compute_retrieval_metrics(
        eeg_feature_all,
        image_feature_all,
        object_index_all,
        image_index_all,
        eval_metrics=cfg.eval_metrics,
    )

    return finalize_split_evaluation(
        split_name=split_name,
        retrieval_metrics=retrieval_metrics,
        avg_loss=avg_loss,
        writer=writer,
        epoch=epoch,
        log=log,
    )
