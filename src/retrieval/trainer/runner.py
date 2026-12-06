from __future__ import annotations

from dataclasses import fields
from datetime import datetime
from itertools import islice
import logging
import os

import pandas as pd
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from module.aggregation import HierarchicalImageFusion, ConfidenceIntervalAggregation
from module.eeg_encoder import build_eeg_encoder
from module.profile_utils import write_yaml
from module.util import ResultTable, seed_everything
from retrieval.train_config import TrainJobConfig

from .checkpoint_manager import CheckpointManager
from .data_splits import build_datasets_and_loaders
from .early_stop import (
    init_early_stop_state,
    resolve_early_stop_mode,
    update_early_stop_state,
)
from .loss import ContrastiveLoss
from .evaluator import (
    get_confidence_interval_config,
    compute_feature_auxiliary_training_loss,
    compute_score_fusion_training_loss,
    encode_eeg_batch,
    evaluate_split,
    move_image_feature_to_device,
    prepare_text_feature_batch,
    split_loss_and_similarity_matrix,
    uses_text_contrastive_loss,
)
from .metadata import (
    METADATA_FILE_NAME,
    RESULT_FILE_NAME,
    build_trainable_parameter_count_m,
    build_training_metadata,
    count_trainable_parameters,
    load_data_info,
    relativized_runtime_specs,
)


def read_profile_provenance_from_env() -> dict[str, str]:
    env_mapping = {
        "config_path": "TRAIN_PROFILE_CONFIG",
        "profile_name": "TRAIN_PROFILE_NAME",
        "job_name": "TRAIN_PROFILE_JOB",
        "selection_mode": "TRAIN_PROFILE_SELECTION_MODE",
        "selection_value": "TRAIN_PROFILE_SELECTION_VALUE",
    }
    provenance = {}
    for key, env_name in env_mapping.items():
        env_value = os.environ.get(env_name)
        if env_value not in (None, ""):
            provenance[key] = env_value
    return provenance


def _get_fusion_mode(runtime_specs: dict) -> str:
    fusion = runtime_specs.get("fusion") or {}
    train_fusion = fusion.get("train") or {}
    model_level = train_fusion.get("model_level") or {}
    return str(model_level.get("mode", fusion.get("mode", "feature")))


def run_training(cfg: TrainJobConfig) -> int:
    runtime_specs = cfg.runtime_specs
    if not runtime_specs:
        raise ValueError("Training profile execution requires runtime specs.")
    fusion_mode = _get_fusion_mode(runtime_specs)
    if fusion_mode not in {"feature", "score"}:
        raise ValueError("Image fusion runtime only supports feature-mode and score-mode specs.")

    cfg.seed = seed_everything(seed=cfg.seed)

    timestamp = datetime.now().strftime(r"%Y%m%d-%H%M%S")
    log_dir = (
        os.path.join(cfg.output_dir, f"{timestamp}-{cfg.output_name}")
        if cfg.output_name is not None
        else os.path.join(cfg.output_dir, timestamp)
    )

    writer = SummaryWriter(log_dir=log_dir)
    checkpoint_manager = CheckpointManager(
        log_dir=writer.log_dir,
        extra_checkpoints=cfg.extra_checkpoints,
        val_mode=cfg.val_mode,
        save_weights=cfg.save_weights,
        image_fusion_state={
            "fusion_mode": fusion_mode,
            "runtime_specs": relativized_runtime_specs(runtime_specs),
        },
    )
    profile_provenance = read_profile_provenance_from_env()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        encoding="utf-8",
        filename=f"{writer.log_dir}/train.log",
        filemode="w",
    )

    def log(msg: str) -> None:
        logging.info(msg)
        print(msg)

    data_info, data_info_src = load_data_info(cfg.eeg_data_dir)
    checkpoint_manager.set_log_fn(log)

    log("Input arguments:")
    if profile_provenance:
        log("Profile provenance:")
        for key, val in profile_provenance.items():
            log(f"{key:22} {val}")
    for fld in fields(cfg):
        if fld.name == "runtime_specs":
            continue
        log(f"{fld.name:22} {getattr(cfg, fld.name)}")
    log(f"{'resolved_extra_checkpoints':22} {checkpoint_manager.resolved_extra_checkpoints}")
    log(f"{'data_info_source':22} {data_info_src}")
    log(f"{'runtime_specs_version':22} {runtime_specs.get('version')}")
    log(f"{'fusion_mode':22} {fusion_mode}")

    with open(os.path.join(cfg.output_dir, "last_run.txt"), "w", encoding="utf-8") as f:
        f.write(writer.log_dir)

    print("")
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")

    prepared = build_datasets_and_loaders(cfg, log)
    train_source_dataset = prepared.train_source_dataset
    train_dataset = prepared.train_dataset
    val_dataset = prepared.val_dataset
    test_dataset = prepared.test_dataset
    train_dataloader = prepared.train_dataloader
    val_dataloader = prepared.val_dataloader
    test_dataloader = prepared.test_dataloader

    eeg_sample_points = train_dataset.num_sample_points
    feature_dim = train_dataset.feature_dim
    channels_num = train_dataset.channels_num

    model = build_eeg_encoder(
        cfg.eeg_encoder_type,
        feature_dim=cfg.eeg_latent_dim,
        eeg_sample_points=eeg_sample_points,
        channels_num=channels_num,
        subject_ids=cfg.train_subject_ids,
    ).to(device)

    eeg_encoder_num_params = count_trainable_parameters(model)
    log(f"EEG Encoder trainable parameters: {eeg_encoder_num_params / 1e6:.2f}M")
    log(str(model))

    criterion = ContrastiveLoss(
        cfg.init_temperature,
        cfg.alpha,
        cfg.beta,
        cfg.t_learnable,
        cfg.softplus,
    ).to(device)
    text_branch_enabled = uses_text_contrastive_loss(cfg)
    contrastive_loss_num_params = count_trainable_parameters(criterion)
    log(str(criterion))

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if cfg.t_learnable:
        trainable_parameters.extend([p for p in criterion.parameters() if p.requires_grad])

    text_feature_dim = (
        int(train_source_dataset.text_features.shape[-1])
        if getattr(train_source_dataset, "text_features", None) is not None
        else feature_dim
    )
    image_fusion = HierarchicalImageFusion(
        runtime_specs=runtime_specs,
        candidate_feature_dims=train_dataset.candidate_feature_dims,
        eeg_latent_dim=cfg.eeg_latent_dim,
        text_feature_dim=text_feature_dim,
        feature_dim=cfg.feature_dim,
        use_text_branch=text_branch_enabled,
    ).to(device)
    trainable_parameters.extend([p for p in image_fusion.parameters() if p.requires_grad])

    image_fusion_parameter_counts = image_fusion.trainable_parameter_counts_by_group()
    source_adapter_num_params = image_fusion_parameter_counts["source_adapter"]
    fusion_num_params = image_fusion_parameter_counts["fusion"]
    modality_adapter_num_params = image_fusion_parameter_counts["modality_adapter"]
    image_fusion_num_params = sum(image_fusion_parameter_counts.values())
    log(f"Hierarchical image fusion (mode={image_fusion.mode}) trainable parameters: {image_fusion_num_params / 1e6:.2f}M")
    log(f"Source adapter trainable parameters: {source_adapter_num_params / 1e6:.2f}M")
    log(f"Fusion trainable parameters: {fusion_num_params / 1e6:.2f}M")
    log(f"Modality adapter trainable parameters: {modality_adapter_num_params / 1e6:.2f}M")

    confidence_interval_config = get_confidence_interval_config(runtime_specs)
    if confidence_interval_config is not None:
        if cfg.data_random:
            raise ValueError("`confidence_interval` requires stable dataset indices and does not support data_random.")
        confidence_interval_aggregation = ConfidenceIntervalAggregation(
            len(train_dataset),
            **confidence_interval_config,
        )
        image_fusion.bind_confidence_interval_state(confidence_interval_aggregation)
        log(confidence_interval_aggregation.describe())
    else:
        confidence_interval_aggregation = None

    score_fusion_training_enabled = image_fusion.mode == "score"
    if score_fusion_training_enabled:
        log(
            "Score-mode image fusion training enabled: "
            "loss=symmetric_eeg_image_cross_entropy, "
            f"model_fusion={image_fusion.score_model_level}, "
            "per_model_modality_adapters=True"
        )
    if image_fusion.uses_auxiliary_loss():
        log(
            "Model auxiliary contrastive loss enabled: "
            f"type={image_fusion.auxiliary_loss_type}, weight={image_fusion.auxiliary_loss_weight:g}"
        )

    optimizer = optim.AdamW(
        trainable_parameters,
        lr=cfg.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=cfg.weight_decay,
    )
    scheduler = None
    if cfg.lr_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.lr_scheduler_step_size,
            gamma=cfg.lr_scheduler_gamma,
        )
        log(
            "Learning rate scheduler enabled: "
            f"StepLR(step_size={cfg.lr_scheduler_step_size}, gamma={cfg.lr_scheduler_gamma})"
        )
    else:
        log("Learning rate scheduler disabled.")

    trainable_parameter_count_m = build_trainable_parameter_count_m(
        eeg_encoder_num_params=eeg_encoder_num_params,
        source_adapter_num_params=source_adapter_num_params,
        fusion_num_params=fusion_num_params,
        modality_adapter_num_params=modality_adapter_num_params,
        loss_num_params=contrastive_loss_num_params,
    )

    metadata_path = os.path.join(writer.log_dir, METADATA_FILE_NAME)
    metadata = build_training_metadata(
        cfg=cfg,
        runtime_device=str(device),
        log_dir=writer.log_dir,
        profile_provenance=profile_provenance,
        data_info=data_info,
        data_info_path=data_info_src,
        resolved_extra_checkpoints=checkpoint_manager.resolved_extra_checkpoints,
        eeg_sample_points=eeg_sample_points,
        loaded_image_feature_dim=feature_dim,
        target_feature_dim=cfg.feature_dim,
        candidate_feature_dims=train_dataset.candidate_feature_dims,
        channels_num=channels_num,
        train_source_dataset_len=len(train_source_dataset),
        train_dataset_len=len(train_dataset),
        val_dataset_len=len(val_dataset) if val_dataset is not None else None,
        test_dataset_len=len(test_dataset),
        train_dataloader_batches=len(train_dataloader),
        val_dataloader_batches=len(val_dataloader) if val_dataloader is not None else None,
        test_dataloader_batches=len(test_dataloader),
        val_split_summary=prepared.val_split_summary if cfg.val_mode in ("split", "class_split") else None,
        val_class_split_info=prepared.val_class_split_info if cfg.val_mode == "class_split" else None,
        train_average_repetitions=train_source_dataset.get_average_repetition_metadata(),
        test_average_repetitions=test_dataset.get_average_repetition_metadata(),
        eeg_encoder_num_params=eeg_encoder_num_params,
        trainable_parameter_count_m=trainable_parameter_count_m,
        image_fusion_num_params=image_fusion_num_params,
        train_subset_info=prepared.train_subset_info,
    )
    write_yaml(metadata_path, metadata, format_training_scalars=True)
    log(f"{'metadata':22} {metadata_path}")

    checkpoint_manager.attach_runtime(
        model=model,
        optimizer=optimizer,
        image_fusion=image_fusion,
        confidence_interval_aggregation=confidence_interval_aggregation,
    )
    checkpoint_manager.write_summary()

    early_stop_state = None
    early_stop_mode = resolve_early_stop_mode(cfg.early_stop_monitor)
    if cfg.early_stop_monitor:
        early_stop_state = init_early_stop_state(
            cfg.early_stop_monitor,
            early_stop_mode,
            cfg.early_stop_patience,
            cfg.early_stop_min_delta,
        )
        log(
            f"Early stopping enabled: monitor={cfg.early_stop_monitor}, "
            f"mode={early_stop_mode}, patience={cfg.early_stop_patience}, "
            f"min_delta={cfg.early_stop_min_delta}"
        )
    else:
        log("Early stopping disabled.")

    global_step = 0
    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        image_fusion.train()
        if confidence_interval_aggregation is not None:
            image_fusion.bind_confidence_interval_state(confidence_interval_aggregation)

        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("LR/main", current_lr, epoch)
        log(f"Epoch [{epoch}/{cfg.num_epochs}] Learning Rate: {current_lr:.8f}")

        total_loss = 0.0
        total_fused_loss = 0.0
        total_aux_loss = 0.0
        epoch_batches = len(train_dataloader)
        if cfg.max_steps is not None:
            epoch_batches = min(epoch_batches, cfg.max_steps - global_step)

        for batch in tqdm(
            islice(train_dataloader, epoch_batches),
            total=epoch_batches,
            desc=f"Epoch {epoch}/{cfg.num_epochs} [Train]",
        ):
            eeg_batch = batch[0].to(device)
            subject_id_batch = batch[3].to(device)
            image_feature_batch = move_image_feature_to_device(batch[1], device)
            dataset_index_batch = batch[7].cpu().numpy()

            optimizer.zero_grad()
            eeg_latent_batch = encode_eeg_batch(model, eeg_batch, subject_id_batch, cfg.eeg_encoder_type)

            if score_fusion_training_enabled:
                loss, _, fused_loss, aux_loss = compute_score_fusion_training_loss(
                    query_eeg_latent=eeg_latent_batch,
                    candidate_image_features=image_feature_batch,
                    criterion=criterion,
                    image_fusion=image_fusion,
                )
                loss.backward()
                optimizer.step()
                global_step += 1

                total_loss += loss.item()
                total_fused_loss += fused_loss.item()
                if aux_loss is not None:
                    total_aux_loss += (image_fusion.auxiliary_loss_weight * aux_loss).item()
                continue

            eeg_feature_batch = image_fusion.encode_eeg(eeg_latent_batch)
            if image_fusion.uses_auxiliary_loss():
                feature_outputs = image_fusion.compute_feature_training_outputs(
                    image_feature_batch,
                    sample_indices=dataset_index_batch,
                    include_model_features=True,
                )
                fused_image_batch = feature_outputs["image_feature"]
                model_image_features = feature_outputs["model_image_features"]
            else:
                fused_image_batch = image_fusion.encode_feature(
                    image_feature_batch,
                    sample_indices=dataset_index_batch,
                )
                model_image_features = None

            text_feature_batch = prepare_text_feature_batch(
                batch,
                device=device,
                cfg=cfg,
                image_fusion=image_fusion,
            )
            criterion_output = criterion(
                eeg_feature_batch,
                fused_image_batch,
                text_feature_batch,
                return_similarity_matrix=True,
            )
            fused_loss, similarity_matrix = split_loss_and_similarity_matrix(criterion_output)
            if image_fusion.uses_auxiliary_loss():
                aux_loss = compute_feature_auxiliary_training_loss(
                    eeg_feature=eeg_feature_batch,
                    model_image_features=model_image_features,
                    criterion=criterion,
                    image_fusion=image_fusion,
                )
                loss = fused_loss + image_fusion.auxiliary_loss_weight * aux_loss
            else:
                aux_loss = None
                loss = fused_loss

            loss.backward()
            optimizer.step()
            global_step += 1

            total_loss += loss.item()
            total_fused_loss += fused_loss.item()
            if aux_loss is not None:
                total_aux_loss += (image_fusion.auxiliary_loss_weight * aux_loss).item()
            if confidence_interval_aggregation is not None:
                confidence_interval_aggregation.update_train_batch(dataset_index_batch, similarity_matrix)

        avg_loss = total_loss / epoch_batches
        writer.add_scalar("Loss/train", avg_loss, epoch)
        if image_fusion.uses_auxiliary_loss():
            avg_fused_loss = total_fused_loss / epoch_batches
            avg_aux_loss = total_aux_loss / epoch_batches
            writer.add_scalar("LossFused/train", avg_fused_loss, epoch)
            writer.add_scalar("LossAux/train", avg_aux_loss, epoch)
            aux_weights = image_fusion.auxiliary_loss_weights(device=torch.device("cpu"), dtype=torch.float32)
            for model_id, aux_weight in zip(image_fusion.model_ids, aux_weights.detach()):
                writer.add_scalar(f"AuxiliaryLossWeight/{model_id}", float(aux_weight.item()), epoch)
            log(
                f"Epoch [{epoch}/{cfg.num_epochs}] Train Loss: {avg_loss:.4f} "
                f"(fused={avg_fused_loss:.4f}, aux={avg_aux_loss:.4f})"
            )
        else:
            log(f"Epoch [{epoch}/{cfg.num_epochs}] Train Loss: {avg_loss:.4f}")

        if confidence_interval_aggregation is not None:
            routing_counts = confidence_interval_aggregation.finalize_train_epoch()
            writer.add_scalar("ConfidenceInterval/low", routing_counts["low"], epoch)
            writer.add_scalar("ConfidenceInterval/medium", routing_counts["medium"], epoch)
            writer.add_scalar("ConfidenceInterval/high", routing_counts["high"], epoch)
            log(
                f"Epoch [{epoch}/{cfg.num_epochs}] confidence_interval labels: "
                f"low={routing_counts['low']}, medium={routing_counts['medium']}, high={routing_counts['high']}"
            )

        val_metrics = evaluate_split(
            "val",
            val_dataloader,
            device=device,
            model=model,
            criterion=criterion,
            cfg=cfg,
            writer=writer,
            epoch=epoch,
            log=log,
            image_fusion=image_fusion,
            confidence_interval_aggregation=confidence_interval_aggregation,
        )
        test_metrics = evaluate_split(
            "test",
            test_dataloader,
            device=device,
            model=model,
            criterion=criterion,
            cfg=cfg,
            writer=writer,
            epoch=epoch,
            log=log,
            image_fusion=image_fusion,
            confidence_interval_aggregation=confidence_interval_aggregation,
        )

        epoch_record = {
            "epoch": int(epoch),
            "train": {"loss": float(avg_loss)},
            "val": None
            if val_metrics is None
            else {metric_name: float(metric_value) for metric_name, metric_value in val_metrics.items()},
            "test": {metric_name: float(metric_value) for metric_name, metric_value in test_metrics.items()},
        }
        checkpoint_manager.update(epoch_record)

        if scheduler is not None:
            scheduler.step()

        if cfg.max_steps is not None and global_step >= cfg.max_steps:
            log(f"Reached max_steps: {global_step}")
            break

        if early_stop_state is not None:
            monitor_values = {"train_loss": avg_loss}
            if val_metrics is not None:
                monitor_values["val_loss"] = val_metrics["loss"]
                monitor_values["val_top1"] = val_metrics["top1"]
                monitor_values["val_top5"] = val_metrics["top5"]
            stop_training, stop_reason = update_early_stop_state(
                early_stop_state,
                monitor_values[cfg.early_stop_monitor],
                epoch,
            )
            if stop_reason is not None:
                log(stop_reason)
            if stop_training:
                break

    checkpoint_manager.write_summary()
    metadata["training"]["completed_steps"] = global_step
    write_yaml(metadata_path, metadata, format_training_scalars=True)
    log(f"Completed optimizer steps: {global_step}")

    result_dict = checkpoint_manager.build_result_row(cfg.eval_metrics)
    df = pd.DataFrame(result_dict, index=[0])
    df = ResultTable.format_dataframe(df)
    df.to_csv(os.path.join(log_dir, RESULT_FILE_NAME), index=False)

    checkpoint_manager.log_selected_summaries(cfg.eval_metrics)
    writer.close()
    return 0
