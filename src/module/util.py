import os
import json
import random
import time
from typing import Any

import torch
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


def to_project_root_relative_path(path: str, project_root: str) -> str:
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        return path
    return os.path.relpath(os.path.normpath(path), os.path.normpath(project_root))


def relativize_project_root_paths(value: Any, project_root: str) -> Any:
    if isinstance(value, dict):
        return {
            key: relativize_project_root_paths(nested_value, project_root)
            for key, nested_value in value.items()
        }

    if isinstance(value, list):
        converted_items = [relativize_project_root_paths(item, project_root) for item in value]
        if type(value) is list:
            return converted_items
        try:
            return type(value)(converted_items)
        except Exception:
            return converted_items

    if isinstance(value, tuple):
        return tuple(relativize_project_root_paths(item, project_root) for item in value)

    if isinstance(value, str):
        return to_project_root_relative_path(value, project_root)

    return value

# A custom JSON dumper that pretty-prints dictionaries with indentation, while keeping lists in a compact format.
def dump_pretty(obj, fp, indent=4, ensure_ascii=False):
    def _serialize(o, level):
        if isinstance(o, dict):
            if not o:
                return "{}"
            items = []
            indent_str = " " * (indent * level)
            child_indent_str = " " * (indent * (level + 1))

            items.append("{\n")
            kvs = list(o.items())
            for i, (k, v) in enumerate(kvs):
                key = json.dumps(k, ensure_ascii=ensure_ascii)
                value = _serialize(v, level + 1)
                items.append(f"{child_indent_str}{key}: {value}")
                if i < len(kvs) - 1:
                    items.append(",")
                items.append("\n")
            items.append(indent_str + "}")
            return "".join(items)

        elif isinstance(o, list):
            inner = ", ".join(_serialize(v, level) for v in o)
            return "[" + inner + "]"

        else:
            return json.dumps(o, ensure_ascii=ensure_ascii)

    fp.write(_serialize(obj, 0))


def seed_everything(seed: int = None):
    if seed is None:
        seed = int(time.time()) % (2**32 - 1)

    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"[seed_everything] All seeds set to: {seed}")
    return seed


def topk(matrix, target_indices, k):
    sorted_indices = np.argsort(-matrix, axis=1)
    topk_indices = sorted_indices[:, :k]
    count_k = np.sum(np.any(topk_indices == target_indices[:, None], axis=1))
    count_1 = np.sum(sorted_indices[:, 0] == target_indices)
    return int(count_k), int(count_1)


def build_retrieval_targets(image_features, object_indices, image_indices):
    label_to_target_idx = {}
    grouped_image_features = []
    target_indices = np.empty(len(image_features), dtype=np.int64)

    for sample_idx, (image_feature, object_idx, image_idx) in enumerate(zip(image_features, object_indices, image_indices)):
        label = (int(object_idx), int(image_idx))
        if label not in label_to_target_idx:
            label_to_target_idx[label] = len(grouped_image_features)
            grouped_image_features.append([image_feature])
        else:
            grouped_image_features[label_to_target_idx[label]].append(image_feature)
        target_indices[sample_idx] = label_to_target_idx[label]

    unique_image_features = np.stack(
        [np.mean(np.stack(feature_group, axis=0), axis=0) for feature_group in grouped_image_features],
        axis=0,
    )
    return unique_image_features, target_indices


def compute_retrieval_metrics_from_similarity(similarity_matrix, target_indices, eval_metrics=None):
    if eval_metrics is None:
        eval_metrics = ['top1', 'top5']

    similarity_matrix = np.asarray(similarity_matrix)
    target_indices = np.asarray(target_indices, dtype=np.int64)
    if similarity_matrix.ndim != 2:
        raise ValueError(
            "`similarity_matrix` must have shape [num_queries, num_candidates]."
        )
    if target_indices.shape != (similarity_matrix.shape[0],):
        raise ValueError(
            "`target_indices` must have shape [num_queries], "
            f"got {target_indices.shape} for {similarity_matrix.shape[0]} queries."
        )
    if similarity_matrix.shape[1] == 0:
        raise ValueError("`similarity_matrix` must contain at least one candidate column.")
    if np.any(target_indices < 0) or np.any(target_indices >= similarity_matrix.shape[1]):
        raise ValueError("`target_indices` contains out-of-range candidate indices.")

    sorted_indices = np.argsort(-similarity_matrix, axis=1)
    results = {'total': similarity_matrix.shape[0]}

    if any(metric_name in eval_metrics for metric_name in ('top1', 'top3', 'top5')):
        if 'top5' in eval_metrics:
            top5_k = min(5, similarity_matrix.shape[1])
            top5_indices = sorted_indices[:, :top5_k]
            count_5 = np.sum(np.any(top5_indices == target_indices[:, None], axis=1))
            results['top5'] = float(count_5 / similarity_matrix.shape[0] * 100)
        if 'top3' in eval_metrics:
            top3_k = min(3, similarity_matrix.shape[1])
            top3_indices = sorted_indices[:, :top3_k]
            count_3 = np.sum(np.any(top3_indices == target_indices[:, None], axis=1))
            results['top3'] = float(count_3 / similarity_matrix.shape[0] * 100)
        if 'top1' in eval_metrics:
            count_1 = np.sum(sorted_indices[:, 0] == target_indices)
            results['top1'] = float(count_1 / similarity_matrix.shape[0] * 100)

    if 'mrr' in eval_metrics:
        ranks = np.argmax(sorted_indices == target_indices[:, None], axis=1) + 1
        results['mrr'] = float(np.mean(1.0 / ranks))

    if 'similarity' in eval_metrics:
        results['similarity'] = float(
            np.mean(similarity_matrix[np.arange(similarity_matrix.shape[0]), target_indices])
        )

    return results


def compute_retrieval_metrics(eeg_features, image_features, object_indices, image_indices, eval_metrics=None):
    if eval_metrics is None:
        eval_metrics = ['top1', 'top5']

    unique_image_features, target_indices = build_retrieval_targets(
        image_features,
        object_indices,
        image_indices,
    )
    similarity_matrix = cosine_similarity(eeg_features, unique_image_features)
    return compute_retrieval_metrics_from_similarity(
        similarity_matrix,
        target_indices,
        eval_metrics=eval_metrics,
    )



class ResultTable:
    POLICY_DISPLAY_ORDER = (
        ('last', 'last'),
        ('val_best', 'val best'),
        ('test_best', 'test best'),
    )

    @staticmethod
    def is_epoch_column(column_name: str) -> bool:
        return column_name.endswith(' epoch')

    @staticmethod
    def is_topk_column(column_name: str) -> bool:
        return (
            column_name.endswith(' top1')
            or column_name.endswith(' top3')
            or column_name.endswith(' top5')
        )

    @classmethod
    def iter_metric_specs(cls, eval_metrics):
        yield 'top1', 'top1'
        if 'top3' in eval_metrics:
            yield 'top3', 'top3'
        yield 'top5', 'top5'
        if 'mrr' in eval_metrics:
            yield 'mrr', 'MRR'
        if 'similarity' in eval_metrics:
            yield 'similarity', 'similarity'
        yield 'loss', 'loss'

    @classmethod
    def append_metrics(cls, result_row, prefix: str, metrics, eval_metrics):
        for metric_name, column_suffix in cls.iter_metric_specs(eval_metrics):
            result_row[f'{prefix} {column_suffix}'] = None if metrics is None else metrics.get(metric_name)

    @classmethod
    def format_value(cls, column_name: str, value):
        try:
            import pandas as pd
            if pd.isna(value):
                return ""
        except Exception:
            if value is None:
                return ""

        if cls.is_epoch_column(column_name):
            return f"{int(round(float(value)))}"
        if cls.is_topk_column(column_name):
            return f"{float(value):.1f}"
        if (
            column_name.endswith(' loss')
            or column_name.endswith(' MRR')
            or column_name.endswith(' similarity')
        ):
            return f"{float(value):.3f}"
        return value

    @classmethod
    def format_dataframe(cls, df):
        formatted_df = df.copy()
        for column_name in formatted_df.columns:
            formatted_df[column_name] = formatted_df[column_name].map(
                lambda value, col_name=column_name: cls.format_value(col_name, value)
            )
        return formatted_df
