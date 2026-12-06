import copy
import json
import os

from module.util import ResultTable
from retrieval.train_config import EXTRA_CHECKPOINT_CHOICES, resolve_extra_checkpoints


CHECKPOINT_FILENAMES = {
    'last': 'checkpoint_last.pth',
    'test_best': 'checkpoint_test_best.pth',
    'val_best': 'checkpoint_val_best.pth',
}

POLICY_RULES = {
    'last': {
        'selection': 'latest_epoch',
    },
    'test_best': {
        'primary_metric': 'test.top1',
        'primary_mode': 'max',
        'secondary_metric': 'test.loss',
        'secondary_mode': 'min',
        'tertiary_rule': 'earlier_epoch',
    },
    'val_best': {
        'primary_metric': 'val.top1',
        'primary_mode': 'max',
        'secondary_metric': 'val.loss',
        'secondary_mode': 'min',
        'tertiary_rule': 'earlier_epoch',
    },
}

POLICY_ORDER = ('last', 'val_best', 'test_best')


def _make_policy_state(policy_name: str, *, enabled: bool, disabled_reason=None):
    selector_state = {}
    if policy_name == 'test_best':
        selector_state = {
            'best_primary': None,
            'best_secondary': None,
        }
    elif policy_name == 'val_best':
        selector_state = {
            'best_primary': None,
            'best_secondary': None,
        }

    return {
        'enabled': enabled,
        'disabled_reason': disabled_reason,
        'checkpoint_filename': CHECKPOINT_FILENAMES[policy_name],
        'checkpoint_path': CHECKPOINT_FILENAMES[policy_name],
        'checkpoint_written': False,
        'selected_epoch': None,
        'selected_metrics': None,
        'selector_state': selector_state,
        'history': [],
    }


def init_checkpoint_selector_states(resolved_extra_checkpoints, val_mode: str):
    resolved_set = set(resolved_extra_checkpoints)
    return {
        'last': _make_policy_state('last', enabled=True),
        'val_best': _make_policy_state(
            'val_best',
            enabled='val_best' in resolved_set,
            disabled_reason=(
                None
                if 'val_best' in resolved_set else
                ('validation_unavailable' if val_mode == 'none' else 'not_selected')
            ),
        ),
        'test_best': _make_policy_state(
            'test_best',
            enabled='test_best' in resolved_set,
            disabled_reason=None if 'test_best' in resolved_set else 'not_selected',
        ),
    }


def _clone_epoch_record(epoch_record):
    return copy.deepcopy(epoch_record)


def _compare_max_then_min(current_primary, current_secondary, best_primary, best_secondary):
    if best_primary is None:
        return True
    if current_primary > best_primary:
        return True
    if current_primary < best_primary:
        return False
    if best_secondary is None:
        return True
    if current_secondary < best_secondary:
        return True
    return False


def _set_policy_selection(state, epoch_record):
    state['selected_epoch'] = int(epoch_record['epoch'])
    state['selected_metrics'] = _clone_epoch_record(epoch_record)


def _update_last_selector(state, epoch_record):
    if not state['enabled']:
        return False

    _set_policy_selection(state, epoch_record)
    state['history'].append(
        {
            'epoch': int(epoch_record['epoch']),
            'updated': True,
        }
    )
    return True


def _update_test_best_selector(state, epoch_record):
    if not state['enabled']:
        return False

    current_primary = float(epoch_record['test']['top1'])
    current_secondary = float(epoch_record['test']['loss'])
    best_primary = state['selector_state']['best_primary']
    best_secondary = state['selector_state']['best_secondary']
    should_update = _compare_max_then_min(
        current_primary,
        current_secondary,
        best_primary,
        best_secondary,
    )

    state['history'].append(
        {
            'epoch': int(epoch_record['epoch']),
            'current_primary': current_primary,
            'current_secondary': current_secondary,
            'previous_best_primary': best_primary,
            'previous_best_secondary': best_secondary,
            'updated': should_update,
        }
    )

    if should_update:
        state['selector_state']['best_primary'] = current_primary
        state['selector_state']['best_secondary'] = current_secondary
        _set_policy_selection(state, epoch_record)
        return True
    return False


def _update_val_best_selector(state, epoch_record):
    if not state['enabled']:
        return False

    if epoch_record['val'] is None:
        raise ValueError("`val_best` requires validation metrics for every evaluated epoch.")

    current_primary = float(epoch_record['val']['top1'])
    current_secondary = float(epoch_record['val']['loss'])
    best_primary = state['selector_state']['best_primary']
    best_secondary = state['selector_state']['best_secondary']
    should_update = _compare_max_then_min(
        current_primary,
        current_secondary,
        best_primary,
        best_secondary,
    )

    state['history'].append(
        {
            'epoch': int(epoch_record['epoch']),
            'current_primary': current_primary,
            'current_secondary': current_secondary,
            'previous_best_primary': best_primary,
            'previous_best_secondary': best_secondary,
            'updated': should_update,
        }
    )

    if should_update:
        state['selector_state']['best_primary'] = current_primary
        state['selector_state']['best_secondary'] = current_secondary
        _set_policy_selection(state, epoch_record)
        return True
    return False


def build_result_row(states, eval_metrics):
    result_row = {}

    for policy_name, prefix in ResultTable.POLICY_DISPLAY_ORDER:
        policy_state = states[policy_name]
        if policy_name != 'last' and not policy_state['enabled']:
            continue

        selected_metrics = policy_state['selected_metrics']
        test_metrics = None if selected_metrics is None else selected_metrics['test']
        ResultTable.append_metrics(result_row, prefix, test_metrics, eval_metrics)
        result_row[f'{prefix} epoch'] = policy_state['selected_epoch']

    return result_row


def build_checkpoint_summary(
    *,
    raw_extra_checkpoints,
    resolved_extra_checkpoints,
    val_mode: str,
    save_weights: bool,
    states,
):
    return {
        'raw_extra_checkpoints': list(raw_extra_checkpoints),
        'resolved_extra_checkpoints': list(resolved_extra_checkpoints),
        'last_always_enabled': True,
        'val_mode': val_mode,
        'save_weights': bool(save_weights),
        'policy_rules': copy.deepcopy(POLICY_RULES),
        'policies': {
            policy_name: {
                'enabled': bool(states[policy_name]['enabled']),
                'disabled_reason': states[policy_name]['disabled_reason'],
                'checkpoint_filename': states[policy_name]['checkpoint_filename'],
                'checkpoint_path': states[policy_name]['checkpoint_path'],
                'checkpoint_written': bool(states[policy_name]['checkpoint_written']),
                'selected_epoch': states[policy_name]['selected_epoch'],
                'selected_metrics': copy.deepcopy(states[policy_name]['selected_metrics']),
                'selector_state': copy.deepcopy(states[policy_name]['selector_state']),
            }
            for policy_name in POLICY_ORDER
        },
        'update_history': {
            policy_name: copy.deepcopy(states[policy_name]['history'])
            for policy_name in POLICY_ORDER
        },
    }


class CheckpointManager:
    def __init__(
        self,
        *,
        log_dir: str,
        extra_checkpoints,
        val_mode: str,
        save_weights: bool,
        image_fusion_state: dict,
        log_fn=None,
    ):
        self.log_dir = log_dir
        self.summary_path = os.path.join(log_dir, 'checkpoint_summary.json')
        self.raw_extra_checkpoints, self.resolved_extra_checkpoints = resolve_extra_checkpoints(
            extra_checkpoints,
            val_mode,
        )
        self.val_mode = val_mode
        self.save_weights = bool(save_weights)
        self.image_fusion_state = copy.deepcopy(image_fusion_state)
        self.log_fn = log_fn
        self.states = init_checkpoint_selector_states(
            self.resolved_extra_checkpoints,
            val_mode,
        )

        self.model = None
        self.optimizer = None
        self.image_fusion = None
        self.confidence_interval_aggregation = None

    def set_log_fn(self, log_fn):
        self.log_fn = log_fn

    def attach_runtime(
        self,
        *,
        model,
        optimizer,
        image_fusion=None,
        confidence_interval_aggregation=None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.image_fusion = image_fusion
        self.confidence_interval_aggregation = confidence_interval_aggregation

    def _log(self, message: str):
        if self.log_fn is not None:
            self.log_fn(message)

    def _build_checkpoint(self, epoch_record, policy_name: str, selector_state: dict):
        if self.model is None or self.optimizer is None:
            raise RuntimeError(
                "CheckpointManager runtime is incomplete. Call `attach_runtime(...)` before saving checkpoints."
            )

        checkpoint = {
            'epoch': epoch_record['epoch'],
            'checkpoint_policy': policy_name,
            'metrics': epoch_record,
            'selector_state': copy.deepcopy(selector_state),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'image_fusion_state': copy.deepcopy(self.image_fusion_state),
        }
        if self.image_fusion is not None:
            checkpoint['image_fusion_state_dict'] = (
                self.image_fusion.state_dict()
            )
        if self.confidence_interval_aggregation is not None:
            self.confidence_interval_aggregation.append_checkpoint_state(checkpoint)
        return checkpoint

    def _save_checkpoint(self, policy_name: str):
        policy_state = self.states[policy_name]
        if policy_state['selected_metrics'] is None or not self.save_weights:
            return

        import torch

        checkpoint_path = os.path.join(self.log_dir, policy_state['checkpoint_filename'])
        torch.save(
            self._build_checkpoint(
                policy_state['selected_metrics'],
                policy_name,
                policy_state['selector_state'],
            ),
            checkpoint_path,
        )
        policy_state['checkpoint_written'] = True

    def write_summary(self):
        summary = build_checkpoint_summary(
            raw_extra_checkpoints=self.raw_extra_checkpoints,
            resolved_extra_checkpoints=self.resolved_extra_checkpoints,
            val_mode=self.val_mode,
            save_weights=self.save_weights,
            states=self.states,
        )
        with open(self.summary_path, 'w') as f:
            json.dump(summary, f, indent=4)

    def update(self, epoch_record):
        if _update_last_selector(self.states['last'], epoch_record):
            self._save_checkpoint('last')

        if _update_test_best_selector(self.states['test_best'], epoch_record):
            self._save_checkpoint('test_best')
            self._log(
                "Checkpoint `test_best` updated at epoch "
                f"{epoch_record['epoch']}: test_top1={epoch_record['test']['top1']:.2f}, "
                f"test_loss={epoch_record['test']['loss']:.4f}"
            )

        if self.states['val_best']['enabled']:
            if _update_val_best_selector(self.states['val_best'], epoch_record):
                self._save_checkpoint('val_best')
                self._log(
                    "Checkpoint `val_best` updated at epoch "
                    f"{epoch_record['epoch']}: val_top1={epoch_record['val']['top1']:.2f}, "
                    f"val_loss={epoch_record['val']['loss']:.4f}"
                )

        self.write_summary()

    def build_result_row(self, eval_metrics):
        return build_result_row(self.states, eval_metrics)

    def build_selected_summary_lines(self, eval_metrics):
        summary_lines = []
        for policy_name, display_name in (
            ('last', 'last'),
            ('val_best', 'val best'),
            ('test_best', 'test best'),
        ):
            policy_state = self.states[policy_name]
            if not policy_state['enabled'] or policy_state['selected_metrics'] is None:
                continue

            selected_record = policy_state['selected_metrics']
            summary_parts = [
                f'Checkpoint summary [{display_name}]',
                f"epoch={policy_state['selected_epoch']}",
                f"test_top1={selected_record['test']['top1']:.2f}",
                f"test_top5={selected_record['test']['top5']:.2f}",
                f"test_loss={selected_record['test']['loss']:.4f}",
            ]
            if 'top3' in eval_metrics:
                summary_parts.append(f"test_top3={selected_record['test']['top3']:.2f}")
            if selected_record['val'] is not None:
                summary_parts.append(f"val_top1={selected_record['val']['top1']:.2f}")
                summary_parts.append(f"val_loss={selected_record['val']['loss']:.4f}")
            summary_lines.append(' '.join(summary_parts))
        return summary_lines

    def log_selected_summaries(self, eval_metrics):
        for summary_line in self.build_selected_summary_lines(eval_metrics):
            self._log(summary_line)
