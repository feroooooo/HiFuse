import numpy as np

from retrieval.train_config import EARLY_STOP_MODES


def resolve_early_stop_mode(monitor: str):
    if not monitor:
        return None
    return EARLY_STOP_MODES[monitor]


def init_early_stop_state(monitor: str, mode: str, patience: int, min_delta: float):
    adjusted_min_delta = min_delta if mode == 'max' else -min_delta
    best_score = -float('inf') if mode == 'max' else float('inf')
    return {
        'monitor': monitor,
        'mode': mode,
        'patience': patience,
        'min_delta': min_delta,
        'adjusted_min_delta': adjusted_min_delta,
        'best_score': best_score,
        'wait_count': 0,
    }


def update_early_stop_state(state, current_value: float, epoch: int):
    if not np.isfinite(current_value):
        reason = (
            f"Early stopping at epoch {epoch}: `{state['monitor']}` is not finite "
            f"({current_value})."
        )
        return True, reason

    if state['mode'] == 'max':
        improved = (current_value - state['adjusted_min_delta']) > state['best_score']
    else:
        improved = (current_value - state['adjusted_min_delta']) < state['best_score']

    if improved:
        previous_best = state['best_score']
        state['best_score'] = current_value
        state['wait_count'] = 0
        if np.isfinite(previous_best):
            reason = (
                f"`{state['monitor']}` improved from {previous_best:.4f} "
                f"to {current_value:.4f} at epoch {epoch}."
            )
        else:
            reason = f"`{state['monitor']}` initialized at {current_value:.4f} at epoch {epoch}."
        return False, reason

    state['wait_count'] += 1
    if state['wait_count'] >= state['patience']:
        reason = (
            f"Early stopping at epoch {epoch}: `{state['monitor']}`={current_value:.4f} "
            f"did not improve by more than {state['min_delta']:.4f} for "
            f"{state['wait_count']} consecutive checks. Best value: {state['best_score']:.4f}."
        )
        return True, reason

    return False, None
