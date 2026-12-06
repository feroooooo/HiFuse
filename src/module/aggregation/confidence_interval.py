from statistics import NormalDist

import numpy as np
import torch


class CandidateIndexState:
    def __init__(
        self,
        dataset_length: int,
        *,
        default_index: int | None = None,
        candidate_indices=None,
    ):
        if dataset_length <= 0:
            raise ValueError("`dataset_length` must be greater than 0.")

        self.dataset_length = int(dataset_length)
        if candidate_indices is None:
            if default_index is None:
                raise ValueError("`default_index` must be provided when `candidate_indices` is omitted.")
            candidate_indices = np.full(
                self.dataset_length,
                int(default_index),
                dtype=np.int64,
            )
        self.set_candidate_indices(candidate_indices)

    def _validate_candidate_indices(self, candidate_indices):
        candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
        if candidate_indices.shape != (self.dataset_length,):
            raise ValueError(
                f"Expected candidate index shape {(self.dataset_length,)}, got {candidate_indices.shape}."
            )
        return candidate_indices.copy()

    def get_candidate_index(self, sample_index: int) -> int:
        return int(self.candidate_indices[sample_index])

    def get_candidate_indices(self):
        return self.candidate_indices.copy()

    def set_candidate_indices(self, candidate_indices) -> None:
        self.candidate_indices = self._validate_candidate_indices(candidate_indices)


class ConfidenceIntervalAggregation:
    @classmethod
    def from_args(cls, args, dataset_length: int):
        return cls(
            dataset_length,
            alpha=args.confidence_interval_alpha,
            gamma=args.confidence_interval_gamma,
            low_index=args.confidence_interval_low_index,
            medium_index=args.confidence_interval_medium_index,
            high_index=args.confidence_interval_high_index,
        )

    def __init__(
        self,
        dataset_length: int,
        *,
        alpha: float,
        gamma: float,
        low_index: int,
        medium_index: int,
        high_index: int,
        initial_sim_value: float = 1.0,
    ):
        if dataset_length <= 0:
            raise ValueError("`dataset_length` must be greater than 0.")
        if not 0 < alpha < 1:
            raise ValueError("`alpha` must be between 0 and 1.")
        if not 0 <= gamma <= 1:
            raise ValueError("`gamma` must be between 0 and 1.")

        self.dataset_length = int(dataset_length)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.low_index = int(low_index)
        self.medium_index = int(medium_index)
        self.high_index = int(high_index)
        self.z_score = float(NormalDist().inv_cdf(1 - self.alpha / 2))

        self.sim = np.full(self.dataset_length, initial_sim_value, dtype=np.float32)
        self.match_label = np.full(
            self.dataset_length,
            self.medium_index,
            dtype=np.int64,
        )
        self.eval_state = self._build_eval_state(self.sim)

    @property
    def requires_similarity_matrix(self) -> bool:
        return True

    def _compute_bounds(self, sim_values):
        sim_values = np.asarray(sim_values, dtype=np.float32)
        mean_sim = float(np.mean(sim_values))
        if sim_values.size > 1:
            std_sim = float(np.std(sim_values, ddof=1))
        else:
            std_sim = 0.0
        lower_bound = mean_sim - self.z_score * std_sim
        upper_bound = mean_sim + self.z_score * std_sim
        return mean_sim, std_sim, float(lower_bound), float(upper_bound)

    def _build_eval_state(self, sim_values):
        mean_sim, std_sim, lower_bound, upper_bound = self._compute_bounds(sim_values)
        return {
            'alpha': self.alpha,
            'gamma': self.gamma,
            'z_score': self.z_score,
            'mean': mean_sim,
            'std': std_sim,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'low_index': self.low_index,
            'medium_index': self.medium_index,
            'high_index': self.high_index,
        }

    def _count_labels(self, candidate_indices):
        candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
        return {
            'low': int(np.sum(candidate_indices == self.low_index)),
            'medium': int(np.sum(candidate_indices == self.medium_index)),
            'high': int(np.sum(candidate_indices == self.high_index)),
        }

    def _validate_candidate_indices(self, candidate_indices):
        candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
        if candidate_indices.shape != (self.dataset_length,):
            raise ValueError(
                f"Expected candidate index shape {(self.dataset_length,)}, got {candidate_indices.shape}."
            )
        return candidate_indices.copy()

    def get_candidate_index(self, sample_index: int) -> int:
        return int(self.match_label[sample_index])

    def get_candidate_indices(self):
        return self.match_label.copy()

    def set_candidate_indices(self, candidate_indices) -> None:
        self.match_label = self._validate_candidate_indices(candidate_indices)

    def get_eval_state(self):
        return None if self.eval_state is None else self.eval_state.copy()

    def describe(self) -> str:
        return (
            "Confidence interval aggregation enabled: "
            f"alpha={self.alpha}, gamma={self.gamma}, "
            f"low={self.low_index}, medium={self.medium_index}, high={self.high_index}"
        )

    def _split_criterion_output(self, criterion_output):
        if not isinstance(criterion_output, (tuple, list)) or len(criterion_output) != 2:
            raise ValueError(
                "`confidence_interval` expects criterion output to be a (loss, similarity_matrix) pair."
            )
        return criterion_output[0], criterion_output[1]

    def extract_loss(self, criterion_output):
        loss, _ = self._split_criterion_output(criterion_output)
        return loss

    def update_train_batch(self, dataset_index_batch, similarity_matrix_ie: torch.Tensor) -> None:
        dataset_index_batch = np.asarray(dataset_index_batch, dtype=np.int64)
        diagonal_elements = torch.diagonal(similarity_matrix_ie).detach().cpu().numpy()
        diagonal_elements = np.asarray(diagonal_elements, dtype=np.float32)

        if dataset_index_batch.shape != diagonal_elements.shape:
            raise ValueError(
                "Dataset indices and diagonal similarity values must have the same shape. "
                f"Got {dataset_index_batch.shape} and {diagonal_elements.shape}."
            )

        previous_sim = self.sim[dataset_index_batch]
        batch_sim = self.gamma * diagonal_elements + (1 - self.gamma) * previous_sim

        _, _, lower_bound, upper_bound = self._compute_bounds(batch_sim)
        match_label = np.full(
            diagonal_elements.shape,
            self.medium_index,
            dtype=np.int64,
        )
        match_label[diagonal_elements > upper_bound] = self.low_index
        match_label[diagonal_elements < lower_bound] = self.high_index

        self.sim[dataset_index_batch] = batch_sim
        self.match_label[dataset_index_batch] = match_label

    def update_train_batch_from_output(self, dataset_index_batch, criterion_output) -> None:
        _, similarity_matrix_ie = self._split_criterion_output(criterion_output)
        self.update_train_batch(dataset_index_batch, similarity_matrix_ie)

    def finalize_train_epoch(self):
        self.eval_state = self._build_eval_state(self.sim)
        return self._count_labels(self.match_label)

    def state_dict(self):
        return {
            'sim': self.sim.copy(),
            'match_label': self.match_label.copy(),
            'alpha': self.alpha,
            'gamma': self.gamma,
            'low_index': self.low_index,
            'medium_index': self.medium_index,
            'high_index': self.high_index,
            'eval_state': self.get_eval_state(),
        }

    def append_checkpoint_state(self, checkpoint: dict) -> None:
        checkpoint['confidence_interval_state'] = self.state_dict()

    def load_state_dict(self, state_dict) -> None:
        self.alpha = float(state_dict.get('alpha', self.alpha))
        self.gamma = float(state_dict.get('gamma', self.gamma))
        self.low_index = int(state_dict.get('low_index', self.low_index))
        self.medium_index = int(state_dict.get('medium_index', self.medium_index))
        self.high_index = int(state_dict.get('high_index', self.high_index))
        self.z_score = float(NormalDist().inv_cdf(1 - self.alpha / 2))

        sim = np.asarray(state_dict['sim'], dtype=np.float32)
        if sim.shape != (self.dataset_length,):
            raise ValueError(
                f"Expected `sim` shape {(self.dataset_length,)}, got {sim.shape}."
            )
        self.sim = sim.copy()
        self.match_label = self._validate_candidate_indices(state_dict['match_label'])

        eval_state = state_dict.get('eval_state')
        if eval_state is None:
            self.eval_state = self._build_eval_state(self.sim)
        else:
            self.eval_state = dict(eval_state)
