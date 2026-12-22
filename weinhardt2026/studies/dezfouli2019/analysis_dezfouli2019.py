"""dezfouli2019: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

from functools import lru_cache

import torch

from spice import SpiceDataset
from weinhardt2026.studies.dezfouli2019.benchmarking_dezfouli2019 import session_reward_probabilities
from weinhardt2026.utils.statistics import (
    BANDIT_CRITERIA, PredictiveChecks, bandit_bins, bandit_counts, bandit_scalar_panels, chose, history_counts,
    history_panel, learning_curve_panel, run_counts, run_panel,
)
from weinhardt2026.utils.study import SimulatedData
from weinhardt2026.utils.task import choices_and_rewards


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

@lru_cache
def reward_probabilities() -> torch.Tensor:
    """Read the reward probabilities once and keep them.

    Returns:
        table (torch.Tensor, float, (P, max_block + 1, 2)): Probabilities of ``session_reward_probabilities``.
    """
    return session_reward_probabilities()


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Bandit statistics, with the arm of the higher reward probability of the session as the best arm (from the
    condition in the raw data), and the statistics of the runs of equal choices.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    choices, _ = choices_and_rewards(dataset)
    metadata = dataset.xs[:, :, 0, -3:].nan_to_num(-1).max(dim=1).values.long()   # trial 0 may be padded
    probabilities = reward_probabilities()[metadata[:, -1], metadata[:, 0]]
    counts = bandit_counts(dataset, chose(choices, probabilities.argmax(dim=-1).numpy()[:, None]))
    counts.update(run_counts(dataset, bins))
    counts.update(history_counts(dataset, bins))
    return counts


PREDICTIVE_CHECKS = PredictiveChecks(
    counts=counts, bins=bandit_bins,
    panels=lambda bins: bandit_scalar_panels() + [learning_curve_panel(), history_panel(bins), run_panel(bins)],
)


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

CRITERIA = [
    ('depression vs control', 'group', ('diag', 'Depression', 'Control')),
    ('bipolar vs control', 'group', ('diag', 'Bipolar', 'Control')),
    ('bipolar vs depression', 'group', ('diag', 'Bipolar', 'Depression')),
    ('patients vs control', 'group', ('diag', ('Depression', 'Bipolar'), 'Control')),
    *BANDIT_CRITERIA,
]

DYNAMICS_LEVELS = {
    'value_wm_reward_chosen': dict(conditions=[({'reward[t]': 0}, 'r = 0'), ({'reward[t]': 1}, 'r = 1')]),
    'value_wm_reward_not_chosen': [({}, 'not chosen')],
    'value_reward_chosen': [({'reward[t]': 1}, 'rewarded (r = 1)'), ({'reward[t]': 0}, 'unrewarded (r = 0)')],
    'value_reward_not_chosen': [({}, 'not chosen')],
    'value_choice': [({'choice[t]': 1}, 'chosen (c = 1)'), ({'choice[t]': 0}, 'not chosen (c = 0)')],
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

SIMULATED_DATA = SimulatedData()
