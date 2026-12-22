"""eckstein2026: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

from functools import lru_cache

import numpy as np

from spice import SpiceDataset
from weinhardt2026.studies.eckstein2026.benchmarking_eckstein2026 import payout_schedule
from weinhardt2026.utils.statistics import (
    BANDIT_CRITERIA, Panel, PredictiveChecks, bandit_bins, bandit_counts, bandit_scalar_panels, chose, history_counts,
    history_panel, run_counts, run_panel,
)
from weinhardt2026.utils.study import SimulatedData
from weinhardt2026.utils.task import choices_and_rewards


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

@lru_cache
def payouts_of_every_arm() -> np.ndarray:
    """Read the payouts once and keep them.

    Returns:
        payouts (np.ndarray, float, (n_sessions, n_trials, 4)): Payouts of ``payout_schedule``, aligned with the
            dataset.
    """
    return payout_schedule().numpy()


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Bandit statistics, with the arm of the highest payout on the trial as the best arm; the statistics of the runs
    and of the reward history; and the cyclic sequences per block: 4 consecutive choices that visit all arms in one
    rotational direction (each step +1 or each step -1 mod 4).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    choices, _ = choices_and_rewards(dataset)
    payouts = payouts_of_every_arm()[:, :choices.shape[1]]
    counts = bandit_counts(dataset, chose(choices, payouts.argmax(axis=-1)))

    n_arms = dataset.n_actions
    step = (choices[:, 1:] - choices[:, :-1]) % n_arms
    rotation = (step == 1) | (step == n_arms - 1)
    window = n_arms - 1
    cyclic = np.ones((choices.shape[0], step.shape[1] - window + 1), dtype=bool)
    for k in range(window):
        cyclic &= rotation[:, k:k + cyclic.shape[1]] & (step[:, k:k + cyclic.shape[1]] == step[:, :cyclic.shape[1]])
    has_trials = (~np.isnan(choices)).sum(axis=1) > n_arms
    counts['cyclic'] = (cyclic.sum(axis=1).astype(float), has_trials.astype(float))
    counts.update(run_counts(dataset, bins))
    counts.update(history_counts(dataset, bins))
    return counts


PREDICTIVE_CHECKS = PredictiveChecks(
    counts=counts, bins=bandit_bins,     # no learning curve: the payouts drift, there is no block to learn
    panels=lambda bins: bandit_scalar_panels() + [Panel('cyclic', 'Cyclic Sequences / Block', hide_top=1),
                                                  history_panel(bins), run_panel(bins)],
)


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

CRITERIA = BANDIT_CRITERIA + [('cyclic sequences / block', 'statistic', 'cyclic')]

DYNAMICS_LEVELS = {
    'value_wm_reward_chosen': dict(input='reward[t]', range=(0., 1.), xlabel='r = payout'),
    'value_wm_reward_not_chosen': [({}, 'not chosen')],
    'value_reward_chosen': [({'reward[t]': .2}, 'low payout (r = .2)'), ({'reward[t]': .8}, 'high payout (r = .8)')],
    'value_reward_not_chosen': [({}, 'not chosen')],
    'value_choice': [({'choice[t]': 1}, 'chosen (c = 1)'), ({'choice[t]': 0}, 'not chosen (c = 0)')],
    'bias_attention': [({}, 'chosen option'), ({'is_adjacent': 1}, 'adjacent (a = 1)'),
                       ({'is_opposite': 1}, 'opposite (o = 1)')],
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

SIMULATED_DATA = SimulatedData()
