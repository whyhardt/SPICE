"""bustamante2023: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

from functools import lru_cache

import numpy as np
import pandas as pd

from spice import SpiceDataset
from weinhardt2026.utils.statistics import (
    MIN_COUNT, Panel, PredictiveChecks, bin_index, grid_counts, quantile_edges, range_labels, ratio,
)
from weinhardt2026.utils.studies import data_path
from weinhardt2026.utils.study import SimulatedData
from weinhardt2026.utils.task import choices_and_rewards


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

# Action 0 = harvest, 1 = exit. After a harvest at trial t, the decision choices[:, t + 1] is taken with the patch's
# harvests so far and the last reward (the exit threshold when the participant exits).

@lru_cache
def reward_scale() -> float:
    """Read the scale of the normalized rewards.

    Returns:
        scale (float): Largest reward in the data (apples).
    """
    return float(pd.read_csv(data_path('bustamante2023'), usecols=['reward']).reward.max())


def state(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the choices and what the participant knew when deciding whether to leave the patch. The columns of the last
    four arrays are the decisions for trial t+1.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        choices (np.ndarray, float, (n_sessions, n_trials)): 0 = harvest, 1 = exit; NaN where padded.
        rewards (np.ndarray, float, (n_sessions, n_trials)): Normalized rewards; NaN where padded.
        in_patch (np.ndarray, bool, (n_sessions, n_trials - 1)): Trial t was a harvest and trial t+1 is not padded.
        exit_next (np.ndarray, float, (n_sessions, n_trials - 1)): 1 where trial t+1 is an exit.
        harvests (np.ndarray, float, (n_sessions, n_trials - 1)): Harvests in this patch up to trial t.
        last_reward (np.ndarray, float, (n_sessions, n_trials - 1)): Reward of trial t.
    """
    choices, rewards = choices_and_rewards(dataset)
    harvests = np.zeros_like(choices)
    run = np.zeros(choices.shape[0])
    for t in range(choices.shape[1]):
        run = np.where(choices[:, t] == 0, run + 1., 0.)
        harvests[:, t] = run
    in_patch = (choices[:, :-1] == 0) & ~np.isnan(choices[:, 1:])
    exit_next = (choices[:, 1:] == 1).astype(float)
    return choices, rewards, in_patch, exit_next, harvests[:, :-1], rewards[:, :-1]


def bins(dataset: SpiceDataset) -> dict:
    """Quantile bins of the reward before an exit, from the real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict, {'exit_reward': edges}): Bins of the statistics.
    """
    _, _, in_patch, exit_next, _, last_reward = state(dataset)
    exits = in_patch & (exit_next == 1)
    return dict(exit_reward=quantile_edges(last_reward[exits], n_bins=5))


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """P(exit | last reward), pooled over the harvests in the patch and all conditions; the mean reward before an exit;
    the reward per second.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    choices, rewards, in_patch, exit_next, _, last_reward = state(dataset)
    cols = bin_index(last_reward, bins['exit_reward'], closed_last=True)
    counts = grid_counts('exit_last_reward', exit_next, in_patch, np.zeros_like(cols), cols,
                          1, len(bins['exit_reward']) - 1)

    counts['exit_reward'] = ratio(last_reward, in_patch & (exit_next == 1))
    first_input = dataset.n_actions + dataset.n_reward_features
    xs = dataset.xs[:, :, 0].numpy()
    duration = np.where(choices == 0, xs[..., first_input], xs[..., first_input + 1])
    duration[np.isnan(choices)] = np.nan
    counts['reward_rate'] = (np.nansum(rewards, axis=1), np.nansum(duration, axis=1))
    return counts


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Bins of the real data.

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    return [
        Panel('exit_last_reward', 'P(Exit) | Last Reward',
              col_labels=range_labels(bins['exit_reward'], scale=reward_scale(), digits=1),
              xlabel='Last reward (apples; all conditions)', min_count=MIN_COUNT, category='choice'),
        Panel('exit_reward', 'Mean Exit Reward'),
        Panel('reward_rate', 'Reward Rate (reward / s)'),
    ]


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels)


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

CRITERIA = [
    ('reward per second', 'statistic', 'reward_rate'),
    ('mean exit reward', 'statistic', 'exit_reward'),
    ('P(exit)', 'statistic', 'exit_last_reward'),
]

DYNAMICS_LEVELS = {
    'value_reward_chosen': [({'reward[t]': r}, f'harvest, r = {r}') for r in (.2, .5, .8)],
    'value_reward_not_chosen': [({}, 'exit')],
    'value_choice': [({'choice[t]': 1}, 'after a harvest (c = 1)'), ({'choice[t]': 0}, 'after an exit (c = 0)')],
    'leave_threshold': dict(conditions=[
        ({'is_msit': 0, 'is_high': 0}, 'physical low'), ({'is_msit': 0, 'is_high': 1}, 'physical high'),
        ({'is_msit': 1, 'is_high': 0}, 'MSIT low'), ({'is_msit': 1, 'is_high': 1}, 'MSIT high')]),
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

SIMULATED_DATA = SimulatedData()
