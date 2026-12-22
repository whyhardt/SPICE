"""ganesh2024a: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

from functools import lru_cache

import numpy as np

from spice import SpiceDataset
from weinhardt2026.studies.ganesh2024a.benchmarking_ganesh2024a import payout_schedule
from weinhardt2026.utils.statistics import (
    BANDIT_CRITERIA, BANDIT_SCALARS, MIN_COUNT, Panel, PredictiveChecks, bandit_counts, bandit_scalar_panels,
    bandit_signals, bin_index, broadcast_rows, learning_curve_panel, ratio,
)
from weinhardt2026.utils.study import SimulatedData
from weinhardt2026.utils.task import choices_and_rewards


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

@lru_cache
def payouts_of_every_arm() -> np.ndarray:
    """Read the outcomes once and keep them.

    Returns:
        payouts (np.ndarray, float, (n_sessions, n_trials, 2)): Outcomes of ``payout_schedule``, aligned with the
            dataset.
    """
    return payout_schedule().numpy()


def contrast_difference(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray]:
    """Read the contrast difference of every trial.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        abs_contrast (tuple[np.ndarray, np.ndarray], float, (n_sessions, n_trials)): Absolute contrast difference; NaN
            where padded.
        left_is_high (tuple[np.ndarray, np.ndarray], bool, (n_sessions, n_trials)): The left side has the higher
            contrast.
    """
    choices, _ = choices_and_rewards(dataset)
    contrast = dataset.xs[:, :, 0, 2 * dataset.n_actions].numpy()
    return np.where(np.isnan(choices), np.nan, np.abs(contrast)), contrast > 0


def bins(dataset: SpiceDataset) -> dict:
    """Bins of the task's two conditions: low and high absolute contrast difference.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict, {'contrast': 3 edges}): Bins of the statistics.
    """
    abs_contrast, _ = contrast_difference(dataset)
    abs_contrast = abs_contrast[~np.isnan(abs_contrast)]
    # the task's two conditions: low |contrast difference| (uniform in 0-0.1) and high (0.3-0.45)
    return dict(contrast=[0., 0.2, float(abs_contrast.max())])


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Bandit statistics, with the side that the block's contingency favors as the best arm (higher- or lower-contrast
    side, read from the replayed outcomes, so the same for real and simulated behavior).

    They are also given per absolute contrast difference of trial t (contrast_scalars) and per contingency
    (contingency_scalars; 100/0: the block's share of rewarded high-contrast trials beyond 0.5 +- 0.3), one column per
    statistic; switch_lose and stay_win by the feedback trial t.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    choices, _ = choices_and_rewards(dataset)
    valid = ~np.isnan(choices)
    abs_contrast, left_is_high = contrast_difference(dataset)
    schedule = payouts_of_every_arm()[:, :choices.shape[1]]
    reward_high = np.where(left_is_high, schedule[..., 0], schedule[..., 1])
    share_high = ratio(reward_high, valid)[0] / np.maximum(valid.sum(axis=1), 1)
    best = ((choices == 0) == left_is_high) == (share_high > 0.5)[:, None]
    best = np.where(valid, best.astype(float), np.nan)

    counts = bandit_counts(dataset, best)
    contrast = bin_index(abs_contrast, bins['contrast'], closed_last=True)
    contingency = broadcast_rows((np.abs(share_high - 0.5) > 0.3).astype(int), valid.shape)
    for col, (values, mask) in enumerate(bandit_signals(dataset, best).values()):
        for row in range(len(bins['contrast']) - 1):
            counts[f'contrast_scalars[{row},{col}]'] = ratio(values, mask & (contrast == row))
        for row in range(len(CONTINGENCIES)):
            counts[f'contingency_scalars[{row},{col}]'] = ratio(values, mask & (contingency == row))
    return counts


CONTINGENCIES = ['70/30', '100/0']


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Bins of the real data.

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    edges = bins['contrast']
    statistics = list(BANDIT_SCALARS.values())
    by_statistic = [
        Panel('contrast_scalars', 'Summary Statistics | |Contrast Difference|', col_labels=statistics,
              row_labels=['low (0–0.1)', f'high (0.3–{edges[2]:.2f})'],
              ylabel='|Contrast difference| (P(Switch | Lose), P(Stay | Win): of the feedback trial)',
              min_count=MIN_COUNT),
        Panel('contingency_scalars', 'Summary Statistics | Contingency', col_labels=statistics,
              row_labels=CONTINGENCIES, ylabel='Contingency (favoured / other item)', min_count=MIN_COUNT),
    ]
    return bandit_scalar_panels() + by_statistic + [learning_curve_panel()]


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels)


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

CRITERIA = BANDIT_CRITERIA

DYNAMICS_LEVELS = {
    'perception_certainty': dict(input='contr_diff[t]', range=(0., .45), xlabel='|Δ| = |contrast difference|'),
    # the value modules get the uncertainty u = 1 - κ
    'value_reward_chosen': [({'reward[t]': 1, 'uncertainty[t]': 0}, 'reward, certain (κ = 1)'),
                            ({'reward[t]': 1, 'uncertainty[t]': .5}, 'reward, uncertain (κ = .5)'),
                            ({'reward[t]': 0, 'uncertainty[t]': 0}, 'no reward, certain (κ = 1)')],
    'value_reward_not_chosen': [({'uncertainty[t]': 0}, 'certain (κ = 1)'), ({'uncertainty[t]': .5}, 'uncertain (κ = .5)')],
    'value_choice': [({'choice[t]': 1, 'uncertainty[t]': 0, 'uncertainty_next[t+1]': 0}, 'chosen, certain'),
                     ({'choice[t]': 1, 'uncertainty[t]': .5, 'uncertainty_next[t+1]': .5}, 'chosen, uncertain (κ = .5)'),
                     ({'choice[t]': 0, 'uncertainty[t]': 0, 'uncertainty_next[t+1]': 0}, 'not chosen, certain')],
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

SIMULATED_DATA = SimulatedData()
