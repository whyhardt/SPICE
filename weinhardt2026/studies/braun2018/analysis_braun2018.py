"""braun2018: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

import numpy as np
import pandas as pd

from spice import SpiceDataset
from weinhardt2026.utils.statistics import (
    COVERAGE, MIN_COUNT, Panel, PredictiveChecks, bin_index, grid_counts, integer_edges, integer_labels,
)
from weinhardt2026.utils.study import SimulatedData
from weinhardt2026.utils.task import choices_and_rewards


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

# Action 1 = switch. The inputs of trial t ([difference = other - current, current_decreased, other_increased]) are the
# state shown before the choice of trial t + 1 (timeshift -1), so they condition the decision choices[:, t + 1].
# Repeats = trials in the current task up to t.

def state(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the switch decisions and what the participant knew when taking them. The columns of all arrays are the
    decisions for trial t+1.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        decision (np.ndarray, float, (n_sessions, n_trials - 1)): 1 = switch, 0 = repeat; NaN where padded.
        decided (np.ndarray, bool, (n_sessions, n_trials - 1)): There is a decision, and trial t is not padded.
        difference (np.ndarray, float, (n_sessions, n_trials - 1)): Points of the other minus the current task.
        current_decreased (np.ndarray, float, (n_sessions, n_trials - 1)): 1 where the value of the current task
            decreased.
        other_increased (np.ndarray, float, (n_sessions, n_trials - 1)): 1 where the value of the other task increased.
        repeats (np.ndarray, float, (n_sessions, n_trials - 1)): Trials in the current task up to trial t.
    """
    switches, _ = choices_and_rewards(dataset)
    xs = dataset.xs[:, :, 0].numpy()
    first_input = dataset.n_actions + dataset.n_reward_features
    difference, current_decreased, other_increased = (xs[:, :-1, first_input + i] for i in range(3))
    repeats = np.full_like(switches, np.nan)
    run = np.zeros(switches.shape[0])
    for t in range(switches.shape[1]):
        run = np.where((switches[:, t] == 1) | (t == 0), 1., run + 1.)
        repeats[:, t] = np.where(np.isnan(switches[:, t]), np.nan, run)
    decision = switches[:, 1:]
    decided = ~np.isnan(decision) & ~np.isnan(switches[:, :-1])
    return decision, decided, difference, current_decreased, other_increased, repeats[:, :-1]


def bins(dataset: SpiceDataset) -> dict:
    """Bins of the point difference (the integers that cover COVERAGE of the decisions) and of the repeats, from the
    real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict, 'difference': integers; 'repeats': edges): Bins of the statistics.
    """
    _, decided, difference, _, _, repeats = state(dataset)
    tail = (1 - COVERAGE) / 2
    low, high = np.quantile(difference[decided], [tail, 1 - tail])
    return dict(difference=[int(d) for d in np.arange(np.floor(low), np.ceil(high) + 1)],
                repeats=integer_edges(repeats[decided], n_bins=7))


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """P(switch) by the repeats of the current task, and by the point difference or the last change of the two task
    values.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    decision, decided, difference, current_decreased, other_increased, repeats = state(dataset)
    differences = bins['difference']
    points = np.full(difference.shape, -1)
    for index, value in enumerate(differences):
        points[difference == value] = index
    repeat_bins = bin_index(repeats, bins['repeats'])   # columns of both grids
    n_repeat_bins = len(bins['repeats']) - 1
    counts = grid_counts('switch_points_repeats', decision, decided, points, repeat_bins, len(differences), n_repeat_bins)
    change = (2 * np.nan_to_num(current_decreased, nan=-1) + np.nan_to_num(other_increased, nan=-1)).astype(int)
    change[np.isnan(current_decreased) | np.isnan(other_increased)] = -1
    counts.update(grid_counts('switch_change_repeats', decision, decided, change, repeat_bins,
                               len(CHANGES), n_repeat_bins))
    return counts


# row = 2 * current_decreased + other_increased
CHANGES = ['Current constant,\nother constant', 'Current constant,\nother increase',
                 'Current decrease,\nother constant', 'Current decrease,\nother increase']


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Bins of the real data.

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    return [
        Panel('switch_points_repeats', 'P(Switch) | Point Difference × Repeats',
              row_labels=[f'{d:+d}' for d in bins['difference']], col_labels=integer_labels(bins['repeats']),
              xlabel='Repeats of the current task', ylabel='Point difference (other − current)', min_count=MIN_COUNT,
              category='choice'),
        Panel('switch_change_repeats', 'P(Switch) | Value Change × Repeats',
              row_labels=CHANGES, col_labels=integer_labels(bins['repeats']),
              xlabel='Repeats of the current task', ylabel='Value change', min_count=MIN_COUNT, category='choice'),
    ]


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels)


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

TARGET_POINTS = 500


def participant_data(df: pd.DataFrame) -> pd.DataFrame:
    """Add points_per_second and rt_switch_cost, constant per block and per participant.

    points_per_second: a block ends when the points reach TARGET_POINTS (the reconstructed totals of the gap-free blocks
    are 495-508; participants are assumed correct on every trial), so block points = target. Time = the block's summed
    RTs over all its trials (excluded trials, missing rows, at the block's mean RT), which leaves out the
    response-stimulus interval (200 / 1100 ms by block).

    rt_switch_cost: mean RT on switch minus repeat trials (RTs 200-3000 ms); NaN for a participant who never switches.

    Args:
        df (pd.DataFrame, one row per trial): Data of the study; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    blocks = df.groupby(['subject', 'block'])
    seconds = blocks['rt'].transform('mean') / 1000 * blocks['trial'].transform('max')   # trials are numbered from 1
    df['points_per_second'] = TARGET_POINTS / seconds / blocks['trial'].transform('size')
    rt = df['rt'].where(df['rt'].between(200, 3000))
    switch_cost = rt[df['transcode'] == 1].groupby(df['subject']).mean() - rt[df['transcode'] == 0].groupby(df['subject']).mean()
    df['rt_switch_cost'] = df['subject'].map(switch_cost)
    return df


CRITERIA = [
    ('P(switch)', 'statistic', 'switch_points_repeats'),
    ('RT switch cost', 'column', 'rt_switch_cost'),
    ('points per second', 'column', 'points_per_second'),
]

DYNAMICS_LEVELS = {
    'task_switch': [({'switch': 0}, 'after a repeat (s = 0)'), ({'switch': 1}, 'after a switch (s = 1)')],
    'reward_switch': dict(input='dreward_tasks', range=(-.3, .3), xlabel='Δr = (other − current task value) / 10'),
    'fatigue_switch': dict(input='block', range=(1 / 12, 1.), xlabel='b = block / 12'),
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

SIMULATED_DATA = SimulatedData(inputs=('difference', 'current', 'other'))
