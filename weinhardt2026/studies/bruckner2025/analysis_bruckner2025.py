"""bruckner2025: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset
from weinhardt2026.studies.bruckner2025.benchmarking_bruckner2025 import Z_NEXT
from weinhardt2026.studies.bruckner2025.data_bruckner2025 import ADDITIONAL_INPUTS, POSITION_SCALE
from weinhardt2026.utils.scoring import valid_trials
from weinhardt2026.utils.statistics import (
    MIN_COUNT, Panel, PredictiveChecks, bin_index, broadcast_rows, error_bins, error_labels, grid_counts,
    single_trial_learning_rate,
)
from weinhardt2026.utils.studies import data_path
from weinhardt2026.utils.study import SimulatedData


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

def trial_signals(dataset: SpiceDataset) -> dict:
    """Read the signals of every trial, in pixels.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        signals (dict, {name: (n_sessions, n_trials)}): 'valid': not padded; 'update': a_t = b_{t+1} - b_t (b: bucket);
            'error': prediction error delta_t = x_t - b_t; 'push': y_t = z_{t+1} - b_t, 0 on the first trial of a block
            (as in the models); 'push_condition': the block has pushes.
    """
    xs, ys = dataset.xs[:, :, 0].numpy(), dataset.ys[:, :, 0].numpy()
    ai = 1 + dataset.n_reward_features
    column = {name: ai + index for index, name in enumerate(ADDITIONAL_INPUTS)}
    valid = ~torch.isnan(dataset.xs[:, :, 0, 0]).numpy()
    bucket = xs[..., 0] * POSITION_SCALE
    push = (np.clip(xs[..., column['z_next']], 0., 1.) * POSITION_SCALE - bucket)
    push[:, 0] = 0.
    return dict(
        valid=valid,
        update=ys[..., 0] * POSITION_SCALE - bucket,
        error=xs[..., 1] * POSITION_SCALE - bucket,
        push=np.where(valid, push, 0.),
        push_condition=np.nan_to_num(xs[..., column['push_condition']]) == 1,
    )


def bins(dataset: SpiceDataset) -> dict:
    """Quantile bins of the absolute prediction error, from the real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict, {'error': edges}): Bins of ``error_bins``.
    """
    return error_bins(trial_signals(dataset))


AGE_GROUPS = {1: 'Children', 3: 'Younger adults', 4: 'Older adults'}   # age_group codes (data_bruckner2025.py)


@lru_cache
def age_rows() -> np.ndarray:
    """Age group of every participant.

    Returns:
        rows (np.ndarray, int, (P,)): Index into AGE_GROUPS, participants in order of first appearance, as
            ``csv_to_dataset`` numbers them.
    """
    df = pd.read_csv(data_path('bruckner2025'), usecols=['participant', 'age_group'])
    age = df.groupby('participant', sort=False)['age_group'].first()
    return np.array([list(AGE_GROUPS).index(code) for code in age.to_numpy()])


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Statistics per age group (rows) and bin of |delta_t| (columns).

    learning_rate_<condition>: a_t / delta_t (|delta_t| >= 1 px). move: P(|a_t| >= half a pixel) without push (1 -
    perseveration). anchoring: the push condition's slope of a_t on the push y_t, sum(a y) / sum(y^2). The push is drawn
    independently of the prediction error, so the slope is the anchoring bias, the benchmark's d.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    signals = trial_signals(dataset)
    valid, update, error, push_condition = signals['valid'], signals['update'], signals['error'], signals['push_condition']
    participants = dataset.xs[:, :, 0, -1].nan_to_num(-1).max(dim=1).values.long().numpy()
    rows = broadcast_rows(age_rows()[participants], valid.shape)
    cols = bin_index(np.abs(error), bins['error'], closed_last=True)
    n_rows, n_cols = len(AGE_GROUPS), len(bins['error']) - 1

    learning_rate = single_trial_learning_rate(update, error, valid & (np.abs(error) >= 1.))
    counts = grid_counts('learning_rate_no_push', learning_rate, valid & ~push_condition, rows, cols, n_rows, n_cols)
    counts.update(grid_counts('learning_rate_push', learning_rate, valid & push_condition, rows, cols, n_rows, n_cols))
    moved = np.where(valid, (np.abs(update) >= 0.5).astype(float), np.nan)
    counts.update(grid_counts('move', moved, valid & ~push_condition, rows, cols, n_rows, n_cols))

    push_trials = valid & push_condition
    push = signals['push'] / 300.
    product = np.nan_to_num(update / 300.) * push
    for row in range(n_rows):
        for col in range(n_cols):
            cell = push_trials & (rows == row) & (cols == col)
            counts[f'anchoring[{row},{col}]'] = (np.where(cell, product, 0.).sum(axis=1),
                                                 np.where(cell, push ** 2, 0.).sum(axis=1))
    return counts


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Bins of the real data.

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    labels = error_labels(bins['error'], ' px')
    ages = list(AGE_GROUPS.values())
    grid = dict(row_labels=ages, col_labels=labels, xlabel='|Prediction error| (outcome − response)', ylabel='Age group')
    return [
        Panel('learning_rate_no_push', 'Learning Rate | Age × |Prediction Error|, No Push', min_count=MIN_COUNT,
              category='learning', **grid),
        Panel('learning_rate_push', 'Learning Rate | Age × |Prediction Error|, Push', min_count=MIN_COUNT,
              category='learning', **grid),
        Panel('anchoring', 'Anchoring (Slope of Update on Push) | Age × |Prediction Error|', min_count=0,
              category='learning', **grid),
        Panel('move', 'P(Move) | Age × |Prediction Error|, No Push', min_count=MIN_COUNT, category='choice', **grid),
    ]


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels)


# -------------------------------------------------------------------------------------------
# PREDICTION IN THE TASK'S UNITS (analysis/evaluation/run_task_unit_evaluation.py)
# -------------------------------------------------------------------------------------------

def bucket_error(outputs: torch.Tensor, dataset: SpiceDataset) -> float:
    """Mean absolute error of the predicted next bucket position. The bucket stays if P(perseveration) > .5, else it
    moves by the predicted update.

    Args:
        outputs (torch.Tensor, float, (n_sessions, n_trials, 1, 3)): [b_t + a_hat, epsilon, lambda], normalized.
        dataset (SpiceDataset, ys: (n_sessions, n_trials, 1, 2)): Data with the targets [b_{t+1}, b_t].

    Returns:
        error (float, scalar): Mean absolute error in pixels over the valid trials.
    """
    outputs, targets = outputs[:, :, 0], dataset.ys[:, :, 0]
    predicted = torch.where(outputs[..., 2] > .5, targets[..., 1], outputs[..., 0])
    return ((predicted - targets[..., 0]).abs() * POSITION_SCALE)[valid_trials(dataset)].mean().item()


TASK_UNITS = (bucket_error, 'Held-out error of the predicted bucket position (px) ↓')


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

def participant_data(df: pd.DataFrame) -> pd.DataFrame:
    """Add trial_reward: the coin value r_t if the bag was caught, else 0.

    Args:
        df (pd.DataFrame, one row per trial): Data of the study; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    df['trial_reward'] = df['r_t'] * df['catch']
    return df


CRITERIA = [
    # age groups: 1 children (7-11 y), 3 younger adults (20-28 y), 4 older adults (61-76 y)
    ('children vs younger', 'group', ('age_group', 1, 3)),
    ('older vs younger', 'group', ('age_group', 4, 3)),
    ('older vs children', 'group', ('age_group', 4, 1)),
    ('reward per trial', 'column', 'trial_reward'),
    ('learning rate, no push', 'statistic', 'learning_rate_no_push'),
    ('learning rate, push', 'statistic', 'learning_rate_push'),
    ('anchoring', 'statistic', 'anchoring'),
    ('P(move)', 'statistic', 'move'),
]

DYNAMICS_LEVELS = {
    # δ = |PE| / 0.5 (clipped to 1), c caught, helicopter hidden (v = 0)
    'learning_rate': [({'|prediction_error|': .05, 'caught': 1}, 'caught (δ = .05)'),
                      ({'|prediction_error|': .3}, 'missed, δ = .3'),
                      ({'|prediction_error|': .8}, 'missed, δ = .8')],
    'anchoring': dict(input='push', range=(-1., 1.), xlabel='p = push of the bucket / 0.3',
                      series=[({}, 'helicopter hidden'), ({'helicopter_outcome_distance': .5}, 'visible, O = .5')]),
    'perseveration': dict(input='|predicted_update|', range=(0., 1.), xlabel='u = |predicted update| / 0.1'),
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

def simulated_columns(actions: np.ndarray, features: np.ndarray) -> dict[str, np.ndarray]:
    """Turn simulated behaviour into the columns of the CSV: the bucket position b_t and the next trial's start position
    z_t (``prepare_dataframe``: z_next = z_t of the next row).

    Args:
        actions (np.ndarray, float, (n_sessions, n_trials, 1)): Simulated bucket positions, normalized.
        features (np.ndarray, float, (n_sessions, n_trials, F)): Input features of the simulated sessions.

    Returns:
        columns (dict[str, np.ndarray], (n_sessions, n_trials) per column): 'b_t' and 'z_t' in pixels; z_t is NaN on the
            first trial.
    """
    z_t = np.full(features.shape[:2], np.nan)
    z_t[:, 1:] = features[:, :-1, Z_NEXT]
    return {'b_t': actions[..., 0] * POSITION_SCALE, 'z_t': z_t * POSITION_SCALE}


SIMULATED_DATA = SimulatedData(action_column='b_t', columns=simulated_columns)
