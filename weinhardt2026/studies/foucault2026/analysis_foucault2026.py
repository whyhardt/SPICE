"""foucault2026: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset
from weinhardt2026.studies.foucault2026.data_foucault2026 import AI
from weinhardt2026.utils.circular_response import sincos_to_degrees, wrap_degrees
from weinhardt2026.utils.scoring import valid_trials
from weinhardt2026.utils.statistics import (
    Panel, PredictiveChecks, circular_counts, circular_panels, error_bins,
)
from weinhardt2026.utils.study import SimulatedData


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

def trial_signals(dataset: SpiceDataset) -> dict:
    """Read the signals of every trial, in degrees.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        signals (dict, {name: (n_sessions, n_trials)}): 'valid': not padded; 'update': u_t = wrap(s_{t+1} - s_t) (s:
            paddle); 'error': observed error d_t = wrap(x_t - s_t).
    """
    xs, ys = dataset.xs[:, :, 0], dataset.ys[:, :, 0]
    response = sincos_to_degrees(xs[..., 0:2])
    return dict(
        valid=~torch.isnan(dataset.xs[:, :, 0, 0]).numpy(),
        update=wrap_degrees(sincos_to_degrees(ys[..., 0:2]) - response).numpy(),
        error=wrap_degrees(sincos_to_degrees(xs[..., 2:4]) - response).numpy(),
    )


def bins(dataset: SpiceDataset) -> dict:
    """Quantile bins of the absolute prediction error, from the real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict, {'error': edges}): Bins of ``error_bins``.
    """
    return error_bins(trial_signals(dataset))


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Statistics of the paddle updates (``circular_counts``) per beam s.d. (rows: 10 and 30 degrees).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real or simulated data.
        bins (dict): Bins of the real data.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    rows = np.where(dataset.xs[:, :, 0, AI['hsd']].numpy() > 20, 1, 0)
    return circular_counts(trial_signals(dataset), bins, rows, 2)


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Bins of the real data.

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    return circular_panels(bins, ['10°', '30°'], 'Beam s.d.')


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels)


# -------------------------------------------------------------------------------------------
# PREDICTION IN THE TASK'S UNITS (analysis/evaluation/run_task_unit_evaluation.py)
# -------------------------------------------------------------------------------------------

def paddle_error(outputs: torch.Tensor, dataset: SpiceDataset) -> float:
    """Mean absolute circular error of the predicted next paddle position. The paddle moves to the predicted target if
    P(move) > .5, else it stays.

    Args:
        outputs (torch.Tensor, float, (n_sessions, n_trials, 1, 4)): Sine and cosine of the target, P(move),
            concentration of the moves.
        dataset (SpiceDataset, ys: (n_sessions, n_trials, 1, 5)): Data with the targets of ``prepare_dataset``.

    Returns:
        error (float, scalar): Mean absolute error in degrees over the valid trials.
    """
    outputs, targets = outputs[:, :, 0], dataset.ys[:, :, 0]
    current, next_response = sincos_to_degrees(targets[..., 2:4]), sincos_to_degrees(targets[..., 0:2])
    predicted = torch.where(outputs[..., 2] > .5, sincos_to_degrees(outputs[..., 0:2]), current)
    return wrap_degrees(predicted - next_response).abs()[valid_trials(dataset)].mean().item()


TASK_UNITS = (paddle_error, 'Held-out error of the predicted paddle position (°) ↓')


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

def participant_data(df: pd.DataFrame) -> pd.DataFrame:
    """Add trial_points: +10 for a beam caught by the narrow paddle, +5 by the wide one, -10 for a miss (caught: the
    beam within half the paddle's width).

    Args:
        df (pd.DataFrame, one row per trial): Data of the study; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    distance = ((df['obs'] - df['betloc'] + 180) % 360 - 180).abs()
    caught = distance <= df['betwid'] / 2
    df['trial_points'] = np.where(caught, np.where(df['betwid'] < 90, 10., 5.), -10.)
    return df


CRITERIA = [
    ('points per trial', 'column', 'trial_points'),
    ('learning rate', 'statistic', 'learning_rate'),
    ('P(move)', 'statistic', 'move'),
]

DYNAMICS_LEVELS = {
    'learning_rate': [({'|prediction_error|': .05, 'caught': 1}, 'caught (δ = .05, 9°)'),
                      ({'|prediction_error|': .3}, 'missed, δ = .3 (54°)'),
                      ({'|prediction_error|': .7}, 'missed, δ = .7 (126°)')],
    'move_probability': dict(input='|observed_error|', range=(0., 1.), xlabel='e = |beam − paddle| / 180°',
                             series=[({}, 'belief at paddle (d = 0)'), ({'|belief_paddle_distance|': .2}, 'd = .2 (36°)'),
                                     ({'|belief_paddle_distance|': .4}, 'd = .4 (72°)'),
                                     ({'|belief_paddle_distance|': .6}, 'd = .6 (108°)')]),
}


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

def simulated_columns(actions: np.ndarray, features: np.ndarray) -> dict[str, np.ndarray]:
    """Turn simulated behaviour into the columns of the CSV: the paddle location. The width is not simulated.

    Args:
        actions (np.ndarray, float, (n_sessions, n_trials, 2)): Sine and cosine of the simulated paddle.
        features (np.ndarray, float, (n_sessions, n_trials, F)): Not used.

    Returns:
        columns (dict[str, np.ndarray], (n_sessions, n_trials) per column): 'betloc' in degrees, [0, 360).
    """
    return {'betloc': np.degrees(np.arctan2(actions[..., 0], actions[..., 1])) % 360}


SIMULATED_DATA = SimulatedData(action_column='betloc', columns=simulated_columns)
