"""weber2024: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset
from weinhardt2026.studies.weber2024.config_weber2024 import log_likelihood
from weinhardt2026.studies.weber2024.data_weber2024 import AI, FRAMES_PER_BIN, FRAMES_PER_SECOND, N_ACTIONS, STAY
from weinhardt2026.utils.circular_response import wrap_degrees
from weinhardt2026.utils.scoring import scored_dataset
from weinhardt2026.utils.statistics import (
    MIN_COUNT, Panel, PredictiveChecks, bin_index, circular_counts, circular_panels, error_bins, error_labels,
    grid_counts,
)


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

def trial_signals(dataset: SpiceDataset) -> dict:
    """Read the signals of every beam at its onset (the first frame), in degrees.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Data.

    Returns:
        signals (dict, {name: (n_sessions, n_beams)}): 'valid': the beam is not padded and has a next one; 'update': u_t
            = wrap(s_{t+1} - s_t), the shield s at this and at the next onset; 'error': observed error d_t = wrap(x_t -
            s_t).
    """
    onset = dataset.xs[:, :, 0]
    shield, laser = onset[..., AI['shield']], onset[..., AI['laser']]
    shield_next = torch.cat((shield[:, 1:], torch.full_like(shield[:, :1], float('nan'))), dim=1)
    valid = ~torch.isnan(onset[..., 0]) & ~torch.isnan(shield_next)
    return dict(valid=valid.numpy(), update=wrap_degrees(shield_next - shield).numpy(),
                error=wrap_degrees(laser - shield).numpy())


def beam_response(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray]:
    """Duration of every beam and time until the first move.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Data.

    Returns:
        duration (tuple[np.ndarray, np.ndarray], float, (n_sessions, n_beams)): Seconds until the next onset, cut at
            MAX_FRAMES frames; NaN where padded.
        response (tuple[np.ndarray, np.ndarray], float, (n_sessions, n_beams)): Seconds from the onset to the first step
            whose move is not 'stay'; NaN if the shield does not move during the beam.
    """
    steps_per_second = FRAMES_PER_SECOND / FRAMES_PER_BIN
    xs = dataset.xs.numpy()
    frames = ~np.isnan(xs[..., 0])                                          # (S, T, W)
    moved = frames & (xs[..., :N_ACTIONS].argmax(axis=-1) != STAY)
    moved[..., 0] = False                                                   # the move into the onset frame
    n_frames = frames.sum(axis=-1).astype(float)
    duration = np.where(n_frames > 0, n_frames / steps_per_second, np.nan)
    response = np.where(moved.any(axis=-1), moved.argmax(axis=-1) / steps_per_second, np.nan)
    return duration, response


def bins(dataset: SpiceDataset) -> dict:
    """Quantile bins of the absolute prediction error, from the real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Real data.

    Returns:
        bins (dict, {'error': edges}): Bins of ``error_bins``.
    """
    return error_bins(trial_signals(dataset))


def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Statistics of the shield updates (``circular_counts``) and the mean response time of the beams with a move, per
    condition (rows: volatility x stochasticity, i.e. change-point rate 1/30 or 1/11 per beam, beam s.d. 10 or 20
    degrees) and observed error |d_t| at the onset (what the participant sees when deciding to move).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Real or simulated data.
        bins (dict): Bins of ``bins``.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic (or cell of a
            panel).
    """
    xs = dataset.xs[:, :, 0].nan_to_num(0.).numpy()
    rows = (2 * xs[..., AI['volatility']] + xs[..., AI['stochasticity']]).astype(int)
    signals = trial_signals(dataset)
    counts = circular_counts(signals, bins, rows, 4)
    duration, response = beam_response(dataset)
    cols = bin_index(np.abs(signals['error']), bins['error'], closed_last=True)
    counts.update(grid_counts('response_time', response, signals['valid'] & ~np.isnan(duration), rows, cols, 4,
                               len(bins['error']) - 1))
    return counts


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Bins of the real data.

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    rows = ['Stable, s.d. 10°', 'Stable, s.d. 20°', 'Volatile, s.d. 10°', 'Volatile, s.d. 20°']
    return circular_panels(bins, rows, 'Condition') + [
        Panel('response_time', 'Response Time (s) | Condition × |Prediction Error|', row_labels=rows,
              col_labels=error_labels(bins['error'], '°'), xlabel='|Prediction error| at the beam onset (beam − shield)',
              ylabel='Condition', category='choice', min_count=MIN_COUNT),
    ]


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels)


# -------------------------------------------------------------------------------------------
# PREDICTION IN THE TASK'S UNITS (analysis/evaluation/run_task_unit_evaluation.py)
# -------------------------------------------------------------------------------------------

def step_likelihood(outputs: torch.Tensor, dataset: SpiceDataset) -> float:
    """Choice likelihood per 100 ms step (the model's time step of 2 frames): exp(mean log likelihood per scored step)
    of the next move.

    Args:
        outputs (torch.Tensor, float, (n_sessions, n_beams, W, 3)): Logits of the moves [-1, stay, +1].
        dataset (SpiceDataset, ys: (n_sessions, n_beams, W, 3)): Data.

    Returns:
        likelihood (float, scalar): Likelihood per step.
    """
    return float(np.exp(log_likelihood(outputs, scored_dataset('weber2024', dataset).ys).nanmean().item()))


TASK_UNITS = (step_likelihood, 'Held-out choice likelihood per 100 ms step ↑')


# -------------------------------------------------------------------------------------------
# MECHANISM TREE (analysis/discovery/run_mechanism_tree.py)
# -------------------------------------------------------------------------------------------

def participant_data(df: pd.DataFrame) -> pd.DataFrame:
    """Add catch_rate: the participant's fraction of beams caught. The data have one row per frame, so it is computed on
    the onset frames.

    Args:
        df (pd.DataFrame, one row per frame): Data of the study; changed in place.

    Returns:
        df (pd.DataFrame, one row per frame): The data with the new column.
    """
    onsets = df['frame'] == 0
    df['catch_rate'] = df['participant'].map(df.loc[onsets, 'laser_caught'].groupby(df.loc[onsets, 'participant']).mean())
    return df


CRITERIA = [
    ('catch rate', 'column', 'catch_rate'),
    ('learning rate', 'statistic', 'learning_rate'),
    ('P(move)', 'statistic', 'move'),
    ('response time (s)', 'statistic', 'response_time'),
]

DYNAMICS_LEVELS = {
    # δ = |PE| / 180°, c caught; low volatility and noise
    'learning_rate': [({'|prediction_error|': .05, 'caught': 1}, 'caught (δ = .05, 9°)'),
                      ({'|prediction_error|': .2}, 'missed, δ = .2 (36°)'),
                      ({'|prediction_error|': .6}, 'missed, δ = .6 (108°)')],
    # move value of a direction: d = distance from the shield to the belief seen from that direction / 180°
    # (20° = .11, outside the 10° catch zone, near the median |error|), m moving that way, o the other way,
    # τ = frames moving that way / 20
    'move': [({'distance': 20 / 180}, 'at rest, belief 20° ahead'),
             ({'distance': 20 / 180, 'move_continue': 1, 'move_duration': .5}, 'moving toward it for 10 frames'),
             ({'distance': -20 / 180, 'move_other': 1}, 'moving away, belief 20° behind')],
}
