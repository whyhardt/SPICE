"""weber2024: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset
from spice.utils.plotting import EMPTY_COLOR, save_figure
from weinhardt2026.studies.weber2024.benchmarking_weber2024 import generate_behavior
from weinhardt2026.studies.weber2024.config_weber2024 import log_likelihood
from weinhardt2026.studies.weber2024.data_weber2024 import AI, FRAMES_PER_BIN, FRAMES_PER_SECOND, N_ACTIONS, STAY
from weinhardt2026.utils.figures import HIGHLIGHT_COLOR, MODEL_COLORS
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


# rollout figure (PredictiveChecks.rollout): every model simulates the first HISTOGRAM_BEAMS beams of every session once
# (torch seed 0); the trajectories of session ROLLOUT_SESSION's first ROLLOUT_BEAMS beams and the histograms of all
ROLLOUT_SESSION = 0         # participant 0, block 0: volatile
ROLLOUT_BEAMS = 30
HISTOGRAM_BEAMS = 100
REAL_COLOR = 'black'
SECONDS_PER_STEP = FRAMES_PER_BIN / FRAMES_PER_SECOND


def first_beams(dataset: SpiceDataset, n_beams: int) -> SpiceDataset:
    """The first beams of every session.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Data.
        n_beams (int): Number of beams to keep.

    Returns:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): The data of these beams.
    """
    return SpiceDataset(dataset.xs[:, :n_beams].clone(), dataset.ys[:, :n_beams].clone(), n_reward_features=0)


def session_steps(xs: torch.Tensor) -> dict:
    """The valid steps of one session in order.

    Args:
        xs (torch.Tensor, float, (n_beams, W, F)): Inputs of the session.

    Returns:
        steps (dict, {name: (n_steps,)}): 'frame' (frames since the first step), 'beam', 'onset' (the beam's first
            step), 'shield', 'laser' and 'ideal_location' (degrees).
    """
    xs = xs.numpy()
    valid = ~np.isnan(xs[..., 0])
    beam = np.broadcast_to(np.arange(xs.shape[0])[:, None], valid.shape)[valid]
    return dict(frame=np.arange(valid.sum()) * FRAMES_PER_BIN, beam=beam, onset=xs[..., AI['frame']][valid] == 0,
                shield=xs[..., AI['shield']][valid], laser=xs[..., AI['laser']][valid],
                ideal_location=xs[..., AI['ideal_location']][valid])


@torch.no_grad()
def spice_beliefs(model, xs: torch.Tensor) -> np.ndarray:
    """SPICE's belief mu_t+1 (the aim of beam t's frames) along a session, beam by beam.

    Args:
        model (EnsembleMember): SPICE ensemble member, in the mode of its Fit.
        xs (torch.Tensor, float, (n_beams, W, F)): Inputs of the session (the model's own simulated trajectory).

    Returns:
        beliefs (np.ndarray, float, (n_beams,)): Belief after every beam's onset, degrees.
    """
    xs = xs[None].to(model.device)
    beliefs, state = [], None
    for beam in range(xs.shape[1]):
        _, state = model(xs[:, beam:beam + 1], state)
        beliefs.append(float(state['belief'][-1, model.member, 0, 0]))
    return np.array(beliefs)


def move_durations(dataset: SpiceDataset) -> np.ndarray:
    """Duration of every key press: the run of steps that move the shield in one direction without a break, over a
    session's valid steps in order (beams cut at MAX_FRAMES frames join their neighbours).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Data.

    Returns:
        durations (np.ndarray, float, (n_presses,)): Seconds per press.
    """
    xs = dataset.xs.numpy()
    durations = []
    for session in xs:
        session_actions = session[..., :N_ACTIONS][~np.isnan(session[..., 0])]
        moves = session_actions.argmax(axis=-1) - STAY
        change = np.flatnonzero(np.diff(moves) != 0) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(moves)]))
        pressed = moves[starts] != 0
        durations.append((ends - starts)[pressed] * SECONDS_PER_STEP)
    return np.concatenate(durations)


def response_times(dataset: SpiceDataset) -> np.ndarray:
    """Response time of every beam with a move (``beam_response``).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Data.

    Returns:
        response_times (np.ndarray, float, (n_beams_with_move,)): Seconds from the onset to the first move.
    """
    response = beam_response(dataset)[1]
    return response[~np.isnan(response)]


def unwrapped(values: np.ndarray, reference: np.ndarray, reference_unwrapped: np.ndarray) -> np.ndarray:
    """Place circular values next to an unwrapped reference: reference_unwrapped + wrap(values - reference).

    Args:
        values (np.ndarray, float, (n_steps,)): Angles (degrees).
        reference (np.ndarray, float, (n_steps,)): Reference angles (degrees).
        reference_unwrapped (np.ndarray, float, (n_steps,)): The reference without jumps of 360 degrees.

    Returns:
        values (np.ndarray, float, (n_steps,)): Angles on the reference's turn of the circle.
    """
    return reference_unwrapped + wrap_degrees(torch.from_numpy(values - reference)).numpy()


def rollout_traces(fits: list, real: SpiceDataset, simulations: dict) -> pd.DataFrame:
    """Trajectories of session ROLLOUT_SESSION's first ROLLOUT_BEAMS beams, real and simulated.

    Args:
        fits (list[Fit], one entry per model): Models.
        real (SpiceDataset, xs: (n_sessions, HISTOGRAM_BEAMS, W, F)): Real data.
        simulations (dict, {model: SpiceDataset as `real`}): One simulated run per model.

    Returns:
        traces (pd.DataFrame, one row per model and step): Columns model, seed, frame, beam, onset, real_shield, shield,
            belief (NaN: the model has none) and laser, in degrees; model 'Real' has the participant's shield.
    """
    real_steps = session_steps(real.xs[ROLLOUT_SESSION, :ROLLOUT_BEAMS])
    frames = [pd.DataFrame(dict(model='Real', seed=0, frame=real_steps['frame'], beam=real_steps['beam'],
                                onset=real_steps['onset'], real_shield=real_steps['shield'],
                                shield=real_steps['shield'], belief=np.nan, laser=real_steps['laser']))]
    for fit in fits:
        xs = simulations[fit.name].xs[ROLLOUT_SESSION, :ROLLOUT_BEAMS]
        steps = session_steps(xs)
        if fit.name == 'Benchmark':
            belief = steps['ideal_location']
        elif fit.use_sindy is not None:     # SPICE
            belief = spice_beliefs(fit.model, xs)[steps['beam']]
        else:
            belief = np.full(len(steps['beam']), np.nan)
        frames.append(pd.DataFrame(dict(model=fit.name, seed=fit.seed, frame=steps['frame'], beam=steps['beam'],
                                        onset=steps['onset'], real_shield=real_steps['shield'],
                                        shield=steps['shield'], belief=belief, laser=steps['laser'])))
    return pd.concat(frames, ignore_index=True)


def histograms(datasets: dict) -> pd.DataFrame:
    """Densities of the response times and the move durations, on edges at the steps' midpoints.

    Args:
        datasets (dict, {model: SpiceDataset}): Real data ('Real') and one simulated run per model.

    Returns:
        histograms (pd.DataFrame, one row per model, measure and bin): Columns model, measure, bin_low, bin_high,
            density and n (values of the model and measure).
    """
    measures = {'response_time': response_times, 'move_duration': move_durations}
    rows = []
    for measure, values_of in measures.items():
        values = {model: values_of(dataset) for model, dataset in datasets.items()}
        largest = np.quantile(values['Real'], .99)
        edges = (np.arange(int(np.ceil(largest / SECONDS_PER_STEP)) + 2) - .5) * SECONDS_PER_STEP
        for model, model_values in values.items():
            density = np.histogram(model_values, bins=edges)[0] / max(len(model_values), 1) / SECONDS_PER_STEP
            for low, high, value in zip(edges[:-1], edges[1:], density):
                rows.append(dict(model=model, measure=measure, bin_low=low, bin_high=high, density=value,
                                 n=len(model_values)))
    return pd.DataFrame(rows)


def draw_rollout(traces: pd.DataFrame, densities: pd.DataFrame, path: str, annotated: bool):
    """Draw one row of trajectories per model and the two histograms below.

    Args:
        traces (pd.DataFrame): Table of ``rollout_traces``.
        densities (pd.DataFrame): Table of ``histograms``.
        path (str): Path of the figure without extension.
        annotated (bool): Write titles, labels, legend and caption.
    """
    models = [model for model in traces['model'].unique() if model != 'Real']
    real = traces[traces['model'] == 'Real']
    reference = real['shield'].to_numpy()
    reference_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(reference)))
    onsets = real['onset'].to_numpy()

    fig = plt.figure(figsize=(12, 1.7 * len(models) + 2.6), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.7 * len(models), 2.4])
    axes = top.subplots(len(models), 1, sharex=True, sharey=True, squeeze=False)[:, 0]
    for ax, model in zip(axes, models):
        trace = traces[traces['model'] == model]
        frame = trace['frame'].to_numpy()     # the simulated beams have the real steps: aligned with `reference`
        ax.plot(real['frame'], reference_unwrapped, color=REAL_COLOR, linewidth=1.3, label='Real shield', zorder=2)
        ax.plot(frame, unwrapped(trace['shield'].to_numpy(), reference, reference_unwrapped),
                color=MODEL_COLORS[model], linewidth=1.3, label='Shield', zorder=3)
        if trace['belief'].notna().any():
            ax.plot(frame, unwrapped(trace['belief'].to_numpy(), reference, reference_unwrapped),
                    color=MODEL_COLORS[model], linewidth=1.1, linestyle='--', label='Belief', zorder=3)
        ax.scatter(real['frame'][onsets], unwrapped(real['laser'].to_numpy(), reference, reference_unwrapped)[onsets],
                   s=36, color=HIGHLIGHT_COLOR, edgecolor=REAL_COLOR, linewidth=0.6, label='Laser beam', zorder=4)
        ax.grid(axis='y', color='#e6e6e6', linewidth=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7)
        if annotated:
            seed = int(trace['seed'].iloc[0])
            ax.set_title(f'{model} (seed {seed})', fontsize=8, loc='left')
            ax.set_ylabel('Position (°)', fontsize=7.5)
            ax.legend(fontsize=6.5, loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False)
    if annotated:
        axes[-1].set_xlabel('Frame (20 per second; beams cut at 60 frames)', fontsize=8)

    hist_axes = bottom.subplots(1, 2)
    titles = {'response_time': 'Response time (s): onset to first move',
              'move_duration': 'Move duration (s): one key press'}
    for ax, (measure, title) in zip(hist_axes, titles.items()):
        measure_densities = densities[densities['measure'] == measure]
        for model in ['Real'] + models:
            rows = measure_densities[measure_densities['model'] == model]
            edges = np.append(rows['bin_low'].to_numpy(), rows['bin_high'].iloc[-1])
            if model == 'Real':
                ax.stairs(rows['density'], edges, fill=True, color=EMPTY_COLOR, zorder=1)
                ax.stairs(rows['density'], edges, color=REAL_COLOR, linewidth=1.2, label='Real', zorder=3)
            else:
                ax.stairs(rows['density'], edges, color=MODEL_COLORS[model], linewidth=1.2, label=model, zorder=2)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7)
        if annotated:
            n_real = int(measure_densities.loc[measure_densities['model'] == 'Real', 'n'].iloc[0])
            ax.set_title(f'{title}, n = {n_real} real', fontsize=8)
            ax.set_ylabel('Density (1/s)', fontsize=7.5)
            ax.set_xlabel('Seconds', fontsize=7.5)
    if annotated:
        hist_axes[-1].legend(fontsize=6.5, frameon=False)
        fig.suptitle(f'weber2024: simulated rollouts (session {ROLLOUT_SESSION}, beams 1-{ROLLOUT_BEAMS}; '
                     f'histograms: first {HISTOGRAM_BEAMS} beams of every session)', fontsize=10)
        fig.text(0.5, 0.0, 'Each model plays the real beams with its own moves from the real first shield (one run, '
                 'torch seed 0); seeds: the median held-out score, unless chosen. Belief: SPICE mu_t+1, Benchmark the '
                 'normative learner\'s ideal location (the aim of the beam\'s frames); the GRU has none. Angles are '
                 'unwrapped around the real shield.', ha='center', va='top', fontsize=6.5, color='#555555', wrap=True)
    save_figure(fig, path + ('' if annotated else '_clean'))


def rollout(fits: list, dataset: SpiceDataset, output_dir: str, name: str):
    """Simulate every model once and draw its trajectories and histograms (``draw_rollout``); write the tables
    <name>.csv (``rollout_traces``) and <name>_histograms.csv (``histograms``).

    Args:
        fits (list[Fit], one entry per model): Models, one seed each.
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Real data.
        output_dir (str): Folder of the figure and tables.
        name (str): Name of the figure and tables.
    """
    real = first_beams(dataset, HISTOGRAM_BEAMS)
    simulations = {}
    for fit in fits:
        print(f'weber2024 rollout: simulating {fit.name} (seed {fit.seed})', flush=True)
        fit.set_mode()
        torch.manual_seed(0)
        simulations[fit.name] = generate_behavior(fit.model, real)
    traces = rollout_traces(fits, real, simulations)
    densities = histograms({'Real': real, **simulations})
    traces.to_csv(os.path.join(output_dir, f'{name}.csv'), index=False)
    densities.to_csv(os.path.join(output_dir, f'{name}_histograms.csv'), index=False)
    for annotated in (True, False):
        draw_rollout(traces, densities, os.path.join(output_dir, name), annotated)


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, bins=bins, panels=panels, rollout=rollout)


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
