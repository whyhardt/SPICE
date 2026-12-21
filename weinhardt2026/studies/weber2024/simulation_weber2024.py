"""weber2024 (frame resolution): autonomous rollouts of a frame model and behavioral statistics of real vs simulated
frames (a realism check of the frame models; spice_weber2024.py for the conventions).

Rollout (`rollout`): every session is replayed frame by frame with the real beams as the environment (positions, onsets
and durations; the task's beam schedule does not depend on the shield). The model starts from the session's real first
shield and key state and then plays on its own: each step (FRAMES_PER_BIN frames) it samples the next move from its
logits, the shield moves by -1, 0 or +1 degree per frame (the key held through the step), and a beam counts as caught if it lands within 10 degrees of the simulated shield at its onset.

Statistics (`frame_table`, `statistics`), per session and pooled:
    moving              fraction of frames with a move (the move out of the frame)
    start_rt            frames from a beam's onset to the start of a press, for beams that begin at rest
    p_start             fraction of beams beginning at rest in which a press starts before the next beam
    press_duration      frames of an uninterrupted press (same direction)
    presses_per_beam    press starts per beam
    toward_beam         fraction of press starts heading toward the current beam
    catch_rate          beams within 10 degrees of the shield at their onset
    mean_error          |shield - hidden mean| at the onsets (degrees)
    move_by_error       P(the shield moves within the beam) by the observed error |wrap(x_t - s_t)| (binned)
    update_by_error     mean of (shield at the next onset - shield at the onset) / the observed error (clipped to
                        [-1, 2]; errors above 1 degree), by the observed error

Simulation interface for the paper analyses (utils/study_models.py; run_posterior_predictive.py): `load_dataset`,
`load_models` (the registered final models) and `generate` (one rollout of every session in the dataset's layout).

Models: the final GRU of --seed (params/gru_weber2024_<grid point>_rs<seed>.pkl, utils/final_models.py), the benchmark
of --seed (params/benchmark_weber2024_change_point_rs<seed>.pkl, if fitted: weber2024.py --train_benchmark) and, with
--spice, SPICE-RNN and SPICE-EQ of each checkpoint's best member (highest SPICE-EQ training log likelihood), run frame by
frame.

One run per test session (one sample per frame, every test session in one batch, each with its own beam pattern);
the statistics are over the test sessions, the example trajectory is test session 0.

Usage (from the SPICE root): python weinhardt2026/studies/weber2024/simulation_weber2024.py [--seed 0]
    [--data <frame csv>] [--test_blocks 3,5,9,12] [--spice <checkpoint> ...] [--rnn_only]
    [--results <folder>]
    Writes <folder>/rollout.csv and rollout.pdf/.png (default results/rollout/), rollout_distributions.pdf/.png
    (`plot_distributions`) and the example window (`plot_example`): rollout_example_shields and one
    rollout_example_<model> per model.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from spice import SpiceDataset
from spice.utils.convert_dataset import split_data_along_blockdim
from spice.utils.plotting import MODEL_COLORS, shade_colors
from weinhardt2026.studies.weber2024 import spice_weber2024 as spice_module
from weinhardt2026.studies.weber2024.benchmarking_weber2024 import (
    PATH_DATA, TEST_BLOCKS, ChangePointMoveModel, FrameGRU, compact_order, get_dataset, load_dataset as load_frame_dataset,
)
from weinhardt2026.studies.weber2024.spice_weber2024 import AI, FRAMES_PER_BIN, FRAMES_PER_SECOND, N_ACTIONS, STAY, next_step_targets
from weinhardt2026.utils.final_models import load_gru, seed_checkpoint
from weinhardt2026.utils.studies import DEVICE, load_spice
from weinhardt2026.utils.study_models import load_registered_models

CATCH_HALF_WIDTH = 10.
ERROR_BINS = np.array([0., 10., 20., 30., 45., 60., 90., 180.])
DURATION_BINS = np.array([0., 0.5, 1., 1.5, 2., 3., 10.])   # seconds from a beam's onset to the next
RESULTS_DIR = 'weinhardt2026/studies/weber2024/results/rollout'
REAL_COLOR = 'black'
INK_COLOR = '#1f3b47'
EXAMPLE_STEPS = 600         # steps (FRAMES_PER_BIN frames each) of the example window: 60 s
SECONDS_PER_STEP = FRAMES_PER_BIN / FRAMES_PER_SECOND


def wrap(angle):
    return (angle + 180.) % 360. - 180.


# -------------------------------------------------------------------------------------------
# ROLLOUT
# -------------------------------------------------------------------------------------------

class SpiceMember:
    """One ensemble member of a SPICE estimator with the GRU's rollout interface: (B, 1, 1, F) frame -> logits (B, 1, 1, A).
    Each frame is passed as its own trial with one within-trial step; the state carries over, so this equals running
    the beam's frames as one trial."""

    def __init__(self, estimator, member: int, use_sindy: bool):
        self.model, self.member, self.use_sindy = estimator.model, member, use_sindy

    def to(self, device):
        return self

    def __call__(self, frame: torch.Tensor, state=None):
        self.model.eval(use_sindy=self.use_sindy)        # the members of one estimator share its model
        logits, state = self.model(frame.to(self.model.device), state)
        probabilities = torch.softmax(logits[self.member, :, 0, 0], dim=-1)
        self.traces = {                                            # per session, (B,): read by `rollout`
            'belief': state['belief'][-1, self.member, :, 0],      # the aim of the frame's logits
            'learning_rate': torch.sigmoid(state['learning_rate_value'][-1, self.member, :, 0]),   # alpha of the beam
            'p_minus': probabilities[:, 0],                        # P(-1) and P(+1) of the move out of the frame
            'p_plus': probabilities[:, 2],
        }
        return logits[self.member], state


def compact_sessions(xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T, W, F) -> every session's valid frames in order, (B, L, F), and their count, (B,)."""
    B, T, W, F = xs.shape
    flat = xs.reshape(B, T * W, F)
    valid = ~torch.isnan(flat[..., :N_ACTIONS]).any(dim=-1)
    order = compact_order(valid)[:, :int(valid.sum(dim=1).max())]
    return flat.gather(1, order.unsqueeze(-1).expand(-1, -1, F)), valid.sum(dim=1)


def expand_sessions(frames: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
    """Inverse of compact_sessions: compacted frames (B, L, F) back into the (B, T, W, F) layout of `xs`."""
    B, T, W, F = xs.shape
    flat = xs.reshape(B, T * W, F)
    valid = ~torch.isnan(flat[..., :N_ACTIONS]).any(dim=-1)
    order = compact_order(valid)[:, :frames.shape[1]]
    return flat.clone().scatter_(1, order.unsqueeze(-1).expand(-1, -1, F), frames).reshape(B, T, W, F)


@torch.no_grad()
def rollout(model, xs: torch.Tensor, seed: int = 0, device: torch.device = torch.device('cpu'), desc: str = None) -> tuple[torch.Tensor, dict]:
    """Autonomous frame-by-frame rollout; returns the real frames (B, L, F) with the simulated key states (actions),
    shield and laser_caught in place of the real ones (NaN beyond each session's length), and the model's traces per
    frame: name -> (B, L) for belief, learning_rate, p_minus and p_plus (`SpiceMember`; other models: p_minus and
    p_plus, and the benchmark its belief, the normative learner's ideal location; NaN where a model has none)."""
    generator = torch.Generator(device=device).manual_seed(seed)
    frames, lengths = compact_sessions(xs)
    frames, lengths = frames.to(device), lengths.to(device)
    B, L, F = frames.shape
    simulated = frames.clone()

    shield = frames[:, 0, AI['shield']].clone()
    move = frames[:, 0, :N_ACTIONS].argmax(dim=-1)
    caught = frames[:, 0, AI['laser_caught']].clone()
    state = None
    traces = None
    for step in tqdm(range(L), desc=desc, mininterval=5., disable=desc is None):
        row = frames[:, step].nan_to_num(0.).clone()
        laser = row[:, AI['laser']]
        onset = row[:, AI['frame']] == 0
        caught = torch.where(onset, (wrap(laser - shield).abs() <= CATCH_HALF_WIDTH).float(), caught)
        row[:, :N_ACTIONS] = torch.nn.functional.one_hot(move, N_ACTIONS).float()
        row[:, AI['shield']] = shield
        row[:, AI['laser_caught']] = caught
        simulated[:, step, :N_ACTIONS + len(AI)] = row[:, :N_ACTIONS + len(AI)]

        logits, state = model(row[:, None, None], state)
        if logits.dim() == 5:                   # utils.study_models.EnsembleMember: (1, B, 1, 1, A)
            logits = logits[0]
        if traces is None:
            traces = {name: torch.full((B, L), float('nan'), device=device) for name in TRACES}
        if isinstance(model, SpiceMember):
            for name, value in model.traces.items():
                traces[name][:, step] = value
        else:   # every model: its move probabilities; the benchmark: its belief, the normative learner's ideal location
            probabilities = torch.softmax(logits[:, 0, 0], dim=-1)
            traces['p_minus'][:, step], traces['p_plus'][:, step] = probabilities[:, 0], probabilities[:, 2]
            if isinstance(model, ChangePointMoveModel):
                traces['belief'][:, step] = row[:, AI['ideal_location']]
        move = torch.multinomial(torch.softmax(logits[:, 0, 0], dim=-1), 1, generator=generator)[:, 0]
        shield = (shield + FRAMES_PER_BIN * (move - STAY).float()) % 360.

    beyond = torch.arange(L, device=device)[None] >= lengths[:, None]
    simulated[beyond] = float('nan')
    if traces is not None:
        for name, value in traces.items():
            value[beyond] = float('nan')
        traces = {name: value.cpu() for name, value in traces.items()}
    return simulated.cpu(), traces


# -------------------------------------------------------------------------------------------
# SIMULATION INTERFACE (utils/study_models.py: analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

def load_dataset() -> SpiceDataset:
    """All blocks, as run.py builds them (the cached frame dataset of benchmarking_weber2024)."""
    return load_frame_dataset()


def load_models(dataset: SpiceDataset) -> dict:
    return load_registered_models('weber2024', dataset)


def generate(model, dataset: SpiceDataset) -> SpiceDataset:
    """One autonomous rollout of every session (`rollout`; its seed drawn from torch's global generator), in the
    dataset's (B, T, W, F) layout with next-frame targets."""
    if isinstance(model, torch.nn.Module):
        model.to(DEVICE)
    device = model.device if hasattr(model, 'device') and not isinstance(model, torch.nn.Module) else DEVICE
    seed = int(torch.randint(2 ** 31 - 1, (1,)).item())
    simulated, _ = rollout(model, dataset.xs, seed=seed, device=device)
    xs = expand_sessions(simulated, dataset.xs)
    return SpiceDataset(xs, next_step_targets(xs, N_ACTIONS), n_reward_features=0)


# -------------------------------------------------------------------------------------------
# STATISTICS
# -------------------------------------------------------------------------------------------

TRACES = ('belief', 'learning_rate', 'p_minus', 'p_plus')


def frame_table(frames: torch.Tensor, traces: dict = None) -> pd.DataFrame:
    """(B, L, F) compacted frames -> one row per frame with the move out of the frame ('move_out', -1/0/+1; NaN on a
    session's last frame), the beam number within the session and the model's traces (`rollout`; NaN if not given)."""
    tables = []
    for session, session_frames in enumerate(frames.numpy()):
        valid = ~np.isnan(session_frames[:, 0])
        session_frames = session_frames[valid]
        move_in = session_frames[:, :N_ACTIONS].argmax(axis=1) - STAY
        table = pd.DataFrame({
            'session': session,
            'participant': session_frames[:, -1],
            'frame': session_frames[:, AI['frame']],
            'shield': session_frames[:, AI['shield']],
            'laser': session_frames[:, AI['laser']],
            'true_mean': session_frames[:, AI['trueMean']],
            'move_in': move_in,
            'move_out': np.r_[move_in[1:], np.nan],
            **{name: traces[name][session].numpy()[valid] if traces is not None else np.nan for name in TRACES},
        })
        table['beam'] = (table['frame'] == 0).cumsum() - 1
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def press_starts(table: pd.DataFrame) -> pd.Series:
    """A press starts on a frame whose move out is nonzero and differs from the move into it."""
    return (table['move_out'] != 0) & table['move_out'].notna() & (table['move_out'] != table['move_in'])


def statistics(table: pd.DataFrame) -> tuple[dict, dict]:
    """Scalar statistics and distributions/curves (`dict` of name -> pd.Series indexed by bin)."""
    table = table[table['beam'] >= 0]
    starts = press_starts(table)
    onsets = table[table['frame'] == 0]
    by_beam = table.groupby(['session', 'beam'])

    # beams beginning at rest: the first press start and its frame
    at_rest = onsets.set_index(['session', 'beam'])['move_in'] == 0
    first_start = table[starts].groupby(['session', 'beam'])['frame'].min()
    first_start = first_start.reindex(at_rest.index)[at_rest]

    # uninterrupted presses: runs of equal nonzero moves out
    moves = table['move_out'].fillna(0).to_numpy()
    sessions = table['session'].to_numpy()
    run_id = np.cumsum(np.r_[True, (moves[1:] != moves[:-1]) | (sessions[1:] != sessions[:-1])])
    runs = pd.Series(moves).groupby(run_id).agg(['first', 'size'])
    durations = runs.loc[runs['first'] != 0, 'size'] * FRAMES_PER_BIN        # steps -> frames

    direction_to_beam = np.sign(wrap(table['laser'] - table['shield']))
    toward = (np.sign(table.loc[starts, 'move_out']) == direction_to_beam[starts]).mean()

    # per beam: observed error at the onset, whether the shield moved, the update until the next onset
    beams = onsets.set_index(['session', 'beam'])[['shield', 'laser', 'true_mean']].copy()
    beams['error'] = wrap(beams['laser'] - beams['shield'])
    beams['moved'] = by_beam['move_out'].apply(lambda m: (m.fillna(0) != 0).any())
    beams['next_shield'] = beams.groupby(level='session')['shield'].shift(-1)
    beams['update'] = wrap(beams['next_shield'] - beams['shield'])
    beams = beams.dropna(subset=['next_shield'])
    error_bin = pd.cut(beams['error'].abs(), ERROR_BINS, include_lowest=True)
    large = beams['error'].abs() > 1.
    update_rate = (beams['update'] / beams['error']).where(large).clip(-1., 2.)

    scalars = {
        'moving': (table['move_out'].dropna() != 0).mean(),
        'p_start': first_start.notna().mean(),
        'start_rt_median': first_start.median(),
        'press_duration_median': durations.median(),
        'presses_per_beam': starts.groupby([table['session'], table['beam']]).sum().mean(),
        'toward_beam': toward,
        'catch_rate': (beams['error'].abs() <= CATCH_HALF_WIDTH).mean(),
        'mean_error': wrap(beams['shield'] - beams['true_mean']).abs().mean(),
    }
    # beam duration (seconds from the onset to the next onset) and the moving fraction by time since the onset
    beams['duration'] = (by_beam['frame'].max().reindex(beams.index) + FRAMES_PER_BIN) / FRAMES_PER_SECOND
    duration_bin = pd.cut(beams['duration'], DURATION_BINS, include_lowest=True)
    moving_by_frame = (table['move_out'] != 0).where(table['move_out'].notna()).groupby(table['frame']).mean()
    curves = {
        'start_rt': first_start.dropna().value_counts(normalize=True).sort_index(),
        'press_duration': durations.value_counts(normalize=True).sort_index(),
        'move_by_error': beams.groupby(error_bin, observed=False)['moved'].mean(),
        'update_by_error': update_rate.groupby(error_bin, observed=False).mean(),
        'update_by_duration': update_rate.groupby(duration_bin, observed=False).mean(),
        'moving_by_frame': moving_by_frame[moving_by_frame.index <= 60],
    }
    return scalars, curves


# -------------------------------------------------------------------------------------------
# OUTPUT
# -------------------------------------------------------------------------------------------

def results_frame(results: dict) -> pd.DataFrame:
    """results[split][source] = (scalars, curves) -> long table (statistic, bin, split, source, value)."""
    rows = []
    for split, sources in results.items():
        for source, (scalars, curves) in sources.items():
            rows += [dict(statistic=name, bin='', split=split, source=source, value=value) for name, value in scalars.items()]
            for name, curve in curves.items():
                rows += [dict(statistic=name, bin=str(index), split=split, source=source, value=value)
                         for index, value in curve.items()]
    return pd.DataFrame(rows)


def plot(results: dict, tables: dict, path: str, sources: dict, title: str, example_title: str):
    """Real vs simulated: distributions, curves and scalar statistics on the test blocks, an example block (tables,
    session 0; example_title names it).
    sources: name -> colour, 'data' first."""
    # rows of the example's key presses: one per source, and a learning-rate row below every SPICE source
    layout = []
    for source in sources:
        layout.append((source, 'moves', 1.))
        if tables[source]['learning_rate'].notna().any():
            layout.append((source, 'learning_rate', 0.45))
    height_example = 0.75 * sum(height for _, _, height in layout)
    figure = plt.figure(figsize=(16, 10 + height_example))
    grid = figure.add_gridspec(3, 3, height_ratios=(5, 5, height_example))
    axes = np.array([[figure.add_subplot(grid[row, column]) for column in range(3)] for row in range(2)])
    curves = {source: results['test'][source][1] for source in sources}

    for axis, name, panel_title, xlabel, limit in (
            (axes[0, 0], 'start_rt', 'Press start after onset (beams at rest)', 'frames since onset', 60),
            (axes[0, 1], 'press_duration', 'Press duration', 'frames', 90)):
        for source, color in sources.items():
            curve = curves[source][name]
            curve = curve[curve.index <= limit]
            axis.plot(curve.index, curve.values, color=color, label=source, lw=1.5)
        axis.set(title=panel_title, xlabel=xlabel, ylabel='fraction')
        axis.legend(frameon=False)

    centers = (ERROR_BINS[:-1] + ERROR_BINS[1:]) / 2
    for axis, name, panel_title, ylabel in ((axes[0, 2], 'move_by_error', 'Moves within the beam', 'P(move)'),
                                            (axes[1, 0], 'update_by_error', 'Update until the next beam', 'mean update / error')):
        for source, color in sources.items():
            axis.plot(centers, curves[source][name].values, 'o-', color=color, label=source)
        axis.set(title=panel_title, xlabel='observed error |x_t - s_t| (degrees)', ylabel=ylabel)
        axis.legend(frameon=False)

    # scalar statistics: every model relative to the data
    axis = axes[1, 1]
    names = list(results['test']['data'][0])
    real = np.array([results['test']['data'][0][name] for name in names])
    models = [source for source in sources if source != 'data']
    height = 0.8 / len(models)
    for index_model, source in enumerate(models):
        simulated = np.array([results['test'][source][0][name] for name in names])
        axis.barh(np.arange(len(names)) - 0.4 + height * (index_model + 0.5), simulated / real, height=height,
                  color=sources[source], label=source)
    for index, value_real in enumerate(real):
        axis.text(0.02, index, f'data {value_real:.3g}', va='center', fontsize=7, transform=axis.get_yaxis_transform())
    axis.axvline(1., color=REAL_COLOR, lw=1)
    axis.set(yticks=np.arange(len(names)), yticklabels=names, xlabel='model / data', title='Summary statistics')
    axis.invert_yaxis()
    axis.legend(frameon=False, fontsize=7, loc='lower right')

    # example: session 0's first EXAMPLE_STEPS steps
    axis = axes[1, 2]
    for source, color in sources.items():
        session = tables[source][tables[source]['session'] == 0].iloc[:EXAMPLE_STEPS]
        shield = session['shield'].to_numpy().copy()
        shield[np.r_[False, np.abs(np.diff(shield)) > 180.]] = np.nan          # break the line where it wraps
        axis.plot(np.arange(len(session)) * SECONDS_PER_STEP, shield, color=color, lw=1.2, label=f'shield ({source})')
        if session['belief'].notna().any():
            belief = session['belief'].to_numpy().copy()
            belief[np.r_[False, np.abs(np.diff(belief)) > 180.]] = np.nan
            axis.plot(np.arange(len(session)) * SECONDS_PER_STEP, belief, color=color, lw=1., ls='--', label=f'belief ({source})')
    session = tables['data'][tables['data']['session'] == 0].iloc[:EXAMPLE_STEPS]
    onsets = session['frame'] == 0
    axis.scatter(np.flatnonzero(onsets) * SECONDS_PER_STEP, session.loc[onsets, 'laser'], s=6, color='0.5', label='beam')
    axis.plot(np.arange(len(session)) * SECONDS_PER_STEP, session['true_mean'], color='0.5', lw=0.8, ls=':', label='hidden mean')
    axis.set(title=example_title, xlabel='seconds', ylabel='degrees')
    axis.legend(frameon=False, fontsize=7)

    # key presses of the same example window, one subplot per source: the move into each frame (-1, 0, +1), grey lines
    # at the beam onsets, ticks at the lower edge for the beams caught (within CATCH_HALF_WIDTH of the shield at the
    # onset); for SPICE also the move probabilities (shaded: P(+1) up, P(-1) down) and, in a row below, the learning rate
    rows = grid[2, :].subgridspec(len(layout), 1, hspace=0.15, height_ratios=[height for _, _, height in layout])
    axes_rows = []
    for index_row, (source, kind, _) in enumerate(layout):
        color = sources[source]
        axis = figure.add_subplot(rows[index_row], sharex=axes_rows[0] if axes_rows else None)
        axes_rows.append(axis)
        session = tables[source][tables[source]['session'] == 0].iloc[:EXAMPLE_STEPS]
        seconds = np.arange(len(session)) * SECONDS_PER_STEP
        onsets = (session['frame'] == 0).to_numpy()
        for onset in seconds[onsets]:
            axis.axvline(onset, color='0.9', lw=0.5, zorder=0)
        if kind == 'learning_rate':
            axis.step(seconds, session['learning_rate'].to_numpy(), where='post', color=color, lw=1.)
            axis.set(ylim=(0, 1), yticks=[0, 0.5, 1])
            axis.set_ylabel('alpha', rotation=0, ha='right', va='center', fontsize=8)
            axis.tick_params(labelsize=7)
        else:
            if session['p_plus'].notna().any():
                axis.fill_between(seconds, 0, session['p_plus'].to_numpy(), step='post', color=color, alpha=0.3, lw=0)
                axis.fill_between(seconds, 0, -session['p_minus'].to_numpy(), step='post', color=color, alpha=0.3, lw=0)
            caught = onsets & (wrap(session['laser'] - session['shield']).abs() <= CATCH_HALF_WIDTH).to_numpy()
            axis.step(seconds, session['move_in'].to_numpy(), where='post', color=color, lw=1.)
            axis.scatter(seconds[caught], np.full(caught.sum(), -1.45), marker='|', s=40, color=color, clip_on=False)
            axis.set(ylim=(-1.5, 1.2), yticks=[-1, 0, 1])
            # the shield (dotted) and, for SPICE, the belief (dashed) on a right-hand degree axis
            axis_degrees = axis.twinx()
            for column, style in (('shield', ':'), ('belief', '--')):
                if session[column].notna().any():
                    position = session[column].to_numpy().copy()
                    position[np.r_[False, np.abs(np.diff(position)) > 180.]] = np.nan
                    axis_degrees.plot(seconds, position, color=color, lw=0.9, ls=style)
            axis_degrees.set_ylabel('degrees', fontsize=8)
            axis_degrees.tick_params(labelsize=7)
            axis.set_ylabel(source, rotation=0, ha='right', va='center')
        axis.set_xlim(0, len(session) * SECONDS_PER_STEP)
        if index_row == 0:
            axis.set_title('Key presses in the example block (move -1 / 0 / +1 per frame; grey lines: beam onsets; '
                           'ticks: beams caught;\nSPICE: shaded P(+1) up and P(-1) down, learning rate alpha below; '
                           'right axis: shield dotted, SPICE belief dashed)')
        if index_row < len(layout) - 1:
            axis.tick_params(labelbottom=False)
        else:
            axis.set_xlabel('seconds')

    figure.suptitle(title)
    figure.tight_layout()
    for extension in ('pdf', 'png'):
        figure.savefig(f'{path}.{extension}', dpi=150)
    plt.close(figure)


def plot_distributions(results: dict, sources: dict, path: str, title: str):
    """Averaged over the test sessions, real vs simulated (descriptive, not scored): response time, press duration,
    moving by time since the onset, learning rate (update / error) by beam duration, P(move) and learning rate by the
    observed error."""
    curves = {source: results['test'][source][1] for source in sources}
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    error_centers = (ERROR_BINS[:-1] + ERROR_BINS[1:]) / 2
    duration_centers = (DURATION_BINS[:-1] + np.minimum(DURATION_BINS[1:], 4.)) / 2
    panels = (
        (axes[0, 0], 'start_rt', 'Response time (beams beginning at rest)', 'seconds from the onset to the first press', 'fraction of beams',
         lambda c: (c.index / FRAMES_PER_SECOND, c.values), 3.),
        (axes[0, 1], 'press_duration', 'Move duration (one uninterrupted press)', 'seconds', 'fraction of presses',
         lambda c: (c.index / FRAMES_PER_SECOND, c.values), 4.5),
        (axes[0, 2], 'moving_by_frame', 'Moving over the beam', 'seconds since the onset', 'P(moving)',
         lambda c: (c.index / FRAMES_PER_SECOND, c.values), 3.),
        (axes[1, 0], 'update_by_duration', 'Learning rate over beam duration', 'seconds until the next beam', 'update / error (clipped −1…2)',
         lambda c: (duration_centers, c.values), None),
        (axes[1, 1], 'move_by_error', 'Moves within the beam', 'observed error |x_t − s_t| (degrees)', 'P(move)',
         lambda c: (error_centers, c.values), None),
        (axes[1, 2], 'update_by_error', 'Learning rate by error', 'observed error |x_t − s_t| (degrees)', 'update / error (clipped −1…2)',
         lambda c: (error_centers, c.values), None),
    )
    for axis, name, panel_title, xlabel, ylabel, xy, xmax in panels:
        for source, color in sources.items():
            x, y = xy(curves[source][name])
            marker = 'o' if name in ('update_by_duration', 'move_by_error', 'update_by_error') else None
            axis.plot(x, y, color=color, lw=2.2 if source == 'data' else 1.5, marker=marker, ms=4, label='real' if source == 'data' else source)
        axis.set(title=panel_title, xlabel=xlabel, ylabel=ylabel)
        if xmax is not None:
            axis.set_xlim(0, xmax)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False)
    figure.suptitle(title)
    figure.tight_layout()
    for extension in ('pdf', 'png'):
        figure.savefig(f'{path}.{extension}', dpi=150)
    plt.close(figure)


def _positions(values: np.ndarray) -> np.ndarray:
    """Angles with the line broken where it wraps around the circle."""
    values = np.asarray(values, dtype=float).copy()
    values[np.r_[False, np.abs(np.diff(values)) > 180.]] = np.nan
    return values


def plot_example(tables: dict, sources: dict, path: str, title: str, session: int = 0, steps: int = EXAMPLE_STEPS):
    """The example window (session `session`, the first `steps` steps):
    <path>_shields: the shields of the data (black) and every model, the hidden mean (dashed), the beams (dots);
    <path>_<model> per model: P(move) (solid; ticks at the lower edge: beams caught), the distance from the shield to
    the beam and to the belief (dashed, dash-dot; right axis); for models with a belief (benchmark, SPICE) the belief
    and the shield (thick) against the real shield (thin) with the beams and the caught ticks; for SPICE the learning
    rate."""
    real = tables['data'][tables['data']['session'] == session].iloc[:steps]
    seconds = np.arange(len(real)) * SECONDS_PER_STEP
    real_onsets = (real['frame'] == 0).to_numpy()

    def beams(axis):
        axis.scatter(seconds[real_onsets], real.loc[real_onsets, 'laser'], s=9, color='0.45', zorder=3, label='beam (laser hit)')

    def caught_ticks(axis, table, color, y):
        onsets = (table['frame'] == 0).to_numpy()
        caught = onsets & (wrap(table['laser'] - table['shield']).abs() <= CATCH_HALF_WIDTH).to_numpy()
        axis.scatter(seconds[caught], np.full(caught.sum(), y), marker='|', s=60, color=color, clip_on=False, zorder=4)

    # degree axis zoomed to the window's positions (the full circle unless they stay within 300 degrees)
    positions = np.concatenate([tables[source][tables[source]['session'] == session].iloc[:steps][column].to_numpy()
                                for source in sources for column in ('shield', 'belief', 'laser')])
    positions = positions[np.isfinite(positions)]
    span = (0., 360.) if np.ptp(positions) > 300. else (max(0., positions.min() - 15.), min(360., positions.max() + 15.))

    figure, axis = plt.subplots(figsize=(16, 4.2))
    for source, color in sources.items():
        table = tables[source][tables[source]['session'] == session].iloc[:steps]
        axis.plot(seconds, _positions(table['shield']), color=color, lw=1.8 if source == 'data' else 1.2,
                  label='real shield' if source == 'data' else f'shield ({source})', zorder=2 if source == 'data' else 1)
    axis.plot(seconds, _positions(real['true_mean']), color=REAL_COLOR, lw=1., ls='--', label='hidden mean (real)')
    beams(axis)
    axis.set(xlim=(0, seconds[-1]), ylim=span, xlabel='seconds', ylabel='degrees', title=f'{title}: shield positions')
    axis.legend(frameon=False, fontsize=8, ncol=4, loc='upper left', bbox_to_anchor=(0, -0.18))
    axis.spines[['top', 'right']].set_visible(False)
    figure.tight_layout()
    for extension in ('pdf', 'png'):
        figure.savefig(f'{path}_shields.{extension}', dpi=150)
    plt.close(figure)

    for source, color in sources.items():
        if source == 'data':
            continue
        table = tables[source][tables[source]['session'] == session].iloc[:steps]
        has_belief, has_rate = table['belief'].notna().any(), table['learning_rate'].notna().any()
        rows = [('move', 1.)] + ([('positions', 1.)] if has_belief else []) + ([('learning_rate', .5)] if has_rate else [])
        figure, axes = plt.subplots(len(rows), 1, figsize=(16, 2.6 * sum(h for _, h in rows) + .6), sharex=True,
                                    gridspec_kw=dict(height_ratios=[h for _, h in rows]), squeeze=False)
        for axis, (kind, _) in zip(axes[:, 0], rows):
            for onset in seconds[(table['frame'] == 0).to_numpy()]:
                axis.axvline(onset, color='0.92', lw=0.5, zorder=0)
            if kind == 'move':
                axis.plot(seconds, (table['p_minus'] + table['p_plus']).to_numpy(), color=color, lw=1.3, label='P(move)')
                caught_ticks(axis, table, color, -0.04)
                axis.set(ylim=(0, 1.02), ylabel='P(move)')
                right = axis.twinx()
                right.plot(seconds, wrap(table['laser'] - table['shield']).abs().to_numpy(), color=INK_COLOR, lw=0.9, ls='--', label='|beam − shield|')
                if has_belief:
                    right.plot(seconds, wrap(table['belief'] - table['shield']).abs().to_numpy(), color=INK_COLOR, lw=0.9, ls='-.', label='|belief − shield|')
                right.set(ylim=(0, 180), ylabel='degrees')
                handles = axis.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
                axis.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8, ncol=3, loc='upper right')
                axis.set_title(f'{source}: move probability (ticks: beams caught by the model)')
            elif kind == 'positions':
                axis.plot(seconds, _positions(real['shield']), color=REAL_COLOR, lw=0.8, label='real shield')
                axis.plot(seconds, _positions(table['shield']), color=color, lw=2.2, label=f'shield ({source})')
                axis.plot(seconds, _positions(table['belief']), color=color, lw=2.2, ls='--', label=f'belief ({source})')
                beams(axis)
                caught_ticks(axis, table, color, span[0] - 0.02 * (span[1] - span[0]))
                axis.set(ylim=span, ylabel='degrees')
                axis.legend(frameon=False, fontsize=8, ncol=4, loc='upper right')
                axis.set_title(f'{source}: belief and shield vs the real shield')
            else:
                axis.step(seconds, table['learning_rate'].to_numpy(), where='post', color=color, lw=1.3)
                axis.set(ylim=(0, 1), ylabel='learning rate α')
                axis.set_title(f'{source}: learning rate (per beam)')
            axis.spines[['top']].set_visible(False)
        axes[-1, 0].set(xlim=(0, seconds[-1]), xlabel='seconds')
        figure.tight_layout()
        name = source.replace(' ', '_')
        for extension in ('pdf', 'png'):
            figure.savefig(f'{path}_{name}.{extension}', dpi=150)
        plt.close(figure)


def checkpoint_labels(paths: list) -> list:
    """Per checkpoint, the name parts (split at '_') that not all checkpoints share; '' for a single checkpoint."""
    parts = [os.path.basename(path).removesuffix('.pkl').split('_') for path in paths]
    shared = set.intersection(*map(set, parts)) if len(parts) > 1 else set(parts[0]) if parts else set()
    return [' '.join(part for part in name if part not in shared) for name in parts]


def rollout_models(seed: int, paths_spice: list, dataset_train, device, rnn_only: bool = False) -> dict:
    """name -> rollout model: the final GRU and the benchmark of `seed` (if fitted) and, per checkpoint, SPICE-RNN and SPICE-EQ of its best member
    (highest SPICE-EQ training log likelihood per frame); rnn_only (stage-1 checkpoints): SPICE-RNN alone, its best
    member by the SPICE-RNN training log likelihood. With several checkpoints the SPICE names carry what tells the
    checkpoints apart (`checkpoint_labels`: e.g. rs1, or gp0.001)."""
    models = {'GRU': load_gru(seed_checkpoint('weber2024', 'gru', seed), FrameGRU).to(device).eval()}
    path_benchmark = seed_checkpoint('weber2024', 'benchmark', seed)
    if path_benchmark is not None:
        benchmark = ChangePointMoveModel(dataset_train.n_participants)
        benchmark.load_state_dict(torch.load(path_benchmark, map_location='cpu'))
        models['Benchmark'] = benchmark.to(device).eval()
    for path, label in zip(paths_spice, checkpoint_labels(paths_spice)):
        suffix = f' {label}' if label else ''
        estimator = load_spice(path, spice_module, dataset_train)
        member = best_member(estimator, dataset_train, use_sindy=not rnn_only)
        models[f'SPICE-RNN{suffix}'] = SpiceMember(estimator, member, use_sindy=False)
        if not rnn_only:
            models[f'SPICE-EQ{suffix}'] = SpiceMember(estimator, member, use_sindy=True)
    return models


def model_colors(names: list) -> dict:
    """MODEL_COLORS; several SPICE models (one per checkpoint) in blue-green shades."""
    spice = [name for name in names if name.startswith('SPICE')]
    if len(spice) <= len({name.split(' ')[0] for name in spice}):
        return {name: MODEL_COLORS[name.split(' ')[0]] for name in names}
    return {**{name: MODEL_COLORS[name] for name in names if name not in spice}, **dict(zip(spice, shade_colors(len(spice))))}


@torch.no_grad()
def best_member(estimator, dataset, use_sindy: bool = True) -> int:
    estimator.model.eval(use_sindy=use_sindy)
    estimator.model.init_state(batch_size=dataset.xs.shape[0])
    prediction, _ = estimator.model(dataset.xs.to(estimator.model.device))
    scores = spice_module.log_likelihood(prediction.cpu(), dataset.ys.unsqueeze(0))     # (E, B, T, W)
    return int(np.argmax([member[~torch.isnan(member)].mean().item() for member in scores]))


def main(seed: int, path_data: str, test_blocks: tuple, paths_spice: list, results_dir: str,
         rnn_only: bool = False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if path_data == PATH_DATA:
        dataset_train, dataset_test = get_dataset(test_blocks=test_blocks)
    else:
        dataset_train, dataset_test = split_data_along_blockdim(load_frame_dataset(path_data, path_cache=None), list(test_blocks))
    models = rollout_models(seed, paths_spice, dataset_train, device, rnn_only)

    tables = {'data': frame_table(compact_sessions(dataset_test.xs)[0])}
    for name, model in models.items():
        tables[name] = frame_table(*rollout(model, dataset_test.xs, seed=seed, device=device, desc=name))
    results = {'test': {source: statistics(table) for source, table in tables.items()}}

    os.makedirs(results_dir, exist_ok=True)
    frame = results_frame(results)
    frame.to_csv(os.path.join(results_dir, 'rollout.csv'), index=False)
    sources = {'data': REAL_COLOR, **model_colors(list(models))}
    plot(results, tables, os.path.join(results_dir, 'rollout'), sources,
         f'weber2024: autonomous rollouts vs data (test blocks {", ".join(map(str, test_blocks))}; one run; '
         f'{os.path.basename(path_data)})', 'Example block (test, session 0)')
    plot_distributions(results, sources, os.path.join(results_dir, 'rollout_distributions'),
                       f'weber2024: real vs simulated, test blocks {", ".join(map(str, test_blocks))} (one run, all test sessions)')
    plot_example(tables, sources, os.path.join(results_dir, 'rollout_example'), 'Example block (test, session 0, first 60 s)')
    print(frame[frame['bin'] == ''].pivot_table(index=['statistic'], columns=['split', 'source'], values='value').round(3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=0, help='GRU seed and sampling seed of the rollouts')
    parser.add_argument('--data', default=PATH_DATA, help='frame CSV (e.g. data/weber2024_proto.csv)')
    parser.add_argument('--test_blocks', default=','.join(map(str, TEST_BLOCKS)))
    parser.add_argument('--spice', nargs='*', default=[], help='SPICE checkpoints to roll out next to the GRU')
    parser.add_argument('--results', default=RESULTS_DIR, help='output folder')
    parser.add_argument('--rnn_only', action='store_true', help='stage-1 SPICE checkpoints: roll out SPICE-RNN only')
    args = parser.parse_args()
    main(args.seed, args.data, tuple(int(block) for block in args.test_blocks.split(',')),
         args.spice, args.results, args.rnn_only)
