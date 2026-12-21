"""
Posterior predictive checks: simulate every fitted model in the study's task and compare the simulated
behavior with the real participants' behavior on summary statistics.

Discrete studies (dezfouli2019, ganesh2024a, eckstein2026, bustamante2023, braun2018, kolff2025) and the
continuous studies, scored by their own likelihood (bruckner2025, weber2024, foucault2026_<environment>; the models
sample their responses from it: move probability and learning rate by condition x |prediction error|,
bruckner2025's anchoring slope):
    Every model instance (final seed of GRU, Benchmark, SPICE-EQ, SPICE-RNN) runs the experiment N_RUNS
    times, run r with torch seed r. Every statistic is a ratio of sums over a participant's sessions
    (e.g. P(Switch | cell) = switches in the cell / decisions in the cell); a conditional probability
    needs at least MIN_COUNT decisions of the participant (per run for the violins, over runs for the scores).

    nRMSE per statistic and instance: RMSE across participants between the real value and the instance's
    value pooled over runs, divided by SD(real) across participants; lower is better. A grid of cells
    (e.g. P(Switch | point difference x repeats)) is one panel: its score is the mean over its cells.
    The instance's overall score is the mean over the panels; reported as mean and SD over instances.
    kolff2025's models are group models (one fit for all apes; the benchmark a single closed-form fit), so
    their participant values differ only through the replayed partner acts.

All blocks of the data are simulated (models: final seeds, weinhardt2026/utils/final_models.py; SPICE:
the ensemble member with the highest training likelihood per seed). Study loading and simulation use the
study's simulation_<study>.py (load_dataset, load_models, generate; utils/study_models.py).

Per study, written to weinhardt2026/studies/<study>/results/posterior_predictive/ (foucault2026: .../<environment>/):
    ppc.png/.pdf                 one figure with every panel, one section per category (the single statistics, then
                                 each grid); violins over participants x runs (x instances) per model, participants
                                 as dots (models: pooled over instances and runs) joined to Real (SPICE-RNN: to
                                 SPICE-EQ); only participants with a real value in the cell. nRMSE per cell, per
                                 category and the mean over categories (the reported score).
    ppc_bins.json                the bins of the grids, from the real data (95% of the decisions captured)
    ppc_participants.csv         per (model, participant, statistic) value (models: pooled over instances and runs)
    ppc_scores_instances.csv     per (model, instance, seed, panel, statistic) nRMSE; statistic 'all' = panel score,
                                 panel 'all' = overall score
    ppc_scores.csv               the same, mean and SD over instances
    simulations_runs<N>/         the simulated runs per (model, instance): the input columns the simulation changes and
                                 the targets (lossless, compressed); re-used while the model's checkpoint is unchanged
                                 (--resimulate forces a new simulation), so a new statistic or figure needs no simulation
    cache_runs<N>_bins<hash>/    counts of these runs per (model, instance) for these bins (--recount counts again)

analysis/evaluation/run_model_evaluation.py reads the overall scores (ppc_scores_instances.csv, panel 'all').

Usage:
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py all
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py braun2018 dezfouli2019 --n_runs 10
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py all --recount      # changed statistic definitions
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py all --resimulate
"""

import os

os.environ.setdefault('TQDM_DISABLE', '1')   # generate_behavior shows a progress bar per run

import argparse
import contextlib
import hashlib
import io
import json
import sys
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'weinhardt2026'))  # study modules import 'studies.<study>...' (as in run.py)

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.transforms import blended_transform_factory

from spice import SpiceDataset
from spice.utils.plotting import MODEL_COLORS
from weinhardt2026.utils.study_models import load_study_module, choices_and_rewards, valid_trials
from weinhardt2026.utils.studies import results_path
from weinhardt2026.utils.final_models import checkpoint_seed, final_checkpoints


N_RUNS = 100            # runs per model instance, run r with torch seed r

MODEL_ORDER = ['GRU', 'Benchmark', 'Real', 'SPICE-EQ', 'SPICE-RNN']
DOT_LINKS = {'GRU': 'Real', 'Benchmark': 'Real', 'SPICE-EQ': 'Real', 'SPICE-RNN': 'SPICE-EQ'}   # participant lines
# drawing order, back to front: participant lines, violins, participant dots, medians
ZORDER = {'lines': 1, 'violins': 2, 'dots': 3, 'medians': 4}
SIMULATED_MODELS = [model for model in MODEL_ORDER if model != 'Real']
# model colors of spice.utils.plotting (as in run_model_evaluation.py); Real is neutral ink
COLORS = {**MODEL_COLORS, 'Real': '#6b6b6b'}
MIN_COUNT = 5           # decisions of a participant for a conditional probability
MIN_PARTICIPANTS = 10   # participants for an nRMSE
COVERAGE = 0.95         # share of the real decisions captured by the grids
KIND_TO_MODELS = {'GRU': ['GRU'], 'Benchmark': ['Benchmark'], 'SPICE': ['SPICE-EQ', 'SPICE-RNN']}


# -------------------------------------------------------------------------------------------
# PANELS AND STUDY SPECIFICATIONS
# -------------------------------------------------------------------------------------------

CATEGORIES = ('summary', 'learning', 'choice')   # summary statistics, learning (e.g. learning rates), choosing (e.g. P(Move))


@dataclass
class Panel:
    """One statistic (grid of 1 x 1) or a grid of statistics (one per cell); scored as one unit."""
    name: str
    title: str
    row_labels: list = field(default_factory=lambda: [''])
    col_labels: list = field(default_factory=lambda: [''])
    xlabel: str = ''
    ylabel: str = ''
    min_count: int = 1
    hide_top: int = 0       # participants with the highest real values left out of the figure (not the scores)
    category: str = 'summary'   # CATEGORIES: the figure's sections are ordered by it (single statistics: summary)

    @property
    def is_grid(self) -> bool:
        return len(self.row_labels) * len(self.col_labels) > 1

    def stat(self, row: int, col: int) -> str:
        return f'{self.name}[{row},{col}]' if self.is_grid else self.name

    @property
    def stats(self) -> list[str]:
        return [self.stat(row, col) for row in range(len(self.row_labels)) for col in range(len(self.col_labels))]


@dataclass
class StudySpec:
    """counts(dataset, bins) -> {statistic: (numerator, denominator)}, both (n_sessions,);
    bins(real dataset) -> dict (JSON-serializable); panels(bins) -> [Panel]."""
    counts: Callable
    panels: Callable
    bins: Callable = lambda dataset: {}


def _ratio(values: np.ndarray, mask: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
    """Per session: sum of `values` and number of trials in `mask` (NaN values excluded)."""
    keep = ~np.isnan(values) if mask is None else mask & ~np.isnan(values)
    return np.where(keep, values, 0.).sum(axis=1), keep.sum(axis=1).astype(float)


def _bin_index(values: np.ndarray, edges: list, closed_last: bool = False) -> np.ndarray:
    """Bin i = [edges[i], edges[i + 1]) (the last bin closed if `closed_last`); -1 outside (or NaN)."""
    edges = np.asarray(edges, dtype=float)
    index = np.searchsorted(edges, values, side='right') - 1
    if closed_last:
        index[values == edges[-1]] = len(edges) - 2
    index[np.isnan(values) | (index < 0) | (index > len(edges) - 2)] = -1
    return index


def _grid_counts(panel: str, values: np.ndarray, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                 n_rows: int, n_cols: int) -> dict:
    return {
        f'{panel}[{row},{col}]': _ratio(values, mask & (rows == row) & (cols == col))
        for row in range(n_rows) for col in range(n_cols)
    }


def _integer_edges(values: np.ndarray, n_bins: int, n_single: int = 4) -> list[int]:
    """Up to `n_bins` bins of integer `values` from their minimum to the COVERAGE quantile: the first
    `n_single` values one bin each, the rest log-spaced (counts like repeats are right-skewed)."""
    lower, upper = int(np.min(values)), int(np.floor(np.quantile(values, COVERAGE)))
    singles = np.arange(lower, min(lower + n_single, upper + 1))
    start = lower + len(singles)
    spaced = np.round(np.geomspace(start, upper + 1, n_bins - len(singles) + 1)) if start <= upper else [upper + 1]
    return [int(edge) for edge in np.unique(np.concatenate([singles, spaced]))]


def _integer_labels(edges: list[int]) -> list[str]:
    return [f'{low}' if high - low == 1 else f'{low}–{high - 1}' for low, high in zip(edges[:-1], edges[1:])]


def _quantile_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """`n_bins` quantile bins over the central COVERAGE of `values`."""
    tail = (1 - COVERAGE) / 2
    return [float(edge) for edge in np.quantile(values, np.linspace(tail, 1 - tail, n_bins + 1))]


def _range_labels(edges: list, scale: float = 1., digits: int = 2, unit: str = '') -> list[str]:
    def number(value):
        return f'{value * scale:.{digits}f}'.replace('-', '−')
    separator = ' – ' if min(edges) < 0 else '–'
    return [f'{number(low)}{separator}{number(high)}{unit}' for low, high in zip(edges[:-1], edges[1:])]


def _broadcast_rows(rows: np.ndarray, shape: tuple) -> np.ndarray:
    """A row index per session -> per (session, trial)."""
    return np.broadcast_to(np.asarray(rows)[:, None], shape)


# ── Braun 2018: reward-based voluntary task switching ──────────────────────────────────────
# Action 1 = switch. The inputs of trial t ([difference = other - current, current_decreased,
# other_increased]) are the state shown before the choice of trial t + 1 (timeshift -1), so they
# condition the decision choices[:, t + 1]. Repeats = trials in the current task up to t.

def _braun_state(dataset: SpiceDataset):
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


def _braun_bins(dataset: SpiceDataset) -> dict:
    _, decided, difference, _, _, repeats = _braun_state(dataset)
    tail = (1 - COVERAGE) / 2
    low, high = np.quantile(difference[decided], [tail, 1 - tail])
    return dict(difference=[int(d) for d in np.arange(np.floor(low), np.ceil(high) + 1)],
                repeats=_integer_edges(repeats[decided], n_bins=7))


def _braun_counts(dataset: SpiceDataset, bins: dict) -> dict:
    decision, decided, difference, current_decreased, other_increased, repeats = _braun_state(dataset)
    differences = bins['difference']
    points = np.full(difference.shape, -1)
    for index, value in enumerate(differences):
        points[difference == value] = index
    repeat_bins = _bin_index(repeats, bins['repeats'])   # columns of both grids
    n_repeat_bins = len(bins['repeats']) - 1
    counts = _grid_counts('switch_points_repeats', decision, decided, points, repeat_bins, len(differences), n_repeat_bins)
    change = (2 * np.nan_to_num(current_decreased, nan=-1) + np.nan_to_num(other_increased, nan=-1)).astype(int)
    change[np.isnan(current_decreased) | np.isnan(other_increased)] = -1
    counts.update(_grid_counts('switch_change_repeats', decision, decided, change, repeat_bins,
                               len(BRAUN_CHANGES), n_repeat_bins))
    return counts


# row = 2 * current_decreased + other_increased
BRAUN_CHANGES = ['Current constant,\nother constant', 'Current constant,\nother increase',
                 'Current decrease,\nother constant', 'Current decrease,\nother increase']


def _braun_panels(bins: dict) -> list[Panel]:
    return [
        Panel('switch_points_repeats', 'P(Switch) | Point Difference × Repeats',
              row_labels=[f'{d:+d}' for d in bins['difference']], col_labels=_integer_labels(bins['repeats']),
              xlabel='Repeats of the current task', ylabel='Point difference (other − current)', min_count=MIN_COUNT,
              category='choice'),
        Panel('switch_change_repeats', 'P(Switch) | Value Change × Repeats',
              row_labels=BRAUN_CHANGES, col_labels=_integer_labels(bins['repeats']),
              xlabel='Repeats of the current task', ylabel='Value change', min_count=MIN_COUNT, category='choice'),
    ]


# ── Bustamante 2023: patch foraging ────────────────────────────────────────────────────────
# Action 0 = harvest, 1 = exit. After a harvest at trial t, the decision choices[:, t + 1] is taken with
# the patch's harvests so far and the last reward (the exit threshold when the participant exits).
# Inputs: [harvest_duration, travel_duration, is_msit, is_high].

@lru_cache
def _bustamante_reward_scale() -> float:
    from weinhardt2026.studies.bustamante2023.benchmarking_bustamante2023 import DATA_PATH
    return float(pd.read_csv(DATA_PATH, usecols=['reward']).reward.max())


def _bustamante_state(dataset: SpiceDataset):
    choices, rewards = choices_and_rewards(dataset)
    harvests = np.zeros_like(choices)
    run = np.zeros(choices.shape[0])
    for t in range(choices.shape[1]):
        run = np.where(choices[:, t] == 0, run + 1., 0.)
        harvests[:, t] = run
    in_patch = (choices[:, :-1] == 0) & ~np.isnan(choices[:, 1:])
    exit_next = (choices[:, 1:] == 1).astype(float)
    return choices, rewards, in_patch, exit_next, harvests[:, :-1], rewards[:, :-1]


def _bustamante_bins(dataset: SpiceDataset) -> dict:
    _, _, in_patch, exit_next, _, last_reward = _bustamante_state(dataset)
    exits = in_patch & (exit_next == 1)
    return dict(exit_reward=_quantile_edges(last_reward[exits], n_bins=5))


def _bustamante_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """exit_last_reward: P(Exit | last reward), pooled over the harvests in the patch and all conditions."""
    choices, rewards, in_patch, exit_next, _, last_reward = _bustamante_state(dataset)
    cols = _bin_index(last_reward, bins['exit_reward'], closed_last=True)
    counts = _grid_counts('exit_last_reward', exit_next, in_patch, np.zeros_like(cols), cols,
                          1, len(bins['exit_reward']) - 1)

    counts['exit_reward'] = _ratio(last_reward, in_patch & (exit_next == 1))
    first_input = dataset.n_actions + dataset.n_reward_features
    xs = dataset.xs[:, :, 0].numpy()
    duration = np.where(choices == 0, xs[..., first_input], xs[..., first_input + 1])
    duration[np.isnan(choices)] = np.nan
    counts['reward_rate'] = (np.nansum(rewards, axis=1), np.nansum(duration, axis=1))
    return counts


def _bustamante_panels(bins: dict) -> list[Panel]:
    return [
        Panel('exit_last_reward', 'P(Exit) | Last Reward',
              col_labels=_range_labels(bins['exit_reward'], scale=_bustamante_reward_scale(), digits=1),
              xlabel='Last reward (apples; all conditions)', min_count=MIN_COUNT, category='choice'),
        Panel('exit_reward', 'Mean Exit Reward'),
        Panel('reward_rate', 'Reward Rate (reward / s)'),
    ]


# ── Bandits: Dezfouli 2019, Eckstein 2026, Ganesh 2024a ────────────────────────────────────
# best(dataset) -> (n_sessions, n_trials) 1 if the chosen arm is the best arm, NaN where padded.
# Win = reward > 0.5 (eckstein2026: payouts min-max scaled to [0, 1]).

N_LEARNING_BINS = 5


BANDIT_SCALARS = {'p_best': 'P(Best Arm)', 'switch_lose': 'P(Switch | Lose)', 'stay_win': 'P(Stay | Win)',
                  'reward_rate': 'Reward Rate (reward / trial)'}


def _bandit_signals(dataset: SpiceDataset, best: np.ndarray) -> dict:
    """Per scalar statistic: (values, mask), both (n_sessions, n_trials), aligned at trial t: the choice at t (p_best,
    reward_rate) or the feedback at t and the choice at t + 1 (switch_lose, stay_win)."""
    choices, rewards = choices_and_rewards(dataset)
    valid = ~np.isnan(choices)
    stay = np.zeros_like(choices)
    stay[:, :-1] = choices[:, 1:] == choices[:, :-1]
    decided = np.zeros_like(valid)
    decided[:, :-1] = valid[:, 1:] & valid[:, :-1]
    return {
        'p_best': (best, valid),
        'switch_lose': (1. - stay, decided & (rewards <= 0.5)),
        'stay_win': (stay, decided & (rewards > 0.5)),
        'reward_rate': (rewards, valid),
    }


def _bandit_counts(dataset: SpiceDataset, best: np.ndarray) -> dict:
    valid = ~np.isnan(choices_and_rewards(dataset)[0])
    position = np.cumsum(valid, axis=1) - 1
    progress = np.floor(N_LEARNING_BINS * position / np.maximum(valid.sum(axis=1, keepdims=True), 1)).astype(int)
    counts = _grid_counts('learning_curve', best, valid, np.zeros_like(progress), np.where(valid, progress, -1),
                          1, N_LEARNING_BINS)
    counts.update({name: _ratio(values, mask) for name, (values, mask) in _bandit_signals(dataset, best).items()})
    return counts


def _bandit_scalar_panels() -> list[Panel]:
    return [
        Panel('p_best', BANDIT_SCALARS['p_best']),
        Panel('switch_lose', BANDIT_SCALARS['switch_lose'], min_count=MIN_COUNT),
        Panel('stay_win', BANDIT_SCALARS['stay_win'], min_count=MIN_COUNT),
        Panel('reward_rate', BANDIT_SCALARS['reward_rate']),
    ]


def _learning_curve_panel() -> Panel:
    return Panel('learning_curve', 'P(Best Arm) | Block Progress',
                 col_labels=[f'{100 * i // N_LEARNING_BINS}–{100 * (i + 1) // N_LEARNING_BINS}%' for i in range(N_LEARNING_BINS)],
                 xlabel='Block progress (share of trials)', min_count=MIN_COUNT, category='learning')


# reward history (rewards at t, t - 1, t - 2; + above bins['history_threshold']) -> 4 r_t + 2 r_{t-1} + r_{t-2}
HISTORY_PATTERNS = {'+++': 7, '++−': 6, '+−−': 4, '−−−': 0, '−−+': 1, '−++': 3}


def _history_threshold(dataset: SpiceDataset) -> float:
    """The mean reward before a switch (r_t of the trials whose next choice is another arm), from the real data;
    0.5 for binary rewards (+ = rewarded)."""
    choices, rewards = choices_and_rewards(dataset)
    if _binary_rewards(rewards):
        return 0.5
    decided = ~np.isnan(choices[:, 1:]) & ~np.isnan(choices[:, :-1])
    switch = choices[:, 1:] != choices[:, :-1]
    return float(np.nanmean(rewards[:, :-1][decided & switch]))


def _binary_rewards(rewards: np.ndarray) -> bool:
    return bool(np.isin(rewards[~np.isnan(rewards)], (0., 1.)).all())


def _history_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """P(Switch at t + 1) by the pattern of the rewards at t, t - 1, t - 2 (HISTORY_PATTERNS; the two alternating
    patterns are left out)."""
    choices, rewards = choices_and_rewards(dataset)
    valid = ~np.isnan(choices)
    positive = (rewards > bins['history_threshold']).astype(int)
    code = 4 * positive[:, 2:-1] + 2 * positive[:, 1:-2] + positive[:, :-3]
    lookup = np.full(8, -1)
    lookup[list(HISTORY_PATTERNS.values())] = np.arange(len(HISTORY_PATTERNS))
    decided = valid[:, 3:] & valid[:, 2:-1] & valid[:, 1:-2] & valid[:, :-3]
    switch = (choices[:, 3:] != choices[:, 2:-1]).astype(float)
    return _grid_counts('switch_history', switch, decided, np.zeros_like(code), lookup[code], 1, len(HISTORY_PATTERNS))


def _history_panel(bins: dict) -> Panel:
    meaning = ('+: rewarded, −: not rewarded' if bins.get('history_binary')
               else f'+: above {bins["history_threshold"]:.2f}, the mean reward before a switch')
    return Panel('switch_history', 'P(Switch) | Reward History', col_labels=list(HISTORY_PATTERNS),
                 xlabel=f'Rewards at t, t − 1, t − 2 ({meaning})', min_count=MIN_COUNT, category='learning')


def _bandit_bins(dataset: SpiceDataset) -> dict:
    _, rewards = choices_and_rewards(dataset)
    return {**_run_bins(dataset), 'history_threshold': _history_threshold(dataset),
            'history_binary': _binary_rewards(rewards)}


def _run_state(dataset: SpiceDataset):
    """The decision at t + 1 (switch = another arm than at t) for t >= 1, with the reward change r_t - r_{t-1} and the
    length of the current run at t (consecutive choices of the arm chosen at t, t included)."""
    choices, rewards = choices_and_rewards(dataset)
    valid = ~np.isnan(choices)
    run = np.full_like(choices, np.nan)
    current = np.ones(choices.shape[0])
    for t in range(choices.shape[1]):
        if t > 0:
            current = np.where(choices[:, t] == choices[:, t - 1], current + 1., 1.)
        run[:, t] = np.where(valid[:, t], current, np.nan)
    switch = (choices[:, 2:] != choices[:, 1:-1]).astype(float)
    decided = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    return switch, decided, rewards[:, 1:-1] - rewards[:, :-2], run[:, 1:-1]


def _run_bins(dataset: SpiceDataset) -> dict:
    """Run lengths: integer bins; reward change: its values if there are at most N_CHANGE_BINS (binary rewards),
    else quantile bins."""
    _, decided, change, run = _run_state(dataset)
    values = np.unique(change[decided])
    bins = dict(run=_integer_edges(run[decided], n_bins=6))
    if len(values) <= N_CHANGE_BINS:
        bins['reward_change_values'] = [float(value) for value in values]
    else:
        bins['reward_change'] = _quantile_edges(change[decided], N_CHANGE_BINS)
    return bins


def _run_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Rows: reward change r_t - r_{t-1}; columns: repeats of the current choice (run length), as braun2018's repeats."""
    switch, decided, change, run = _run_state(dataset)
    if 'reward_change_values' in bins:
        rows = np.full(change.shape, -1)
        for index, value in enumerate(bins['reward_change_values']):
            rows[np.isclose(change, value)] = index
        n_rows = len(bins['reward_change_values'])
    else:
        rows = _bin_index(change, bins['reward_change'], closed_last=True)
        n_rows = len(bins['reward_change']) - 1
    cols = _bin_index(run, bins['run'])
    return _grid_counts('switch_reward_repeats', switch, decided, rows, cols, n_rows, len(bins['run']) - 1)


def _run_panel(bins: dict) -> Panel:
    if 'reward_change_values' in bins:
        labels = [f'{value:+g}' for value in bins['reward_change_values']]
    else:
        labels = _range_labels(bins['reward_change'])
    return Panel('switch_reward_repeats', 'P(Switch) | Reward Change × Repeats',
                 row_labels=labels, col_labels=_integer_labels(bins['run']),
                 xlabel='Repeats of the current choice', ylabel='Reward change r$_t$ − r$_{t-1}$', min_count=MIN_COUNT,
                 category='choice')


N_CHANGE_BINS = 5


def _chose(choices: np.ndarray, arm: np.ndarray) -> np.ndarray:
    best = (choices == arm).astype(float)
    best[np.isnan(choices)] = np.nan
    return best


@lru_cache
def _dezfouli_probabilities() -> torch.Tensor:
    from weinhardt2026.studies.dezfouli2019.benchmarking_dezfouli2019 import session_reward_probabilities
    return session_reward_probabilities()


def _dezfouli_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Best arm: the higher reward probability of the session (from the raw data's condition)."""
    choices, _ = choices_and_rewards(dataset)
    metadata = dataset.xs[:, :, 0, -3:].nan_to_num(-1).max(dim=1).values.long()   # trial 0 may be padded
    probabilities = _dezfouli_probabilities()[metadata[:, -1], metadata[:, 0]]
    counts = _bandit_counts(dataset, _chose(choices, probabilities.argmax(dim=-1).numpy()[:, None]))
    counts.update(_run_counts(dataset, bins))
    counts.update(_history_counts(dataset, bins))
    return counts


@lru_cache
def _payout_schedule(study: str) -> np.ndarray:
    """(n_sessions, n_trials, n_arms) outcome of every arm on every trial, aligned with the study's dataset."""
    module = load_study_module(study)
    return module.get_reward_schedule(module.PATH_DATA).numpy()


def _eckstein_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Best arm: the highest payout on the trial. Cyclic sequence: 4 consecutive choices that visit all arms
    in one rotational direction (each step +1 or each step -1 mod 4); counted per block."""
    choices, _ = choices_and_rewards(dataset)
    payouts = _payout_schedule('eckstein2026')[:, :choices.shape[1]]
    counts = _bandit_counts(dataset, _chose(choices, payouts.argmax(axis=-1)))

    n_arms = dataset.n_actions
    step = (choices[:, 1:] - choices[:, :-1]) % n_arms
    rotation = (step == 1) | (step == n_arms - 1)
    window = n_arms - 1
    cyclic = np.ones((choices.shape[0], step.shape[1] - window + 1), dtype=bool)
    for k in range(window):
        cyclic &= rotation[:, k:k + cyclic.shape[1]] & (step[:, k:k + cyclic.shape[1]] == step[:, :cyclic.shape[1]])
    has_trials = (~np.isnan(choices)).sum(axis=1) > n_arms
    counts['cyclic'] = (cyclic.sum(axis=1).astype(float), has_trials.astype(float))
    counts.update(_run_counts(dataset, bins))
    counts.update(_history_counts(dataset, bins))
    return counts


def _ganesh_contrast(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray]:
    """Absolute contrast difference (NaN where padded) and whether the left side has the higher contrast."""
    choices, _ = choices_and_rewards(dataset)
    contrast = dataset.xs[:, :, 0, 2 * dataset.n_actions].numpy()
    return np.where(np.isnan(choices), np.nan, np.abs(contrast)), contrast > 0


def _ganesh_bins(dataset: SpiceDataset) -> dict:
    abs_contrast, _ = _ganesh_contrast(dataset)
    abs_contrast = abs_contrast[~np.isnan(abs_contrast)]
    # the task's two conditions: low |contrast difference| (uniform in 0-0.1) and high (0.3-0.45)
    return dict(contrast=[0., 0.2, float(abs_contrast.max())])


def _ganesh_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Best arm: the side the block's contingency favors (higher- or lower-contrast side, read from the
    replayed outcomes, so the same for real and simulated behavior). The bandit statistics also per |contrast
    difference| of trial t (contrast_scalars) and per contingency (contingency_scalars; 100/0: the block's share of
    rewarded high-contrast trials beyond 0.5 +- 0.3), one column per statistic (as the single statistics above them);
    switch_lose and stay_win by the feedback trial t."""
    choices, _ = choices_and_rewards(dataset)
    valid = ~np.isnan(choices)
    abs_contrast, left_is_high = _ganesh_contrast(dataset)
    schedule = _payout_schedule('ganesh2024a')[:, :choices.shape[1]]
    reward_high = np.where(left_is_high, schedule[..., 0], schedule[..., 1])
    share_high = _ratio(reward_high, valid)[0] / np.maximum(valid.sum(axis=1), 1)
    best = ((choices == 0) == left_is_high) == (share_high > 0.5)[:, None]
    best = np.where(valid, best.astype(float), np.nan)

    counts = _bandit_counts(dataset, best)
    contrast = _bin_index(abs_contrast, bins['contrast'], closed_last=True)
    contingency = _broadcast_rows((np.abs(share_high - 0.5) > 0.3).astype(int), valid.shape)
    for col, (values, mask) in enumerate(_bandit_signals(dataset, best).values()):
        for row in range(len(bins['contrast']) - 1):
            counts[f'contrast_scalars[{row},{col}]'] = _ratio(values, mask & (contrast == row))
        for row in range(len(GANESH_CONTINGENCIES)):
            counts[f'contingency_scalars[{row},{col}]'] = _ratio(values, mask & (contingency == row))
    return counts


GANESH_CONTINGENCIES = ['70/30', '100/0']


def _ganesh_panels(bins: dict) -> list[Panel]:
    edges = bins['contrast']
    statistics = list(BANDIT_SCALARS.values())
    by_statistic = [
        Panel('contrast_scalars', 'Summary Statistics | |Contrast Difference|', col_labels=statistics,
              row_labels=['low (0–0.1)', f'high (0.3–{edges[2]:.2f})'],
              ylabel='|Contrast difference| (P(Switch | Lose), P(Stay | Win): of the feedback trial)',
              min_count=MIN_COUNT),
        Panel('contingency_scalars', 'Summary Statistics | Contingency', col_labels=statistics,
              row_labels=GANESH_CONTINGENCIES, ylabel='Contingency (favoured / other item)', min_count=MIN_COUNT),
    ]
    return _bandit_scalar_panels() + by_statistic + [_learning_curve_panel()]


# ── Kolff 2025: grooming interactions (group models) ───────────────────────────────────────
# Decision events: the focal ape acts, from the second event on; groom = its act is grooming
# (as in studies/kolff2025/simulation_kolff2025.py; the partner's acts are replayed).

def _kolff_counts(dataset: SpiceDataset, bins: dict) -> dict:
    from weinhardt2026.studies.kolff2025.simulation_kolff2025 import COLUMNS_PARTNER, COLUMNS_SELF, SELF_COLUMNS
    xs = dataset.xs[:, :, 0].numpy()
    valid = ~np.isnan(xs[..., 0])
    own = np.nan_to_num(xs[..., COLUMNS_SELF])
    partner = np.nan_to_num(xs[..., COLUMNS_PARTNER])
    category = {name: index for index, name in enumerate(c.split('_', 1)[1] for c in SELF_COLUMNS)}

    decision = np.zeros_like(valid)
    decision[:, 1:] = valid[:, 1:] & (own[:, 1:].sum(axis=-1) > 0)
    groom = np.where(decision, own[..., category['groom']], np.nan)
    previous_partner = np.zeros_like(partner)
    previous_partner[:, 1:] = partner[:, :-1]
    previous_own_groom = np.zeros_like(valid)
    previous_own_groom[:, 1:] = own[:, :-1, category['groom']] == 1

    groomed = groom == 1
    first = groomed.argmax(axis=1)
    acts_before = np.cumsum(decision, axis=1) - decision
    any_groom = groomed.any(axis=1)
    latency = np.where(any_groom, acts_before[np.arange(len(first)), first], 0.)
    return {
        'p_groom': _ratio(groom, decision),
        'groom_partner_solicitation': _ratio(groom, previous_partner[..., category['grooming_solicitation']] == 1),
        'groom_partner_preparation': _ratio(groom, (previous_partner[..., category['reposition_body']] == 1)
                                            | (previous_partner[..., category['grooming_process']] == 1)),
        'groom_partner_groom': _ratio(groom, previous_partner[..., category['groom']] == 1),
        'groom_own_groom': _ratio(groom, previous_own_groom),
        'first_groom_latency': (latency, any_groom.astype(float)),
    }


def _kolff_panels(bins: dict) -> list[Panel]:
    return [
        Panel('p_groom', 'P(Groom)'),
        Panel('groom_partner_solicitation', 'P(Groom | Partner Solicited)', min_count=MIN_COUNT),
        Panel('groom_partner_preparation', 'P(Groom | Partner Prepared)', min_count=MIN_COUNT),
        Panel('groom_partner_groom', 'P(Groom | Partner Groomed)', min_count=MIN_COUNT),
        Panel('groom_own_groom', 'P(Groom | Own Groom)', min_count=MIN_COUNT),
        Panel('first_groom_latency', 'Own Acts Before First Groom'),
    ]


# ── Predictive inference scored by a likelihood (bruckner2025, foucault2026) ───────────────
# The models sample their responses from the likelihood they are fitted with, so their behavior is compared on the
# statistics of the task's literature: the single-trial learning rate (update / prediction error) and how often the
# response stays put, by the size of the prediction error, per condition.

LEARNING_RATE_CLIP = (-0.5, 1.5)    # single-trial learning rates outside are clipped (tiny prediction errors)
N_ERROR_BINS = 5


def _learning_rate(update: np.ndarray, error: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, np.clip(update / np.where(mask, error, 1.), *LEARNING_RATE_CLIP), np.nan)


def _error_labels(edges: list, unit: str) -> list[str]:
    return [f'{low:.0f}–{high:.0f}{unit}' for low, high in zip(edges[:-1], edges[1:])]


def _bruckner_signals(dataset: SpiceDataset) -> dict:
    """Pixels: bucket b_t, update a_t = b_{t+1} - b_t, prediction error delta_t = x_t - b_t, push y_t = z_{t+1} - b_t
    (0 on a block's first trial, as in the models); push condition per trial."""
    from weinhardt2026.studies.bruckner2025.spice_bruckner2025 import CONFIG, POSITION_SCALE
    xs, ys = dataset.xs[:, :, 0].numpy(), dataset.ys[:, :, 0].numpy()
    ai = 1 + dataset.n_reward_features
    column = {name: ai + index for index, name in enumerate(CONFIG.additional_inputs)}
    valid = valid_trials(dataset)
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


def _bruckner_bins(dataset: SpiceDataset) -> dict:
    signals = _bruckner_signals(dataset)
    return dict(error=_quantile_edges(np.abs(signals['error'][signals['valid']]), N_ERROR_BINS))


BRUCKNER_AGE_GROUPS = {1: 'Children', 3: 'Younger adults', 4: 'Older adults'}   # age_group codes (data_processing.py)


@lru_cache
def _bruckner_age_rows() -> np.ndarray:
    """Row (index into BRUCKNER_AGE_GROUPS) per participant index (participants in order of first appearance, as
    csv_to_dataset numbers them)."""
    from weinhardt2026.utils.studies import study_path
    df = pd.read_csv(study_path('bruckner2025', 'data', 'bruckner2025.csv'), usecols=['participant', 'age_group'])
    age = df.groupby('participant', sort=False)['age_group'].first()
    return np.array([list(BRUCKNER_AGE_GROUPS).index(code) for code in age.to_numpy()])


def _bruckner_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Rows: age group; columns: |delta_t| bins. learning_rate_<condition>: a_t / delta_t (|delta_t| >= 1 px);
    move: P(|a_t| >= half a pixel) without push (1 - perseveration); anchoring: the push condition's slope of a_t on
    the push y_t, sum(a y) / sum(y^2) (the push is drawn independently of the prediction error, so the slope is the
    anchoring bias, the benchmark's d)."""
    signals = _bruckner_signals(dataset)
    valid, update, error, push_condition = signals['valid'], signals['update'], signals['error'], signals['push_condition']
    participants = dataset.xs[:, :, 0, -1].nan_to_num(-1).max(dim=1).values.long().numpy()
    rows = _broadcast_rows(_bruckner_age_rows()[participants], valid.shape)
    cols = _bin_index(np.abs(error), bins['error'], closed_last=True)
    n_rows, n_cols = len(BRUCKNER_AGE_GROUPS), len(bins['error']) - 1

    learning_rate = _learning_rate(update, error, valid & (np.abs(error) >= 1.))
    counts = _grid_counts('learning_rate_no_push', learning_rate, valid & ~push_condition, rows, cols, n_rows, n_cols)
    counts.update(_grid_counts('learning_rate_push', learning_rate, valid & push_condition, rows, cols, n_rows, n_cols))
    moved = np.where(valid, (np.abs(update) >= 0.5).astype(float), np.nan)
    counts.update(_grid_counts('move', moved, valid & ~push_condition, rows, cols, n_rows, n_cols))

    push_trials = valid & push_condition
    push = signals['push'] / 300.
    product = np.nan_to_num(update / 300.) * push
    for row in range(n_rows):
        for col in range(n_cols):
            cell = push_trials & (rows == row) & (cols == col)
            counts[f'anchoring[{row},{col}]'] = (np.where(cell, product, 0.).sum(axis=1),
                                                 np.where(cell, push ** 2, 0.).sum(axis=1))
    return counts


def _bruckner_panels(bins: dict) -> list[Panel]:
    labels = _error_labels(bins['error'], ' px')
    ages = list(BRUCKNER_AGE_GROUPS.values())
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


MOVE_THRESHOLD = 3.     # degrees: a paddle displacement above this is a move (a stay is von Mises with 1 degree s.d.)


def _circular_signals(dataset: SpiceDataset) -> dict:
    """Degrees: update u_t = wrap(s_{t+1} - s_t), observed error d_t = wrap(x_t - s_t) (foucault2026, weber2024)."""
    from weinhardt2026.utils.circular_response import sincos_to_degrees, wrap_degrees
    xs, ys = dataset.xs[:, :, 0], dataset.ys[:, :, 0]
    response = sincos_to_degrees(xs[..., 0:2])
    return dict(
        valid=valid_trials(dataset),
        update=wrap_degrees(sincos_to_degrees(ys[..., 0:2]) - response).numpy(),
        error=wrap_degrees(sincos_to_degrees(xs[..., 2:4]) - response).numpy(),
    )


def _error_bins(signals: dict) -> dict:
    return dict(error=_quantile_edges(np.abs(signals['error'][signals['valid']]), N_ERROR_BINS))


def _circular_bins(dataset: SpiceDataset) -> dict:
    return _error_bins(_circular_signals(dataset))


def _circular_counts(signals: dict, bins: dict, rows: np.ndarray, n_rows: int) -> dict:
    """move: P(move) by condition x |d_t|; learning_rate: u_t / d_t on moves (|d_t| >= MOVE_THRESHOLD) by condition
    x |d_t| (the move probability and update curves of Foucault, Weber & Hunt, 2026). signals: valid, update, error."""
    valid, update, error = signals['valid'], signals['update'], signals['error']
    cols = _bin_index(np.abs(error), bins['error'], closed_last=True)
    n_cols = len(bins['error']) - 1
    moved = np.abs(update) > MOVE_THRESHOLD
    counts = _grid_counts('move', np.where(valid, moved.astype(float), np.nan), valid, rows, cols, n_rows, n_cols)
    learning_rate = _learning_rate(update, error, valid & moved & (np.abs(error) >= MOVE_THRESHOLD))
    counts.update(_grid_counts('learning_rate', learning_rate, valid & moved, rows, cols, n_rows, n_cols))
    return counts


def _circular_panels(bins: dict, rows: list[str], condition: str) -> list[Panel]:
    grid = dict(row_labels=rows, col_labels=_error_labels(bins['error'], '°'), xlabel='|Prediction error| (outcome − response)', ylabel=condition,
                min_count=MIN_COUNT)
    return [
        Panel('learning_rate', f'Single-Trial Learning Rate of Moves (Update / Error, Clipped to −0.5…1.5) | {condition} × |Prediction Error|',
              category='learning', **grid),
        Panel('move', f'P(Move) | {condition} × |Prediction Error|', category='choice', **grid),
    ]


def _foucault_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Rows: beam s.d. 10 / 30 degrees."""
    from weinhardt2026.studies.foucault2026.spice_foucault2026 import AI
    rows = np.where(dataset.xs[:, :, 0, AI['hsd']].numpy() > 20, 1, 0)
    return _circular_counts(_circular_signals(dataset), bins, rows, 2)


def _foucault_panels(bins: dict) -> list[Panel]:
    return _circular_panels(bins, ['10°', '30°'], 'Beam s.d.')


def _weber_signals(dataset: SpiceDataset) -> dict:
    """Frame data, per beam (the onset frame, W index 0): update u_t = wrap(s_{t+1} - s_t) between the shield at this
    and at the next onset, observed error d_t = wrap(x_t - s_t) at the onset; a beam needs a next onset."""
    from weinhardt2026.studies.weber2024.spice_weber2024 import AI
    from weinhardt2026.utils.circular_response import wrap_degrees
    onset = dataset.xs[:, :, 0]
    shield, laser = onset[..., AI['shield']], onset[..., AI['laser']]
    shield_next = torch.cat((shield[:, 1:], torch.full_like(shield[:, :1], float('nan'))), dim=1)
    valid = ~torch.isnan(onset[..., 0]) & ~torch.isnan(shield_next)
    return dict(valid=valid.numpy(), update=wrap_degrees(shield_next - shield).numpy(),
                error=wrap_degrees(laser - shield).numpy())


def _weber_response(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray]:
    """Per beam: its duration (s; steps of FRAMES_PER_BIN frames until the next onset, cut at MAX_FRAMES; NaN if
    padded) and the response time (s; the first step after the onset whose move is not 'stay'; NaN if the shield does
    not move during the beam)."""
    from weinhardt2026.studies.weber2024.spice_weber2024 import FRAMES_PER_BIN, FRAMES_PER_SECOND, N_ACTIONS, STAY
    steps_per_second = FRAMES_PER_SECOND / FRAMES_PER_BIN
    xs = dataset.xs.numpy()
    frames = ~np.isnan(xs[..., 0])                                          # (S, T, W)
    moved = frames & (xs[..., :N_ACTIONS].argmax(axis=-1) != STAY)
    moved[..., 0] = False                                                   # the move into the onset frame
    n_frames = frames.sum(axis=-1).astype(float)
    duration = np.where(n_frames > 0, n_frames / steps_per_second, np.nan)
    response = np.where(moved.any(axis=-1), moved.argmax(axis=-1) / steps_per_second, np.nan)
    return duration, response


def _weber_bins(dataset: SpiceDataset) -> dict:
    return _error_bins(_weber_signals(dataset))


def _weber_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """Rows: volatility x stochasticity (change-point rate 1/30 or 1/11 per beam, beam s.d. 10 or 20 degrees).
    response_time: mean response time of the beams with a move, by condition x the observed error |d_t| at the
    onset (what the participant sees when deciding to move)."""
    from weinhardt2026.studies.weber2024.spice_weber2024 import AI
    xs = dataset.xs[:, :, 0].nan_to_num(0.).numpy()
    rows = (2 * xs[..., AI['volatility']] + xs[..., AI['stochasticity']]).astype(int)
    signals = _weber_signals(dataset)
    counts = _circular_counts(signals, bins, rows, 4)
    duration, response = _weber_response(dataset)
    cols = _bin_index(np.abs(signals['error']), bins['error'], closed_last=True)
    counts.update(_grid_counts('response_time', response, signals['valid'] & ~np.isnan(duration), rows, cols, 4,
                               len(bins['error']) - 1))
    return counts


def _weber_panels(bins: dict) -> list[Panel]:
    rows = ['Stable, s.d. 10°', 'Stable, s.d. 20°', 'Volatile, s.d. 10°', 'Volatile, s.d. 20°']
    return _circular_panels(bins, rows, 'Condition') + [
        Panel('response_time', 'Response Time (s) | Condition × |Prediction Error|', row_labels=rows,
              col_labels=_error_labels(bins['error'], '°'), xlabel='|Prediction error| at the beam onset (beam − shield)',
              ylabel='Condition',
              category='choice',
              min_count=MIN_COUNT),
    ]


STUDY_SPECS = {
    'dezfouli2019': StudySpec(counts=_dezfouli_counts, bins=_bandit_bins,
                              panels=lambda bins: _bandit_scalar_panels() + [_learning_curve_panel(), _history_panel(bins),
                                                                              _run_panel(bins)]),
    'ganesh2024a': StudySpec(counts=_ganesh_counts, panels=_ganesh_panels, bins=_ganesh_bins),
    'eckstein2026': StudySpec(   # no learning curve: the payouts drift, there is no block to learn
        counts=_eckstein_counts, bins=_bandit_bins,
        panels=lambda bins: _bandit_scalar_panels() + [Panel('cyclic', 'Cyclic Sequences / Block', hide_top=1),
                                                        _history_panel(bins), _run_panel(bins)]),
    'bustamante2023': StudySpec(counts=_bustamante_counts, panels=_bustamante_panels, bins=_bustamante_bins),
    'braun2018': StudySpec(counts=_braun_counts, panels=_braun_panels, bins=_braun_bins),
    'kolff2025': StudySpec(counts=_kolff_counts, panels=_kolff_panels),
    'bruckner2025': StudySpec(counts=_bruckner_counts, panels=_bruckner_panels, bins=_bruckner_bins),
    'weber2024': StudySpec(counts=_weber_counts, panels=_weber_panels, bins=_weber_bins),
    'foucault2026_changepoint': StudySpec(counts=_foucault_counts, panels=_foucault_panels, bins=_circular_bins),
    'foucault2026_randomwalk': StudySpec(counts=_foucault_counts, panels=_foucault_panels, bins=_circular_bins),
}

STUDIES = tuple(STUDY_SPECS)


# -------------------------------------------------------------------------------------------
# SIMULATION
# -------------------------------------------------------------------------------------------

def _seeds(study: str, kind: str) -> list[int]:
    """Seeds of the final checkpoints of `kind`; [0] for a single fit without checkpoints (kolff2025's benchmark);
    [] for a study without a benchmark."""
    from weinhardt2026.utils.studies import STUDIES as REGISTRY
    if kind == 'Benchmark' and study in REGISTRY and REGISTRY[study]['benchmark'] is None:
        return []
    try:
        return [checkpoint_seed(path) for path in final_checkpoints(study, kind.lower())]
    except (FileNotFoundError, ValueError):
        return [0]


def _model_instances(study: str, models: dict) -> list[tuple[str, int, int, object]]:
    """(model name, instance, seed of the checkpoint, model) for every simulated model."""
    instances = []
    for kind, names in KIND_TO_MODELS.items():
        fits = models[kind] if isinstance(models[kind], (list, tuple)) else [models[kind]]
        seeds = _seeds(study, kind)
        for name in names:
            instances += [(name, instance, seeds[instance], model) for instance, model in enumerate(fits)]
    return sorted(instances, key=lambda item: SIMULATED_MODELS.index(item[0]))


def _set_mode(name: str, model):
    if name.startswith('SPICE'):
        model.eval(use_sindy=name == 'SPICE-EQ')
    else:
        model.eval()


def _generate(study_module, model, dataset: SpiceDataset, seed: int) -> SpiceDataset:
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return study_module.generate(model, dataset)


def _participant_counts(counts: dict, participants: np.ndarray) -> pd.DataFrame:
    """Session counts -> one row per participant: numerators and denominators summed over sessions."""
    columns = {}
    for stat, (numerator, denominator) in counts.items():
        columns[f'{stat}|num'] = numerator
        columns[f'{stat}|den'] = denominator
    df = pd.DataFrame(columns)
    df.insert(0, 'participant_id', participants)
    return df.groupby('participant_id', as_index=False).sum()


def _cache_path(cache_dir: str, name: str, instance: int) -> str:
    return os.path.join(cache_dir, f'{name}_{instance}.csv.gz')


def _simulation_path(study: str, n_runs: int, name: str, instance: int) -> str:
    return results_path(study, 'posterior_predictive', f'simulations_runs{n_runs}', f'{name}_{instance}.npz')


def _checkpoint_stamps(study: str) -> dict[tuple[str, int], str]:
    """'<checkpoint file>@<modification time>' per (model, instance); '' for a fit without checkpoint (kolff2025's
    benchmark). A simulation is re-used only under the same stamp, so a refit model is simulated again."""
    stamps = {}
    for kind, names in KIND_TO_MODELS.items():
        seeds = _seeds(study, kind)
        try:
            paths = final_checkpoints(study, kind.lower())
            kind_stamps = [f'{os.path.basename(path)}@{os.path.getmtime(path):.0f}' for path in paths]
        except (FileNotFoundError, ValueError):
            kind_stamps = [''] * len(seeds)
        for name in names:
            stamps.update({(name, instance): stamp for instance, stamp in enumerate(kind_stamps)})
    return stamps


NAN_CODE = -128   # int8 code of NaN in the saved simulations
# a saved file that cannot be read (e.g. left empty by a job killed while writing): treated as missing
UNREADABLE = (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile)


def _write_atomic(path: str, write: Callable[[str], None]):
    """write(temporary path), then rename to `path`: a killed job leaves no partial file under the final name.
    The temporary name keeps the extension (savez and to_csv choose the format by it)."""
    directory, name = os.path.split(path)
    temporary = os.path.join(directory, f'.tmp{os.getpid()}_{name}')
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _encode(values: np.ndarray) -> np.ndarray:
    """Lossless: int8 if every finite value is an integer in [-127, 127] (actions, binary rewards), else float32."""
    finite = values[np.isfinite(values)]
    if np.all(finite == np.round(finite)) and (finite.size == 0 or (finite.min() >= -127 and finite.max() <= 127)):
        return np.where(np.isfinite(values), values, NAN_CODE).astype(np.int8)
    return values.astype(np.float32)


def _decode(values: np.ndarray) -> np.ndarray:
    if values.dtype == np.int8:
        return np.where(values == NAN_CODE, np.nan, values).astype(np.float32)
    return values


def _save_simulation(path: str, dataset: SpiceDataset, runs: list[SpiceDataset], stamp: str):
    """The runs of one (model, instance): the input columns the simulation changed (all others are the real data's)
    and the targets, losslessly compressed."""
    real_xs = dataset.xs.numpy()
    runs_xs = [run.xs.cpu().numpy() for run in runs]
    assert all(xs.shape == real_xs.shape for xs in runs_xs), 'simulated inputs must have the shape of the real inputs'
    changed = [column for column in range(real_xs.shape[-1])
               if any(not np.array_equal(xs[..., column], real_xs[..., column], equal_nan=True) for xs in runs_xs)]
    arrays = {f'xs_{column}': _encode(np.stack([xs[..., column] for xs in runs_xs])) for column in changed}
    arrays['ys'] = _encode(np.stack([run.ys.cpu().numpy() for run in runs]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_atomic(path, lambda temporary: np.savez_compressed(temporary, columns=np.array(changed, dtype=int),
                                                               stamp=np.array(stamp), **arrays))


def _load_simulation(path: str, dataset: SpiceDataset, stamp: str | None) -> list[SpiceDataset] | None:
    """The saved runs as datasets; None if missing or simulated with another checkpoint (`stamp` None: any)."""
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path) as saved:
            if stamp is not None and str(saved['stamp']) != stamp:
                return None
            columns = {int(column): _decode(saved[f'xs_{column}']) for column in saved['columns']}
            ys = _decode(saved['ys'])
    except UNREADABLE:
        return None
    runs = []
    for run in range(len(ys)):
        xs = dataset.xs.clone()
        for column, values in columns.items():
            xs[..., column] = torch.from_numpy(values[run])
        runs.append(SpiceDataset(xs, torch.from_numpy(ys[run]), n_reward_features=dataset.n_reward_features,
                                 continuous_action=dataset.continuous_action))
    return runs


def simulate_counts(study: str, spec: StudySpec, dataset: SpiceDataset, bins: dict, panels: list[Panel], n_runs: int,
                    recount: bool, resimulate: bool, keep_simulations: bool = False,
                    only_seeds: list[int] | None = None) -> pd.DataFrame:
    """Per (model, instance, seed, run, participant) counts of every statistic, Real included (instance 0, run 0).

    Two layers per (model, instance):
        simulations_runs<N>/        the simulated runs (_save_simulation); re-used while the checkpoint is unchanged,
                                    re-simulated with `resimulate`; `keep_simulations` re-uses them after a refit
                                    too (small changes). The models are only loaded to simulate.
        cache_runs<N>_bins<hash>/   the counts of these runs for these bins; re-used if newer than the simulation and
                                    holding every statistic of `panels`, counted again with `recount` (needed for a
                                    changed definition under the same statistic name).
    `only_seeds`: only the instances whose checkpoint seed is listed (one cluster job per seed; scored afterwards by a
    run without it, which re-uses both layers).
    """
    study_module = load_study_module(study)
    participants = dataset.xs[:, :, 0, -1].nan_to_num(-1).max(dim=1).values.long().numpy()
    bins_hash = hashlib.sha1(json.dumps(bins, sort_keys=True).encode()).hexdigest()[:8]   # cell counts depend on the bins
    cache_dir = results_path(study, 'posterior_predictive', f'cache_runs{n_runs}_bins{bins_hash}')
    os.makedirs(cache_dir, exist_ok=True)
    columns = [f'{stat}|{part}' for panel in panels for stat in panel.stats for part in ('num', 'den')]
    stamps = _checkpoint_stamps(study)
    seeds = {(name, instance): _seeds(study, kind)[instance]
             for kind, names in KIND_TO_MODELS.items() for name in names for instance in range(len(_seeds(study, kind)))}
    models = {}

    def cached_counts(name: str, instance: int):
        path, simulation = _cache_path(cache_dir, name, instance), _simulation_path(study, n_runs, name, instance)
        if recount or resimulate or not os.path.isfile(path) or not os.path.isfile(simulation) \
                or os.path.getmtime(path) < os.path.getmtime(simulation):
            return None
        try:
            with np.load(simulation) as saved:
                if not keep_simulations and str(saved['stamp']) != stamps[name, instance]:
                    return None
            df = pd.read_csv(path)
        except UNREADABLE:
            return None
        return df if set(columns) <= set(df.columns) else None

    def simulate(name: str, instance: int) -> list[SpiceDataset]:
        if not models:
            models.update({(model_name, model_instance): model for model_name, model_instance, _, model
                           in _model_instances(study, study_module.load_models(dataset))})
        model = models[name, instance]
        print(f'{study}: simulating {name} instance {instance} (seed {seeds[name, instance]}), {n_runs} runs', flush=True)
        _set_mode(name, model)
        runs = [_generate(study_module, model, dataset, seed=run) for run in range(n_runs)]
        _save_simulation(_simulation_path(study, n_runs, name, instance), dataset, runs, stamps[name, instance])
        return runs

    frames = [_participant_counts(spec.counts(dataset, bins), participants).assign(model='Real', instance=0, seed=0, run=0)]
    for name, instance in sorted(stamps, key=lambda key: (SIMULATED_MODELS.index(key[0]), key[1])):
        if only_seeds is not None and seeds[name, instance] not in only_seeds:
            continue
        df = cached_counts(name, instance)
        if df is None:
            runs = None if resimulate else _load_simulation(_simulation_path(study, n_runs, name, instance), dataset,
                                                            None if keep_simulations else stamps[name, instance])
            if runs is None:
                runs = simulate(name, instance)
            df = pd.concat([_participant_counts(spec.counts(run, bins), participants).assign(run=index)
                            for index, run in enumerate(runs)], ignore_index=True)
            df = df.assign(model=name, instance=instance, seed=seeds[name, instance])
            _write_atomic(_cache_path(cache_dir, name, instance), lambda temporary: df.to_csv(temporary, index=False))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# -------------------------------------------------------------------------------------------
# SCORES
# -------------------------------------------------------------------------------------------

def _values(df: pd.DataFrame, stat: str, min_count: int) -> pd.Series:
    """Ratio numerator / denominator, NaN below `min_count`."""
    denominator = df[f'{stat}|den']
    return (df[f'{stat}|num'] / denominator.where(denominator > 0)).where(denominator >= min_count)


def _pooled(df: pd.DataFrame, panels: list[Panel]) -> pd.DataFrame:
    """Participant values pooled over the rows of `df` (runs, instances): one row per participant."""
    sums = df.groupby('participant_id').sum(numeric_only=True)
    return pd.DataFrame({stat: _values(sums, stat, panel.min_count) for panel in panels for stat in panel.stats})


def _nrmse(real: pd.Series, simulated: pd.Series) -> float:
    paired = pd.concat([real, simulated], axis=1, join='inner').dropna().to_numpy()
    if len(paired) < MIN_PARTICIPANTS or paired[:, 0].std(ddof=1) == 0:
        return np.nan
    return float(np.sqrt(np.mean((paired[:, 1] - paired[:, 0]) ** 2)) / paired[:, 0].std(ddof=1))


def score_discrete(df: pd.DataFrame, panels: list[Panel]) -> pd.DataFrame:
    """nRMSE per (model, instance, panel, statistic); statistic 'all' = mean over the panel's statistics,
    panel 'all' = mean over the panels."""
    real = _pooled(df[df['model'] == 'Real'], panels)
    rows = []
    for (model, instance, seed), simulated in df[df['model'] != 'Real'].groupby(['model', 'instance', 'seed']):
        simulated = _pooled(simulated, panels)
        panel_scores = []
        for panel in panels:
            stat_scores = [_nrmse(real[stat], simulated[stat]) for stat in panel.stats]
            rows += [dict(model=model, instance=instance, seed=seed, panel=panel.name, statistic=stat, nrmse=score)
                     for stat, score in zip(panel.stats, stat_scores)]
            panel_score = np.nanmean(stat_scores) if np.isfinite(stat_scores).any() else np.nan
            if panel.is_grid:
                rows.append(dict(model=model, instance=instance, seed=seed, panel=panel.name, statistic='all', nrmse=panel_score))
            panel_scores.append(panel_score)
        rows.append(dict(model=model, instance=instance, seed=seed, panel='all', statistic='all', nrmse=np.nanmean(panel_scores)))
    return pd.DataFrame(rows)


def summarize(scores_instances: pd.DataFrame, value: str) -> pd.DataFrame:
    return scores_instances.groupby(['model', 'panel', 'statistic'], sort=False)[value].agg(['mean', 'std']).reset_index()


# -------------------------------------------------------------------------------------------
# PLOTS
# -------------------------------------------------------------------------------------------

def _style(ax, models: list[str], show_xticks: bool):
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models if show_xticks else [], rotation=35, ha='right', fontsize=7)
    ax.tick_params(axis='y', labelsize=7)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def _draw(ax, violins: dict, dots: pd.DataFrame, models: list[str], jitter: pd.Series, dot_size: float = 6):
    """Violins (values per model), participant dots (columns of `dots`) joined as in DOT_LINKS."""
    positions = {model: index for index, model in enumerate(models)}
    for model, values in violins.items():
        values = values[~np.isnan(values)]
        if len(values) == 0:
            continue
        x = positions[model]
        if np.ptp(values) > 0:
            body = ax.violinplot(values, positions=[x], widths=0.8, showextrema=False)['bodies'][0]
            body.set_facecolor(to_rgba(COLORS[model], 0.3))
            body.set_edgecolor('black')   # outline: tells the violin apart from the participant lines behind it
            body.set_linewidth(0.4)
            body.set_zorder(ZORDER['violins'])
        ax.hlines(np.median(values), x - 0.3, x + 0.3, color=COLORS[model], linewidth=1.6, zorder=ZORDER['medians'])

    columns = [model for model in MODEL_ORDER if model in dots.columns and model in positions]
    offsets = jitter.reindex(dots.index).fillna(0.)
    for model, partner in DOT_LINKS.items():
        if model not in columns or partner not in columns:
            continue
        paired = dots[[model, partner]].dropna()
        x = np.array([positions[model], positions[partner]])[None, :] + offsets.reindex(paired.index).to_numpy()[:, None]
        ax.plot(x.T, paired.to_numpy().T, color='#9a9a9a', linewidth=0.35, alpha=0.3,
                zorder=ZORDER['lines'])
    for model in columns:
        values = dots[model].dropna()
        ax.scatter(positions[model] + offsets.reindex(values.index).to_numpy(), values, s=dot_size,
                   color=COLORS[model], alpha=0.75, linewidths=0, zorder=ZORDER['dots'])


def _score_text(scores: pd.DataFrame, panel: str, statistic: str, models: list[str]) -> dict:
    table = scores[(scores['panel'] == panel) & (scores['statistic'] == statistic)].set_index('model')
    return {model: table.loc[model, 'mean'] for model in models if model in table.index}


def _format(value: float) -> str:
    return '–' if value is None or np.isnan(value) else f'{value:.2f}'


def _add_headroom(ax, fraction: float = 0.15):
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + fraction * (top - bottom))


def _annotate_scores(ax, scores: pd.DataFrame, panel: str, statistic: str, models: list[str], fontsize: float = 7):
    """Each model's nRMSE vs Real for this statistic, at the top of the axes above its violin."""
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    for model, value in _score_text(scores, panel, statistic, models).items():
        ax.text(models.index(model), 0.985, _format(value), transform=transform, ha='center', va='top',
                fontsize=fontsize, color='#333333')


def _save(fig, path: str):
    for extension in ('png', 'pdf'):
        fig.savefig(f'{path}.{extension}', bbox_inches='tight', dpi=200)
    plt.close(fig)


CAPTION = ('Violins: participants × runs × instances (Real: participants). Dots: participants (models: pooled over '
           'instances and runs), each model joined to Real, SPICE-RNN to SPICE-EQ. nRMSE: RMSE to Real across participants '
           '/ SD(Real), mean over instances, lower is better.')


CELL_WIDTH, CELL_HEIGHT, SECTION_HEADER = 1.7, 1.5, 0.75   # inches


def _scores_line(scores: pd.DataFrame, panel: str, models: list[str]) -> str:
    return '   '.join(f'{model} {_format(value)}' for model, value in _score_text(scores, panel, 'all', models).items())


def _sections(panels: list[Panel]) -> list[tuple[str, list[Panel]]]:
    """(name, panels) per figure section, in the order of CATEGORIES: the single statistics together ('summary'),
    then one section per grid (stable within a category)."""
    scalars = [panel for panel in panels if not panel.is_grid]
    grids = sorted([panel for panel in panels if panel.is_grid], key=lambda panel: CATEGORIES.index(panel.category))
    return ([('summary', scalars)] if scalars else []) + [(panel.name, [panel]) for panel in grids]


def plot_discrete(df: pd.DataFrame, panels: list[Panel], scores: pd.DataFrame, study: str, output_dir: str,
                  clean: bool = False):
    """One figure with every panel (ppc.png/.pdf) and one per section (sections/ppc_<section>.png/.pdf): the single
    statistics together, then one section per grid, ordered summary statistics, learning, choosing (Panel.category);
    cells of the same size. Annotated: each model's nRMSE per cell, per category (section title; a single statistic's
    cell is its category) and the mean over categories (figure title; the score of the model evaluation). With
    *clean*, also without titles, labels, scores and caption (<name>_clean)."""
    models = [model for model in MODEL_ORDER if (df['model'] == model).any()]
    run_values = {}   # model -> per (participant, run, instance) values of every statistic
    for model in models:
        rows = df[df['model'] == model]
        run_values[model] = pd.DataFrame({'participant_id': rows['participant_id'].to_numpy(),
                                          **{stat: _values(rows, stat, panel.min_count).to_numpy()
                                             for panel in panels for stat in panel.stats}})
    dots = {model: _pooled(df[df['model'] == model], panels) for model in models}
    participants = dots['Real'].index
    jitter = pd.Series(np.random.default_rng(0).uniform(-0.12, 0.12, len(participants)), index=participants)

    def draw_stat(ax, stat, panel):
        """Only the participants with a real value in this cell (a simulated participant lands in almost every cell
        over the runs); without the `panel.hide_top` highest real values."""
        real = dots['Real'][stat].dropna()
        present = real.drop(real.nlargest(panel.hide_top).index).index
        _draw(ax, {model: values.loc[values['participant_id'].isin(present), stat].to_numpy()
                   for model, values in run_values.items()},
              pd.DataFrame({model: values[stat] for model, values in dots.items()}).reindex(present), models, jitter,
              dot_size=4)

    def draw_scalars(subfig, scalars: list[Panel], n_cols: int, annotated: bool):
        axes = subfig.subplots(int(np.ceil(len(scalars) / n_cols)), n_cols, squeeze=False)
        for ax, scalar in zip(axes.flat, scalars):
            draw_stat(ax, scalar.name, scalar)
            _add_headroom(ax, fraction=0.2)
            _style(ax, models, show_xticks=True)
            if annotated:
                _annotate_scores(ax, scores, scalar.name, scalar.name, models, fontsize=5.5)
                ax.set_title(scalar.title, fontsize=8)
        for ax in axes.flat[len(scalars):]:
            ax.set_visible(False)
        if annotated:
            subfig.suptitle('Summary statistics (nRMSE per panel above the violins)', fontsize=9, fontweight='bold')

    def draw_grid(subfig, panel: Panel, n_cols: int, annotated: bool):
        n_rows = len(panel.row_labels)
        axes = subfig.subplots(n_rows, n_cols, sharey=True, squeeze=False)
        for row in range(n_rows):
            for col in range(n_cols):
                ax = axes[row, col]
                if col >= len(panel.col_labels):
                    ax.set_visible(False)
                    continue
                draw_stat(ax, panel.stat(row, col), panel)
                _style(ax, models, show_xticks=row == n_rows - 1)
                if annotated:
                    _annotate_scores(ax, scores, panel.name, panel.stat(row, col), models, fontsize=5)
                    if row == 0:
                        ax.set_title(panel.col_labels[col], fontsize=7.5)
                    if col == 0 and panel.row_labels[row]:
                        ax.set_ylabel(panel.row_labels[row], fontsize=7.5)
        _add_headroom(axes[0, 0], fraction=0.2)   # shared y-axis: once for all cells
        if annotated:
            subfig.suptitle(f'{panel.title}\nnRMSE, mean over cells: {_scores_line(scores, panel.name, models)}',
                            fontsize=9, fontweight='bold')
            if panel.xlabel:
                subfig.supxlabel(panel.xlabel, fontsize=8)
            if panel.ylabel:
                subfig.supylabel(panel.ylabel, fontsize=8)

    def figure(sections: list[tuple[str, list[Panel]]], path: str, title: str, annotated: bool):
        grid_cols = [len(section[0].col_labels) for name, section in sections if name != 'summary']
        scalar_counts = [len(section) for name, section in sections if name == 'summary']
        n_cols = max(grid_cols + [min(count, 4) for count in scalar_counts])
        n_rows = [int(np.ceil(len(section) / n_cols)) if name == 'summary' else len(section[0].row_labels)
                  for name, section in sections]
        heights = [rows * CELL_HEIGHT + SECTION_HEADER for rows in n_rows]
        fig = plt.figure(figsize=(n_cols * CELL_WIDTH + 1.2, sum(heights) + 0.8), layout='constrained')
        subfigs = fig.subfigures(len(sections), 1, height_ratios=heights, squeeze=False)[:, 0]
        for subfig, (name, section) in zip(subfigs, sections):
            if name == 'summary':
                draw_scalars(subfig, section, n_cols, annotated)
            else:
                draw_grid(subfig, section[0], n_cols, annotated)
        if annotated:
            fig.suptitle(title, fontsize=11)
            fig.text(0.5, 0.0, CAPTION, ha='center', va='top', fontsize=6.5, color='#555555', wrap=True)
        _save(fig, path + ('' if annotated else '_clean'))

    sections = _sections(panels)
    section_dir = os.path.join(output_dir, 'sections')
    os.makedirs(section_dir, exist_ok=True)
    for name in os.listdir(section_dir):   # sections of earlier panel sets
        os.remove(os.path.join(section_dir, name))
    for annotated in ((True, False) if clean else (True,)):
        figure(sections, os.path.join(output_dir, 'ppc'), f'{study}: posterior predictive checks\n'
               f'nRMSE, mean over categories (reported): {_scores_line(scores, "all", models)}', annotated)
        for section in sections:
            figure([section], os.path.join(section_dir, f'ppc_{section[0]}'),
                   f'{study}: posterior predictive checks', annotated)


# -------------------------------------------------------------------------------------------
# PIPELINE
# -------------------------------------------------------------------------------------------

def run_posterior_predictive(study: str, n_runs: int = N_RUNS, recount: bool = False,
                             resimulate: bool = False, keep_simulations: bool = False,
                             only_seeds: list[int] | None = None) -> pd.DataFrame | None:
    """Simulate (or load the cache), score and plot one study; returns the scores per (model, panel, statistic).
    With `only_seeds`: simulate and count only the instances of these checkpoint seeds, no scores or figure (None)."""
    if only_seeds is not None:
        spec, dataset = STUDY_SPECS[study], load_study_module(study).load_dataset()
        bins = spec.bins(dataset)
        simulate_counts(study, spec, dataset, bins, spec.panels(bins), n_runs, recount, resimulate, keep_simulations,
                        only_seeds)
        print(f'{study}: seeds {only_seeds} simulated; score with a run without --seeds')
        return None

    output_dir = results_path(study, 'posterior_predictive')
    os.makedirs(output_dir, exist_ok=True)

    spec = STUDY_SPECS[study]
    dataset = load_study_module(study).load_dataset()
    bins = spec.bins(dataset)   # from the real data, so always current
    with open(os.path.join(output_dir, 'ppc_bins.json'), 'w') as file:
        json.dump(bins, file, indent=2)
    panels = spec.panels(bins)
    df = simulate_counts(study, spec, dataset, bins, panels, n_runs, recount, resimulate, keep_simulations)
    scores_instances = score_discrete(df, panels)
    value = 'nrmse'
    participants = pd.concat([
        _pooled(df[df['model'] == model], panels).rename_axis('participant_id').reset_index()
        .melt(id_vars='participant_id', var_name='statistic', value_name='value').assign(model=model)
        for model in MODEL_ORDER if (df['model'] == model).any()
    ], ignore_index=True)

    scores = summarize(scores_instances, value)
    scores_instances.to_csv(os.path.join(output_dir, 'ppc_scores_instances.csv'), index=False)
    scores.to_csv(os.path.join(output_dir, 'ppc_scores.csv'), index=False)
    participants[['model', 'participant_id', 'statistic', 'value']].to_csv(os.path.join(output_dir, 'ppc_participants.csv'), index=False)

    plot_discrete(df, panels, scores, study, output_dir, clean=True)

    overview = scores[scores['statistic'] == 'all'].pivot(index='panel', columns='model', values='mean')
    print(f'\n{study}: {value} (mean over instances, lower is better)')
    print(overview.reindex(columns=[model for model in SIMULATED_MODELS if model in overview.columns]).round(3).to_string())
    print(f'Saved to {output_dir}')
    return scores.assign(study=study)


def load_scores(study: str) -> pd.DataFrame:
    """Overall posterior predictive score per (model, seed): columns model, seed, ppc; empty if not computed."""
    path = results_path(study, 'posterior_predictive', 'ppc_scores_instances.csv')
    if not os.path.isfile(path):
        return pd.DataFrame(columns=['model', 'seed', 'ppc'])
    df = pd.read_csv(path)
    df = df[(df['panel'] == 'all') & (df['statistic'] == 'all')]
    return df.rename(columns={'nrmse': 'ppc'})[['model', 'seed', 'ppc']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Posterior predictive checks of every fitted model.')
    parser.add_argument('studies', nargs='+', help=f"study names or 'all' ({', '.join(STUDIES)})")
    parser.add_argument('--n_runs', type=int, default=N_RUNS, help='runs per model instance, seeds 0..n_runs-1')
    parser.add_argument('--recount', action='store_true', help='count the statistics again from the saved simulations')
    parser.add_argument('--resimulate', action='store_true', help='simulate again even if the checkpoints are unchanged')
    parser.add_argument('--keep_simulations', action='store_true',
                        help='re-use the saved simulations even if a checkpoint is newer (refit after a small change)')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='only simulate the instances of these checkpoint seeds (no scores or figure; one job '
                             'per seed, then score with a run without --seeds)')
    args = parser.parse_args()

    for study in (STUDIES if args.studies == ['all'] else args.studies):
        run_posterior_predictive(study, n_runs=args.n_runs, recount=args.recount, resimulate=args.resimulate,
                                 keep_simulations=args.keep_simulations, only_seeds=args.seeds)
