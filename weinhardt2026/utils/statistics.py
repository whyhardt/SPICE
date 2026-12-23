"""Building blocks of the posterior predictive checks: statistics, their figure panels, and the statistics shared by
several studies (bandits, predictive inference). Every study composes its own in studies/<study>/analysis_<study>.py
(`PREDICTIVE_CHECKS`); analysis/evaluation/run_posterior_predictive.py simulates, scores and plots them.

A statistic is a ratio of sums over a participant's trials; `Panel` is one statistic or a grid of them (scored as one
unit).
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from spice import SpiceDataset
from weinhardt2026.utils.task import choices_and_rewards

MIN_COUNT = 5           # decisions of a participant for a conditional probability


COVERAGE = 0.95         # share of the real decisions captured by the grids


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
    category: str = 'summary'   # section of the figure: 'summary' (single statistics), 'learning' or 'choice'

    @property
    def is_grid(self) -> bool:
        """Does the panel hold more than one statistic?

        Returns:
            is_grid (bool): True for a grid of statistics.
        """
        return len(self.row_labels) * len(self.col_labels) > 1

    def stat(self, row: int, col: int) -> str:
        """Name of the statistic in one cell.

        Args:
            row (int): Row of the cell.
            col (int): Column of the cell.

        Returns:
            name (str): '<panel>[<row>,<col>]', or the name of the panel if it has one cell.
        """
        return f'{self.name}[{row},{col}]' if self.is_grid else self.name

    @property
    def stats(self) -> list[str]:
        """Names of all statistics of the panel.

        Returns:
            names (list[str], n_rows * n_cols entries): Names, row by row.
        """
        names = []
        for row in range(len(self.row_labels)):
            for col in range(len(self.col_labels)):
                names.append(self.stat(row, col))
        return names


@dataclass
class PredictiveChecks:
    """counts(dataset, bins) -> {statistic: (numerator, denominator)}, both (n_sessions,);
    bins(real dataset) -> dict (JSON-serializable); panels(bins) -> [Panel];
    rollout(fits, real dataset, output_dir, name) -> None, optional: the study's own figure of simulated trajectories, from one
    Fit per model (weinhardt2026/utils/models.py), written to output_dir."""
    counts: Callable
    panels: Callable
    bins: Callable = lambda dataset: {}
    rollout: Callable | None = None


def ratio(values: np.ndarray, mask: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
    """Sum and number of values per session, from which a mean over any group of sessions follows.

    Args:
        values (np.ndarray, float, (n_sessions, n_trials)): Values; NaN is left out.
        mask (np.ndarray, bool, (n_sessions, n_trials)): Trials to use. None: all.

    Returns:
        numerator (np.ndarray, float, (n_sessions,)): Sum of the values.
        denominator (np.ndarray, float, (n_sessions,)): Number of trials.
    """
    keep = ~np.isnan(values) if mask is None else mask & ~np.isnan(values)
    return np.where(keep, values, 0.).sum(axis=1), keep.sum(axis=1).astype(float)


def bin_index(values: np.ndarray, edges: list, closed_last: bool = False) -> np.ndarray:
    """Sort values into bins; bin i holds edges[i] <= value < edges[i + 1].

    Args:
        values (np.ndarray, float, any): Values.
        edges (list, n_bins + 1 entries): Edges of the bins, ascending.
        closed_last (bool): The last bin holds its upper edge as well.

    Returns:
        index (np.ndarray, int, as `values`): Bin of every value; -1 outside of the bins or for NaN.
    """
    edges = np.asarray(edges, dtype=float)
    index = np.searchsorted(edges, values, side='right') - 1
    if closed_last:
        index[values == edges[-1]] = len(edges) - 2
    index[np.isnan(values) | (index < 0) | (index > len(edges) - 2)] = -1
    return index


def grid_counts(panel: str, values: np.ndarray, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                 n_rows: int, n_cols: int) -> dict:
    """Sums and numbers of values per session (``ratio``) in every cell of a grid.

    Args:
        panel (str): Name of the panel.
        values (np.ndarray, float, (n_sessions, n_trials)): Values.
        mask (np.ndarray, bool, (n_sessions, n_trials)): Trials to use.
        rows (np.ndarray, int, (n_sessions, n_trials)): Row of every trial; -1: none.
        cols (np.ndarray, int, (n_sessions, n_trials)): Column of every trial; -1: none.
        n_rows (int): Number of rows.
        n_cols (int): Number of columns.

    Returns:
        counts (dict, {'<panel>[<row>,<col>]': two arrays (n_sessions,)}): Numerator and denominator of every cell.
    """
    counts = {}
    for row in range(n_rows):
        for col in range(n_cols):
            in_cell = mask & (rows == row) & (cols == col)
            counts[f'{panel}[{row},{col}]'] = ratio(values, in_cell)
    return counts


def integer_edges(values: np.ndarray, n_bins: int, n_single: int = 4) -> list[int]:
    """Bins for integers from their minimum to the COVERAGE quantile: the first `n_single` values get one bin each, the
    rest log-spaced bins (counts like repeats are right-skewed).

    Args:
        values (np.ndarray, int, any): Values.
        n_bins (int): Highest number of bins.
        n_single (int): Number of bins with a single value.

    Returns:
        edges (list[int], up to n_bins + 1 entries): Edges of the bins.
    """
    lower, upper = int(np.min(values)), int(np.floor(np.quantile(values, COVERAGE)))
    singles = np.arange(lower, min(lower + n_single, upper + 1))
    start = lower + len(singles)
    spaced = np.round(np.geomspace(start, upper + 1, n_bins - len(singles) + 1)) if start <= upper else [upper + 1]
    return [int(edge) for edge in np.unique(np.concatenate([singles, spaced]))]


def integer_labels(edges: list[int]) -> list[str]:
    """Labels of integer bins.

    Args:
        edges (list[int], n_bins + 1 entries): Edges of the bins.

    Returns:
        labels (list[str], n_bins entries): '<low>' or '<low>–<high>', both included.
    """
    return [f'{low}' if high - low == 1 else f'{low}–{high - 1}' for low, high in zip(edges[:-1], edges[1:])]


def quantile_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Bins with equally many values over the central COVERAGE of the values.

    Args:
        values (np.ndarray, float, any): Values without NaN.
        n_bins (int): Number of bins.

    Returns:
        edges (list[float], n_bins + 1 entries): Edges of the bins.
    """
    tail = (1 - COVERAGE) / 2
    return [float(edge) for edge in np.quantile(values, np.linspace(tail, 1 - tail, n_bins + 1))]


def range_labels(edges: list, scale: float = 1., digits: int = 2, unit: str = '') -> list[str]:
    """Labels of bins of real numbers.

    Args:
        edges (list, n_bins + 1 entries): Edges of the bins.
        scale (float): Factor for the printed values.
        digits (int): Decimals.
        unit (str): Text after the numbers.

    Returns:
        labels (list[str], n_bins entries): '<low>–<high><unit>'.
    """
    def number(value: float) -> str:
        """An edge as text, with a proper minus sign.

        Args:
            value (float): Edge.

        Returns:
            text (str): Scaled and rounded edge.
        """
        return f'{value * scale:.{digits}f}'.replace('-', '−')
    separator = ' – ' if min(edges) < 0 else '–'
    return [f'{number(low)}{separator}{number(high)}{unit}' for low, high in zip(edges[:-1], edges[1:])]


def broadcast_rows(rows: np.ndarray, shape: tuple) -> np.ndarray:
    """Repeat a row index per session over its trials.

    Args:
        rows (np.ndarray, int, (n_sessions,)): Row of every session.
        shape (tuple): (n_sessions, n_trials).

    Returns:
        rows (np.ndarray, int, (n_sessions, n_trials)): Row of every trial (read-only view).
    """
    return np.broadcast_to(np.asarray(rows)[:, None], shape)


# -------------------------------------------------------------------------------------------
# BANDITS (dataset, best: 1 if the chosen arm is the best arm, NaN where padded)
# Win = reward > 0.5 (payouts are scaled to [0, 1])
# -------------------------------------------------------------------------------------------

N_LEARNING_BINS = 5


BANDIT_SCALARS = {'p_best': 'P(Best Arm)', 'switch_lose': 'P(Switch | Lose)', 'stay_win': 'P(Stay | Win)',
                  'reward_rate': 'Reward Rate (reward / trial)'}


# criteria of the mechanism tree shared by the bandits (analysis/discovery/run_mechanism_tree.py)
BANDIT_CRITERIA = [('P(best arm)', 'statistic', 'p_best'), ('P(stay | win)', 'statistic', 'stay_win'),
                   ('P(switch | lose)', 'statistic', 'switch_lose'), ('reward per trial', 'statistic', 'reward_rate')]


def bandit_signals(dataset: SpiceDataset, best: np.ndarray) -> dict:
    """Values and trials of the scalar bandit statistics, aligned at trial t: the choice at t (p_best, reward_rate) or
    the feedback at t and the choice at t + 1 (switch_lose, stay_win).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.
        best (np.ndarray, float, (n_sessions, n_trials)): 1 where the best arm was chosen, else 0; NaN where padded.

    Returns:
        signals (dict, {statistic: two arrays (n_sessions, n_trials)}): Values (float) and trials to use (bool).
    """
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


def bandit_counts(dataset: SpiceDataset, best: np.ndarray) -> dict:
    """Sums and numbers per session of the scalar bandit statistics and the learning curve.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.
        best (np.ndarray, float, (n_sessions, n_trials)): 1 where the best arm was chosen, else 0; NaN where padded.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator.
    """
    valid = ~np.isnan(choices_and_rewards(dataset)[0])
    position = np.cumsum(valid, axis=1) - 1
    progress = np.floor(N_LEARNING_BINS * position / np.maximum(valid.sum(axis=1, keepdims=True), 1)).astype(int)
    counts = grid_counts('learning_curve', best, valid, np.zeros_like(progress), np.where(valid, progress, -1),
                          1, N_LEARNING_BINS)
    counts.update({name: ratio(values, mask) for name, (values, mask) in bandit_signals(dataset, best).items()})
    return counts


def bandit_scalar_panels() -> list[Panel]:
    """Panels of the scalar bandit statistics.

    Returns:
        panels (list[Panel], 4 entries): P(best arm), P(switch | loss), P(stay | win) and reward rate.
    """
    return [
        Panel('p_best', BANDIT_SCALARS['p_best']),
        Panel('switch_lose', BANDIT_SCALARS['switch_lose'], min_count=MIN_COUNT),
        Panel('stay_win', BANDIT_SCALARS['stay_win'], min_count=MIN_COUNT),
        Panel('reward_rate', BANDIT_SCALARS['reward_rate']),
    ]


def learning_curve_panel() -> Panel:
    """Panel of the learning curve.

    Returns:
        panel (Panel): P(best arm) in N_LEARNING_BINS parts of the block.
    """
    return Panel('learning_curve', 'P(Best Arm) | Block Progress',
                 col_labels=[f'{100 * i // N_LEARNING_BINS}–{100 * (i + 1) // N_LEARNING_BINS}%' for i in range(N_LEARNING_BINS)],
                 xlabel='Block progress (share of trials)', min_count=MIN_COUNT, category='learning')


# reward history (rewards at t, t - 1, t - 2; + above bins['history_threshold']) -> 4 r_t + 2 r_{t-1} + r_{t-2}
HISTORY_PATTERNS = {'+++': 7, '++−': 6, '+−−': 4, '−−−': 0, '−−+': 1, '−++': 3}


def history_threshold(dataset: SpiceDataset) -> float:
    """Reward that separates + from − in the reward history, from the real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        threshold (float): 0.5 for binary rewards, else the mean reward before a switch (trials whose next choice is
            another arm).
    """
    choices, rewards = choices_and_rewards(dataset)
    if binary_rewards(rewards):
        return 0.5
    decided = ~np.isnan(choices[:, 1:]) & ~np.isnan(choices[:, :-1])
    switch = choices[:, 1:] != choices[:, :-1]
    return float(np.nanmean(rewards[:, :-1][decided & switch]))


def binary_rewards(rewards: np.ndarray) -> bool:
    """Are all rewards 0 or 1?

    Args:
        rewards (np.ndarray, float, any): Rewards; NaN is ignored.

    Returns:
        is_binary (bool): True for 0/1 rewards.
    """
    return bool(np.isin(rewards[~np.isnan(rewards)], (0., 1.)).all())


def history_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """P(switch at t + 1) by the pattern of the rewards at t, t - 1, t - 2 (HISTORY_PATTERNS; the two alternating
    patterns are left out).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.
        bins (dict): Bins of ``bandit_bins``.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator per pattern.
    """
    choices, rewards = choices_and_rewards(dataset)
    valid = ~np.isnan(choices)
    positive = (rewards > bins['history_threshold']).astype(int)
    code = 4 * positive[:, 2:-1] + 2 * positive[:, 1:-2] + positive[:, :-3]
    lookup = np.full(8, -1)
    lookup[list(HISTORY_PATTERNS.values())] = np.arange(len(HISTORY_PATTERNS))
    decided = valid[:, 3:] & valid[:, 2:-1] & valid[:, 1:-2] & valid[:, :-3]
    switch = (choices[:, 3:] != choices[:, 2:-1]).astype(float)
    return grid_counts('switch_history', switch, decided, np.zeros_like(code), lookup[code], 1, len(HISTORY_PATTERNS))


def history_panel(bins: dict) -> Panel:
    """Panel of the reward history.

    Args:
        bins (dict): Bins of ``bandit_bins``.

    Returns:
        panel (Panel): P(switch) by reward pattern.
    """
    meaning = ('+: rewarded, −: not rewarded' if bins.get('history_binary')
               else f'+: above {bins["history_threshold"]:.2f}, the mean reward before a switch')
    return Panel('switch_history', 'P(Switch) | Reward History', col_labels=list(HISTORY_PATTERNS),
                 xlabel=f'Rewards at t, t − 1, t − 2 ({meaning})', min_count=MIN_COUNT, category='learning')


def bandit_bins(dataset: SpiceDataset) -> dict:
    """Bins of all bandit statistics, from the real data.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict): Bins of ``run_bins``, 'history_threshold' and 'history_binary'.
    """
    _, rewards = choices_and_rewards(dataset)
    return {**run_bins(dataset), 'history_threshold': history_threshold(dataset),
            'history_binary': binary_rewards(rewards)}


def run_state(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The decision at t + 1 (switch = another arm than at t) for t >= 1 and what preceded it.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        switch (np.ndarray, float, (n_sessions, n_trials - 2)): 1 for a switch, 0 for a stay.
        decided (np.ndarray, bool, (n_sessions, n_trials - 2)): The trials t - 1, t and t + 1 exist.
        reward_change (np.ndarray, float, (n_sessions, n_trials - 2)): r_t - r_{t-1}.
        run (np.ndarray, float, (n_sessions, n_trials - 2)): Consecutive choices of the arm chosen at t, t included.
    """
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


N_CHANGE_BINS = 5


def run_bins(dataset: SpiceDataset) -> dict:
    """Bins of the run length and the reward change.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real data.

    Returns:
        bins (dict): 'run': edges of integer bins; 'reward_change_values': the values of the reward change if there are
            at most N_CHANGE_BINS (binary rewards), else 'reward_change': edges of quantile bins.
    """
    _, decided, change, run = run_state(dataset)
    values = np.unique(change[decided])
    bins = dict(run=integer_edges(run[decided], n_bins=6))
    if len(values) <= N_CHANGE_BINS:
        bins['reward_change_values'] = [float(value) for value in values]
    else:
        bins['reward_change'] = quantile_edges(change[decided], N_CHANGE_BINS)
    return bins


def run_counts(dataset: SpiceDataset, bins: dict) -> dict:
    """P(switch) by reward change (rows) and repeats of the current choice (columns).

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.
        bins (dict): Bins of ``run_bins``.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator per cell.
    """
    switch, decided, change, run = run_state(dataset)
    if 'reward_change_values' in bins:
        rows = np.full(change.shape, -1)
        for index, value in enumerate(bins['reward_change_values']):
            rows[np.isclose(change, value)] = index
        n_rows = len(bins['reward_change_values'])
    else:
        rows = bin_index(change, bins['reward_change'], closed_last=True)
        n_rows = len(bins['reward_change']) - 1
    cols = bin_index(run, bins['run'])
    return grid_counts('switch_reward_repeats', switch, decided, rows, cols, n_rows, len(bins['run']) - 1)


def run_panel(bins: dict) -> Panel:
    """Panel of ``run_counts``.

    Args:
        bins (dict): Bins of ``run_bins``.

    Returns:
        panel (Panel): P(switch) by reward change and repeats.
    """
    if 'reward_change_values' in bins:
        labels = [f'{value:+g}' for value in bins['reward_change_values']]
    else:
        labels = range_labels(bins['reward_change'])
    return Panel('switch_reward_repeats', 'P(Switch) | Reward Change × Repeats',
                 row_labels=labels, col_labels=integer_labels(bins['run']),
                 xlabel='Repeats of the current choice', ylabel='Reward change r$_t$ − r$_{t-1}$', min_count=MIN_COUNT,
                 category='choice')


def chose(choices: np.ndarray, arm: np.ndarray) -> np.ndarray:
    """Was this arm chosen?

    Args:
        choices (np.ndarray, float, (n_sessions, n_trials)): Chosen arms; NaN where padded.
        arm (np.ndarray, int, (n_sessions, n_trials) or broadcastable): Arm of interest, e.g. the best one.

    Returns:
        chosen (np.ndarray, float, (n_sessions, n_trials)): 1 or 0; NaN where padded.
    """
    best = (choices == arm).astype(float)
    best[np.isnan(choices)] = np.nan
    return best


# -------------------------------------------------------------------------------------------
# PREDICTIVE INFERENCE
# The models sample their responses from the likelihood they are fitted with, so their behavior is compared on the
# statistics of the task's literature: the single-trial learning rate (update / prediction error) and how often the
# response stays put, by the size of the prediction error, per condition
# -------------------------------------------------------------------------------------------

LEARNING_RATE_CLIP = (-0.5, 1.5)    # single-trial learning rates outside are clipped (tiny prediction errors)


N_ERROR_BINS = 5


def single_trial_learning_rate(update: np.ndarray, error: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Learning rate of single trials: update / error, clipped to LEARNING_RATE_CLIP.

    Args:
        update (np.ndarray, float, any): Change of the response.
        error (np.ndarray, float, as `update`): Prediction error.
        mask (np.ndarray, bool, as `update`): Trials to compute; the error must not be 0 there.

    Returns:
        learning_rate (np.ndarray, float, as `update`): Learning rate; NaN outside of the mask.
    """
    return np.where(mask, np.clip(update / np.where(mask, error, 1.), *LEARNING_RATE_CLIP), np.nan)


def error_labels(edges: list, unit: str) -> list[str]:
    """Labels of the error bins, without decimals.

    Args:
        edges (list, n_bins + 1 entries): Edges of the bins.
        unit (str): Text after the numbers.

    Returns:
        labels (list[str], n_bins entries): '<low>–<high><unit>'.
    """
    return [f'{low:.0f}–{high:.0f}{unit}' for low, high in zip(edges[:-1], edges[1:])]


def error_bins(signals: dict) -> dict:
    """Quantile bins of the absolute prediction error, from the real data.

    Args:
        signals (dict, 'error' and 'valid': (n_sessions, n_trials)): Signals of the real data.

    Returns:
        bins (dict, N_ERROR_BINS + 1 edges): {'error': edges}.
    """
    return dict(error=quantile_edges(np.abs(signals['error'][signals['valid']]), N_ERROR_BINS))


MOVE_THRESHOLD = 3.     # degrees: a paddle displacement above this is a move (a stay is von Mises with 1 degree s.d.)


def circular_counts(signals: dict, bins: dict, rows: np.ndarray, n_rows: int) -> dict:
    """Statistics of the response updates by condition and absolute error |d_t|: the probability of a move, and the
    learning rate u_t / d_t of the moves with |d_t| >= MOVE_THRESHOLD (as in Foucault, Weber & Hunt, 2026).

    Args:
        signals (dict, 'valid' (bool), 'update' and 'error' (degrees): (n_sessions, n_trials)): Signals of the data.
        bins (dict): Bins of ``error_bins``.
        rows (np.ndarray, int, (n_sessions, n_trials)): Condition of every trial.
        n_rows (int): Number of conditions.

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator per cell of the panels 'move'
            and 'learning_rate'.
    """
    valid, update, error = signals['valid'], signals['update'], signals['error']
    cols = bin_index(np.abs(error), bins['error'], closed_last=True)
    n_cols = len(bins['error']) - 1
    moved = np.abs(update) > MOVE_THRESHOLD
    counts = grid_counts('move', np.where(valid, moved.astype(float), np.nan), valid, rows, cols, n_rows, n_cols)
    learning_rate = single_trial_learning_rate(update, error, valid & moved & (np.abs(error) >= MOVE_THRESHOLD))
    counts.update(grid_counts('learning_rate', learning_rate, valid & moved, rows, cols, n_rows, n_cols))
    return counts


def circular_panels(bins: dict, rows: list[str], condition: str) -> list[Panel]:
    """Panels of ``circular_counts``.

    Args:
        bins (dict): Bins of ``error_bins``.
        rows (list[str], n_rows entries): Labels of the conditions.
        condition (str): Name of the condition.

    Returns:
        panels (list[Panel], 2 entries): Learning rate and probability of a move.
    """
    grid = dict(row_labels=rows, col_labels=error_labels(bins['error'], '°'), xlabel='|Prediction error| (outcome − response)', ylabel=condition,
                min_count=MIN_COUNT)
    return [
        Panel('learning_rate', f'Single-Trial Learning Rate of Moves (Update / Error, Clipped to −0.5…1.5) | {condition} × |Prediction Error|',
              category='learning', **grid),
        Panel('move', f'P(Move) | {condition} × |Prediction Error|', category='choice', **grid),
    ]
