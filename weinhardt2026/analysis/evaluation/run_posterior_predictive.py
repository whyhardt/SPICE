"""
Posterior predictive checks: simulate every fitted model in the study's task and compare the simulated
behavior with the real participants' behavior on summary statistics.

    Every model instance (final seed of GRU, Benchmark, SPICE-EQ, SPICE-RNN) runs the experiment N_RUNS
    times, run r with torch seed r. Every statistic is a ratio of sums over a participant's sessions
    (e.g. P(Switch | cell) = switches in the cell / decisions in the cell); a conditional probability
    needs at least MIN_COUNT decisions of the participant (per run for the violins, over runs for the scores).

    nRMSE per statistic and instance: RMSE across participants between the real value and the instance's
    value pooled over runs, divided by SD(real) across participants; lower is better. A grid of cells
    (e.g. P(Switch | point difference x repeats)) is one panel: its score is the mean over its cells.
    The instance's overall score is the mean over the panels; reported as mean and SD over instances.
    kolff2025's models are group models (one fit for all apes), so their participant values differ only
    through the replayed partner acts.

All blocks of the data are simulated (models: final seeds, weinhardt2026/utils/models.py; simulation:
`generate_behavior` of the study's benchmarking_<study>.py, weinhardt2026/utils/task.py). The statistics per study:
PREDICTIVE_CHECKS in its analysis_<study>.py.

Per study, written to weinhardt2026/studies/<study>/results/posterior_predictive/ (foucault2026: .../<dataset>/):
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
    ppc_rollout*                 only studies with PREDICTIVE_CHECKS.rollout (weber2024): the study's figure of simulated
                                 trajectories, from one seed per model: the seed with the median held-out score in
                                 results/model_evaluation/model_evaluation.csv (else the first seed);
                                 --rollout_spice_seeds: one figure per given SPICE seed (ppc_rollout_seed<k>)

analysis/evaluation/run_model_evaluation.py reads the overall scores (ppc_scores_instances.csv, panel 'all').

Usage:
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py braun2018 dezfouli2019 --n_runs 10
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py --recount      # changed statistic definitions
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py --resimulate
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py weber2024 --rollout   # only the rollout figure
    python weinhardt2026/analysis/evaluation/run_posterior_predictive.py weber2024 --rollout --rollout_spice_seeds 1 7
"""

import os

os.environ.setdefault('TQDM_DISABLE', '1')   # generate_behavior shows a progress bar per run

import argparse
import hashlib
import json
import sys
from functools import partial
import zipfile
from dataclasses import dataclass
from typing import Callable

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.figure import SubFigure
from matplotlib.transforms import blended_transform_factory

from spice import SpiceDataset
from spice.utils.plotting import save_figure
from weinhardt2026.utils.figures import MODEL_COLORS
from weinhardt2026.utils.models import KINDS, MODELS, Fit, checkpoint_seed, final_checkpoints, load_fits
from weinhardt2026.utils.statistics import Panel, PredictiveChecks
from weinhardt2026.utils.studies import analysis_settings, load_dataset, load_study, results_path, run_studies
from weinhardt2026.utils.task import simulate


N_RUNS = 100            # runs per model instance, run r with torch seed r

MODEL_ORDER = ['GRU', 'Benchmark', 'Real', 'SPICE-EQ', 'SPICE-RNN']
DOT_LINKS = {'GRU': 'Real', 'Benchmark': 'Real', 'SPICE-EQ': 'Real', 'SPICE-RNN': 'SPICE-EQ'}   # participant lines
# drawing order, back to front: participant lines, violins, participant dots, medians
ZORDER = {'lines': 1, 'violins': 2, 'dots': 3, 'medians': 4}
SIMULATED_MODELS = [model for model in MODEL_ORDER if model != 'Real']
COLORS = {**MODEL_COLORS, 'Real': '#6b6b6b'}
MIN_PARTICIPANTS = 10   # participants for an nRMSE
CATEGORIES = ('summary', 'learning', 'choice')   # order of the figure's sections (Panel.category)


# -------------------------------------------------------------------------------------------
# SIMULATION
# -------------------------------------------------------------------------------------------

@dataclass
class Instance:
    """One simulated model: `name` (SIMULATED_MODELS) of one final checkpoint."""
    name: str
    index: int      # of the checkpoint among the final seeds; names the saved files
    kind: str
    path: str

    @property
    def seed(self) -> int:
        """Seed of the checkpoint.

        Returns:
            seed (int): Seed.
        """
        return checkpoint_seed(self.path)

    @property
    def stamp(self) -> str:
        """Mark of the checkpoint file. A simulation is re-used only under the same stamp, so a refitted model is
        simulated again.

        Returns:
            stamp (str): '<file name>@<time of the last change>'.
        """
        return f'{os.path.basename(self.path)}@{os.path.getmtime(self.path):.0f}'


def _instances(study: str) -> list[Instance]:
    """All models of a study to simulate.

    Args:
        study (str): Name of the study.

    Returns:
        instances (list[Instance], one entry per model and seed): Instances in the order of SIMULATED_MODELS.
    """
    instances = []
    for kind in KINDS:
        for index, path in enumerate(final_checkpoints(study, kind)):
            for name in MODELS[kind]:
                instances.append(Instance(name, index, kind, path))
    return sorted(instances, key=lambda instance: (SIMULATED_MODELS.index(instance.name), instance.index))


def _participant_counts(counts: dict, participants: np.ndarray) -> pd.DataFrame:
    """Sum the counts of the sessions per participant.

    Args:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator per session.
        participants (np.ndarray, int, (n_sessions,)): Participant of every session.

    Returns:
        df (pd.DataFrame, one row per participant): Columns participant_id and '<statistic>|num', '<statistic>|den'.
    """
    columns = {}
    for stat, (numerator, denominator) in counts.items():
        columns[f'{stat}|num'] = numerator
        columns[f'{stat}|den'] = denominator
    df = pd.DataFrame(columns)
    df.insert(0, 'participant_id', participants)
    return df.groupby('participant_id', as_index=False).sum()


NAN_CODE = -128   # int8 code of NaN in the saved simulations
# a saved file that cannot be read (e.g. left empty by a job killed while writing): treated as missing
UNREADABLE = (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile)


def _write_atomic(path: str, write: Callable[[str], None]):
    """Write a file under a temporary name and rename it, so that a killed job leaves no partial file under the final
    name. The temporary file is removed after an error.

    Args:
        path (str): Final path.
        write (Callable[[str], None]): Function that writes to the path it is given. The temporary name keeps the
            extension (savez and to_csv choose the format by it).
    """
    directory, name = os.path.split(path)
    temporary = os.path.join(directory, f'.tmp{os.getpid()}_{name}')
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _encode(values: np.ndarray) -> np.ndarray:
    """Save memory without loss: int8 if every finite value is an integer in [-127, 127] (actions, binary rewards), else
    float32.

    Args:
        values (np.ndarray, float, any): Values.

    Returns:
        values (np.ndarray, int8 or float32, as given): Encoded values; NaN is NAN_CODE in int8.
    """
    finite = values[np.isfinite(values)]
    if np.all(finite == np.round(finite)) and (finite.size == 0 or (finite.min() >= -127 and finite.max() <= 127)):
        return np.where(np.isfinite(values), values, NAN_CODE).astype(np.int8)
    return values.astype(np.float32)


def _decode(values: np.ndarray) -> np.ndarray:
    """Undo ``_encode``.

    Args:
        values (np.ndarray, int8 or float32, any): Encoded values.

    Returns:
        values (np.ndarray, float32, as given): Values.
    """
    if values.dtype == np.int8:
        return np.where(values == NAN_CODE, np.nan, values).astype(np.float32)
    return values


def _save_simulation(path: str, dataset: SpiceDataset, runs: list[SpiceDataset], stamp: str):
    """Save the runs of one model, compressed: the input columns that the simulation changed (all others are those of
    the real data) and the targets.

    Args:
        path (str): Path of the .npz file.
        dataset (SpiceDataset, xs: (B, T, W, F)): Real data.
        runs (list[SpiceDataset], n_runs entries as `dataset`): Simulated data.
        stamp (str): Stamp of the checkpoint (``Instance.stamp``).

    Raises:
        AssertionError: If a run has another shape than the real data.
    """
    real_xs = dataset.xs.numpy()
    runs_xs, runs_ys = [], []
    for run in runs:
        assert run.xs.shape == real_xs.shape, 'simulated inputs must have the shape of the real inputs'
        runs_xs.append(run.xs.cpu().numpy())
        runs_ys.append(run.ys.cpu().numpy())

    def is_changed(column: int) -> bool:
        """Does any run differ from the real data in this input column?

        Args:
            column (int): Column of xs.

        Returns:
            is_changed (bool): True if the column has to be saved.
        """
        for xs in runs_xs:
            if not np.array_equal(xs[..., column], real_xs[..., column], equal_nan=True):
                return True
        return False

    changed, arrays = [], {'ys': _encode(np.stack(runs_ys))}
    for column in range(real_xs.shape[-1]):
        if is_changed(column):
            changed.append(column)
            # one column at a time: all runs together would need far more memory
            column_runs = []
            for xs in runs_xs:
                column_runs.append(xs[..., column])
            arrays[f'xs_{column}'] = _encode(np.stack(column_runs))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_atomic(path, lambda temporary: np.savez_compressed(temporary, columns=np.array(changed, dtype=int),
                                                               stamp=np.array(stamp), **arrays))


def _load_simulation(path: str, dataset: SpiceDataset, stamp: str | None) -> list[SpiceDataset] | None:
    """Load the saved runs of one model.

    Args:
        path (str): Path of the .npz file.
        dataset (SpiceDataset, xs: (B, T, W, F)): Real data.
        stamp (str | None): Stamp of the checkpoint. None: any.

    Returns:
        runs (list[SpiceDataset] | None, n_runs entries as `dataset`): Simulated data; None if the file is missing,
            cannot be read (the error is caught) or belongs to another checkpoint.
    """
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


def simulate_counts(study: str, checks: PredictiveChecks, dataset: SpiceDataset, bins: dict, panels: list[Panel], n_runs: int,
                    recount: bool, resimulate: bool, keep_simulations: bool = False,
                    only_seeds: list[int] | None = None) -> pd.DataFrame:
    """Counts of every statistic for the real data and all simulated runs, simulated where necessary.

    Two layers of saved files per model and seed:
        simulations_runs<N>/        the simulated runs (_save_simulation); re-used while the checkpoint is unchanged.
                                    The models are only loaded to simulate.
        cache_runs<N>_bins<hash>/   the counts of these runs for these bins; re-used if newer than the simulation and
                                    holding every statistic of `panels`.

    Args:
        study (str): Name of the study.
        checks (PredictiveChecks): Statistics of the study.
        dataset (SpiceDataset, xs: (B, T, W, F)): Real data.
        bins (dict): Bins of the statistics, from the real data.
        panels (list[Panel]): Panels with the needed statistics.
        n_runs (int): Simulated runs per model and seed.
        recount (bool): Count again (needed for a changed definition under the same name).
        resimulate (bool): Simulate again.
        keep_simulations (bool): Re-use the simulations also after a refit (small changes).
        only_seeds (list[int] | None): Only the models with these seeds (one cluster job per seed; a later run without
            it re-uses both layers and scores). None: all.

    Returns:
        df (pd.DataFrame, one row per model, instance, seed, run and participant): Numerators and denominators of
            ``_participant_counts``; the real data as model 'Real' (instance 0, run 0).
    """
    participants = dataset.xs[:, :, 0, -1].nan_to_num(-1).max(dim=1).values.long().numpy()
    bins_hash = hashlib.sha1(json.dumps(bins, sort_keys=True).encode()).hexdigest()[:8]   # cell counts depend on the bins
    counts_dir = results_path(study, 'posterior_predictive', f'cache_runs{n_runs}_bins{bins_hash}')
    simulations_dir = results_path(study, 'posterior_predictive', f'simulations_runs{n_runs}')
    os.makedirs(counts_dir, exist_ok=True)
    columns = []
    for panel in panels:
        for stat in panel.stats:
            columns += [f'{stat}|num', f'{stat}|den']

    def cached_counts(path: str, simulation: str, stamp: str) -> pd.DataFrame | None:
        """Saved counts of one model.

        Args:
            path (str): Path of the counts.
            simulation (str): Path of the simulation.
            stamp (str): Stamp of the checkpoint.

        Returns:
            df (pd.DataFrame | None, one row per run and participant): The counts; None if they are missing, unreadable
                (the error is caught), older than the simulation, from another fit or without a needed statistic.
        """
        if recount or resimulate or not os.path.isfile(path) or not os.path.isfile(simulation) \
                or os.path.getmtime(path) < os.path.getmtime(simulation):
            return None
        try:
            with np.load(simulation) as saved:
                if not keep_simulations and str(saved['stamp']) != stamp:
                    return None
            df = pd.read_csv(path)
        except UNREADABLE:
            return None
        return df if set(columns) <= set(df.columns) else None

    def simulated_runs(instance: Instance, simulation: str) -> list[SpiceDataset]:
        """Saved runs of one model; simulated and saved first if there are none for this fit.

        Args:
            instance (Instance): Model.
            simulation (str): Path of the simulation.

        Returns:
            runs (list[SpiceDataset], n_runs entries as the real data): Simulated data.
        """
        runs = None if resimulate else _load_simulation(simulation, dataset, None if keep_simulations else instance.stamp)
        if runs is None:
            print(f'{study}: simulating {instance.name} (seed {instance.seed}), {n_runs} runs', flush=True)
            fit, = (fit for fit in load_fits(study, instance.kind, instance.path, load_study(study)[0]) if fit.name == instance.name)
            fit.set_mode()
            runs = [simulate(study, fit.model, dataset, seed=run) for run in range(n_runs)]
            _save_simulation(simulation, dataset, runs, instance.stamp)
        return runs

    frames = [_participant_counts(checks.counts(dataset, bins), participants).assign(model='Real', instance=0, seed=0, run=0)]
    for instance in _instances(study):
        if only_seeds is not None and instance.seed not in only_seeds:
            continue
        path = os.path.join(counts_dir, f'{instance.name}_{instance.index}.csv.gz')
        simulation = os.path.join(simulations_dir, f'{instance.name}_{instance.index}.npz')
        df = cached_counts(path, simulation, instance.stamp)
        if df is None:
            df = pd.concat([_participant_counts(checks.counts(run, bins), participants).assign(run=index)
                            for index, run in enumerate(simulated_runs(instance, simulation))], ignore_index=True)
            df = df.assign(model=instance.name, instance=instance.index, seed=instance.seed)
            _write_atomic(path, lambda temporary: df.to_csv(temporary, index=False))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# -------------------------------------------------------------------------------------------
# SCORES
# -------------------------------------------------------------------------------------------

def _values(df: pd.DataFrame, stat: str, min_count: int) -> pd.Series:
    """Values of one statistic.

    Args:
        df (pd.DataFrame, one row per participant (and run)): Counts.
        stat (str): Name of the statistic.
        min_count (int): Smallest denominator.

    Returns:
        values (pd.Series, one per row): Numerator / denominator; NaN below `min_count`.
    """
    denominator = df[f'{stat}|den']
    return (df[f'{stat}|num'] / denominator.where(denominator > 0)).where(denominator >= min_count)


def _all_values(df: pd.DataFrame, panels: list[Panel]) -> pd.DataFrame:
    """Values of every statistic.

    Args:
        df (pd.DataFrame, one row per participant (and run)): Counts.
        panels (list[Panel]): Panels with the statistics.

    Returns:
        values (pd.DataFrame, (rows of `df`, n_statistics)): Values, NaN below the panel's min_count.
    """
    values = {}
    for panel in panels:
        for stat in panel.stats:
            values[stat] = _values(df, stat, panel.min_count)
    return pd.DataFrame(values)


def _pooled(df: pd.DataFrame, panels: list[Panel]) -> pd.DataFrame:
    """Values of every participant, pooled over runs and instances.

    Args:
        df (pd.DataFrame, one row per participant and run): Counts.
        panels (list[Panel]): Panels with the statistics.

    Returns:
        values (pd.DataFrame, (P, n_statistics)): Values with the participants as index.
    """
    return _all_values(df.groupby('participant_id').sum(numeric_only=True), panels)


def _nrmse(real: pd.Series, simulated: pd.Series) -> float:
    """Root mean square error between real and simulated values over participants, divided by the SD of the real values.

    Args:
        real (pd.Series, (P,)): Real values.
        simulated (pd.Series, (P,)): Simulated values.

    Returns:
        nrmse (float): NaN with fewer than MIN_PARTICIPANTS participants or without real variance.
    """
    paired = pd.concat([real, simulated], axis=1, join='inner').dropna().to_numpy()
    if len(paired) < MIN_PARTICIPANTS or paired[:, 0].std(ddof=1) == 0:
        return np.nan
    return float(np.sqrt(np.mean((paired[:, 1] - paired[:, 0]) ** 2)) / paired[:, 0].std(ddof=1))


def score(df: pd.DataFrame, panels: list[Panel]) -> pd.DataFrame:
    """nRMSE of every model and statistic against the real data.

    Args:
        df (pd.DataFrame, one row per model, instance, seed, run and participant): Counts of ``simulate_counts``.
        panels (list[Panel]): Panels with the statistics.

    Returns:
        scores (pd.DataFrame, one row per model, instance, panel and statistic): nRMSE; statistic 'all' = mean over the
            panel's statistics, panel 'all' = mean over the panels.
    """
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


def summarize(scores_instances: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of the scores over the seeds.

    Args:
        scores_instances (pd.DataFrame, one row per model, instance, panel and statistic): Table of ``score``.

    Returns:
        scores (pd.DataFrame, one row per model, panel and statistic): Columns mean and std.
    """
    return scores_instances.groupby(['model', 'panel', 'statistic'], sort=False)['nrmse'].agg(['mean', 'std']).reset_index()


# -------------------------------------------------------------------------------------------
# PLOTS
# -------------------------------------------------------------------------------------------

def _style(ax: plt.Axes, models: list[str], show_xticks: bool):
    """Ticks, grid and spines of one cell.

    Args:
        ax (plt.Axes): Axes of the cell.
        models (list[str]): Models on the x-axis.
        show_xticks (bool): Write the names of the models.
    """
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models if show_xticks else [], rotation=35, ha='right', fontsize=7)
    ax.tick_params(axis='y', labelsize=7)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def _draw(ax: plt.Axes, violins: dict, dots: pd.DataFrame, models: list[str], jitter: pd.Series, dot_size: float = 6):
    """Draw the values of one statistic: violins, and dots for the participants, joined as in DOT_LINKS.

    Args:
        ax (plt.Axes): Axes of the cell.
        violins (dict, {model: (n,)}): Values of the violins, per participant and run.
        dots (pd.DataFrame, (P, n_models)): Value of every participant.
        models (list[str]): Models on the x-axis.
        jitter (pd.Series, (P,)): Horizontal offset of every participant.
        dot_size (float): Size of the dots.
    """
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
    """Mean scores of one statistic.

    Args:
        scores (pd.DataFrame, one row per model, panel and statistic): Table of ``summarize``.
        panel (str): Name of the panel.
        statistic (str): Name of the statistic.
        models (list[str]): Models to return.

    Returns:
        values (dict, one entry per scored model): {model: nRMSE}.
    """
    table = scores[(scores['panel'] == panel) & (scores['statistic'] == statistic)].set_index('model')
    return {model: table.loc[model, 'mean'] for model in models if model in table.index}


def _format(value: float) -> str:
    """Text of a score.

    Args:
        value (float): Score, or None.

    Returns:
        text (str): Two decimals; '–' if it is missing.
    """
    return '–' if value is None or np.isnan(value) else f'{value:.2f}'


def _add_headroom(ax: plt.Axes, fraction: float = 0.15):
    """Extend the y-axis upwards to make room for the scores.

    Args:
        ax (plt.Axes): Axes of the cell.
        fraction (float): Added share of the axis.
    """
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + fraction * (top - bottom))


def _annotate_scores(ax: plt.Axes, scores: pd.DataFrame, panel: str, statistic: str, models: list[str],
                     fontsize: float = 7):
    """Write each model's nRMSE at the top of the cell, above its violin.

    Args:
        ax (plt.Axes): Axes of the cell.
        scores (pd.DataFrame, one row per model, panel and statistic): Table of ``summarize``.
        panel (str): Name of the panel.
        statistic (str): Name of the statistic.
        models (list[str]): Models on the x-axis.
        fontsize (float): Size of the text.
    """
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    for model, value in _score_text(scores, panel, statistic, models).items():
        ax.text(models.index(model), 0.985, _format(value), transform=transform, ha='center', va='top',
                fontsize=fontsize, color='#333333')


CAPTION = ('Violins: participants × runs × instances (Real: participants). Dots: participants (models: pooled over '
           'instances and runs), each model joined to Real, SPICE-RNN to SPICE-EQ. nRMSE: RMSE to Real across participants '
           '/ SD(Real), mean over instances, lower is better.')


CELL_WIDTH, CELL_HEIGHT, SECTION_HEADER = 1.7, 1.5, 0.75   # inches


def _scores_line(scores: pd.DataFrame, panel: str, models: list[str]) -> str:
    """The overall scores of a panel as one line.

    Args:
        scores (pd.DataFrame, one row per model, panel and statistic): Table of ``summarize``.
        panel (str): Name of the panel.
        models (list[str]): Models to write.

    Returns:
        text (str): '<model> <nRMSE>   <model> <nRMSE> ...'.
    """
    return '   '.join(f'{model} {_format(value)}' for model, value in _score_text(scores, panel, 'all', models).items())


def _sections(panels: list[Panel]) -> list[tuple[str, list[Panel]]]:
    """Sections of the figure, in the order of CATEGORIES: the single statistics together ('summary'), then one section
    per grid.

    Args:
        panels (list[Panel]): All panels.

    Returns:
        sections (list[tuple[str, list[Panel]]]): (name, panels) per section.
    """
    scalars = [panel for panel in panels if not panel.is_grid]
    grids = sorted([panel for panel in panels if panel.is_grid], key=lambda panel: CATEGORIES.index(panel.category))
    return ([('summary', scalars)] if scalars else []) + [(panel.name, [panel]) for panel in grids]


def plot(df: pd.DataFrame, panels: list[Panel], scores: pd.DataFrame, study: str, output_dir: str):
    """Draw one figure with every panel (ppc) and one per section (sections/ppc_<section>). Annotated: each model's
    nRMSE per cell, per category (title of the section; a single statistic's cell is its category) and the mean over
    categories (title of the figure; the score of the model evaluation). Also saved without titles, labels, scores and
    caption (<name>_clean).

    Args:
        df (pd.DataFrame, one row per model, instance, seed, run and participant): Counts of ``simulate_counts``.
        panels (list[Panel]): Panels to draw.
        scores (pd.DataFrame, one row per model, panel and statistic): Table of ``summarize``.
        study (str): Name of the study.
        output_dir (str): Folder of the figures.
    """
    models = [model for model in MODEL_ORDER if (df['model'] == model).any()]
    run_values = {}   # model -> per (participant, run, instance) values of every statistic
    for model in models:
        rows = df[df['model'] == model].reset_index(drop=True)
        run_values[model] = _all_values(rows, panels)
        run_values[model].insert(0, 'participant_id', rows['participant_id'])
    dots = {model: _pooled(df[df['model'] == model], panels) for model in models}
    participants = dots['Real'].index
    jitter = pd.Series(np.random.default_rng(0).uniform(-0.12, 0.12, len(participants)), index=participants)

    def draw_stat(ax: plt.Axes, stat: str, panel: Panel):
        """Draw one statistic for the participants with a real value in this cell (a simulated participant lands in
        almost every cell over the runs), without the `panel.hide_top` highest real values.

        Args:
            ax (plt.Axes): Axes of the cell.
            stat (str): Name of the statistic.
            panel (Panel): Panel of the statistic.
        """
        real = dots['Real'][stat].dropna()
        present = real.drop(real.nlargest(panel.hide_top).index).index
        _draw(ax, {model: values.loc[values['participant_id'].isin(present), stat].to_numpy()
                   for model, values in run_values.items()},
              pd.DataFrame({model: values[stat] for model, values in dots.items()}).reindex(present), models, jitter,
              dot_size=4)

    def draw_scalars(subfig: SubFigure, scalars: list[Panel], n_cols: int, annotated: bool):
        """Draw the section of the single statistics: one cell each.

        Args:
            subfig (SubFigure): Part of the figure.
            scalars (list[Panel]): Panels with one statistic.
            n_cols (int): Columns of cells.
            annotated (bool): Write titles and scores.
        """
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

    def draw_grid(subfig: SubFigure, panel: Panel, n_cols: int, annotated: bool):
        """Draw the section of one grid: one cell per statistic.

        Args:
            subfig (SubFigure): Part of the figure.
            panel (Panel): The grid.
            n_cols (int): Columns of cells in the whole figure; surplus ones stay empty.
            annotated (bool): Write titles, labels and scores.
        """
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
        """Draw the given sections below each other and save them.

        Args:
            sections (list[tuple[str, list[Panel]]]): (name, panels) per section.
            path (str): Path of the figure without extension.
            title (str): Title of the figure.
            annotated (bool): Write titles, labels, scores and caption.
        """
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
        save_figure(fig, path + ('' if annotated else '_clean'))

    sections = _sections(panels)
    section_dir = os.path.join(output_dir, 'sections')
    os.makedirs(section_dir, exist_ok=True)
    for name in os.listdir(section_dir):   # sections of earlier panel sets
        os.remove(os.path.join(section_dir, name))
    for annotated in (True, False):
        figure(sections, os.path.join(output_dir, 'ppc'), f'{study}: posterior predictive checks\n'
               f'nRMSE, mean over categories (reported): {_scores_line(scores, "all", models)}', annotated)
        for section in sections:
            figure([section], os.path.join(section_dir, f'ppc_{section[0]}'),
                   f'{study}: posterior predictive checks', annotated)


# -------------------------------------------------------------------------------------------
# ROLLOUT
# -------------------------------------------------------------------------------------------

def _median_seed(study: str, model: str, seeds: list[int]) -> int:
    """Seed of a model whose held-out score is the median over its seeds (the lower one of two middle seeds).

    Args:
        study (str): Name of the study.
        model (str): Name of the model (SIMULATED_MODELS).
        seeds (list[int]): Seeds of the model's final checkpoints.

    Returns:
        seed (int): Seed; the first of `seeds` if the model evaluation has no score of these seeds.
    """
    path = results_path(study, 'model_evaluation', 'model_evaluation.csv')
    evaluation = pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame(columns=['model', 'seed', 'heldout'])
    scored = evaluation[(evaluation['model'] == model) & evaluation['seed'].isin(seeds)].dropna(subset=['heldout'])
    if scored.empty:
        print(f'{study}: no held-out score of {model} in {path}; rollout of seed {seeds[0]}', flush=True)
        return seeds[0]
    scored = scored.sort_values('heldout', kind='stable')
    return int(scored['seed'].iloc[(len(scored) - 1) // 2])


def rollout_fits(study: str, spice_seed: int | None = None) -> list[Fit]:
    """One fit per model for the rollout: the seed of ``_median_seed``.

    Args:
        study (str): Name of the study.
        spice_seed (int | None): Seed of SPICE-EQ and SPICE-RNN instead of the median one.

    Returns:
        fits (list[Fit], one entry per model): Fits in the order of SIMULATED_MODELS.
    """
    dataset_train = load_study(study)[0]
    loaded = {}     # path -> fits of the checkpoint (SPICE-RNN and SPICE-EQ share one)
    fits = []
    for name in SIMULATED_MODELS:
        kind, = (kind for kind in KINDS if name in MODELS[kind])
        paths = {checkpoint_seed(path): path for path in final_checkpoints(study, kind)}
        seed = spice_seed if kind == 'spice' and spice_seed is not None else _median_seed(study, name, list(paths))
        path = paths[seed]
        if path not in loaded:
            loaded[path] = load_fits(study, kind, path, dataset_train)
        fit, = (fit for fit in loaded[path] if fit.name == name)
        fits.append(fit)
    return fits


def run_rollout(study: str, checks: PredictiveChecks, dataset: SpiceDataset, output_dir: str,
                spice_seeds: list[int] | None = None):
    """Draw the study's rollout figure (PredictiveChecks.rollout); nothing if it has none.

    Args:
        study (str): Name of the study.
        checks (PredictiveChecks): Statistics of the study.
        dataset (SpiceDataset, xs: (B, T, W, F)): Real data.
        output_dir (str): Folder of the figure.
        spice_seeds (list[int] | None): One figure per SPICE seed, named ppc_rollout_seed<k>. None: one figure
            (ppc_rollout) with the median seeds.
    """
    if checks.rollout is None:
        return
    if spice_seeds is None:
        checks.rollout(rollout_fits(study), dataset, output_dir, 'ppc_rollout')
    else:
        for seed in spice_seeds:
            checks.rollout(rollout_fits(study, seed), dataset, output_dir, f'ppc_rollout_seed{seed}')
    print(f'{study}: rollout saved to {output_dir}', flush=True)


# -------------------------------------------------------------------------------------------
# PIPELINE
# -------------------------------------------------------------------------------------------

def run_posterior_predictive(study: str, n_runs: int = N_RUNS, recount: bool = False,
                             resimulate: bool = False, keep_simulations: bool = False,
                             only_seeds: list[int] | None = None, only_rollout: bool = False,
                             rollout_spice_seeds: list[int] | None = None) -> pd.DataFrame | None:
    """Simulate (or load the saved files), score and plot one study; then its rollout figure (``run_rollout``).

    Args:
        study (str): Name of the study.
        n_runs (int): Simulated runs per model and seed.
        recount (bool): Count again.
        resimulate (bool): Simulate again.
        keep_simulations (bool): Re-use the simulations also after a refit.
        only_seeds (list[int] | None): Only simulate and count the models with these seeds, without scores and figure.
            None: all.
        only_rollout (bool): Only the rollout figure.
        rollout_spice_seeds (list[int] | None): SPICE seeds of the rollout figures (``run_rollout``). None: the median.

    Returns:
        scores (pd.DataFrame | None, one row per model, panel and statistic): Scores of the study; None with
            `only_seeds` or `only_rollout`.
    """
    checks, dataset = analysis_settings(study, 'PREDICTIVE_CHECKS'), load_dataset(study)
    output_dir = results_path(study, 'posterior_predictive')
    os.makedirs(output_dir, exist_ok=True)
    if only_rollout:
        run_rollout(study, checks, dataset, output_dir, rollout_spice_seeds)
        return None
    bins = checks.bins(dataset)   # from the real data, so always current
    with open(os.path.join(output_dir, 'ppc_bins.json'), 'w') as file:
        json.dump(bins, file, indent=2)
    panels = checks.panels(bins)
    df = simulate_counts(study, checks, dataset, bins, panels, n_runs, recount, resimulate, keep_simulations, only_seeds)
    if only_seeds is not None:
        print(f'{study}: seeds {only_seeds} simulated; score with a run without --seeds')
        return None
    scores_instances = score(df, panels)
    participants = pd.concat([
        _pooled(df[df['model'] == model], panels).rename_axis('participant_id').reset_index()
        .melt(id_vars='participant_id', var_name='statistic', value_name='value').assign(model=model)
        for model in MODEL_ORDER if (df['model'] == model).any()
    ], ignore_index=True)

    scores = summarize(scores_instances)
    scores_instances.to_csv(os.path.join(output_dir, 'ppc_scores_instances.csv'), index=False)
    scores.to_csv(os.path.join(output_dir, 'ppc_scores.csv'), index=False)
    participants[['model', 'participant_id', 'statistic', 'value']].to_csv(os.path.join(output_dir, 'ppc_participants.csv'), index=False)

    plot(df, panels, scores, study, output_dir)
    run_rollout(study, checks, dataset, output_dir, rollout_spice_seeds)

    overview = scores[scores['statistic'] == 'all'].pivot(index='panel', columns='model', values='mean')
    print(f'\n{study}: nRMSE (mean over instances, lower is better)')
    print(overview.reindex(columns=[model for model in SIMULATED_MODELS if model in overview.columns]).round(3).to_string())
    print(f'Saved to {output_dir}')
    return scores.assign(study=study)


def load_scores(study: str) -> pd.DataFrame:
    """Overall posterior predictive score of every model and seed.

    Args:
        study (str): Name of the study.

    Returns:
        scores (pd.DataFrame, one row per model and seed): Columns model, seed and ppc; empty if not computed.
    """
    path = results_path(study, 'posterior_predictive', 'ppc_scores_instances.csv')
    if not os.path.isfile(path):
        return pd.DataFrame(columns=['model', 'seed', 'ppc'])
    df = pd.read_csv(path)
    df = df[(df['panel'] == 'all') & (df['statistic'] == 'all')]
    return df.rename(columns={'nrmse': 'ppc'})[['model', 'seed', 'ppc']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Posterior predictive checks of every fitted model.')
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    parser.add_argument('--n_runs', type=int, default=N_RUNS, help='runs per model instance, seeds 0..n_runs-1')
    parser.add_argument('--recount', action='store_true', help='count the statistics again from the saved simulations')
    parser.add_argument('--resimulate', action='store_true', help='simulate again even if the checkpoints are unchanged')
    parser.add_argument('--keep_simulations', action='store_true',
                        help='re-use the saved simulations even if a checkpoint is newer (refit after a small change)')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='only simulate the instances of these checkpoint seeds (no scores or figure; one job '
                             'per seed, then score with a run without --seeds)')
    parser.add_argument('--rollout', action='store_true',
                        help='only the rollout figure of the studies that define one (no simulation of the checks)')
    parser.add_argument('--rollout_spice_seeds', type=int, nargs='+', default=None,
                        help='one rollout figure per SPICE seed (ppc_rollout_seed<k>) instead of the median seed')
    args = parser.parse_args()

    run_studies(partial(run_posterior_predictive, n_runs=args.n_runs, recount=args.recount, resimulate=args.resimulate,
                        keep_simulations=args.keep_simulations, only_seeds=args.seeds, only_rollout=args.rollout,
                        rollout_spice_seeds=args.rollout_spice_seeds),
                args.studies)
