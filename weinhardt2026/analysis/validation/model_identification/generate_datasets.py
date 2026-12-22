"""Simulated datasets for the model confusion matrix (SPICE, benchmark, GRU).

Per study and generator, one dataset is simulated from the generator's median seed: the final seeds (utils/models.py) are
ranked by their training log-likelihood per trial and the (lower) median one is taken; SPICE is represented by the SPICE-EQ
of its best member. The simulation (utils/task.simulate) replays the real experiment, all blocks and participants.

Every dataset is a copy of the study's CSV with the simulated columns overwritten in raw units, so it is fitted exactly
like the real data. Which columns those are is in the study's analysis_<study>.py (SIMULATED_DATA, utils/study.py); a study
without it is skipped. Simulated cells without a simulated value (e.g. the outcome of a session's last trial, which never
enters the dataset) are NaN; columns the fit does not read keep the real values. Each CSV is checked by loading it as the
fits do and comparing with the simulation.

Written to <out_dir>/ (default weinhardt2026/analysis/validation/model_identification/data/):
    <study>_sim<generator>.csv   the simulated dataset
    generators.csv               the generator of every dataset (checkpoint, seed, member, training likelihood)
    selection.csv                training likelihood of every seed

Usage (from the repository root):
    python weinhardt2026/analysis/validation/model_identification/generate_datasets.py
    python weinhardt2026/analysis/validation/model_identification/generate_datasets.py dezfouli2019 bruckner2025
"""

import argparse
import os
import sys
from functools import partial

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset, csv_to_dataset
from weinhardt2026.utils.models import KINDS, final_checkpoints, load_fits
from weinhardt2026.utils.scoring import log_likelihood_per_trial, session_scores
from weinhardt2026.utils.studies import STUDIES, analysis_settings, data_path, load_dataset, load_study, run_studies
from weinhardt2026.utils.task import simulate

DATA_DIR = os.path.join(ROOT, 'weinhardt2026', 'analysis', 'validation', 'model_identification', 'data')
ROW = '_row'   # raw row index, carried through csv_to_dataset as an extra additional input


def dataset_path(data_dir: str, study: str, generator: str) -> str:
    """Path of a simulated dataset.

    Args:
        data_dir (str): Folder of the simulated data.
        study (str): Name of the study.
        generator (str): Model that simulated the data: 'spice', 'gru' or 'benchmark'.

    Returns:
        path (str): <data_dir>/<study>_sim<generator>.csv.
    """
    return os.path.join(data_dir, f'{study}_sim{generator}.csv')


# ── Generator: the median seed by training likelihood ───────────────

def score_seeds(study: str, generator: str, dataset_train: SpiceDataset) -> pd.DataFrame:
    """Training log likelihood per trial of every final seed (SPICE: SPICE-EQ of its best member).

    Args:
        study (str): Name of the study.
        generator (str): Kind of model: 'spice', 'gru' or 'benchmark'.
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data.

    Returns:
        table (pd.DataFrame, one row per seed, best first): Checkpoint, seed, member and log likelihood; 'selected'
            marks the median seed, which simulates the data.
    """
    rows = []
    for path in final_checkpoints(study, generator):
        fit = load_fits(study, generator, path, dataset_train)[-1]
        loglik = log_likelihood_per_trial(session_scores(study, fit.predict(dataset_train), dataset_train))
        rows.append(dict(study=study, generator=generator, checkpoint=os.path.relpath(path, ROOT), seed=fit.seed,
                         member=getattr(fit.model, 'member', None), loglik_train=loglik))
    table = pd.DataFrame(rows).sort_values('loglik_train', ascending=False, ignore_index=True)
    table['selected'] = table.index == (len(table) - 1) // 2
    return table


# ── Simulated dataset -> CSV in the study's raw format ──────────────

def trial_rows(study: str, df: pd.DataFrame) -> np.ndarray:
    """Rows of the raw data that belong to the trials of the study's dataset.

    Positions 0 .. n-2 of a session are its trials in the dataset; position n-1 is the last trial (only its choice
    enters the dataset, as the target of trial n-2).

    Args:
        study (str): Name of the study.
        df (pd.DataFrame, n_rows rows): Raw data.

    Returns:
        rows (np.ndarray, int, (n_sessions, n_positions)): Row index of every position; -1 where there is none.
    """
    config = STUDIES[study]
    kwargs = dict(config.data_kwargs)

    prepared = df.copy()
    if config.prepare_dataframe is not None:
        prepared = config.prepare_dataframe(prepared)
    prepared[ROW] = np.arange(len(prepared), dtype=float)
    kwargs['additional_inputs'] = list(kwargs.get('additional_inputs') or []) + [ROW]
    if kwargs.get('timeshift_additional_inputs') is not None:
        kwargs['timeshift_additional_inputs'] = list(kwargs['timeshift_additional_inputs']) + [0]
    dataset = csv_to_dataset(file=prepared, **kwargs)
    rows_slots = dataset.xs[:, :, 0, -6].numpy()

    # session columns and their metadata column in xs (csv_to_dataset: ids by first appearance, raw block)
    choice = kwargs.get('df_choice', 'choice')
    choice = choice if isinstance(choice, str) else choice[0]
    session_columns = {kwargs.get('df_participant_id', 'participant'): -1, kwargs.get('df_experiment_id', 'experiment'): -2,
                       kwargs.get('df_block', 'block'): -3}
    session_columns = {column: index for column, index in session_columns.items() if column in prepared.columns}
    keys = list(session_columns)
    valid = prepared[prepared[choice].notna()]

    # the last trial of a session: the session's next row that csv_to_dataset keeps (valid choice)
    next_row = valid.groupby(keys, sort=False)[ROW].shift(-1)
    next_row.index = valid[ROW].astype(int)

    # the only trial of a single-trial session (no slot): found by the session's metadata
    session_ids = valid[keys].copy()
    for column, index in session_columns.items():
        # blocks keep their raw number; participants and experiments are numbered by first appearance
        if index != -3:
            session_ids[column] = pd.Index(prepared[column].unique()).get_indexer(valid[column])
    session_ids = session_ids.astype(float)
    first_row = dict(zip(map(tuple, session_ids.to_numpy()), valid[ROW].astype(int)))   # last occurrence; single-row sessions only
    metadata = dataset.xs[:, 0, 0, list(session_columns.values())].numpy()

    n_sessions, n_slots = rows_slots.shape
    rows = np.full((n_sessions, n_slots + 1), -1, dtype=int)
    for session in range(n_sessions):
        slots = rows_slots[session][~np.isnan(rows_slots[session])].astype(int)
        rows[session, :len(slots)] = slots
        if len(slots):
            rows[session, len(slots)] = int(next_row[slots[-1]])
        else:
            rows[session, 0] = first_row[tuple(metadata[session].astype(float))]
    return rows


def n_actions_of(study: str, dataset: SpiceDataset) -> int:
    """Number of action columns of xs (fewer than those of ys where the targets carry extra columns for the loss).

    Args:
        study (str): Name of the study.
        dataset (SpiceDataset, ys: (B, T, W, Y)): Data.

    Returns:
        n_actions (int): Number of actions.
    """
    return STUDIES[study].spice_kwargs.get('n_actions', dataset.ys.shape[-1])


def simulated_positions(dataset_sim: SpiceDataset, n_actions: int, n_positions: int) -> tuple[np.ndarray, np.ndarray]:
    """Actions and features of a simulation per session and trial position. Position k < m (m = number of simulated
    trials of the session) is trial k; the action of position m is the target of trial m - 1.

    Args:
        dataset_sim (SpiceDataset, xs: (n_sessions, T, 1, F)): Simulated data.
        n_actions (int): Number of actions.
        n_positions (int): Number of trial positions.

    Returns:
        actions (np.ndarray, float, (n_sessions, n_positions, n_actions)): Simulated actions; NaN where there are none.
        features (np.ndarray, float, (n_sessions, n_positions, F)): Features of the trials; NaN where there are none.
    """
    xs, ys = dataset_sim.xs[:, :, 0].numpy(), dataset_sim.ys[:, :, 0].numpy()
    n_sessions, _, n_features = xs.shape
    actions = np.full((n_sessions, n_positions, n_actions), np.nan)
    features = np.full((n_sessions, n_positions, n_features), np.nan)
    for session in range(n_sessions):
        m = int((~np.isnan(xs[session, :, 0])).sum())
        if m == 0:
            continue
        actions[session, :m] = xs[session, :m, :n_actions]
        actions[session, m] = ys[session, m - 1, :n_actions]
        features[session, :m] = xs[session, :m]
    return actions, features


def shifted(values: np.ndarray, shift: int) -> np.ndarray:
    """Undo the time shift with which ``csv_to_dataset`` loaded an additional input.

    Args:
        values (np.ndarray, float, (n_sessions, n_positions)): Values per trial of the dataset.
        shift (int): Time shift: -1 (trial k holds the value of row k + 1) or 0.

    Returns:
        values (np.ndarray, float, (n_sessions, n_positions)): Values per position of the raw data; NaN where unknown.

    Raises:
        ValueError: If the shift is neither -1 nor 0.
    """
    if shift == -1:
        out = np.full_like(values, np.nan)
        out[:, 1:] = values[:, :-1]
        return out
    if shift == 0:
        return values
    raise ValueError(f'timeshift {shift} not supported')


def denormalize(values: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Undo ``SpiceDataset.normalize_column``.

    Args:
        values (np.ndarray, float, any): Normalized values.
        raw (np.ndarray, float, (n,)): Real values of the column before the normalization; give its range.

    Returns:
        values (np.ndarray, float, as given): Values on the raw scale.
    """
    raw = raw[~np.isnan(raw)]
    low, high = raw.min(), raw.max()
    if high == low:
        return values
    target_low, target_high = (-1 if low < 0 else 0), (1 if high > 0 else 0)
    return (values - target_low) / (target_high - target_low) * (high - low) + low


def discrete_columns(study: str, df: pd.DataFrame, rows: np.ndarray, actions: np.ndarray, features: np.ndarray,
                     inputs: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Raw columns of a simulation with discrete actions: choice, feedback (single column, partial feedback) and the
    given additional inputs.

    Args:
        study (str): Name of the study.
        df (pd.DataFrame, n_rows rows): Real data; give the codes of the choices and the range of the rewards.
        rows (np.ndarray, int, (n_sessions, n_positions)): Result of ``trial_rows``.
        actions (np.ndarray, float, (n_sessions, n_positions, n_actions)): Simulated actions.
        features (np.ndarray, float, (n_sessions, n_positions, F)): Simulated features.
        inputs (tuple[str, ...]): Additional inputs that follow from the simulated choices.

    Returns:
        columns (dict[str, np.ndarray], (n_sessions, n_positions) per column): Values in raw units; NaN where the
            simulation sets none.
    """
    config = STUDIES[study]
    kwargs = config.data_kwargs
    choice_column, feedback_column = kwargs.get('df_choice', 'choice'), kwargs.get('df_feedback', 'reward')
    n_actions = actions.shape[-1]

    # choice indices are the sorted raw values (csv_to_dataset: numeric minus the minimum, strings alphabetical)
    action = np.where(np.isnan(actions).any(axis=-1), -1, np.nan_to_num(actions).argmax(axis=-1))
    codes = np.sort(df[choice_column].dropna().unique())
    if not isinstance(codes[0], str):
        codes = codes.min() + np.arange(n_actions)
    columns = {choice_column: np.where(action >= 0, codes[np.maximum(action, 0)], np.nan)}

    if feedback_column is not None:
        reward = np.take_along_axis(features[..., n_actions:2 * n_actions], np.maximum(action, 0)[..., None], axis=-1)[..., 0]
        reward[action < 0] = np.nan
        if config.normalize_rewards:
            slots = rows[:, :-1][rows[:, :-1] >= 0]
            reward = denormalize(reward, df[feedback_column].to_numpy(dtype=float)[slots])
        columns[feedback_column] = reward

    names = list(kwargs.get('additional_inputs') or [])
    shifts = kwargs.get('timeshift_additional_inputs') or [0] * len(names)
    n_rewards = n_actions if feedback_column is not None else 0
    for name in inputs:
        index = names.index(name)
        columns[name] = shifted(features[..., n_actions + n_rewards + index], shifts[index])
    return columns


def simulated_dataframe(study: str, df: pd.DataFrame, rows: np.ndarray, dataset_sim: SpiceDataset) -> pd.DataFrame:
    """The real data with the simulated columns overwritten.

    Cells the simulation sets no value for are NaN, except actions: there the real action is kept, since
    ``csv_to_dataset`` drops rows without one (and sessions without any). These actions never enter a dataset: they are
    the last trial of a session that prepare_dataset cuts or the only trial of a single-trial session.

    Args:
        study (str): Name of the study.
        df (pd.DataFrame, n_rows rows): Real data.
        rows (np.ndarray, int, (n_sessions, n_positions)): Result of ``trial_rows``.
        dataset_sim (SpiceDataset, xs: (n_sessions, T, 1, F)): Simulated data.

    Returns:
        df_sim (pd.DataFrame, n_rows rows): Simulated data in the format of the study's CSV.
    """
    actions, features = simulated_positions(dataset_sim, n_actions_of(study, dataset_sim), rows.shape[1])
    settings = analysis_settings(study, 'SIMULATED_DATA')
    action_column = settings.action_column or STUDIES[study].data_kwargs.get('df_choice', 'choice')
    if settings.columns is not None:
        columns = settings.columns(actions, features)
    else:
        columns = discrete_columns(study, df, rows, actions, features, settings.inputs)
    df_sim = df.copy()
    keep = rows >= 0
    for column, values in columns.items():
        cells = df[column].to_numpy(dtype=float).copy() if column == action_column else np.full(len(df), np.nan)
        simulated = values[keep]
        cells[rows[keep][~np.isnan(simulated)]] = simulated[~np.isnan(simulated)]
        df_sim[column] = cells
    return df_sim


def check_roundtrip(study: str, path: str, dataset_sim: SpiceDataset) -> None:
    """Check that the saved CSV, loaded as the fit loads it, reproduces the simulated choices; prints the largest
    deviation per block of columns.

    Args:
        study (str): Name of the study.
        path (str): Path of the CSV.
        dataset_sim (SpiceDataset, xs: (n_sessions, T, 1, F)): Simulated data.

    Raises:
        RuntimeError: If the behaviour is not reproduced.
    """
    dataset = load_dataset(study, path)
    n_slots = min(dataset.xs.shape[1], dataset_sim.xs.shape[1])
    xs, xs_sim = dataset.xs[:, :n_slots, 0].numpy(), dataset_sim.xs[:, :n_slots, 0].numpy()
    ys, ys_sim = dataset.ys[:, :n_slots, 0].numpy(), dataset_sim.ys[:, :n_slots, 0].numpy()
    both = ~np.isnan(xs[..., 0]) & ~np.isnan(xs_sim[..., 0])
    n_actions, n_rewards = n_actions_of(study, dataset), dataset.n_reward_features

    def deviation(a: np.ndarray, b: np.ndarray) -> float:
        """Largest absolute difference on the trials that both datasets have.

        Args:
            a (np.ndarray, float, (n_sessions, n_trials, n)): Values of one dataset.
            b (np.ndarray, float, (n_sessions, n_trials, n)): Values of the other dataset.

        Returns:
            deviation (float): Largest difference; 0 without common trials.
        """
        difference = np.abs(a[both] - b[both])
        return float(np.nanmax(difference)) if difference.size else 0.

    report = {
        'actions': deviation(xs[..., :n_actions], xs_sim[..., :n_actions]),
        'targets': deviation(ys, ys_sim),
        'rewards': deviation(xs[..., n_actions:n_actions + n_rewards], xs_sim[..., n_actions:n_actions + n_rewards]),
        'inputs': deviation(xs[..., n_actions + n_rewards:-5], xs_sim[..., n_actions + n_rewards:-5]),
    }
    print(f'{os.path.basename(path)}: round trip, largest deviation per block ' + ', '.join(f'{k} {v:.2e}' for k, v in report.items())
          + f'; slots {int(both.sum())} of {int((~np.isnan(xs_sim[..., 0])).sum())} simulated')
    if report['actions'] > 1e-4 or report['targets'] > 1e-4:
        raise RuntimeError(f'{os.path.basename(path)}: the CSV does not reproduce the simulated behavior')


# ── Pipeline ────────────────────────────────────────────────────────

def upsert(path: str, table: pd.DataFrame, study: str) -> None:
    """Replace the study's rows of a table shared across studies; creates the file if it is missing.

    Args:
        path (str): Path of the CSV.
        table (pd.DataFrame, one row per entry): New rows of the study.
        study (str): Name of the study.
    """
    if os.path.exists(path):
        existing = pd.read_csv(path)
        table = pd.concat([existing[existing['study'] != study], table], ignore_index=True)
    table.to_csv(path, index=False)


def generate_study(study: str, out_dir: str = DATA_DIR, simulation_seed: int = 0) -> None:
    """Simulate the study's data with the median seed of every kind of model and save them as CSV, with the table of the
    seeds.

    Args:
        study (str): Name of the study.
        out_dir (str): Folder of the simulated data.
        simulation_seed (int): Seed of the simulation.

    Raises:
        RuntimeError: If the raw rows do not match the sessions of the dataset.
    """
    analysis_settings(study, 'SIMULATED_DATA')      # studies without it are skipped
    os.makedirs(out_dir, exist_ok=True)
    dataset, (dataset_train, _) = load_dataset(study), load_study(study)
    df = pd.read_csv(data_path(study), low_memory=False)
    rows = trial_rows(study, df)
    if not (dataset.xs.shape[0] == rows.shape[0] and dataset.xs.shape[1] <= rows.shape[1]):
        raise RuntimeError(f'{study}: the raw rows do not match the sessions of the dataset')

    scores = []
    for generator in KINDS:
        table = score_seeds(study, generator, dataset_train)
        scores.append(table)
        selected = table[table['selected']].iloc[0]
        fit = load_fits(study, generator, os.path.join(ROOT, selected['checkpoint']), dataset_train)[-1]
        print(f'{study} {generator}: median seed {fit.seed} of {len(table)} (training log-lik. / trial {selected["loglik_train"]:.4f})')
        fit.set_mode()
        dataset_sim = simulate(study, fit.model, dataset, simulation_seed)
        path = dataset_path(out_dir, study, generator)
        simulated_dataframe(study, df, rows, dataset_sim).to_csv(path, index=False)
        check_roundtrip(study, path, dataset_sim)
        torch.cuda.empty_cache()

    scores = pd.concat(scores, ignore_index=True)
    generators = scores[scores['selected']].drop(columns='selected').assign(simulation_seed=simulation_seed)
    generators.insert(2, 'data', [os.path.relpath(dataset_path(out_dir, study, generator), ROOT) for generator in generators['generator']])
    upsert(os.path.join(out_dir, 'generators.csv'), generators, study)
    upsert(os.path.join(out_dir, 'selection.csv'), scores, study)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    parser.add_argument('--simulation_seed', type=int, default=0, help='seed of the sampled actions and outcomes')
    parser.add_argument('--out_dir', default=DATA_DIR)
    args = parser.parse_args()
    run_studies(partial(generate_study, out_dir=args.out_dir, simulation_seed=args.simulation_seed), args.studies)
