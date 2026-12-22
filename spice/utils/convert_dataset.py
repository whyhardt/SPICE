from typing import List, Optional, Union, Iterable

import numpy as np
import pandas as pd
import torch
import warnings

from ..resources.spice_utils import SpiceDataset


# ============================================================================
# Internal helpers — csv_to_dataset
# ============================================================================

def _normalize_ids(df: pd.DataFrame, column: str) -> None:
    """Map the values of a column to integers 0, 1, ... in place, in the order of their first appearance.

    Args:
        df (pd.DataFrame, one row per timestep): Behavioural data; changed in place.
        column (str): Column to map; created with 0 everywhere if it is missing.
    """
    if column not in df.columns:
        df[column] = 0
    else:
        id_map = {val: idx for idx, val in enumerate(df[column].unique())}
        df[column] = df[column].map(id_map)


def _prepare_choices(df: pd.DataFrame, df_choice: str) -> int:
    """Turn the choice column into numbers starting at 0, in place.

    Args:
        df (pd.DataFrame, one row per timestep): Behavioural data; changed in place.
        df_choice (str): Choice column. Text is mapped to integers in alphabetical order, with a warning that states the
            mapping.

    Returns:
        n_actions (int): Highest choice + 1.
    """
    if isinstance(df[df_choice].iloc[0], str):
        choices = df[df_choice].astype('category').cat.codes.values.copy().astype(float)
        choices[choices == -1] = np.nan
        mapping = tuple((i, k) for i, k in enumerate(np.sort(df[df_choice].dropna().unique())))
        warnings.warn(
            f"Choice column '{df_choice}' converted from str to int (alphabetical): {mapping}"
        )
    else:
        choices = df[df_choice].values.astype(float)

    valid = ~np.isnan(choices)
    choices[valid] -= np.nanmin(choices)
    df[df_choice] = choices
    return int(np.nanmax(choices) + 1)


def _validate_additional_inputs(
    df: pd.DataFrame,
    additional_inputs: Optional[Union[str, Iterable[str]]],
) -> tuple[list[str], int]:
    """Check that the columns of the additional inputs exist and turn non-numeric values into numbers.

    Args:
        df (pd.DataFrame, one row per timestep): Behavioural data; non-numeric input columns are changed in place.
        additional_inputs (Optional[Union[str, Iterable[str]]]): Column names, or None.

    Returns:
        additional_inputs (list[str], n_inputs entries): The columns that exist; missing ones are left out with a
            warning.
        n_inputs (int): Number of these columns.
    """
    if not additional_inputs:
        return [], 0
    additional_inputs = list(additional_inputs)

    missing = [a for a in additional_inputs if a not in df.columns]
    if missing:
        warnings.warn(f"Additional inputs {missing} not found in dataset. Ignored.")
        for m in missing:
            additional_inputs.remove(m)

    for col in additional_inputs:
        val = df[col].values[0]
        if isinstance(val, str) and not val.isdigit():
            id_map = {v: i for i, v in enumerate(df[col].unique())}
            df[col] = df[col].map(id_map)
            print(f"Non-numerical column '{col}' converted: {id_map}")

    return additional_inputs, len(additional_inputs)


def _build_reward_matrix(
    group_df: pd.DataFrame,
    df_feedback: tuple[str, ...],
    n_reward_cols: int,
    choice_vals: np.ndarray,
    continuous_action: bool = False,
) -> np.ndarray:
    """Arrange the feedback columns of one session as one reward column per action.

    Discrete actions with one feedback column (partial feedback): the reward goes to the column of the chosen action,
    the others stay NaN. Several feedback columns (full or counterfactual feedback) or continuous actions: every
    feedback column is copied to its own reward column.

    Args:
        group_df (pd.DataFrame, n_rows rows): Rows of one session.
        df_feedback (tuple[str, ...]): Feedback columns.
        n_reward_cols (int): Number of reward columns.
        choice_vals (np.ndarray, (n_rows,)): Index of the chosen action.
        continuous_action (bool): The actions are continuous.

    Returns:
        rewards (np.ndarray, float, (n_rows, n_reward_cols)): Rewards, NaN where no feedback was given.
    """
    n_rows = len(group_df)
    rewards = np.full((n_rows, n_reward_cols), np.nan)
    for col_idx, col_name in enumerate(df_feedback):
        vals = group_df[col_name].values
        if continuous_action or len(df_feedback) > 1:
            rewards[:, col_idx] = vals
        else:
            for i in range(n_rows):
                rewards[i, int(choice_vals[i])] = vals[i]
    return rewards


def _apply_timeshift(
    xs: np.ndarray, ys: np.ndarray, shifts: Iterable, col_start: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift the columns of the additional inputs along the trials, in place.

    Args:
        xs (np.ndarray, float, (sessions, outer_ts, within_ts, features)): Input features.
        ys (np.ndarray, float, (sessions, outer_ts, within_ts, n_actions)): Targets; passed through.
        shifts (Iterable, one per additional input): -1: the value of the next trial, 1: the value of the previous trial
            (0 in the first one), 0: unchanged. A single integer is allowed for one input.
        col_start (int): Column of the first additional input in xs.

    Returns:
        xs (np.ndarray, as given): Input features with shifted columns.
        ys (np.ndarray, as given): Targets, unchanged.
    """
    if isinstance(shifts, int):
        shifts = (shifts,)
    for idx, shift in enumerate(shifts):
        col = col_start + idx
        if shift == -1:
            xs[:, :-1, :, col] = xs[:, 1:, :, col]
        elif shift == 1:
            xs[:, 1:, :, col] = xs[:, :-1, :, col]
            xs[:, 0, :, col] = 0
    if any(s == '-' for s in shifts):
        xs, ys = xs[:, :-1], ys[:, :-1]
    return xs, ys


def _build_arrays_standard(df: pd.DataFrame, groupby_kw: list[str], df_choice: str, df_feedback: tuple[str, ...] | None,
                           additional_inputs: list[str], n_actions: int, n_reward_cols: int, n_features: int,
                           n_groups: int, max_trials: int, remove_failed_trials: bool, continuous_action: bool = False,
                           choice_columns: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build the inputs and targets of data with one row per trial (within_ts = 1).

    Args:
        df (pd.DataFrame, one row per trial): Prepared behavioural data.
        groupby_kw (list[str]): Columns that identify a session.
        df_choice (str): Choice column (discrete actions).
        df_feedback (tuple[str, ...] | None): Feedback columns.
        additional_inputs (list[str]): Columns of the additional inputs.
        n_actions (int): Number of actions.
        n_reward_cols (int): Number of reward columns.
        n_features (int): Number of columns of xs.
        n_groups (int): Number of sessions.
        max_trials (int): Trials of the longest session.
        remove_failed_trials (bool): Drop trials without a choice.
        continuous_action (bool): Actions are stored as they are instead of one-hot.
        choice_columns (list[str] | None): Choice columns of continuous actions.

    Returns:
        xs (np.ndarray, float, (n_groups, max_trials, 1, n_features)): Input features; NaN after the end of a session.
        ys (np.ndarray, float, (n_groups, max_trials, 1, n_actions)): The next trial's action; NaN after the end of a
            session.
    """
    xs = np.full((n_groups, max_trials, 1, n_features), np.nan)
    ys = np.full((n_groups, max_trials, 1, n_actions), np.nan)

    for idx, (_, group_df) in enumerate(df.groupby(groupby_kw)):
        if remove_failed_trials:
            first_choice_col = choice_columns[0] if choice_columns else df_choice
            group_df = group_df[~np.isnan(group_df[first_choice_col].astype(float))]

        if continuous_action:
            # Raw float values for each action dimension
            choice_matrix = np.column_stack(
                [group_df[col].values.astype(float) for col in choice_columns]
            )  # (n_rows, n_actions)
            n = len(choice_matrix) - 1

            xs[idx, :n, 0, :n_actions] = choice_matrix[:-1]
            ys[idx, :n, 0] = choice_matrix[1:]
        else:
            choice_vals = group_df[df_choice].values.astype(int)
            choice_onehot = np.eye(n_actions)[choice_vals]
            n = len(choice_vals) - 1

            xs[idx, :n, 0, :n_actions] = choice_onehot[:-1]
            ys[idx, :n, 0] = choice_onehot[1:]

        if df_feedback is not None:
            if continuous_action:
                rewards = _build_reward_matrix(group_df, df_feedback, n_reward_cols, None, continuous_action=True)
            else:
                choice_vals_int = group_df[df_choice].values.astype(int)
                rewards = _build_reward_matrix(group_df, df_feedback, n_actions, choice_vals_int)
            xs[idx, :n, 0, n_actions:n_actions + n_reward_cols] = rewards[:-1]
        for ai, name in enumerate(additional_inputs):
            xs[idx, :n, 0, n_actions + n_reward_cols + ai] = group_df[name].values[:-1]

        # Metadata (all slots including padding)
        xs[idx, :, 0, -5] = 0                                       # time_trial
        xs[idx, :, 0, -4] = np.arange(max_trials)                   # trial index
        xs[idx, :, 0, -3] = group_df[groupby_kw[2]].values[0]      # block
        xs[idx, :, 0, -2] = group_df[groupby_kw[1]].values[0]      # experiment
        xs[idx, :, 0, -1] = group_df[groupby_kw[0]].values[0]      # participant

    return xs, ys


def _build_arrays_within_trial(df: pd.DataFrame, groupby_kw: list[str], df_trial: str, df_choice: str,
                               df_feedback: tuple[str, ...] | None, df_time: str | None, additional_inputs: list[str],
                               n_actions: int, n_reward_cols: int, n_features: int, n_groups: int,
                               remove_failed_trials: bool, continuous_action: bool = False,
                               choice_columns: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build the inputs and targets of data with several rows per trial, grouped into trials by `df_trial`.

    Args:
        df (pd.DataFrame, one row per within-trial timestep): Prepared behavioural data.
        groupby_kw (list[str]): Columns that identify a session.
        df_trial (str): Column that identifies a trial within a session.
        df_choice (str): Choice column (discrete actions).
        df_feedback (tuple[str, ...] | None): Feedback columns.
        df_time (str | None): Column of the time within the trial. None: linearly spaced values.
        additional_inputs (list[str]): Columns of the additional inputs.
        n_actions (int): Number of actions.
        n_reward_cols (int): Number of reward columns.
        n_features (int): Number of columns of xs.
        n_groups (int): Number of sessions.
        remove_failed_trials (bool): Drop trials with a missing choice.
        continuous_action (bool): Actions are stored as they are instead of one-hot.
        choice_columns (list[str] | None): Choice columns of continuous actions.

    Returns:
        xs (np.ndarray, float, (n_groups, max_outer_ts, max_within_ts, n_features)): Input features; NaN after the end
            of a trial or session.
        ys (np.ndarray, float, (n_groups, max_outer_ts, max_within_ts, n_actions)): Targets; NaN after the end of a
            trial or session.
    """
    groupby_trial_kw = groupby_kw + [df_trial]
    max_within_ts = df.groupby(groupby_trial_kw).size().max()
    max_outer_ts = df.groupby(groupby_kw)[df_trial].nunique().max()

    xs = np.full((n_groups, max_outer_ts, max_within_ts, n_features), np.nan)
    ys = np.full((n_groups, max_outer_ts, max_within_ts, n_actions), np.nan)

    first_choice_col = choice_columns[0] if choice_columns else df_choice

    for idx, (_, group_df) in enumerate(df.groupby(groupby_kw)):
        trials = [t for _, t in group_df.groupby(df_trial, sort=True)]
        if remove_failed_trials:
            trials = [t for t in trials if not np.isnan(t[first_choice_col].values.astype(float)).any()]

        # Metadata (all slots)
        xs[idx, :, :, -5] = 0                                         # time_trial default
        xs[idx, :, :, -4] = np.arange(max_outer_ts)[:, None]          # trial index
        xs[idx, :, :, -3] = group_df[groupby_kw[2]].values[0]        # block
        xs[idx, :, :, -2] = group_df[groupby_kw[1]].values[0]        # experiment
        xs[idx, :, :, -1] = group_df[groupby_kw[0]].values[0]        # participant

        # Data (exclude last trial for next-action shift)
        for t_idx in range(len(trials) - 1):
            trial_df = trials[t_idx]
            n_w = len(trial_df)

            if continuous_action:
                choice_matrix = np.column_stack(
                    [trial_df[col].values.astype(float) for col in choice_columns]
                )
                xs[idx, t_idx, :n_w, :n_actions] = choice_matrix
                if df_feedback is not None:
                    xs[idx, t_idx, :n_w, n_actions:n_actions + n_reward_cols] = \
                        _build_reward_matrix(trial_df, df_feedback, n_reward_cols, None, continuous_action=True)

                # Target: next trial's choice values (replicated across within-trial timesteps)
                next_vals = np.array([trials[t_idx + 1][col].values[0] for col in choice_columns])
                ys[idx, t_idx, :n_w] = next_vals[None, :]
            else:
                choice_vals = trial_df[df_choice].values.astype(int)
                xs[idx, t_idx, :n_w, :n_actions] = np.eye(n_actions)[choice_vals]
                if df_feedback is not None:
                    xs[idx, t_idx, :n_w, n_actions:n_actions + n_reward_cols] = \
                        _build_reward_matrix(trial_df, df_feedback, n_actions, choice_vals)

                # Target: next trial's choice (replicated across within-trial timesteps)
                next_choice = int(trials[t_idx + 1][df_choice].values[0])
                ys[idx, t_idx, :n_w] = np.eye(n_actions)[next_choice]

            for ai, name in enumerate(additional_inputs):
                xs[idx, t_idx, :n_w, n_actions + n_reward_cols + ai] = trial_df[name].values

            # Within-trial time
            if df_time is not None:
                xs[idx, t_idx, :n_w, -5] = trial_df[df_time].values.astype(float)
            elif n_w > 1:
                xs[idx, t_idx, :n_w, -5] = np.linspace(0, 1, n_w)

    return xs, ys


# ============================================================================
# Internal helpers — dataset_to_csv
# ============================================================================

def _infer_feature_layout(dataset: SpiceDataset) -> tuple[int, int, int]:
    """Work out how the columns of a dataset's xs are divided.

    Args:
        dataset (SpiceDataset, xs: (sessions, outer_ts, within_ts, features)): Dataset.

    Returns:
        n_actions (int): Number of action columns.
        n_reward_cols (int): Number of reward columns.
        n_additional_inputs (int): Number of columns left between the rewards and the 5 trailing columns.
    """
    n_features = dataset.xs.shape[-1]
    n_actions = dataset.ys.shape[-1]
    n_trailing = 5
    if hasattr(dataset, 'n_reward_features') and dataset.n_reward_features is not None:
        n_reward_cols = dataset.n_reward_features
    else:
        remaining = n_features - n_actions - n_trailing
        n_reward_cols = n_actions if remaining >= n_actions else 0
    return n_actions, n_reward_cols, n_features - n_actions - n_reward_cols - n_trailing


def _detect_full_feedback(xs: np.ndarray, n_actions: int, n_reward_cols: int) -> bool:
    """Does the first valid trial of any session hold feedback for an action that was not chosen?

    Args:
        xs (np.ndarray, float, (sessions, outer_ts, within_ts, features)): Input features of discrete actions.
        n_actions (int): Number of actions.
        n_reward_cols (int): Number of reward columns.

    Returns:
        is_full (bool): True for full (counterfactual) feedback, False for partial or no feedback.
    """
    if n_reward_cols == 0:
        return False
    for g in range(xs.shape[0]):
        valid = ~np.isnan(xs[g, :, 0, 0])
        if not np.any(valid):
            continue
        first = int(np.argmax(valid))
        chosen = int(np.argmax(xs[g, first, 0, :n_actions]))
        rewards = xs[g, first, 0, n_actions:n_actions + n_reward_cols]
        for a in range(n_actions):
            if a != chosen and not np.isnan(rewards[a]):
                return True
        break
    return False


def _resolve_additional_input_names(provided: Optional[List[str]], n_expected: int) -> Optional[List[str]]:
    """Column names of the additional inputs for the CSV export.

    Args:
        provided (Optional[List[str]], n_expected entries): Names given by the user, or None.
        n_expected (int): Number of additional inputs in the dataset.

    Returns:
        names (Optional[List[str]], n_expected entries): The given names; 'additional_input_<i>' if none are given or
            their number is wrong (with a warning); None without additional inputs.
    """
    if n_expected == 0:
        return None
    generic = [f'additional_input_{i}' for i in range(n_expected)]
    if provided is None:
        return generic
    if len(provided) != n_expected:
        warnings.warn(
            f"additional_inputs length ({len(provided)}) != dataset ({n_expected}). Using generic names."
        )
        return generic
    return provided


# ============================================================================
# Public API
# ============================================================================

def csv_to_dataset(file: Union[str, pd.DataFrame], df_participant_id: str = 'participant', df_block: str = 'block',
                   df_experiment_id: str = 'experiment', df_choice: Union[str, Iterable[str]] = 'choice',
                   df_feedback: Optional[Union[str, Iterable[str]]] = 'reward', df_time: Optional[str] = None,
                   df_trial: Optional[str] = None, additional_inputs: Optional[Union[str, Iterable[str]]] = None,
                   device: torch.device | None = None, sequence_length: int = None,
                   timeshift_additional_inputs: Optional[Iterable[int]] = None, remove_failed_trials: bool = True,
                   continuous_action: bool = False) -> SpiceDataset:
    """Convert a behavioural CSV file to a SpiceDataset.

    The features of xs are ordered as [actions, rewards, *additional_inputs, time_trial, trial, block, experiment,
    participant]. Discrete actions (default) are one-hot encoded and rewards mapped to the chosen action. With
    `continuous_action=True` the raw action values are stored and rewards are independent columns.

    Args:
        file (Union[str, pd.DataFrame], one row per trial or within-trial timestep): Path to the CSV file, or the data
            itself.
        df_participant_id (str): Column of the participant ids.
        df_block (str): Column of the block ids.
        df_experiment_id (str): Column of the experiment ids.
        df_choice (Union[str, Iterable[str]]): Column of the choices. Continuous actions may have several (e.g.
            ``['magnitude', 'direction']``), giving n_actions = len(df_choice).
        df_feedback (Optional[Union[str, Iterable[str]]]): Column(s) of the reward or feedback; None to omit.
        df_time (Optional[str]): Column of the time within a trial; requires `df_trial`.
        df_trial (Optional[str]): Column that groups rows into trials (within-trial timesteps). Without `df_time` the
            time values are linearly spaced.
        additional_inputs (Optional[Union[str, Iterable[str]]]): Column(s) of further input signals.
        device (torch.device | None): Device of the dataset.
        sequence_length (int): Cut the sessions into sequences of this many trials. None: whole sessions.
        timeshift_additional_inputs (Optional[Iterable[int]], one per additional input): Shift of each input by -1, 0 or
            1 trials (see ``_apply_timeshift``).
        remove_failed_trials (bool): Drop trials without a choice.
        continuous_action (bool): Actions are continuous values instead of categories.

    Returns:
        dataset (SpiceDataset, xs: (sessions, outer_ts, within_ts, features), ys: (sessions, outer_ts, within_ts,
            n_actions)): The dataset; shorter sessions are padded with NaN.

    Raises:
        ValueError: If the number of time shifts differs from the number of additional inputs.
        AssertionError: If several choice columns are given for discrete actions.
    """
    if (timeshift_additional_inputs is not None
        and additional_inputs is not None
        and len(timeshift_additional_inputs) != len(additional_inputs)):
        raise ValueError(
            f"timeshift_additional_inputs length ({len(timeshift_additional_inputs)}) "
            f"!= additional_inputs length ({len(additional_inputs)})"
        )

    if isinstance(file, pd.DataFrame):
        df = file.copy()
    else:
        df = pd.read_csv(file, index_col=None)

    # Normalize ID columns to 0-indexed integers
    _normalize_ids(df, df_participant_id)
    _normalize_ids(df, df_experiment_id)
    if df_block not in df.columns:
        df[df_block] = 0

    groupby_kw = [df_participant_id, df_experiment_id, df_block]
    n_groups = df.groupby(groupby_kw).ngroups
    max_trials = df.groupby(groupby_kw).size().max()

    # Normalize choice columns for continuous vs discrete
    if continuous_action:
        choice_columns = [df_choice] if isinstance(df_choice, str) else list(df_choice)
        n_actions = len(choice_columns)
    else:
        assert isinstance(df_choice, str), "df_choice must be a single column name for discrete actions"
        choice_columns = [df_choice]
        n_actions = _prepare_choices(df, df_choice)

    additional_inputs, n_additional = _validate_additional_inputs(df, additional_inputs)

    if df_feedback is not None:
        df_feedback = (df_feedback,) if isinstance(df_feedback, str) else tuple(df_feedback)
    n_reward_cols = len(df_feedback) if (df_feedback is not None and continuous_action) else (n_actions if df_feedback is not None else 0)
    n_features = n_actions + n_reward_cols + n_additional + 5

    # Build 4D arrays: (sessions, outer_ts, within_ts, features)
    if df_trial is not None:
        xs, ys = _build_arrays_within_trial(
            df, groupby_kw, df_trial, df_choice, df_feedback, df_time,
            additional_inputs, n_actions, n_reward_cols, n_features,
            n_groups, remove_failed_trials,
            continuous_action=continuous_action, choice_columns=choice_columns,
        )
    else:
        xs, ys = _build_arrays_standard(
            df, groupby_kw, df_choice, df_feedback, additional_inputs,
            n_actions, n_reward_cols, n_features, n_groups, max_trials,
            remove_failed_trials,
            continuous_action=continuous_action, choice_columns=choice_columns,
        )

    if timeshift_additional_inputs is not None:
        xs, ys = _apply_timeshift(xs, ys, timeshift_additional_inputs, n_actions + n_reward_cols)

    return SpiceDataset(
        xs, ys, device=device, sequence_length=sequence_length,
        n_reward_features=n_reward_cols, continuous_action=continuous_action,
    )


def dataset_to_csv(
    dataset: SpiceDataset,
    path: str,
    df_participant_id: str = 'participant',
    df_experiment_id: str = 'experiment',
    df_block: str = 'block',
    df_choice: Union[str, List[str]] = 'choice',
    df_feedback: str = 'reward',
    additional_inputs: Optional[List[str]] = None,
) -> None:
    """Write a SpiceDataset to a CSV file; steps padded with NaN are skipped.

    Args:
        dataset (SpiceDataset, xs: (sessions, outer_ts, within_ts, features)): Dataset to write.
        path (str): Path of the CSV file.
        df_participant_id (str): Name of the participant column.
        df_experiment_id (str): Name of the experiment column.
        df_block (str): Name of the block column.
        df_choice (Union[str, List[str]]): Name of the choice column; a list of names for several continuous actions.
        df_feedback (str): Name of the reward column (prefix if there are several).
        additional_inputs (Optional[List[str]]): Names of the additional inputs. None: generic names.
    """
    xs = dataset.xs.cpu().numpy() if hasattr(dataset.xs, 'cpu') else np.array(dataset.xs)
    n_groups, _, n_within_ts, _ = xs.shape
    is_continuous = getattr(dataset, 'continuous_action', False)

    n_actions, n_reward_cols, n_additional = _infer_feature_layout(dataset)
    additional_inputs = _resolve_additional_input_names(additional_inputs, n_additional)
    is_full = _detect_full_feedback(xs, n_actions, n_reward_cols) if not is_continuous else False

    # Resolve choice column names for continuous multivariate actions
    if is_continuous and n_actions > 1:
        if isinstance(df_choice, str):
            choice_names = [f'{df_choice}_{i}' for i in range(n_actions)]
        else:
            choice_names = list(df_choice)
    else:
        choice_names = None  # single column, handled below

    rows = []
    for g in range(n_groups):
        session_meta = {
            df_participant_id: int(xs[g, 0, 0, -1]),
            df_experiment_id: int(xs[g, 0, 0, -2]),
            df_block: int(xs[g, 0, 0, -3]),
        }
        n_valid = int((~np.isnan(xs[g, :, 0, 0])).sum())

        for t in range(n_valid):
            for w in range(n_within_ts):
                if np.isnan(xs[g, t, w, 0]):
                    continue
                row = {
                    **session_meta,
                    'trial': int(xs[g, t, w, -4]),
                    'timestep': float(xs[g, t, w, -5]),
                }

                if is_continuous:
                    if choice_names is not None:
                        for a, name in enumerate(choice_names):
                            row[name] = float(xs[g, t, w, a])
                    else:
                        col_name = df_choice if isinstance(df_choice, str) else df_choice[0]
                        row[col_name] = float(xs[g, t, w, 0])
                else:
                    choice = int(np.argmax(xs[g, t, w, :n_actions]))
                    col_name = df_choice if isinstance(df_choice, str) else df_choice[0]
                    row[col_name] = choice

                if n_reward_cols > 0:
                    rewards = xs[g, t, w, n_actions:n_actions + n_reward_cols]
                    if is_continuous or is_full:
                        for r in range(n_reward_cols):
                            col = f'{df_feedback}_{r}' if n_reward_cols > 1 else df_feedback
                            row[col] = rewards[r]
                    else:
                        choice = int(np.argmax(xs[g, t, w, :n_actions]))
                        row[df_feedback] = rewards[choice] if not np.isnan(rewards[choice]) else np.nan
                if additional_inputs is not None:
                    for i, name in enumerate(additional_inputs):
                        row[name] = xs[g, t, w, n_actions + n_reward_cols + i]
                rows.append(row)

    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================================
# Dataset splitting and reshaping utilities
# ============================================================================

def split_data_along_timedim(dataset: SpiceDataset, split_ratio: float,
                             device: torch.device = torch.device('cpu')) -> tuple[SpiceDataset, SpiceDataset]:
    """Split every session in time: its first trials are training data, the rest test data.

    Sessions differ in length, so the split point is computed for each session: with split_ratio 0.8 a session whose
    last valid trial has index 120 is split at trial 96.

    Args:
        dataset (SpiceDataset, xs: (sessions, outer_ts, within_ts, features)): Dataset to split.
        split_ratio (float): Share of each session's trials used for training.
        device (torch.device): Device of the two datasets.

    Returns:
        dataset_train (SpiceDataset, xs: (sessions, longest training part, within_ts, features)): Training data, padded
            with NaN.
        dataset_test (SpiceDataset, xs: (sessions, longest test part, within_ts, features)): Test data, padded with NaN.
    """

    dim = 1
    xs, ys = dataset.xs, dataset.ys

    # Create a mask of non-zero elements
    non_nan_mask = 1-np.isnan(xs[..., 0]).int()

    # Find cumulative sum along the specified dimension in reverse order
    cumsum = torch.cumsum(non_nan_mask, dim)

    # Find the index where the cumulative sum becomes 1 in the reversed array
    last_nonzero_indices = torch.argmax(cumsum, dim=dim)

    # compute the indeces at which the data is going to be splitted into training and testing data
    split_indices = (last_nonzero_indices * split_ratio).int()

    # initialize training data and testing data storages with NaN padding
    # (model loss masking uses torch.isnan() to detect padding)
    train_xs = torch.full((xs.shape[0], max(split_indices), xs.shape[2], xs.shape[3]), float('nan'), device=dataset.device)
    test_xs = torch.full((xs.shape[0], max(last_nonzero_indices - split_indices), xs.shape[2], xs.shape[3]), float('nan'), device=dataset.device)
    train_ys = torch.full((xs.shape[0], max(split_indices), ys.shape[2], ys.shape[3]), float('nan'), device=dataset.device)
    test_ys = torch.full((xs.shape[0], max(last_nonzero_indices - split_indices), ys.shape[2], ys.shape[3]), float('nan'), device=dataset.device)

    # fill up training and testing data
    for index_session in range(xs.shape[0]):
        train_xs[index_session, :split_indices[index_session]] = xs[index_session, :split_indices[index_session]]
        test_xs[index_session, :last_nonzero_indices[index_session]-split_indices[index_session]] = xs[index_session, split_indices[index_session]:last_nonzero_indices[index_session]]
        train_ys[index_session, :split_indices[index_session]] = ys[index_session, :split_indices[index_session]]
        test_ys[index_session, :last_nonzero_indices[index_session]-split_indices[index_session]] = ys[index_session, split_indices[index_session]:last_nonzero_indices[index_session]]

        # these columns (Timesteps_in_trial, Trials, Blocks, Experiments, Participants) are getting filled up along the trial dimension
        train_xs[index_session, :, :, -5:] = xs[index_session, :train_xs.shape[1], :, -5:]
        test_xs[index_session, :, :, -5:] = xs[index_session, :test_xs.shape[1], :, -5:]

    return (
        SpiceDataset(train_xs, train_ys, device=device, n_reward_features=dataset.n_reward_features, continuous_action=dataset.continuous_action),
        SpiceDataset(test_xs, test_ys, device=device, n_reward_features=dataset.n_reward_features, continuous_action=dataset.continuous_action),
    )


def split_data_along_blockdim(dataset: SpiceDataset, test_blocks: list[int] = None,
                              device: torch.device = torch.device('cpu')) -> tuple[SpiceDataset, SpiceDataset]:
    """Split the sessions by their block id into training and test data.

    Args:
        dataset (SpiceDataset, xs: (sessions, outer_ts, within_ts, features)): Dataset to split.
        test_blocks (list[int]): Block ids of the test data. None: no split.
        device (torch.device): Device of the two datasets.

    Returns:
        dataset_train (SpiceDataset, xs: (training sessions, outer_ts, within_ts, features)): Sessions of all other
            blocks.
        dataset_test (SpiceDataset, xs: (test sessions, outer_ts, within_ts, features)): Sessions of `test_blocks`.
            Without `test_blocks` both outputs are the given dataset.

    Raises:
        ValueError: If a session belongs neither to the training nor to the test blocks.
    """

    if test_blocks is not None:

        xs, ys = dataset.xs.cpu(), dataset.ys.cpu()

        # get participant ids
        participants_ids = xs[:, 0, 0, -1].unique()

        # get sessions ids
        session_ids = xs[:, 0, 0, -3].unique()

        # set training sessions
        if test_blocks:
            session_ids_test = torch.tensor(test_blocks, dtype=torch.float32)
        else:
            session_ids_test = torch.tensor([])

        if all(session_ids[:-1] < 1):
            session_ids_test /= len(session_ids) - 1

        # build list of training sessions (only includes sessions that exist in data)
        session_ids_train = []
        for sid in session_ids:
            if not sid in session_ids_test:
                session_ids_train.append(sid)
        session_ids_train = torch.tensor(session_ids_train, dtype=torch.float32)

        # setup new variables - use lists to collect only existing participant-session combinations
        train_xs_list, test_xs_list, train_ys_list, test_ys_list = [], [], [], []

        for pid in participants_ids:
            for sid in session_ids:
                mask_ids = torch.logical_and(xs[:, 00, 0, -3] == sid, xs[:, 0, 0, -1] == pid)
                if mask_ids.max():
                    if sid in session_ids_train:
                        train_xs_list.append(xs[mask_ids])
                        train_ys_list.append(ys[mask_ids])
                    elif sid in session_ids_test:
                        test_xs_list.append(xs[mask_ids])
                        test_ys_list.append(ys[mask_ids])
                    else:
                        raise ValueError("session id was not found in training nor test sessions.")

        # stack into tensors - only includes actual data, no empty rows
        train_xs = torch.cat(train_xs_list, dim=0) if train_xs_list else torch.zeros((0, *xs.shape[1:]))
        train_ys = torch.cat(train_ys_list, dim=0) if train_ys_list else torch.zeros((0, *ys.shape[1:]))
        test_xs = torch.cat(test_xs_list, dim=0) if test_xs_list else torch.zeros((0, *xs.shape[1:]))
        test_ys = torch.cat(test_ys_list, dim=0) if test_ys_list else torch.zeros((0, *ys.shape[1:]))

        return (
            SpiceDataset(train_xs, train_ys, device=device, n_reward_features=dataset.n_reward_features, continuous_action=dataset.continuous_action),
            SpiceDataset(test_xs, test_ys, device=device, n_reward_features=dataset.n_reward_features, continuous_action=dataset.continuous_action),
        )

    else:
        return dataset, dataset
