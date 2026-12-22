"""Beta effects: does belonging to a group of participants relate to a behavioural criterion?

One Firth-penalized logistic regression per group, P(in the group) ~ criterion. Groups come from the *structure* of the
equations (who has which terms), never from the size of coefficients.

    participant_values   one criterion value per participant from the trial table
    presence_beta        slope and p value of one regression
    group_beta           the same with its checks: enough people, binary or continuous criterion
    add_fdr              Benjamini-Hochberg correction over a table of effects
"""

from typing import Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import chi2, false_discovery_control


def participant_values(data: pd.DataFrame, column: str, participant_col: str = 'participant',
                       aggregate: str = 'mean') -> np.ndarray:
    """Aggregate a column of the trial table over each participant's trials.

    Order: first appearance in the data, the order in which ``csv_to_dataset`` numbers the participants.

    Args:
        data (pd.DataFrame, one line per trial): Trial table.
        column (str): Column to aggregate.
        participant_col (str): Column with the participant ids.
        aggregate (str): Name of a pandas aggregation.

    Returns:
        values (np.ndarray, (P,)): One value per participant.
    """
    values = data.groupby(participant_col)[column].agg(aggregate)
    return values.loc[data[participant_col].unique()].to_numpy()


def zscore(values: np.ndarray) -> np.ndarray:
    """Standardize values.

    Args:
        values (np.ndarray, float, (N,)): Values.

    Returns:
        scores (np.ndarray, float, (N,)): Mean 0 and SD 1; all 0 if the values do not vary.
    """
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)


def penalized_loglik(beta: np.ndarray, design: np.ndarray, presence: np.ndarray) -> float:
    """Compute Firth's penalized log-likelihood: log-likelihood + 1/2 log det of the Fisher information.

    Args:
        beta (np.ndarray, float, (2,)): Intercept and slope.
        design (np.ndarray, float, (N, 2)): Ones and the predictor.
        presence (np.ndarray, float, (N,)): 1 = in the group, 0 = not.

    Returns:
        loglik (float): Penalized log-likelihood.
    """
    linear = design @ beta
    probability = expit(linear)
    information = design.T @ ((probability * (1 - probability))[:, None] * design)
    return np.sum(presence * linear - np.logaddexp(0, linear)) + 0.5 * np.linalg.slogdet(information)[1]


def firth_profile(design: np.ndarray, presence: np.ndarray, slope: float, intercept_bound: float = 40.0) -> float:
    """Maximize the penalized log-likelihood over the intercept, at a fixed slope.

    It is unimodal in the intercept, so a bounded scalar search is enough, even where fitted probabilities saturate.

    Args:
        design (np.ndarray, float, (N, 2)): Ones and the predictor.
        presence (np.ndarray, float, (N,)): 1 = in the group, 0 = not.
        slope (float): Fixed slope.
        intercept_bound (float): The intercept is searched in [-bound, bound].

    Returns:
        loglik (float): Maximum over the intercept.
    """
    result = minimize_scalar(lambda intercept: -penalized_loglik(np.array([intercept, slope]), design, presence),
                             bounds=(-intercept_bound, intercept_bound), method='bounded', options={'xatol': 1e-8})
    return -result.fun


def firth_fit(design: np.ndarray, presence: np.ndarray,
              slope_grid: np.ndarray = np.linspace(-15, 15, 121)) -> Tuple[float, float]:
    """Fit the slope of a Firth logistic regression.

    The penalized likelihood is not concave in the slope (an extreme predictor value can add a second mode near zero),
    so the slope is searched globally: the profile on `slope_grid`, refined around its best point.

    Args:
        design (np.ndarray, float, (N, 2)): Ones and the predictor.
        presence (np.ndarray, float, (N,)): 1 = in the group, 0 = not.
        slope_grid (np.ndarray, float, (G,)): Slopes to try, ascending.

    Returns:
        slope (float): Best slope.
        loglik (float): Penalized log-likelihood there.

    Raises:
        np.linalg.LinAlgError: If the best slope lies at the edge of the grid.
    """
    profile = []
    for slope in slope_grid:
        profile.append(firth_profile(design, presence, slope))
    best = int(np.argmax(profile))
    if best in (0, len(slope_grid) - 1):
        raise np.linalg.LinAlgError('Firth slope outside the search grid')
    result = minimize_scalar(lambda slope: -firth_profile(design, presence, slope),
                             bounds=(slope_grid[best - 1], slope_grid[best + 1]), method='bounded', options={'xatol': 1e-6})
    return result.x, -result.fun


def presence_beta(presence: np.ndarray, predictor: np.ndarray, standardize: bool = True) -> Tuple[float, float]:
    """Relate belonging to a group to one predictor (Firth logistic regression).

    The penalty keeps beta finite when a group has nobody, or everybody, with a term.

    Args:
        presence (np.ndarray, float, (N,)): 1 = in the group, 0 = not.
        predictor (np.ndarray, float, (N,)): Predictor without NaN.
        standardize (bool): Standardize the predictor; False for a 0/1 predictor.

    Returns:
        beta (float): Change in log odds per SD, or log odds ratio of a 0/1 predictor; NaN if the fit fails
            (`LinAlgError` is caught).
        p (float): P value of the penalized likelihood-ratio test; NaN if the fit fails.
    """
    design = np.column_stack([np.ones(len(predictor)), zscore(predictor) if standardize else predictor])
    try:
        slope, maximum = firth_fit(design, presence)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    statistic = max(2 * (maximum - firth_profile(design, presence, 0.0)), 0.0)
    return slope, chi2.sf(statistic, 1)


def group_beta(people: np.ndarray, criterion: np.ndarray, min_count: int = 5) -> dict:
    """Estimate the effect of a criterion on being in a group rather than anywhere else.

    Continuous criterion: log odds per SD. Binary 0/1 criterion: log odds ratio.

    Args:
        people (np.ndarray, bool, (P,)): Participants of the group.
        criterion (np.ndarray, float, (P,)): Continuous, or 0/1; NaN: participant left out.
        min_count (int): Fewest participants in and outside the group, and per value of a binary criterion.

    Returns:
        effect (dict): Entries beta, p and status: '' (estimated), 'too few people' or 'too strong to estimate' (beta
            and p are NaN).
    """
    # leave out participants without a value (e.g. the third diagnosis group)
    known = np.isfinite(criterion)
    # 1 = in the group, 0 = anywhere else
    inside, values = people[known].astype(float), criterion[known].astype(float)
    # a label comparison (0/1) or a continuous statistic?
    binary = len(np.unique(values)) == 2
    # the smallest of these counts decides whether an estimate makes sense
    counts = [inside.sum(), (1 - inside).sum()]
    if binary:
        counts += [values.sum(), (1 - values).sum()]
    if min(counts) < min_count:
        return dict(beta=np.nan, p=np.nan, status='too few people')
    beta, p = presence_beta(inside, values, standardize=not binary)
    return dict(beta=beta, p=p, status='' if np.isfinite(beta) else 'too strong to estimate')


def add_fdr(table: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Correct a table of effects for multiple tests (Benjamini-Hochberg).

    Args:
        table (pd.DataFrame, one line per effect): Effects with a column 'p'; NaN: not tested. All tested lines are one
            family.
        alpha (float): Largest q that counts as significant.

    Returns:
        table (pd.DataFrame): The table with the columns q and significant.
    """
    tested = table['p'].notna()
    q = pd.Series(np.nan, index=table.index)
    if tested.any():
        q[tested] = false_discovery_control(table.loc[tested, 'p'].astype(float))
    return table.assign(q=q, significant=q <= alpha)
