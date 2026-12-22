"""Scoring a study's models: outputs, log likelihoods and information criteria.

Every model of a study is scored by the same likelihood: the study's own (`log_likelihood` of its config:
continuous responses, choices within a trial), else the softmax probability of the chosen action.
"""

from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset, SpiceEstimator
from weinhardt2026.utils.studies import STUDIES

EPS = 1e-9
SESSIONS_PER_PASS = 32     # sessions per forward pass (sessions are independent; bounds the memory of large data)


# ── Outputs ─────────────────────────────────────────────────────────

def _forward(model: Callable, xs: torch.Tensor) -> torch.Tensor:
    """Run a model without its state.

    Args:
        model (Callable): Model that returns (outputs, state).
        xs (torch.Tensor, float, (B, T, W, F)): Input features.

    Returns:
        outputs (torch.Tensor, float, (B, T, W, A), SPICE with a leading E): Outputs on the CPU, without gradient.
    """
    outputs, _ = model(xs)
    return outputs.detach().cpu()


@torch.no_grad()
def predict(model: Any, dataset: SpiceDataset, use_sindy: bool = None) -> torch.Tensor:
    """Outputs of a model for a dataset, in batches of SESSIONS_PER_PASS sessions.

    Args:
        model (Any): Model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        use_sindy (bool): Only for SPICE: equations (True) or RNN (False). None: another model, run on the CPU.

    Returns:
        outputs (torch.Tensor, float, (B, T, W, A)): Outputs on the CPU.
    """
    batches = dataset.xs.split(SESSIONS_PER_PASS)
    if use_sindy is None:
        model.eval().to('cpu')
        return torch.cat([_forward(model, xs) for xs in batches])
    model.eval(use_sindy=use_sindy)
    return torch.cat([_forward(model, xs.to(model.device))[0] for xs in batches])


@torch.no_grad()
def predict_members(estimator: SpiceEstimator, dataset: SpiceDataset, use_sindy: bool = True) -> torch.Tensor:
    """Outputs of every ensemble member for a dataset.

    Args:
        estimator (SpiceEstimator): Fitted estimator.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        use_sindy (bool): Equations (True) or RNN (False).

    Returns:
        outputs (torch.Tensor, float, (E, B, T, W, A)): Outputs on the CPU.
    """
    estimator.eval(use_sindy=use_sindy)
    return torch.cat([_forward(estimator, xs.to(estimator.device)) for xs in dataset.xs.split(SESSIONS_PER_PASS)], dim=1)


# ── Log likelihood ──────────────────────────────────────────────────

def softmax_log_likelihood(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Log probability of the choices under softmax(outputs).

    Args:
        outputs (torch.Tensor, float, (..., A)): Logits.
        targets (torch.Tensor, float, (..., A)): One-hot choices.

    Returns:
        log_likelihood (torch.Tensor, float, (...)): Log probability; NaN where the target is NaN.
    """
    return (targets * torch.log(torch.softmax(outputs, dim=-1).clamp(EPS, 1 - EPS))).sum(dim=-1)


def log_likelihood_fn(study: str) -> Callable:
    """Log likelihood by which the study's models are scored.

    Args:
        study (str): Name of the study.

    Returns:
        log_likelihood_fn (Callable): (outputs (..., A), targets) -> (...): the study's own function or
            ``softmax_log_likelihood``.
    """
    return STUDIES[study].log_likelihood or softmax_log_likelihood


def score_kind(study: str) -> str:
    """How the study's prediction is reported.

    Args:
        study (str): Name of the study.

    Returns:
        kind (str): 'discrete' (softmax: as trial likelihood) or 'likelihood' (the study's own function: as log
            likelihood).
    """
    return 'likelihood' if STUDIES[study].log_likelihood else 'discrete'


def valid_trials(dataset: SpiceDataset) -> torch.Tensor:
    """Trials with data and a target at their first within-trial step.

    Args:
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.

    Returns:
        valid (torch.Tensor, bool, (B, T)): Valid trials.
    """
    return ~torch.isnan(dataset.xs[:, :, 0, 0]) & ~torch.isnan(dataset.ys[:, :, 0, 0])


def scored_dataset(study: str, dataset: SpiceDataset) -> SpiceDataset:
    """Copy of the dataset with NaN targets wherever the models are not scored (padding; `scored_targets` of the study's
    config).

    Args:
        study (str): Name of the study.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.

    Returns:
        scored (SpiceDataset, as `dataset`): Data with the scored targets.
    """
    ys = (STUDIES[study].scored_targets or torch.clone)(dataset.ys)
    scored = SpiceDataset(dataset.xs, ys, n_reward_features=dataset.n_reward_features, continuous_action=dataset.continuous_action)
    scored.ys[~valid_trials(scored)] = float('nan')
    return scored


def session_scores(study: str, outputs: torch.Tensor, dataset: SpiceDataset) -> pd.DataFrame:
    """Score a model's outputs per session.

    Args:
        study (str): Name of the study.
        outputs (torch.Tensor, float, (B, T, W, A)): Outputs of the model.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.

    Returns:
        sessions (pd.DataFrame, B rows): Columns participant, experiment, nll (summed over the scored trials) and
            n_trials.
    """
    scored = scored_dataset(study, dataset)
    nll = -log_likelihood_fn(study)(outputs, scored.ys)                 # (B, T, W); a trial = the sum over its steps
    return pd.DataFrame(dict(
        participant=dataset.xs[:, 0, 0, -1].long().numpy(), experiment=dataset.xs[:, 0, 0, -2].long().numpy(),
        nll=nll.nansum(dim=(1, 2)).double().numpy(), n_trials=valid_trials(scored).sum(dim=1).numpy(),
    ))


def log_likelihood_per_trial(sessions: pd.DataFrame) -> float:
    """Log likelihood per trial over all sessions.

    Args:
        sessions (pd.DataFrame, one row per session): Table of ``session_scores``.

    Returns:
        log_likelihood (float): Mean over the scored trials.
    """
    return -sessions['nll'].sum() / sessions['n_trials'].sum()


# ── Information criteria ────────────────────────────────────────────

def information_criteria(study: str, sessions: pd.DataFrame, n_parameters: np.ndarray, by: tuple = ('participant', 'experiment')) -> pd.DataFrame:
    """AIC = 2 NLL + 2 k and BIC = 2 NLL + k log n of every group of training sessions that shares its parameters. A
    group model shares them across all sessions: one row on the pooled data.

    Args:
        study (str): Name of the study.
        sessions (pd.DataFrame, one row per session): Table of ``session_scores`` on the training data.
        n_parameters (np.ndarray, float, (P, X)): Parameters per participant and experiment; size 1 where a dimension
            shares its parameters.
        by (tuple): Columns that identify a group.

    Returns:
        criteria (pd.DataFrame, one row per group): Columns n_trials, n_parameters, aic and bic.
    """
    if STUDIES[study].group_model:
        groups = sessions[['nll', 'n_trials']].sum().to_frame().T
        k = np.array([n_parameters[0, 0]])
    else:
        groups = sessions.groupby(list(by))[['nll', 'n_trials']].sum()
        groups = groups[groups['n_trials'] > 0]
        index = [groups.index.get_level_values(level).to_numpy() if level in by else 0 for level in ('participant', 'experiment')]
        k = np.broadcast_to(n_parameters[tuple(0 if size == 1 else ids for size, ids in zip(n_parameters.shape, index))], len(groups))
    return pd.DataFrame(dict(n_trials=groups['n_trials'], n_parameters=k, aic=2 * groups['nll'] + 2 * k,
                             bic=2 * groups['nll'] + k * np.log(groups['n_trials'])))
