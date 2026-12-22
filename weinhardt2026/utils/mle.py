"""Maximum-likelihood fitting of per-participant benchmark models (bounded parameters, multi-start L-BFGS).

Used by the benchmarks that are fitted as in their original papers, by MLE per participant with box bounds and
several starting points (foucault2026, bruckner2025). The participants' parameters are independent, so all
participants are fitted at once by full-batch L-BFGS on the summed likelihood, and each participant keeps its best
start.

A model fitted here
    - holds its parameters as `BoundedParameter`s in `model.parameters_` (an nn.ModuleDict),
    - has `n_participants`,
    - maps `model(xs)` to (prediction, state), scored by `log_likelihood_fn(prediction, ys)` per trial (NaN for
      padded trials is allowed: they are dropped before the likelihood, see `masked_nll`),
    - optionally defines `log_prior(participant_ids)`, a per-participant log prior added to the objective.
"""

import math
from typing import Callable, Optional

import torch
import torch.nn as nn

from spice import SpiceDataset


class BoundedParameter(nn.Module):
    """One parameter per participant, kept within (low, high) by a scaled sigmoid (on the log scale if log_scale)."""

    def __init__(
        self,
        n_participants: int,
        low: float,
        high: float,
        initial: float,
        log_scale: bool = False,
        start_range: Optional[tuple] = None,
    ):
        """Create a parameter with one value per participant that stays within its bounds.

        Args:
            n_participants (int): Number of participants P.
            low (float): Lower bound.
            high (float): Upper bound.
            initial (float): Starting value.
            log_scale (bool): Move on a log scale between the bounds.
            start_range (Optional[tuple]): Range (low, high) of random starting values. None: uniform on the raw scale,
                -3 to 3.
        """
        super().__init__()
        self.log_scale = log_scale
        self.low, self.high = (math.log(low), math.log(high)) if log_scale else (low, high)
        self.start_range = start_range      # range of random starting values (natural scale); None: raw uniform(-3, 3)
        self.initial = initial
        self.raw = nn.Parameter(torch.zeros(n_participants))
        self.set(initial)

    @torch.no_grad()
    def set(self, value: float | torch.Tensor):
        """Set the parameter to a value, clipped to 1e-6 of its range.

        Args:
            value (float | torch.Tensor, float, scalar or (P,)): New value for all or for each participant.
        """
        value = torch.as_tensor(value, dtype=self.raw.dtype)
        if self.log_scale:
            value = torch.log(value)
        fraction = ((value - self.low) / (self.high - self.low)).clamp(1e-6, 1 - 1e-6)
        self.raw.copy_(torch.log(fraction / (1 - fraction)).expand_as(self.raw))

    @torch.no_grad()
    def randomize(self):
        """Draw every participant's starting value: uniform within `start_range`, else uniform on the raw scale."""
        if self.start_range is None:
            self.raw.uniform_(-3., 3.)
        else:
            self.set(torch.empty_like(self.raw).uniform_(*self.start_range))

    def value(self) -> torch.Tensor:
        """Values of all participants.

        Returns:
            value (torch.Tensor, float, (P,)): Values within the bounds.
        """
        value = self.low + (self.high - self.low) * torch.sigmoid(self.raw)
        return torch.exp(value) if self.log_scale else value

    def forward(self, participant_ids: torch.Tensor) -> torch.Tensor:
        """Values of the given participants.

        Args:
            participant_ids (torch.Tensor, int, any): Participants.

        Returns:
            value (torch.Tensor, float, as `participant_ids`): Their values.
        """
        return self.value()[participant_ids]


def masked_nll(log_likelihood_fn: Callable) -> Callable:
    """Make a loss from a log likelihood: the mean negative log likelihood per scored trial. Trials without a target
    (padding) are dropped before the likelihood is computed: dropping them afterwards would still pass NaN gradients (0
    * NaN) to the model.

    Args:
        log_likelihood_fn (Callable): (prediction (..., A), target (..., Y)) -> (...).

    Returns:
        loss (Callable): Loss function for the training.
    """
    def loss(prediction: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
        """The loss of the scored trials.

        Args:
            prediction (torch.Tensor, float, (..., A)): Outputs of the model.
            target (torch.Tensor, float, (..., Y)): Targets; NaN where a trial is not scored.
            **kwargs (Any): Ignored (further arguments of the training loop).

        Returns:
            loss (torch.Tensor, float, scalar): Mean negative log likelihood.
        """
        scored = ~torch.isnan(target).any(dim=-1)
        return -log_likelihood_fn(prediction[scored], target[scored]).mean()
    return loss


def session_participants(xs: torch.Tensor) -> torch.Tensor:
    """Participant of every session.

    Args:
        xs (torch.Tensor, float, (B, T, W, F)): Input features.

    Returns:
        participant_ids (torch.Tensor, int, (B,)): Index of the participant.
    """
    return xs[:, 0, 0, -1].nan_to_num(0.).long()


@torch.no_grad()
def participant_log_likelihood(model: torch.nn.Module, dataset: SpiceDataset,
                               log_likelihood_fn: Callable) -> torch.Tensor:
    """Log likelihood summed per participant, without the prior.

    Args:
        model (torch.nn.Module): Model with n_participants parameter sets.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        log_likelihood_fn (Callable): (prediction (..., A), target (..., Y)) -> (...).

    Returns:
        log_likelihood (torch.Tensor, float, (P,)): Log likelihood of every participant.
    """
    log_likelihood = log_likelihood_fn(model(dataset.xs)[0], dataset.ys).nan_to_num(0.)
    log_likelihood = log_likelihood.reshape(log_likelihood.shape[0], -1).sum(dim=1)
    return torch.zeros(model.n_participants, dtype=log_likelihood.dtype).index_add_(
        0, session_participants(dataset.xs), log_likelihood)


def log_prior(model: torch.nn.Module) -> torch.Tensor:
    """Log prior per participant.

    Args:
        model (torch.nn.Module): Model, with a method log_prior if it has a prior.

    Returns:
        log_prior (torch.Tensor, float, (P,)): Log prior; 0 if the model has none.
    """
    if hasattr(model, 'log_prior'):
        return model.log_prior(torch.arange(model.n_participants))
    return torch.zeros(model.n_participants)


def objective(model: torch.nn.Module, dataset: SpiceDataset, log_likelihood_fn: Callable) -> torch.Tensor:
    """Negative log posterior summed over participants (negative log likelihood if the model has no prior).

    Args:
        model (torch.nn.Module): Model.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        log_likelihood_fn (Callable): (prediction (..., A), target (..., Y)) -> (...).

    Returns:
        objective (torch.Tensor, float, scalar): Value to minimize.
    """
    prediction, _ = model(dataset.xs)
    scored = ~torch.isnan(dataset.ys).any(dim=-1)
    return -(log_likelihood_fn(prediction[scored], dataset.ys[scored]).sum() + log_prior(model).sum())


def fit_start(model: torch.nn.Module, dataset: SpiceDataset, log_likelihood_fn: Callable) -> torch.nn.Module:
    """Fit the model from its current parameters with L-BFGS on all data.

    Args:
        model (torch.nn.Module): Model; changed in place.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        log_likelihood_fn (Callable): (prediction (..., A), target (..., Y)) -> (...).

    Returns:
        model (torch.nn.Module): The fitted model.
    """
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=200, history_size=50,
                                  tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')

    def closure() -> torch.Tensor:
        """Loss and gradients at the current parameters, as L-BFGS asks for them.

        Returns:
            loss (torch.Tensor, float, scalar): Value of ``objective``.
        """
        optimizer.zero_grad()
        loss = objective(model, dataset, log_likelihood_fn)
        loss.backward()
        return loss

    for _ in range(5):
        optimizer.step(closure)
    return model


def fit(model: torch.nn.Module, dataset: SpiceDataset, log_likelihood_fn: Callable, n_starts: int = 10, seed: int = 0,
        verbose: bool = False) -> torch.nn.Module:
    """Maximum likelihood (or posterior mode, with the model's prior) with several starts per participant.

    Start 0 uses the initial values, the other n_starts - 1 draw every parameter at random
    (``BoundedParameter.randomize``). Each participant keeps the start with the highest objective; a start that ends in
    NaN counts as the worst.

    Args:
        model (torch.nn.Module): Model with its BoundedParameters in `parameters_`; changed in place.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        log_likelihood_fn (Callable): (prediction (..., A), target (..., Y)) -> (...).
        n_starts (int): Number of starts.
        seed (int): Seed of the random starts.
        verbose (bool): Print the progress.

    Returns:
        model (torch.nn.Module): Model with every participant's best parameters.
    """
    torch.manual_seed(seed)
    best_state, best = None, torch.full((model.n_participants,), -float('inf'))
    for start in range(n_starts):
        for parameter in model.parameters_.values():
            if start == 0:
                parameter.set(parameter.initial)
            else:
                parameter.randomize()
        fit_start(model, dataset, log_likelihood_fn)

        score = participant_log_likelihood(model, dataset, log_likelihood_fn) + log_prior(model).detach()
        score = score.nan_to_num(-float('inf'))
        improved = score > best
        if best_state is None:
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        for key, value in model.state_dict().items():
            best_state[key][improved] = value[improved]
        best = torch.where(improved, score, best)
        if verbose:
            print(f'start {start + 1}/{n_starts}: improved {int(improved.sum())} participants, '
                  f'objective {-best.sum().item():.2f}')
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def log_likelihood_per_trial(model: torch.nn.Module, dataset: SpiceDataset, log_likelihood_fn: Callable) -> float:
    """Mean log likelihood per scored trial.

    Args:
        model (torch.nn.Module): Model.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        log_likelihood_fn (Callable): (prediction (..., A), target (..., Y)) -> (...).

    Returns:
        log_likelihood (float): Mean over the trials that are not NaN.
    """
    prediction, _ = model(dataset.xs)
    log_likelihood = log_likelihood_fn(prediction, dataset.ys)
    return log_likelihood[~torch.isnan(log_likelihood)].mean().item()
