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

import itertools
import math
from typing import Callable, Optional

import torch
import torch.nn as nn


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
        super().__init__()
        self.log_scale = log_scale
        self.low, self.high = (math.log(low), math.log(high)) if log_scale else (low, high)
        self.start_range = start_range      # range of random starting values (natural scale); None: raw uniform(-3, 3)
        self.initial = initial
        self.raw = nn.Parameter(torch.zeros(n_participants))
        self.set(initial)

    @torch.no_grad()
    def set(self, value):
        """Set the parameter to `value` (a number or one value per participant), clipped to 1e-6 of the range."""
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
        """All participants' values, (n_participants,)."""
        value = self.low + (self.high - self.low) * torch.sigmoid(self.raw)
        return torch.exp(value) if self.log_scale else value

    def forward(self, participant_ids: torch.Tensor) -> torch.Tensor:
        return self.value()[participant_ids]


def masked_nll(log_likelihood_fn: Callable) -> Callable:
    """Mean negative log likelihood per scored trial. Trials without a target (padding) are dropped before the
    likelihood is computed: dropping them afterwards would still pass NaN gradients (0 * NaN) to the model."""
    def loss(prediction: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
        scored = ~torch.isnan(target).any(dim=-1)
        return -log_likelihood_fn(prediction[scored], target[scored]).mean()
    return loss


def session_participants(xs: torch.Tensor) -> torch.Tensor:
    """Participant index of every session, (B,)."""
    return xs[:, 0, 0, -1].nan_to_num(0.).long()


@torch.no_grad()
def participant_log_likelihood(model, dataset, log_likelihood_fn: Callable) -> torch.Tensor:
    """Summed log likelihood per participant (without the prior), (n_participants,)."""
    log_likelihood = log_likelihood_fn(model(dataset.xs)[0], dataset.ys).nan_to_num(0.)
    log_likelihood = log_likelihood.reshape(log_likelihood.shape[0], -1).sum(dim=1)
    return torch.zeros(model.n_participants, dtype=log_likelihood.dtype).index_add_(
        0, session_participants(dataset.xs), log_likelihood)


def log_prior(model) -> torch.Tensor:
    """Per-participant log prior, (n_participants,); zero if the model has none."""
    if hasattr(model, 'log_prior'):
        return model.log_prior(torch.arange(model.n_participants))
    return torch.zeros(model.n_participants)


def objective(model, dataset, log_likelihood_fn: Callable) -> torch.Tensor:
    """Negative log posterior summed over participants (negative log likelihood if the model has no prior)."""
    log_likelihood = log_likelihood_fn(*_scored(model, dataset))
    return -(log_likelihood.sum() + log_prior(model).sum())


def _scored(model, dataset):
    prediction, _ = model(dataset.xs)
    scored = ~torch.isnan(dataset.ys).any(dim=-1)
    return prediction[scored], dataset.ys[scored]


def fit_start(model, dataset, log_likelihood_fn: Callable, n_steps: int = 5, max_iter: int = 200):
    """Full-batch L-BFGS from the model's current parameters (frozen parameters stay as they are)."""
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.LBFGS(trainable, lr=1, max_iter=max_iter, history_size=50,
                                  tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = objective(model, dataset, log_likelihood_fn)
        loss.backward()
        return loss

    for _ in range(n_steps):
        optimizer.step(closure)
    return model


def fit(model, dataset, log_likelihood_fn: Callable, n_starts: int = 10, profile_grids: dict = None, seed: int = 0,
        verbose: bool = False):
    """Maximum likelihood (or posterior mode, with the model's prior) with multiple starts per participant.

    Parameters in `profile_grids` ({name: values}) are fitted once per grid value with that parameter fixed (a
    profile grid, for likelihoods too jagged in that parameter for gradient steps); the other parameters start from
    their initial values. Without profiled parameters, start 0 uses the initial values and the other n_starts - 1
    starts draw every parameter at random (`BoundedParameter.randomize`). Each participant keeps the start with the
    highest objective.
    """
    torch.manual_seed(seed)
    profile_grids = {name: grid for name, grid in (profile_grids or {}).items() if name in model.parameters_}
    names = list(profile_grids)
    starts = [dict(zip(names, values)) for values in itertools.product(*profile_grids.values())] \
        if names else [None] * n_starts

    best_state, best = None, torch.full((model.n_participants,), -float('inf'))
    for index, fixed in enumerate(starts):
        for name, parameter in model.parameters_.items():
            if fixed is None and index > 0:
                parameter.randomize()
            else:
                parameter.set(fixed[name] if fixed and name in fixed else parameter.initial)
        for name in fixed or {}:
            model.parameters_[name].raw.requires_grad_(False)
        fit_start(model, dataset, log_likelihood_fn)
        for name in fixed or {}:
            model.parameters_[name].raw.requires_grad_(True)

        score = participant_log_likelihood(model, dataset, log_likelihood_fn) + log_prior(model).detach()
        score = score.nan_to_num(-float('inf'))
        improved = score > best
        if best_state is None:
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        for key, value in model.state_dict().items():
            best_state[key][improved] = value[improved]
        best = torch.where(improved, score, best)
        if verbose:
            print(f'start {index + 1}/{len(starts)}: improved {int(improved.sum())} participants, '
                  f'objective {-best.sum().item():.2f}')
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def log_likelihood_per_trial(model, dataset, log_likelihood_fn: Callable) -> float:
    """Mean log likelihood per scored trial."""
    prediction, _ = model(dataset.xs)
    log_likelihood = log_likelihood_fn(prediction, dataset.ys)
    return log_likelihood[~torch.isnan(log_likelihood)].mean().item()
