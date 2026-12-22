"""Simulating a fitted model in its study's task (posterior predictive checks, model identification).

Every study's benchmarking_<study>.py defines ``generate_behavior(model, dataset) -> SpiceDataset``: one run of every
session of `dataset` with the model's own responses. The studies with discrete choices describe their task as an `Env`
and run it with `simulate_sessions`; the others replay their outcomes in their own loop.
"""

from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from spice import SpiceDataset
from weinhardt2026.utils.studies import benchmark_module


def simulate(study: str, model: Any, dataset: SpiceDataset, seed: int) -> SpiceDataset:
    """Simulate one run of a dataset with the study's own simulation. SPICE runs in the mode set by the caller.

    Args:
        study (str): Name of the study.
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, W, F)): Real sessions to simulate.
        seed (int): Seed of the simulation.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    torch.manual_seed(seed)
    return benchmark_module(study).generate_behavior(model, dataset)


class Env:
    """A task, processing all sessions (participant x block) in parallel."""

    def reset(self, block_ids: torch.Tensor, participant_ids: torch.Tensor) -> None:
        """Start all sessions.

        Args:
            block_ids (torch.Tensor, int, (n_sessions,)): Block of every session, as in the metadata of the dataset.
            participant_ids (torch.Tensor, int, (n_sessions,)): Participant of every session, as in the metadata of the
                dataset.

        Raises:
            NotImplementedError: Always; every environment replaces this method.
        """
        raise NotImplementedError

    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Advance all sessions by one trial. An environment returns the observation (n_sessions, n_features): the
        columns of the dataset between the actions and the metadata.

        Args:
            action (torch.Tensor, int, (n_sessions,)): Chosen actions.

        Raises:
            NotImplementedError: Always; every environment replaces this method.
        """
        raise NotImplementedError


@torch.no_grad()
def simulate_sessions(model: Any, dataset: SpiceDataset, environment: Env) -> SpiceDataset:
    """Simulate the sessions of a dataset (same trial counts and metadata) with the model's actions and the
    environment's observations. The first action is uniformly random because the model has seen no trial yet.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.
        environment (Env): Environment of the task.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions, NaN where the real ones are padded.
    """
    n_sessions, n_trials = dataset.xs.shape[:2]
    n_actions = dataset.n_actions
    environment.reset(block_ids=dataset.xs[:, 0, 0, -3].long(), participant_ids=dataset.xs[:, 0, 0, -1].long())

    device = model.device if hasattr(model, 'device') else next(model.parameters()).device
    xs, ys = dataset.xs.clone().to(device), torch.zeros_like(dataset.ys, device=device)
    padded = torch.isnan(dataset.xs[:, :, 0, 0])

    action = torch.randint(n_actions, (n_sessions,), device=device)
    state = None
    for t in tqdm(range(n_trials)):
        xs[:, t, 0, :n_actions] = torch.nn.functional.one_hot(action, n_actions).float()
        xs[:, t, 0, n_actions:-5] = environment.step(action.cpu()).to(device)
        xs[padded[:, t], t] = 0     # finite inputs for the model; NaN again at the end

        logits, state = model(xs[:, t:t + 1], state)
        if logits.dim() == 5:       # SPICE: (members, B, T, W, A)
            logits = logits.mean(dim=0)
        action = torch.multinomial(torch.softmax(logits[:, -1, 0, :n_actions], dim=-1), 1).squeeze(-1)
        ys[:, t, 0, :] = torch.nn.functional.one_hot(action, n_actions).float()

    xs[padded] = float('nan')
    ys[padded] = float('nan')
    return SpiceDataset(xs.cpu(), ys.cpu(), n_reward_features=dataset.n_reward_features)


def choices_and_rewards(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray]:
    """Read the choices and rewards from a dataset.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Data.

    Returns:
        choices (np.ndarray, float, (n_sessions, n_trials)): Index of the chosen action; NaN where padded.
        rewards (np.ndarray, float, (n_sessions, n_trials)): Reward, summed over the reward columns; NaN where padded.
    """
    xs = dataset.xs[:, :, 0]
    padded = torch.isnan(xs[..., 0])
    n_actions = dataset.n_actions
    choices = xs[..., :n_actions].argmax(dim=-1).float()
    rewards = xs[..., n_actions:n_actions + dataset.n_reward_features].nan_to_num(0.).sum(dim=-1)
    choices[padded] = float('nan')
    rewards[padded] = float('nan')
    return choices.numpy(), rewards.numpy()
