"""ganesh2024a: the benchmark (Bayesian belief update) and the simulation of the task."""

import math
from typing import Any

import torch
import torch.nn as nn

from spice import SpiceDataset, csv_to_dataset
from weinhardt2026.utils.task import Env, simulate_sessions
from weinhardt2026.utils.studies import STUDIES, data_path


N_GRID = 100
KAPPA_MAX = 0.1


class BayesianModel(nn.Module):
    """Normative Bayesian belief-update model (Agent from Ganesh et al., 2024).

    Maintains a discretized belief distribution over the contingency parameter
    mu in [0, 1], which links a latent perceptual state to reward probability.
    On each trial the model:
      1. Observes a noisy contrast difference between two Gabor patches.
      2. Computes a posterior belief over which stimulus has higher contrast.
      3. Uses the current belief about mu to compute expected action values.
      4. Updates the mu belief after observing the reward.

    Generative model:
        mu ~ P(mu)                           (prior: uniform; updated each trial)
        s ~ Bernoulli(mu)                    (latent state: which side is rewarded)
        o_t | s ~ N(contrast_diff, sigma^2)  (noisy perceptual observation)
        r | a, s, mu:
            P(r=1 | a matches s) = mu
            P(r=1 | a mismatches s) = 1 - mu

    Learnable parameters (per participant):
        beta:  Inverse softmax temperature  [1, 25]
        sigma: Perceptual noise parameter   [0.01, 0.1]

    State:
        belief_product: (B, N_GRID) unnormalized discrete posterior over mu.
    """

    def __init__(self, n_participants: int, n_actions: int = 2):
        """Create the parameters, one value per participant.

        Args:
            n_participants (int): Number of participants P.
            n_actions (int): Number of actions A.
        """
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = n_actions

        self.beta_raw = nn.Parameter(torch.zeros(n_participants))
        self.sigma_raw = nn.Parameter(torch.zeros(n_participants))

        self.register_buffer('p_mu', torch.linspace(0, 1, N_GRID))

    # ------------------------------------------------------------------
    # Parameter transforms
    # ------------------------------------------------------------------

    @property
    def beta(self) -> torch.Tensor:
        """Inverse temperature.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [1, 25].
        """
        return torch.clamp(torch.nn.functional.softplus(self.beta_raw) + 1.0, 1.0, 25.0)

    @property
    def sigma(self) -> torch.Tensor:
        """Perceptual noise.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0.01, 0.1].
        """
        return torch.clamp(torch.sigmoid(self.sigma_raw) * 0.09 + 0.01, 0.01, 0.1)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the next choice of every trial.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features: [action_0, action_1, reward_0, reward_1,
                contrast_diff_current, contrast_diff_next, timestep, trial, block, experiment, participant].
            prev_state (dict[str, torch.Tensor] | None, 'belief_product': (B, N_GRID)): State to start from. None: flat
                belief.

        Returns:
            logits (torch.Tensor, float, (B, T, 1, A)): Logits of the next choice.
            state (dict[str, torch.Tensor], 'belief_product': (B, N_GRID)): Belief after the last trial.
        """
        inputs = inputs.permute(1, 2, 0, 3)  # (B,T,W,F) -> (T,W,B,F)
        inputs = inputs[:, 0]  # squeeze W -> (T, B, F)
        T, B, _ = inputs.shape
        inputs = inputs.nan_to_num(0.0)

        participant_ids = inputs[0, :, -1].long()
        beta = self.beta[participant_ids]    # (B,)
        sigma = self.sigma[participant_ids]  # (B,)

        if prev_state is not None:
            self.set_state(prev_state)
        else:
            self.set_initial_state(B)

        belief = self.state['belief_product']  # (B, N_GRID)
        logits = torch.zeros(T, B, self.n_actions, device=inputs.device)

        for t in range(T):
            actions_t = inputs[t, :, :self.n_actions]                    # (B, 2)
            rewards_t = inputs[t, :, self.n_actions:2 * self.n_actions]  # (B, 2)
            cd_current = inputs[t, :, 2 * self.n_actions]                # (B,)
            cd_next = inputs[t, :, 2 * self.n_actions + 1]               # (B,)

            had_choice = actions_t.sum(dim=-1) > 0
            action_idx = actions_t.argmax(dim=-1)
            reward_scalar = (rewards_t * actions_t).sum(dim=-1)

            # ---- Bayesian belief update from current trial ----
            pi_0, pi_1 = self._state_beliefs(cd_current, sigma)

            # Recode reward: flip when action=1 so it reflects state-0-action-0 contingency
            r = torch.where(action_idx == 0, reward_scalar, 1.0 - reward_scalar)

            # Bayesian update factors (numerical path from Agent.m)
            q_0 = pi_1 * r + pi_0 * (1.0 - r)
            q_1 = (2.0 * r - 1.0) * (pi_0 - pi_1)

            # Multiplicative posterior update
            update = q_1.unsqueeze(-1) * self.p_mu + q_0.unsqueeze(-1)  # (B, N_GRID)
            update = torch.where(had_choice.unsqueeze(-1), update, torch.ones_like(update))
            belief = (belief * update).clamp(min=1e-30)

            # Expected mu from normalized belief
            belief_norm = belief / belief.sum(dim=-1, keepdim=True)
            E_mu = (belief_norm * self.p_mu).sum(dim=-1)  # (B,)

            # ---- Action values for next choice (based on next contrast) ----
            pi_0n, pi_1n = self._state_beliefs(cd_next, sigma)

            v_a0 = (pi_0n - pi_1n) * E_mu + pi_1n
            v_a1 = (pi_1n - pi_0n) * E_mu + pi_0n

            logits[t] = beta.unsqueeze(-1) * torch.stack([v_a0, v_a1], dim=-1)

        self.state['belief_product'] = belief

        logits = logits.unsqueeze(1)  # (T, B, 2) -> (T, 1, B, 2)
        logits = logits.permute(2, 0, 1, 3)  # -> (B, T, 1, 2)

        return logits, self.get_state()

    # ------------------------------------------------------------------
    # Perceptual belief computation
    # ------------------------------------------------------------------

    def _state_beliefs(self, contrast_diff: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Beliefs about the state of the trial given the observed contrast difference, from a truncated normal
        distribution.

        Args:
            contrast_diff (torch.Tensor, float, (B,)): Contrast difference.
            sigma (torch.Tensor, float, (B,)): Perceptual noise.

        Returns:
            pi_0 (torch.Tensor, float, (B,)): P(state 0): the left patch has the lower contrast (contrast_diff <= 0).
            pi_1 (torch.Tensor, float, (B,)): P(state 1): the left patch has the higher contrast.
        """
        u = self._normal_cdf(0.0, contrast_diff, sigma)
        v = self._normal_cdf(-KAPPA_MAX, contrast_diff, sigma)
        w = self._normal_cdf(KAPPA_MAX, contrast_diff, sigma)

        denom = (w - v).clamp(min=1e-10)
        pi_0 = ((u - v) / denom).clamp(0.0, 1.0)
        pi_1 = ((w - u) / denom).clamp(0.0, 1.0)
        return pi_0, pi_1

    @staticmethod
    def _normal_cdf(x: float, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Distribution function of N(mean, std^2).

        Args:
            x (float): Point.
            mean (torch.Tensor, float, (B,)): Means.
            std (torch.Tensor, float, (B,)): Standard deviations.

        Returns:
            probability (torch.Tensor, float, (B,)): P(X <= x).
        """
        return 0.5 * (1.0 + torch.erf((x - mean) / (std * math.sqrt(2))))

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def set_initial_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        """Set the state to a flat belief.

        Args:
            batch_size (int): Number of sessions B.

        Returns:
            state (dict[str, torch.Tensor], 'belief_product': (B, N_GRID)): The new state.
        """
        device = self.p_mu.device
        self.state = {
            'belief_product': torch.ones(batch_size, N_GRID, device=device),
        }
        return self.get_state()

    def set_state(self, state_dict: dict[str, torch.Tensor]):
        """Replace the state.

        Args:
            state_dict (dict[str, torch.Tensor], 'belief_product': (B, N_GRID)): New state.
        """
        self.state = state_dict

    def get_state(self, detach: bool = False) -> dict[str, torch.Tensor]:
        """Return the state.

        Args:
            detach (bool): Cut the state off from the gradient.

        Returns:
            state (dict[str, torch.Tensor], 'belief_product': (B, N_GRID)): The state.
        """
        if detach:
            return {k: v.detach() for k, v in self.state.items()}
        return self.state

    def count_parameters(self) -> int:
        """Count the free parameters per participant: beta, sigma.

        Returns:
            n_parameters (int): 2.
        """
        return 2  # beta, sigma per participant


class EnvironmentGanesh2024a(Env):
    """Two-armed bandit with perceptual contrast stimuli (Ganesh et al., 2024).

    On each trial the participant sees two Gabor patches with different contrasts
    and chooses one; exactly one side is rewarded. Which side, follows the block's
    contingency between contrast and reward, which is not stored in the data.

    The environment therefore replays the original trials: the contrast differences
    and both sides' outcomes (reward_left, reward_right; see payout_schedule)
    are task stimuli, not model-dependent, and the model receives the outcome of the
    side it chose.

    Sessions are processed in parallel: one session per (participant, block) pair.
    """

    def __init__(self, contrast_current: torch.Tensor, contrast_next: torch.Tensor, rewards: torch.Tensor):
        """Create the environment.

        Args:
            contrast_current (torch.Tensor, float, (n_sessions, n_trials)): Contrast difference of the current trial.
            contrast_next (torch.Tensor, float, (n_sessions, n_trials)): Contrast difference of the next trial.
            rewards (torch.Tensor, float, (n_sessions, n_trials, A)): Outcome of each side on each trial.
        """
        self.contrast_current = contrast_current
        self.contrast_next = contrast_next
        self.rewards = rewards
        self.trial_counter = 0

    def reset(self, block_ids: torch.Tensor, participant_ids: torch.Tensor) -> None:
        """Start all sessions at the first trial.

        Args:
            block_ids (torch.Tensor, int, (n_sessions,)): Block of every session.
            participant_ids (torch.Tensor, int, (n_sessions,)): Participant of every session.
        """
        self.trial_counter = 0

    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Replay the chosen side's outcome on the current trial.

        Args:
            action (torch.Tensor, int, (n_sessions,)): 0 = left, 1 = right.

        Returns:
            observation (torch.Tensor, float, (n_sessions, 4)): [reward_0, reward_1, contrast_current, contrast_next];
                the reward of the other side is NaN.
        """
        n_sessions = action.shape[0]
        t = self.trial_counter
        sessions = torch.arange(n_sessions)

        # Partial feedback: only reveal reward for chosen action
        reward_cols = torch.full((n_sessions, self.rewards.shape[-1]), float('nan'))
        reward_cols[sessions, action] = self.rewards[sessions, t, action]

        observation = torch.cat([
            reward_cols,
            self.contrast_current[:n_sessions, t].unsqueeze(-1),
            self.contrast_next[:n_sessions, t].unsqueeze(-1),
        ], dim=-1)

        self.trial_counter += 1

        return observation


def payout_schedule() -> torch.Tensor:
    """Read both sides' outcome on every trial.

    Returns:
        payouts (torch.Tensor, float, (n_sessions, n_trials, 2)): (reward_left, reward_right), aligned with the
            dataset's sessions (without the last trial of each session, as data_ganesh2024a.prepare_dataset); missing
            trials get 0.
    """
    columns = STUDIES['ganesh2024a'].data_kwargs | {'additional_inputs': ['reward_left', 'reward_right']}
    dataset = csv_to_dataset(file=data_path('ganesh2024a'), **columns)
    n_actions = dataset.n_actions
    return dataset.xs[:, :-1, 0, 2 * n_actions:2 * n_actions + 2].nan_to_num(0.)


def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate the task with a model; contrasts and outcomes are replayed.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): The study's sessions, or whole replications of them.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    n_actions = dataset.n_actions
    payouts = payout_schedule()
    environment = EnvironmentGanesh2024a(
        contrast_current=dataset.xs[:, :, 0, 2 * n_actions].nan_to_num(0.),
        contrast_next=dataset.xs[:, :, 0, 2 * n_actions + 1].nan_to_num(0.),
        rewards=payouts.repeat(dataset.xs.shape[0] // payouts.shape[0], 1, 1),
    )
    return simulate_sessions(model, dataset, environment)
