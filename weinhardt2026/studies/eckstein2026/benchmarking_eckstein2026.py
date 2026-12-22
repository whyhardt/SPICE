"""eckstein2026: the benchmark (Best RL) and the simulation of the task."""

from typing import Any

import torch

from spice import SpiceDataset, csv_to_dataset
from weinhardt2026.utils.task import Env, simulate_sessions
from weinhardt2026.utils.studies import data_path


class BestRLModel(torch.nn.Module):
    """
    Best RL benchmark model of Eckstein et al. (2026), Nature Human Behaviour
    10:972-987, "Model architectures / Q-learning model architectures".

    The winner of their systematic comparison over 48 Q-learning variants, with
    six free parameters per participant (alpha, beta, f, kappa, b, Q_init).

    Per trial, in this order:

    1. Value update of the CHOSEN action only, with the linear update bias b that
       they added to match the freedom of their neural-network models (their eq. 2):
           Q(a_chosen) <- Q(a_chosen) + alpha * (r - Q(a_chosen)) + b
    2. Forgetting of ALL action values toward Q_init (their eq. 5):
           Q(a) <- (1 - f) * Q(a) + f * Q_init
    3. Perseveration (their eq. 4) — a bonus kappa on the action chosen on the
       previous trial, zero elsewhere:
           c(a_prev) = kappa,  c(not a_prev) = 0
    4. Additive choice rule with a single inverse temperature (their eq. 3):
           h = Q + c
           p = softmax(beta * h)

    This is the fixed-learning-rate model: the Pearce-Hall variable learning rate
    (their eqs. 6-8, parameter w) belongs to other variants in their comparison and
    is NOT part of Best RL.

    Parameter ranges are the ones they enforce:
        0 < alpha < 1,  -1 < b < 1,  0 < beta,  -1 < kappa < 1,  0 < f < 1,
        Q_init unrestricted.

    State variables (per trial):
    - q_values:     (B, n_actions) — action values
    - choice_trace: (B, n_actions) — kappa on the previous choice, 0 elsewhere
    """

    def __init__(
        self,
        n_actions: int = 4,
        n_participants: int = 1,
    ):
        """Create the parameters, one value per participant.

        Args:
            n_actions (int): Number of actions A.
            n_participants (int): Number of participants P.
        """
        super().__init__()

        self.n_actions = n_actions
        self.n_participants = n_participants

        self.alpha_raw         = torch.nn.Parameter(torch.zeros(n_participants))
        self.beta_raw          = torch.nn.Parameter(torch.zeros(n_participants))
        self.forget_rate_raw   = torch.nn.Parameter(torch.zeros(n_participants))
        self.perseveration_raw = torch.nn.Parameter(torch.zeros(n_participants))
        self.update_bias_raw   = torch.nn.Parameter(torch.zeros(n_participants))
        self.q_init            = torch.nn.Parameter(torch.zeros(n_participants))

    # ------------------------------------------------------------------
    # Parameter transforms (raw → constrained), ranges as in the paper
    # ------------------------------------------------------------------

    @staticmethod
    def _clip_raw(x: torch.Tensor) -> torch.Tensor:
        """Clip raw parameters to [-5, 5], before they are mapped to their ranges.

        Args:
            x (torch.Tensor, float, any): Raw values.

        Returns:
            x (torch.Tensor, float, as given): Clipped values.
        """
        return torch.clamp(x, -5.0, 5.0)

    @property
    def alpha(self):                       # 0 < alpha < 1
        """Learning rate.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0.01, 0.99].
        """
        return torch.clamp(torch.sigmoid(self._clip_raw(self.alpha_raw)), 0.01, 0.99)

    @property
    def beta(self):                        # 0 < beta
        """Inverse temperature.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0, 20].
        """
        return torch.clamp(torch.nn.functional.softplus(self._clip_raw(self.beta_raw)), 0.0, 20.0)

    @property
    def forget_rate(self):                 # 0 < f < 1
        """Forgetting rate of the unchosen arms.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0, 0.99].
        """
        return torch.clamp(torch.sigmoid(self._clip_raw(self.forget_rate_raw)), 0.0, 0.99)

    @property
    def perseveration(self):               # -1 < kappa < 1
        """Choice perseveration.

        Returns:
            value (torch.Tensor, float, (P,)): Values in (-1, 1).
        """
        return torch.tanh(self._clip_raw(self.perseveration_raw))

    @property
    def update_bias(self):                 # -1 < b < 1
        """Bias of the value update.

        Returns:
            value (torch.Tensor, float, (P,)): Values in (-1, 1).
        """
        return torch.tanh(self._clip_raw(self.update_bias_raw))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the next choice of every trial.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (B, A) per state): State to start from. None: initial state.

        Returns:
            logits (torch.Tensor, float, (B, T, 1, A)): Logits of the next choice.
            state (dict[str, torch.Tensor], (B, A) per state): Values and choice trace after the last trial.
        """

        inputs = inputs.permute(1, 2, 0, 3)  # → (T, B, F)
        inputs = inputs.squeeze(1)

        T, B, _ = inputs.shape
        inputs = inputs.nan_to_num(0.0)

        # Participant IDs are stored in the last feature column (SPICE convention)
        participant_ids = inputs[0, :, -1].long()  # (B,)

        alpha         = self.alpha[participant_ids].unsqueeze(-1)          # (B, 1)
        beta          = self.beta[participant_ids].unsqueeze(-1)           # (B, 1)
        forget_rate   = self.forget_rate[participant_ids].unsqueeze(-1)    # (B, 1)
        perseveration = self.perseveration[participant_ids].unsqueeze(-1)  # (B, 1)
        update_bias   = self.update_bias[participant_ids].unsqueeze(-1)    # (B, 1)
        q_init        = self.q_init[participant_ids].unsqueeze(-1)         # (B, 1)

        if prev_state is not None:
            self.set_state(prev_state)
        else:
            self.set_initial_state(batch_size=B, q_init=q_init)

        logits = torch.zeros(T, B, self.n_actions, device=inputs.device)

        for t in range(T):
            actions_t = inputs[t, :, :self.n_actions]                       # (B, n_actions) one-hot
            rewards_t = inputs[t, :, self.n_actions:2 * self.n_actions]     # (B, n_actions)

            q = self.state['q_values']                                      # (B, n_actions)
            c = self.state['choice_trace']                                  # (B, n_actions)

            had_choice = actions_t.sum(dim=-1, keepdim=True) > 0            # (B, 1)

            # 1. RW update of the chosen action, with the linear update bias b (eq. 2)
            reward_scalar = (rewards_t * actions_t).sum(dim=-1, keepdim=True)  # (B, 1)
            q_chosen = (q * actions_t).sum(dim=-1, keepdim=True)               # (B, 1)
            delta = reward_scalar - q_chosen                                   # (B, 1)
            q_updated = q + (alpha * delta + update_bias) * actions_t

            # 2. Forgetting of ALL action values toward Q_init (eq. 5)
            q_forgotten = (1.0 - forget_rate) * q_updated + forget_rate * q_init
            q = torch.where(had_choice, q_forgotten, q)

            # 3. Perseveration bonus on the action just chosen (eq. 4)
            c = torch.where(had_choice, perseveration * actions_t, c)

            # 4. Additive choice rule with a single inverse temperature (eq. 3)
            logits[t] = beta * (q + c)

            self.state = {'q_values': q, 'choice_trace': c}

        logits = logits.unsqueeze(1)
        logits = logits.permute(2, 0, 1, 3)  # → (B, T, n_actions)

        return logits, self.get_state()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def set_initial_state(self, batch_size: int = 1, q_init: torch.Tensor = None) -> dict[str, torch.Tensor]:
        """Set the state for new sessions: the values start at q_init, the choice trace at 0.

        Args:
            batch_size (int): Number of sessions B.
            q_init (torch.Tensor | None, (B, 1)): Initial value per session. None: those of the first B participants.

        Returns:
            state (dict[str, torch.Tensor], (B, A) per state): The new state.
        """
        device = self.alpha_raw.device
        if q_init is None:
            q_init = self.q_init[:batch_size].unsqueeze(-1)
        self.state = {
            'q_values':     q_init.expand(batch_size, self.n_actions).clone(),
            'choice_trace': torch.zeros(batch_size, self.n_actions, device=device),
        }
        return self.get_state()

    def set_state(self, state_dict: dict[str, torch.Tensor]):
        """Replace the state.

        Args:
            state_dict (dict[str, torch.Tensor], (B, A) per state): New state.
        """
        self.state = state_dict

    def get_state(self, detach: bool = False) -> dict[str, torch.Tensor]:
        """Return the state.

        Args:
            detach (bool): Cut the state off from the gradient.

        Returns:
            state (dict[str, torch.Tensor], (B, A) per state): The state.
        """
        if detach:
            return {k: v.detach() for k, v in self.state.items()}
        return self.state

    def count_parameters(self) -> int:
        """Count the free parameters per participant: alpha, beta, f, kappa, b, Q_init.

        Returns:
            n_parameters (int): 6.
        """
        return 6


PAYOUT_COLUMNS = ('payout_1', 'payout_2', 'payout_3', 'payout_4')


class EnvironmentEckstein2026(Env):
    """Drifting four-armed bandit (Castro et al., 2025; Eckstein et al., 2026).

    The arms' payouts follow Gaussian random walks; the data store every arm's payout on every
    trial (payout_1..4), so the environment replays them (see payout_schedule) and the model
    receives the payout of the arm it chose.

    Sessions are processed in parallel: one session per (participant, block) pair.
    """

    def __init__(self, rewards: torch.Tensor):
        """Create the environment.

        Args:
            rewards (torch.Tensor, float, (n_sessions, n_trials, A)): Payout of each arm on each trial.
        """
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
        """Replay the chosen arm's payout on the current trial (partial feedback).

        Args:
            action (torch.Tensor, int, (n_sessions,)): Chosen arms.

        Returns:
            rewards (torch.Tensor, float, (n_sessions, A)): Payout of the chosen arm, NaN for the others.
        """
        n_sessions = action.shape[0]
        sessions = torch.arange(n_sessions)
        reward_cols = torch.full((n_sessions, self.rewards.shape[-1]), float('nan'))
        reward_cols[sessions, action] = self.rewards[sessions, self.trial_counter, action]
        self.trial_counter += 1
        return reward_cols


def payout_schedule() -> torch.Tensor:
    """Read every arm's payout on every trial, scaled like the rewards (normalize_rewards: min-max over the received
    rewards).

    Returns:
        payouts (torch.Tensor, float, (n_sessions, n_trials, 4)): Payouts, aligned with the dataset's sessions; missing
            trials get 0.
    """
    dataset = csv_to_dataset(file=data_path('eckstein2026'), additional_inputs=list(PAYOUT_COLUMNS))
    n_actions = dataset.n_actions
    received = dataset.xs[..., n_actions:2 * n_actions]
    received = received[~torch.isnan(received)]
    payouts = dataset.xs[:, :, 0, 2 * n_actions:2 * n_actions + len(PAYOUT_COLUMNS)]
    return ((payouts - received.min()) / (received.max() - received.min())).nan_to_num(0.)


def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate the task with a model; the payouts are replayed.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): The study's sessions, or whole replications of them.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    payouts = payout_schedule()
    payouts = payouts.repeat(dataset.xs.shape[0] // payouts.shape[0], 1, 1)
    return simulate_sessions(model, dataset, EnvironmentEckstein2026(payouts))
