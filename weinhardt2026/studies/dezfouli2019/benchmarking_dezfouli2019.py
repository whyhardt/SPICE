"""dezfouli2019: the benchmark (GQL) and the simulation of the task."""

from typing import Any

import torch

from spice import SpiceDataset, csv_to_dataset
from weinhardt2026.studies.dezfouli2019.data_dezfouli2019 import REWARD_COLUMNS
from weinhardt2026.utils.task import Env, simulate_sessions
from weinhardt2026.utils.studies import data_path


class GQLModel(torch.nn.Module):
    """
    Generalized Q-Learning (GQL) model from Dezfouli et al. (2019).

    Maintains d-dimensional Q-values and choice histories per action.

    Update rules:
    - Q_chosen   = (1-phi) * Q_chosen   + phi * reward
    - Q_unchosen = (1-phi) * Q_unchosen
    - H_chosen   = (1-chi) * H_chosen   + chi
    - H_unchosen = (1-chi) * H_unchosen

    Action values:
    - V_a = sum_d(beta_d * Q_a_d) + sum_d(kappa_d * H_a_d) + H_a^T C Q_a

    Model parameters (per participant, per dimension):
    - phi:   Learning rate for Q-values          (n_participants, d)
    - chi:   Learning rate for choice history     (n_participants, d)
    - beta:  Q-value weight                       (n_participants, d)
    - kappa: Choice history weight                (n_participants, d)
    - C:     H*Q interaction matrix               (n_participants, d, d)
    """

    init_values = {
        'q_values': 0.5,
        'h_values': 0.0,
    }

    def __init__(self, n_actions: int = 2, n_participants: int = 1, d: int = 2):
        """Create the parameters, one set per participant.

        Args:
            n_actions (int): Number of actions A.
            n_participants (int): Number of participants P.
            d (int): Number of values and choice traces per action.
        """
        super().__init__()

        self.n_actions = n_actions
        self.n_participants = n_participants
        self.d = d

        # Per-participant, per-dimension parameters (raw, transformed via properties)
        self.phi_raw = torch.nn.Parameter(torch.zeros(n_participants, d))
        self.chi_raw = torch.nn.Parameter(torch.zeros(n_participants, d))
        self.beta_raw = torch.nn.Parameter(torch.zeros(n_participants, d))
        self.kappa_raw = torch.nn.Parameter(torch.zeros(n_participants, d))
        self.C_raw = torch.nn.Parameter(torch.zeros(n_participants, d, d))

        self.device = torch.device('cpu')

    @property
    def phi(self) -> torch.Tensor:
        """Learning rates of the values.

        Returns:
            value (torch.Tensor, float, (P, d)): Values in [0.01, 0.99].
        """
        return torch.clamp(torch.sigmoid(self.phi_raw), 0.01, 0.99)

    @property
    def chi(self) -> torch.Tensor:
        """Learning rates of the choice traces.

        Returns:
            value (torch.Tensor, float, (P, d)): Values in [0.01, 0.99].
        """
        return torch.clamp(torch.sigmoid(self.chi_raw), 0.01, 0.99)

    @property
    def beta(self) -> torch.Tensor:
        """Weights of the values.

        Returns:
            value (torch.Tensor, float, (P, d)): Values in [0.1, 10].
        """
        return torch.clamp(torch.nn.functional.softplus(self.beta_raw), 0.1, 10.0)

    @property
    def kappa(self) -> torch.Tensor:
        """Weights of the choice traces.

        Returns:
            value (torch.Tensor, float, (P, d)): Values in [-10, 10].
        """
        return torch.clamp(self.kappa_raw, -10.0, 10.0)

    @property
    def C(self) -> torch.Tensor:
        """Weights of the interactions between choice traces and values.

        Returns:
            value (torch.Tensor, float, (P, d, d)): Values in [-10, 10].
        """
        return torch.clamp(self.C_raw, -10.0, 10.0)
        
    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the next choice of every trial.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (B, A, d) per state): State to start from. None: initial state.

        Returns:
            logits (torch.Tensor, float, (B, T, 1, A)): Logits of the next choice.
            state (dict[str, torch.Tensor], (B, A, d) per state): Values and choice traces after the last trial.
        """
        input_variables, participant_ids, logits, timesteps = self.init_forward_pass(
            inputs, prev_state
        )
        actions, rewards = input_variables

        q_values = self.state['q_values']  # (B, n_actions, d)
        h_values = self.state['h_values']  # (B, n_actions, d)

        for t in timesteps:
            action_t = actions[t].unsqueeze(-1)   # (B, n_actions, 1)
            reward_t = rewards[t].unsqueeze(-1)   # (B, n_actions, 1)

            # Per-participant learning rates: (B, 1, d)
            phi = self.phi[participant_ids].unsqueeze(1)
            chi = self.chi[participant_ids].unsqueeze(1)

            # Q-value update: chosen gets reward, all decay
            q_values = (1 - phi) * q_values + phi * reward_t * action_t

            # History update: chosen gets +1, all decay
            h_values = (1 - chi) * h_values + chi * action_t

            # Action values: sum_d(beta*Q) + sum_d(kappa*H) + H^T C Q
            beta = self.beta[participant_ids].unsqueeze(1)      # (B, 1, d)
            kappa = self.kappa[participant_ids].unsqueeze(1)     # (B, 1, d)
            C = self.C[participant_ids]                          # (B, d, d)

            q_weighted = (beta * q_values).sum(dim=-1)           # (B, n_actions)
            h_weighted = (kappa * h_values).sum(dim=-1)          # (B, n_actions)
            interaction = torch.einsum('bad,bde,bae->ba', h_values, C, q_values)  # (B, n_actions)

            logits[t] = q_weighted + h_weighted + interaction

        self.state['q_values'] = q_values
        self.state['h_values'] = h_values

        logits = logits.unsqueeze(1)
        logits = logits.permute(2, 0, 1, 3)

        return logits, self.get_state()

    def init_forward_pass(self, inputs: torch.Tensor,
                          prev_state: dict[str, torch.Tensor] | None) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the signals of the model from the inputs and set the state.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features.
            prev_state (dict[str, torch.Tensor] | None, (B, A, d) per state): State to start from. None: initial state.

        Returns:
            signals (tuple[torch.Tensor, torch.Tensor], float, (T, B, A) each): One-hot actions and rewards; NaN is 0.
            participant_ids (torch.Tensor, int, (B,)): Participant of every session.
            logits (torch.Tensor, float, (T, B, A)): Zeros, to be filled.
            timesteps (torch.Tensor, int, (T,)): Trials.
        """
        inputs = inputs.permute(1, 2, 0, 3)
        inputs = inputs[:, 0]

        inputs = inputs.nan_to_num(0.)

        actions = inputs[:, :, :self.n_actions].float()
        rewards = inputs[:, :, self.n_actions:2 * self.n_actions].float()

        participant_ids = inputs[0, :, -1].long()

        if prev_state is not None:
            self.set_state(prev_state)
        else:
            self.set_initial_state(batch_size=inputs.shape[1])

        timesteps = torch.arange(actions.shape[0])
        logits = torch.zeros_like(actions)

        return (actions, rewards), participant_ids, logits, timesteps

    def set_initial_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        """Set the state to its initial values.

        Args:
            batch_size (int): Number of sessions B.

        Returns:
            state (dict[str, torch.Tensor], (B, A, d) per state): The new state.
        """
        state = {}
        for key, val in self.init_values.items():
            state[key] = torch.full((batch_size, self.n_actions, self.d), val, dtype=torch.float32, device=self.phi_raw.device)
        self.set_state(state)
        return self.get_state()

    def set_state(self, state_dict: dict[str, torch.Tensor]):
        """Replace the state.

        Args:
            state_dict (dict[str, torch.Tensor], (B, A, d) per state): New state.
        """
        self.state = state_dict

    def get_state(self, detach: bool = False) -> dict[str, torch.Tensor]:
        """Return the state.

        Args:
            detach (bool): Cut the state off from the gradient.

        Returns:
            state (dict[str, torch.Tensor], (B, A, d) per state): The state.
        """
        state = self.state
        if detach:
            state = {key: state[key].detach() for key in state}
        return state

    def count_parameters(self) -> int:
        """Count the free parameters per participant: 4 * d weights and learning rates, and the matrix C (2 * d, i.e. d
        * d for d = 2).

        Returns:
            n_parameters (int): Number of parameters.
        """
        return 4 * self.d + 2 * self.d


def session_reward_probabilities() -> torch.Tensor:
    """Look up the reward probability of each arm per session. Indices follow ``csv_to_dataset`` (participant index, raw
    block id).

    Returns:
        table (torch.Tensor, float, (P, max_block + 1, 2)): Probabilities; NaN where a session does not exist.
    """
    dataset = csv_to_dataset(file=data_path('dezfouli2019'), additional_inputs=list(REWARD_COLUMNS))
    xs = dataset.xs[:, 0, 0]
    participant, block = xs[:, -1].long(), xs[:, -3].long()
    table = torch.full((int(participant.max()) + 1, int(block.max()) + 1, 2), float('nan'))
    table[participant, block] = xs[:, 4:6]
    return table


class EnvironmentDezfouli2019(Env):
    """Two-armed bandit with session-specific Bernoulli reward probabilities.

    Each participant performs 12 blocks; in each block one arm pays with probability 0.25, 0.125 or 0.08 (4 blocks
    each) and the other with 0.05. Which arm is better and the order of the conditions vary across participants,
    so the probabilities are looked up per (participant, block) (session_reward_probabilities).
    Rewards are binary, sampled from Bernoulli distributions.

    Sessions are processed in parallel: one session per (participant, block) pair.
    """

    def __init__(self):
        """Read the reward probabilities of all sessions."""
        self.reward_probabilities = session_reward_probabilities()
        self.session_reward_probs = None

    def reset(self, block_ids: torch.Tensor, participant_ids: torch.Tensor) -> None:
        """Set the reward probabilities of the sessions.

        Args:
            block_ids (torch.Tensor, int, (n_sessions,)): Raw block of every session (from 1), as in the metadata of the
                dataset.
            participant_ids (torch.Tensor, int, (n_sessions,)): Participant of every session.
        """
        self.session_reward_probs = self.reward_probabilities[participant_ids.long(), block_ids.long()]  # (n_sessions, n_actions)

    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Sample the reward of the chosen arm in every session.

        Args:
            action (torch.Tensor, int, (n_sessions,)): Chosen arms.

        Returns:
            rewards (torch.Tensor, float, (n_sessions, 2)): 0 or 1 for the chosen arm, NaN for the other.
        """
        n_sessions = action.shape[0]
        probs = self.session_reward_probs[torch.arange(n_sessions), action]
        reward = torch.bernoulli(probs)
        reward_cols = torch.full((n_sessions, 2), float('nan'))
        reward_cols[torch.arange(n_sessions), action] = reward

        return reward_cols


def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate the task with a model.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    return simulate_sessions(model, dataset, EnvironmentDezfouli2019())
