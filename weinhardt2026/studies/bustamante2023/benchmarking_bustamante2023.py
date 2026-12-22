"""bustamante2023: the benchmark (marginal value theorem with effort costs) and the simulation of the task."""

import math
from typing import Any

import pandas as pd
import torch

from spice import SpiceDataset
from weinhardt2026.utils.task import Env, simulate_sessions
from weinhardt2026.utils.studies import data_path


EFFORT_CONDITIONS = ('button-pressing/low', 'button-pressing/high', 'MSIT/low', 'MSIT/high')


def effort_condition_table(path_data: str) -> torch.Tensor:
    """Look up the effort condition of every session. Participant indices follow ``csv_to_dataset`` (order of first
    appearance of subject_id), blocks are the raw overall_round.

    Args:
        path_data (str): CSV of the study.

    Returns:
        table (torch.Tensor, int, (P, max_block + 1)): 2 * (travel task is MSIT) + (effort level is high), see
            EFFORT_CONDITIONS; -1 where a session does not exist.

    Raises:
        ValueError: If a session has more than one effort condition.
    """
    df = pd.read_csv(path_data, low_memory=False)
    participant = df['subject_id'].map({value: index for index, value in enumerate(df['subject_id'].unique())})
    condition = 2 * (df['travelTask'] == 'MSIT').astype(int) + (df['effort_level'] == 'high').astype(int)
    table = torch.full((int(participant.max()) + 1, int(df['overall_round'].max()) + 1), -1, dtype=torch.long)
    sessions = pd.DataFrame({'participant': participant, 'block': df['overall_round'], 'condition': condition}).drop_duplicates()
    if sessions.duplicated(['participant', 'block']).any():
        raise ValueError('A session has more than one effort condition.')
    table[torch.tensor(sessions.participant.values), torch.tensor(sessions.block.values)] = torch.tensor(sessions.condition.values)
    return table


class EffortCostMVTModel(torch.nn.Module):
    """
    Marginal Value Theorem model with effort costs of travel (Bustamante et al. 2023, PNAS, Eqs. 2-5).

    The harvest decision compares the expected reward of the next harvest with a fixed threshold per
    effort condition (travel task: button pressing or MSIT x effort level: low or high):

        P(harvest) = sigmoid(beta * (R_e - rho_condition))
        rho_condition = (sum(r) - n_travel * c_condition) / T

    with R_e = 0.88 * mean(last two rewards), or 0.88 * the last reward if the one before was a travel
    (the rule behind the expectedReward column of the authors' data; 0.88 = mean depletion). On arrival at a
    fresh tree (the decision right after a travel), R_e is the expected yield of a fresh tree (15 apples, a task
    constant). The authors' column averages the travel's 0 into R_e there, which makes the model predict leaving
    on arrival, where participants harvest 95% of the time; fitted that way, the thresholds collapse toward 0 and
    leave decisions are barely discriminated (held-out trial likelihood 0.733 vs. 0.784, leave AUC 0.78 vs. 0.91).

    Fitted by maximum likelihood, the effort costs c enter only through rho, whose remaining terms are
    fixed per participant and condition: the model is fitted with one free threshold per condition,
    from which the costs follow as c = (sum(r) - rho * T) / n_travel. This also avoids the block totals
    in rho, which would be future information for trial-by-trial prediction. The original model was fitted
    hierarchically (Stan); here every participant is fitted individually, like the other benchmarks.

    The decision for trial t+1 is computed after processing trial t, i.e. it uses the reward just received.

    Model parameters (per individual): beta (inverse temperature) and rho for the four effort conditions.
    """

    DEPLETION = 0.88
    FRESH_TREE_MEAN = 15.                                            # apples: mean yield of a fresh tree (N(15, 1))

    def __init__(
        self,
        n_actions: int = 2,
        n_participants: int = 1,
        path_data: str = data_path('bustamante2023'),
    ):
        """Create the parameters and read the effort conditions and the value of a fresh tree from the data.

        Args:
            n_actions (int): Number of actions (harvest, exit).
            n_participants (int): Number of participants P.
            path_data (str): CSV of the study.
        """
        super().__init__()
        self.n_actions = n_actions
        self.n_participants = n_participants

        # rewards are normalized to [0, 1], so R_e varies by a few tenths: beta in log space, starting at 10
        # (the paper's prior beta ~ N(0, 0.5) is per apple, rewards 0-20), thresholds near typical R_e
        self.log_beta = torch.nn.Parameter(torch.full((n_participants,), math.log(10.)))
        self.threshold = torch.nn.Parameter(torch.full((n_participants, len(EFFORT_CONDITIONS)), 0.4))
        self.register_buffer('conditions', effort_condition_table(path_data), persistent=False)
        # rewards are min-max normalized over the received rewards (travel = 0 is the minimum)
        rewards = pd.read_csv(path_data, usecols=['reward']).reward
        self.fresh_tree_value = self.FRESH_TREE_MEAN / rewards[rewards > 0].max()

    @property
    def beta(self) -> torch.Tensor:
        """Inverse temperature.

        Returns:
            value (torch.Tensor, float, (P,)): Positive values.
        """
        return torch.exp(self.log_beta)

    def count_parameters(self) -> int:
        """Count the free parameters per participant: the inverse temperature and a threshold per effort condition.

        Returns:
            n_parameters (int): Number of parameters.
        """
        return 1 + len(EFFORT_CONDITIONS)

    def decision_inputs(self, inputs: torch.Tensor,
                        prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the parameter-free part of the harvest decisions.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, 'last_reward': (B,)): State to start from. None: no reward yet.

        Returns:
            expected (torch.Tensor, float, (T, B)): Expected reward R_e of the next harvest after each trial.
            condition (torch.Tensor, int, (B,)): Effort condition of every session.
            participant_ids (torch.Tensor, int, (B,)): Participant of every session.
            state (dict[str, torch.Tensor], 'last_reward': (B,)): State after the last trial.
        """
        inputs = inputs.permute(1, 2, 0, 3)                      # (B, T, W, F) -> (T, W, B, F)
        inputs = inputs[:, 0].nan_to_num(0.)
        actions = inputs[:, :, :self.n_actions]
        rewards = inputs[:, :, self.n_actions:2 * self.n_actions].sum(-1)   # reward of the chosen action (0 for travel)
        participant_ids = inputs[0, :, -1].long()
        block_ids = inputs[0, :, -3].long()

        # -1: no such session -- only rows zeroed for inactive sessions (generate_behavior); their outputs are unused
        condition = self.conditions[participant_ids, block_ids].clamp(min=0)

        last_reward = prev_state['last_reward'] if prev_state is not None else torch.zeros_like(rewards[0])
        expected = torch.zeros_like(rewards)
        for t in range(rewards.shape[0]):
            reward = rewards[t]
            expected_t = self.DEPLETION * torch.where(last_reward > 0, (reward + last_reward) / 2, reward)
            travelled = actions[t][:, 1] > 0.5                       # the next decision is at a fresh tree
            expected[t] = torch.where(travelled, torch.full_like(expected_t, self.fresh_tree_value), expected_t)
            last_reward = reward
        return expected, condition, participant_ids, {'last_reward': last_reward}

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the next decision of every trial.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, 'last_reward': (B,)): State to start from. None: no reward yet.

        Returns:
            logits (torch.Tensor, float, (B, T, 1, 2)): Logits of harvest and exit.
            state (dict[str, torch.Tensor], 'last_reward': (B,)): State after the last trial.
        """
        expected, condition, participant_ids, self.state = self.decision_inputs(inputs, prev_state)
        threshold = self.threshold[participant_ids, condition]       # (B,)
        beta = self.beta[participant_ids]

        logits = torch.zeros(*expected.shape, self.n_actions, device=expected.device)
        logits[..., 0] = beta * (expected - threshold)               # action 0 = harvest; the exit value is 0

        logits = logits.unsqueeze(1)
        logits = logits.permute(2, 0, 1, 3)
        return logits, self.state


class EnvironmentBustamante2023(Env):
    """Patch foraging environment with depleting rewards (Bustamante et al., 2023).

    Each patch starts with an initial reward drawn from a clipped Gaussian.
    Successive harvests deplete the reward via a Beta-distributed multiplicative
    factor.  Exiting a patch yields no reward and resets to a fresh patch.

    Reward generation:
        R_0        ~ N(15, 1),  clipped to [0.5, 20]
        depletion  ~ Beta(14.91, 2.03)            (mean ≈ 0.88)
        R_{t+1}    = max(R_t * depletion, 0.5)

    Actions:
        0 = harvest  (stay in patch, receive reward, deplete)
        1 = exit     (leave patch, no reward, new patch drawn)

    Rewards are scaled like the data (normalize_rewards: divided by the
    largest reward received in the data, `reward_scale`). The non-reward
    inputs (harvest_duration, travel_duration and the block's effort
    condition is_msit, is_high) are task settings and are replayed from the
    original sessions (`inputs`).

    Sessions are processed in parallel: one session per (participant, block).
    """

    RHO_M = 15.0            # mean of initial-reward Gaussian
    RHO_SD = 1.0            # std  of initial-reward Gaussian
    REWARD_MAX = 20.0       # ceiling of the reward process (apples)
    REWARD_CUTOFF = 0.5     # floor
    DELTA_A = 14.90873      # Beta α for depletion factor
    DELTA_B = 2.033008      # Beta β for depletion factor

    def __init__(self, inputs: torch.Tensor, reward_scale: float):
        """Create the environment.

        Args:
            inputs (torch.Tensor, float, (n_sessions, n_trials, n_additional_inputs)): Replayed task inputs
                (CONFIG.additional_inputs).
            reward_scale (float): Divisor that maps apples to the reward scale of the data.
        """
        self.inputs = inputs
        self.reward_scale = reward_scale
        self.trial_counter = 0

    def _draw_initial_reward(self, n: int) -> torch.Tensor:
        """Sample the rewards of fresh patches from a clipped normal distribution.

        Args:
            n (int): Number of patches.

        Returns:
            reward (torch.Tensor, float, (n,)): Rewards in apples.
        """
        r = torch.normal(self.RHO_M, self.RHO_SD, size=(n,))
        return torch.clamp(r, self.REWARD_CUTOFF, self.REWARD_MAX)

    def reset(self, block_ids: torch.Tensor, participant_ids: torch.Tensor) -> None:
        """Start all sessions at a fresh patch.

        Args:
            block_ids (torch.Tensor, int, (n_sessions,)): Block of every session.
            participant_ids (torch.Tensor, int, (n_sessions,)): Participant of every session.
        """
        self.patch_reward = self._draw_initial_reward(block_ids.shape[0])
        self.trial_counter = 0

    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Advance all sessions by one trial: a harvest pays the patch's reward and depletes it, an exit leads to a
        fresh patch.

        Args:
            action (torch.Tensor, int, (n_sessions,)): 0 = harvest, 1 = exit.

        Returns:
            observation (torch.Tensor, float, (n_sessions, 2 + n_additional_inputs)): [reward_harvest, reward_exit,
                replayed inputs (harvest_duration, travel_duration, is_msit, is_high)].
        """
        n = action.shape[0]

        harvest = (action == 0)

        # Reward: harvesters receive current patch reward; exiters get 0
        reward_raw = torch.where(harvest, self.patch_reward, torch.zeros(n))
        reward = torch.clamp(reward_raw / self.reward_scale, 0.0, 1.0)

        # Deplete patch for harvesters
        depletion = torch.distributions.Beta(self.DELTA_A, self.DELTA_B).sample((n,))
        depleted = torch.clamp(self.patch_reward * depletion, min=self.REWARD_CUTOFF)

        # Exiters get a fresh patch
        new_initial = self._draw_initial_reward(n)
        self.patch_reward = torch.where(harvest, depleted, new_initial)

        # Partial feedback: reward only in chosen action's column
        reward_cols = torch.full((n, 2), float('nan'))
        reward_cols[torch.arange(n), action] = reward

        observation = torch.cat([reward_cols, self.inputs[:n, self.trial_counter]], dim=-1)
        self.trial_counter += 1

        return observation


def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate the task with a model.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    # rewards are scaled as normalize_rewards scaled them: by the largest received reward
    rewards = pd.read_csv(data_path('bustamante2023'), usecols=['reward']).reward
    environment = EnvironmentBustamante2023(inputs=dataset.xs[:, :, 0, 2 * dataset.n_actions:-5].nan_to_num(0.),
                                            reward_scale=rewards.max())
    return simulate_sessions(model, dataset, environment)
