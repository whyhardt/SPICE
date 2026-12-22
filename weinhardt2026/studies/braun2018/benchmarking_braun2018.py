"""braun2018: the benchmark (expected value of control) and the simulation of the task."""

from typing import Any

import torch

from spice import SpiceDataset
from weinhardt2026.utils.task import Env, simulate_sessions


class ExpectedValueControl(torch.nn.Module):
    """
    Expected Value of Control (EVC) model for reward-based voluntary task switching
    (Braun & Arrington, 2018; Shenhav, Botvinick & Cohen, 2013).

    The agent switches tasks when the reward benefit of switching outweighs the control cost of a
    switch, where the control cost grows with accumulated fatigue (block position in the experiment).

    EVC formulation
    ---------------
    Actions are coded relative to the previous task, a = {repeat=0, switch=1}. Only the difference
    EVC(switch) - EVC(repeat) is identifiable under a softmax, so the repeat logit is fixed at 0:

        EVC(repeat) = 0
        EVC(switch) = beta_reward * dV - (beta_cost + beta_fatigue * t_norm)

    where:
        dV     : point value of the other task minus the current task (shown before the choice)
        t_norm : fatigue signal in (0, 1], the (1-indexed) block number / N_BLOCKS

    Parameters (per participant)
    ----------------------------
        beta_reward  (n_participants,) : sensitivity to the value difference; > 0
        beta_cost    (n_participants,) : base control cost of a switch (indifference point); >= 0
        beta_fatigue (n_participants,) : additional switch cost per unit of t_norm; >= 0

    Output
    ------
    logits : (B, T, 1, n_actions)
        EVC scores for [repeat, switch]
    """

    def __init__(
        self,
        n_actions: int = 2,
        n_participants: int = 1,
    ):
        """Create the parameters, one value per participant.

        Args:
            n_actions (int): Number of actions (repeat, switch).
            n_participants (int): Number of participants P.
        """
        super().__init__()

        self.n_actions = n_actions
        self.n_participants = n_participants
        self.n_blocks = 12

        # --- learnable parameters (raw; transformed via properties) ----------
        self.beta_reward_raw  = torch.nn.Parameter(torch.zeros(n_participants))
        self.beta_cost_raw    = torch.nn.Parameter(torch.zeros(n_participants))
        self.beta_fatigue_raw = torch.nn.Parameter(torch.zeros(n_participants))

        self.device = torch.device('cpu')

    # --- parameter transforms ------------------------------------------------

    @property
    def beta_reward(self) -> torch.Tensor:
        """Reward sensitivity.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0.001, 20].
        """
        return torch.nn.functional.softplus(self.beta_reward_raw).clamp(1e-3, 20.0)

    @property
    def beta_cost(self) -> torch.Tensor:
        """Base switch cost.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0, 20].
        """
        return torch.nn.functional.softplus(self.beta_cost_raw).clamp(0.0, 20.0)

    @property
    def beta_fatigue(self) -> torch.Tensor:
        """Growth of the switch cost over the blocks.

        Returns:
            value (torch.Tensor, float, (P,)): Values in [0, 20].
        """
        return torch.nn.functional.softplus(self.beta_fatigue_raw).clamp(0.0, 20.0)

    # --- forward pass --------------------------------------------------------

    def forward(self, inputs: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor, dict]:
        """Predict the next decision of every trial.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            *args (Any): Ignored (the model has no state).
            **kwargs (Any): Ignored.

        Returns:
            logits (torch.Tensor, float, (B, T, 1, 2)): Logits of repeat and switch.
            state (dict): Empty.
        """
        (value_differences, t_norms), participant_ids, logits = self._init_forward_pass(inputs)

        # value_differences : (T, B)  dV = V_other - V_current
        # t_norms           : (T, B)  fatigue signal in (0, 1]

        # Gather per-participant parameters for this batch
        beta_r = self.beta_reward[participant_ids]      # (B,)
        beta_c = self.beta_cost[participant_ids]        # (B,)
        beta_f = self.beta_fatigue[participant_ids]     # (B,)

        # EVC(switch) - EVC(repeat): reward benefit minus (base + fatigue) control cost
        logits[..., 1] = beta_r * value_differences - (beta_c + beta_f * t_norms)

        logits = logits.unsqueeze(1)                         # (T, 1, B, n_actions)
        logits = logits.permute(2, 0, 1, 3)             # (B, T, 1, n_actions)

        return logits, {}   # stateless model: return empty state dict

    def _init_forward_pass(self,
                           inputs: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Read the signals of the model from the inputs.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features.

        Returns:
            signals (tuple[torch.Tensor, torch.Tensor], float, (T, B) each): Value of the other minus the current task;
                block divided by the number of blocks.
            participant_ids (torch.Tensor, int, (B,)): Participant of every session.
            logits (torch.Tensor, float, (T, B, 2)): Zeros, to be filled.
        """
        inputs = inputs.permute(1, 2, 0, 3)
        inputs = inputs[:, 0]           # drop layer dim -> (T, B, features)
        inputs = inputs.nan_to_num(0.)

        T, B, _ = inputs.shape

        # first additional input (no reward columns): dV = V_other - V_current
        value_differences = inputs[:, :, self.n_actions].float()     # (T, B)
        block_idx = inputs[:, :, -3].float()                         # (T, B), 1-indexed

        t_norms = block_idx / self.n_blocks

        # Participant IDs are constant within a sequence; read from first timestep
        participant_ids = inputs[0, :, -1].long()   # (B,)

        logits = torch.zeros(T, B, self.n_actions, device=inputs.device)

        return (value_differences, t_norms), participant_ids, logits

    def count_parameters(self) -> int:
        """Count the free parameters per participant: beta_reward, beta_cost, beta_fatigue.

        Returns:
            n_parameters (int): 3.
        """
        return 3


class EnvironmentBraun2018(Env):
    """Reward-based voluntary task switching (rVTS, Braun & Arrington, 2018).

    Two identification tasks, each with a point value (integer, 0-10).
    Both values start at 5 at the beginning of each block.

    After each task selection:
        - Selected task's value:   P=0.5 decreases by 1 (clamped at 0)
        - Unselected task's value: P=0.5 increases by 1 (clamped at 10)

    Actions encode relative choice:
        0 = repeat (perform the same task as the previous trial)
        1 = switch (perform the other task)

    Observation: [difference, current_decreased, other_increased].
    Returns the raw observation from the current step; in the data the columns are shifted by one trial instead
    (timeshift_additional_inputs, utils/studies.py).

    Sessions are processed in parallel: one session per (participant, block).
    """

    def reset(self, block_ids: torch.Tensor, participant_ids: torch.Tensor) -> None:
        """Start all blocks: both tasks are worth 5 points.

        Args:
            block_ids (torch.Tensor, int, (n_sessions,)): Block of every session.
            participant_ids (torch.Tensor, int, (n_sessions,)): Participant of every session.
        """
        n = block_ids.shape[0]
        # Absolute task values (A and B are arbitrary labels)
        self.value_A = torch.full((n,), 5.0)
        self.value_B = torch.full((n,), 5.0)
        # Track which task is "current" (was last selected)
        self.current_is_A = torch.ones(n, dtype=torch.bool)

    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Advance all sessions by one trial: the task is repeated or switched, then the task values may change.

        Args:
            action (torch.Tensor, int, (n_sessions,)): 0 = repeat, 1 = switch.

        Returns:
            observation (torch.Tensor, float, (n_sessions, 3)): [difference, current_decreased, other_increased] after
                this trial.
        """
        n = action.shape[0]

        # Update which task is "current" based on repeat/switch
        switched = (action == 1)
        self.current_is_A = torch.where(switched, ~self.current_is_A, self.current_is_A)

        # Read current and other task values
        current_val = torch.where(self.current_is_A, self.value_A, self.value_B)
        other_val = torch.where(self.current_is_A, self.value_B, self.value_A)

        # Probabilistic value changes (Bernoulli coin flips)
        try_decrease = torch.bernoulli(torch.full((n,), 0.5))
        try_increase = torch.bernoulli(torch.full((n,), 0.5))

        new_current = torch.clamp(current_val - try_decrease, 0, 10)
        new_other = torch.clamp(other_val + try_increase, 0, 10)

        # Record whether a change actually occurred (boundary clamping may block it)
        cur_decreased = (new_current < current_val).float()
        oth_increased = (new_other > other_val).float()

        # Write back to absolute task values
        self.value_A = torch.where(self.current_is_A, new_current, new_other)
        self.value_B = torch.where(self.current_is_A, new_other, new_current)

        difference = new_other - new_current
        observation = torch.stack([difference, cur_decreased, oth_increased], dim=-1)

        return observation


def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate the task with a model.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    return simulate_sessions(model, dataset, EnvironmentBraun2018())
