"""weber2024 (frame resolution): the benchmark, the GRU baseline and behavior generation (spice_weber2024.py for the conventions).

Benchmark (`ChangePointMoveModel`): the frame-level counterpart of foucault2026's change-point model
(benchmarking_foucault2026.BayesianObserverModel), with the paper's per-beam response (P(move), von Mises landing)
replaced by a choice among the three moves of every frame.
    Learner (no free parameters, as in the paper): the normative change-point learner of Foucault, Weber & Hunt (2026,
        eLife 15:RP110137). Bayesian filtering on a 1-degree grid of the hidden mean, with the block's true
        change-point rate (HAZARD) and the beam s.d. inferred among the task's two levels (NOISE_SD). After every beam,
        the ideal shield location A_t is the location that maximizes the expected catch of the next beam
        (`ideal_locations`). It is computed once per beam from each block's first beam (`ideal_location_column`,
        data_weber2024.py, column 'ideal_location') and is the aim of every frame of the beam.
    Response (per frame f, softmax over [-1, stay, +1], stay anchored at logit 0): for a move a in {-1, +1},
        z_a = bias + beta_distance * a * wrap(A_t - s_f) / 180 + beta_continue * [m_f = a] + beta_reverse * [m_f = -a]
              + beta_duration * d_a
        with d_a the move duration of spice_weber2024 (frames the shield has been moving in direction a without a
        break, / MOVE_DURATION_SCALE, at most 1; 0 unless m_f = a): the inputs of spice_weber2024's move module, with
        the learner's aim in place of SPICE's belief. Free per participant: bias, beta_distance, beta_continue,
        beta_reverse, beta_duration (5). Linear in the inputs, like the other benchmarks (no polynomial terms).
Fitted by maximum likelihood on the training blocks (`fit_benchmark`, weinhardt2026/utils/mle.py). The logits are
linear in the parameters, so one start per participant suffices. The move count carries over calls in the state (a
rollout calls the model frame by frame).

GRU (`FrameGRU`): one GRU step per step (FRAMES_PER_BIN frames), over every session's valid steps in order (the beams' within-trial padding
is skipped, so the hidden state runs on from a beam's last frame into the next beam's onset). Inputs per frame: the
move into the frame (one-hot), shield and beam (sin, cos), onset indicator, frames since onset (/ 60, at most 1),
laser_caught, volatility and stochasticity; never the hidden mean or the learner's ideal location. Output: logits of
the next move [-1, stay, +1], scored by config_weber2024.log_likelihood.
"""

from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from spice import SpiceDataset

from weinhardt2026.studies.weber2024.config_weber2024 import log_likelihood
from weinhardt2026.studies.weber2024.data_weber2024 import (
    AI, CATCH_HALF_WIDTH, FRAMES_PER_BIN, MAX_FRAMES, N_ACTIONS, STAY, next_step_targets,
)
from weinhardt2026.studies.weber2024.spice_weber2024 import ANGLE_SCALE, DIRECTIONS, move_duration
from weinhardt2026.utils.circular_response import wrap_degrees
from weinhardt2026.utils.mle import BoundedParameter, fit
from weinhardt2026.utils.studies import DEVICE


FRAME_SCALE = float(MAX_FRAMES)  # longest beam (frames)


# -------------------------------------------------------------------------------------------
# BENCHMARK: NORMATIVE LEARNER + MOVE CHOICE PER FRAME
# -------------------------------------------------------------------------------------------

def compact_order(valid: torch.Tensor) -> torch.Tensor:
    """Sort the valid positions of every row to the front, in their order.

    Args:
        valid (torch.Tensor, bool, (B, L)): The position holds data.

    Returns:
        order (torch.Tensor, int, (B, L)): Indices of the sorted positions.
    """
    return torch.argsort((~valid).int(), dim=1, stable=True)


# name: (low, high, initial); logits of a move relative to stay
MOVE_PARAMETERS = {
    'bias': (-20., 20., -3.),
    'beta_distance': (-500., 500., 50.),     # per unit of wrap(A_t - s_f) / 180
    'beta_continue': (-50., 50., 5.),
    'beta_reverse': (-20., 20., 0.),
    'beta_duration': (-100., 100., 0.),      # per unit of the move duration (spice_weber2024.move_duration)
}


def move_steps_of_sessions(xs: torch.Tensor, state: dict = None) -> tuple[torch.Tensor, dict]:
    """Count the steps that the shield has been moving in its current direction without a break, at every step of every
    session.

    Args:
        xs (torch.Tensor, float, (B, T, W, F)): Input features; NaN where padded.
        state (dict[str, torch.Tensor] | None, 'move_steps' and 'move': (B,)): Last step of the previous call, whose
            move is continued. None: at rest.

    Returns:
        steps (tuple[torch.Tensor, dict], float, (B, T, W)): Number of steps; 0 at rest and where padded.
        state (tuple[torch.Tensor, dict], 'move_steps' and 'move': (B,)): State after the last valid step.
    """
    B, T, W, F = xs.shape
    flat = xs.reshape(B, T * W, F)
    valid = ~torch.isnan(flat[..., :N_ACTIONS]).any(-1)
    order = compact_order(valid)
    valid_compact = valid.gather(1, order)
    moves = (flat[..., :N_ACTIONS].nan_to_num(0.).argmax(-1) - STAY).gather(1, order) * valid_compact
    initial_move = state['move'].to(xs.device) if state is not None else torch.zeros(B, dtype=moves.dtype, device=xs.device)
    initial_steps = state['move_steps'].to(xs.device) if state is not None else torch.zeros(B, device=xs.device)

    position = torch.arange(T * W, device=xs.device).expand(B, -1)
    previous = torch.cat((initial_move[:, None], moves[:, :-1]), dim=1)
    change = (moves != previous) | (moves == 0)
    last_change = torch.where(change, position, -1).cummax(dim=1).values
    steps = (position - last_change).float() + torch.where(last_change < 0, initial_steps[:, None], 1.)
    steps = torch.where(moves != 0, steps, 0.) * valid_compact

    n_valid = valid.sum(dim=1)
    last = (n_valid - 1).clamp(min=0)[:, None]
    has_steps = n_valid > 0
    state = {'move_steps': torch.where(has_steps, steps.gather(1, last)[:, 0], initial_steps),
             'move': torch.where(has_steps, moves.gather(1, last)[:, 0], initial_move)}
    return torch.zeros(B, T * W, device=xs.device).scatter(1, order, steps).reshape(B, T, W), state


class ChangePointMoveModel(nn.Module):
    """The normative change-point learner's aim + a softmax choice of the next move per frame.

    forward(xs, state) -> (logits (B, T, W, 3) of the moves [-1, stay, +1], state); the aim is precomputed per beam,
    the state carries only the current move (`move_steps_of_sessions`), so it runs on whole sessions or frame by
    frame (`generate_behavior`) alike.
    """

    def __init__(self, n_participants: int = 1):
        """Create the parameters (MOVE_PARAMETERS), one value per participant.

        Args:
            n_participants (int): Number of participants P.
        """
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = N_ACTIONS
        self.parameters_ = nn.ModuleDict({
            name: BoundedParameter(n_participants, low, high, initial)
            for name, (low, high, initial) in MOVE_PARAMETERS.items()
        })
        # a per move; stay (0) keeps logit 0. Not persistent: the state dict holds only per-participant parameters (mle.fit)
        self.register_buffer('directions', torch.tensor(DIRECTIONS), persistent=False)

    def parameter(self, name: str, participant_ids: torch.Tensor) -> torch.Tensor:
        """Values of one parameter, to be broadcast over trials, frames and moves.

        Args:
            name (str): Name of the parameter.
            participant_ids (torch.Tensor, int, (B,)): Participant of every session.

        Returns:
            value (torch.Tensor, float, (B, 1, 1, 1)): One value per session.
        """
        return self.parameters_[name](participant_ids)[:, None, None, None]

    def forward(self, xs: torch.Tensor,
                state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the next move of every step.

        Args:
            xs (torch.Tensor, float, (B, T, W, F)): Input features, xs of a SpiceDataset.
            state (dict[str, torch.Tensor] | None, 'move_steps' and 'move': (B,)): State to start from. None: at rest.

        Returns:
            logits (torch.Tensor, float, (B, T, W, 3)): Logits of the moves [-1, stay, +1]; stay is 0.
            state (dict[str, torch.Tensor], 'move_steps' and 'move': (B,)): State after the last valid step.
        """
        participant_ids = xs[:, 0, 0, -1].nan_to_num(0.).long()
        raw, xs = xs, xs.nan_to_num(0.)
        moves = xs[..., :N_ACTIONS]                                                     # one-hot m_f
        distance = wrap_degrees(xs[..., AI['ideal_location']] - xs[..., AI['shield']])[..., None] / ANGLE_SCALE
        move_steps, state = move_steps_of_sessions(raw, state)
        duration = move_duration(move_steps)[..., None] * moves                        # d_a: 0 unless m_f = a
        logits = (self.parameter('bias', participant_ids)
                  + self.parameter('beta_distance', participant_ids) * self.directions * distance
                  + self.parameter('beta_continue', participant_ids) * moves
                  + self.parameter('beta_reverse', participant_ids) * moves.flip(-1)
                  + self.parameter('beta_duration', participant_ids) * duration)
        return logits * self.directions.abs(), state

    def count_parameters(self) -> int:
        """Count the free parameters per participant.

        Returns:
            n_parameters (int): Number of parameters.
        """
        return len(self.parameters_)


def fit_benchmark(dataset_train: SpiceDataset, seed: int = 0) -> ChangePointMoveModel:
    """Fit the benchmark by maximum likelihood, all participants at once by full-batch L-BFGS (``mle.fit``).

    Args:
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data.
        seed (int): Seed; without effect, as the only start uses the initial values.

    Returns:
        model (ChangePointMoveModel): The fitted model.
    """
    return fit(ChangePointMoveModel(dataset_train.n_participants), dataset_train, log_likelihood, n_starts=1, seed=seed)


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

class FrameGRU(nn.Module):

    def __init__(self, n_participants: int, hidden_size: int = 32, embedding_size: int = 8, dropout: float = 0.):
        """Create the layers: linear input layer, GRU, linear output layer and an embedding of the participants.

        Args:
            n_participants (int): Number of participants P.
            hidden_size (int): Hidden units.
            embedding_size (int): Size of the participant embedding.
            dropout (float): Dropout rate before and after the GRU.
        """
        super().__init__()
        self.n_actions = N_ACTIONS
        self.n_participants = n_participants
        self.participant_embedding = nn.Embedding(n_participants, embedding_size)
        n_inputs = N_ACTIONS + 2 + 2 + 1 + 1 + 3 + embedding_size
        self.linear_in = nn.Linear(n_inputs, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.linear_out = nn.Linear(hidden_size, N_ACTIONS)

    def features(self, xs: torch.Tensor) -> torch.Tensor:
        """Turn the data into the inputs of the network (without the embedding): the move, sine and cosine of shield and
        laser, onset, scaled frame, catch and conditions.

        Args:
            xs (torch.Tensor, float, (..., F)): Input features.

        Returns:
            features (torch.Tensor, float, (..., 12)): Inputs of the network.
        """
        xs = xs.nan_to_num(0.)
        shield, laser = (torch.deg2rad(xs[..., AI[name]]) for name in ('shield', 'laser'))
        frame = xs[..., AI['frame']]
        return torch.cat([
            xs[..., :N_ACTIONS],
            torch.stack((torch.sin(shield), torch.cos(shield), torch.sin(laser), torch.cos(laser),
                         (frame == 0).float(), (frame / FRAME_SCALE).clamp(max=1.)), dim=-1),
            xs[..., [AI['laser_caught'], AI['volatility'], AI['stochasticity']]],
        ], dim=-1)

    def forward(self, xs: torch.Tensor, state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the next move of every step. Padded steps are skipped.

        Args:
            xs (torch.Tensor, float, (B, T, W, F)): Input features, xs of a SpiceDataset.
            state (torch.Tensor | None, (1, B, hidden_size)): Hidden state to start from. None: 0.

        Returns:
            logits (torch.Tensor, float, (B, T, W, 3)): Logits of the moves [-1, stay, +1]; 0 where padded.
            state (torch.Tensor, float, (1, B, hidden_size)): Hidden state after the longest session's last step.
        """
        B, T, W, F = xs.shape
        flat = xs.reshape(B, T * W, F)
        valid = ~torch.isnan(flat[..., :N_ACTIONS]).any(dim=-1)
        order = compact_order(valid)[:, :int(valid.sum(dim=1).max())]            # the longest session's frames
        compact = flat.gather(1, order.unsqueeze(-1).expand(-1, -1, F))

        participants = xs[:, 0, 0, -1].nan_to_num(0.).long()
        embedding = self.participant_embedding(participants).unsqueeze(1).expand(-1, order.shape[1], -1)
        hidden = self.dropout(self.linear_in(torch.cat((self.features(compact), embedding), dim=-1)))
        hidden, state = self.gru(hidden, state)
        logits_compact = self.linear_out(self.dropout(hidden))

        logits = logits_compact.new_zeros(B, T * W, N_ACTIONS).scatter(
            1, order.unsqueeze(-1).expand(-1, -1, N_ACTIONS), logits_compact)
        return logits.reshape(B, T, W, N_ACTIONS), state


# -------------------------------------------------------------------------------------------
# BEHAVIOR GENERATION
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate every session once: the real beams (positions, onsets, durations) are the environment.

    The model starts from the session's real first shield position and key state. At every step it samples the next move
    from its logits, the shield moves by -1, 0 or +1 degree per frame (the key held through the step), and a beam counts
    as caught if it lands within CATCH_HALF_WIDTH of the simulated shield at its onset.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_beams, W, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions, NaN where the real ones are padded.
    """
    if isinstance(model, nn.Module):
        model.to(DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(int(torch.randint(2 ** 31 - 1, (1,)).item()))

    # every session's valid steps in order, (B, L, F)
    B, T, W, F = dataset.xs.shape
    flat = dataset.xs.reshape(B, T * W, F)
    valid = ~torch.isnan(flat[..., :N_ACTIONS]).any(dim=-1)
    lengths = valid.sum(dim=1)
    order = compact_order(valid)[:, :int(lengths.max())].unsqueeze(-1).expand(-1, -1, F)
    steps = flat.gather(1, order).to(DEVICE)
    simulated = steps.clone()

    shield = steps[:, 0, AI['shield']].clone()
    move = steps[:, 0, :N_ACTIONS].argmax(dim=-1)
    caught = steps[:, 0, AI['laser_caught']].clone()
    state = None
    for step in tqdm(range(steps.shape[1])):
        row = steps[:, step].nan_to_num(0.)
        onset = row[:, AI['frame']] == 0
        hit = wrap_degrees(row[:, AI['laser']] - shield).abs() <= CATCH_HALF_WIDTH
        caught = torch.where(onset, hit.float(), caught)
        row[:, :N_ACTIONS] = torch.nn.functional.one_hot(move, N_ACTIONS).float()
        row[:, AI['shield']] = shield
        row[:, AI['laser_caught']] = caught
        simulated[:, step, :N_ACTIONS + len(AI)] = row[:, :N_ACTIONS + len(AI)]

        logits, state = model(row[:, None, None], state)
        if logits.dim() == 5:       # SPICE: (members, B, T, W, A)
            logits = logits.mean(dim=0)
        move = torch.multinomial(torch.softmax(logits[:, 0, 0], dim=-1), 1, generator=generator)[:, 0]
        shield = (shield + FRAMES_PER_BIN * (move - STAY).float()) % 360.

    simulated = simulated.cpu()
    simulated[torch.arange(simulated.shape[1])[None] >= lengths[:, None]] = float('nan')
    xs = flat.clone().scatter_(1, order, simulated).reshape(B, T, W, F)
    return SpiceDataset(xs, next_step_targets(xs, N_ACTIONS), n_reward_features=0)
