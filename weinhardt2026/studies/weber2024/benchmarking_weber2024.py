"""weber2024 (frame resolution): data loading, the benchmark and the GRU baseline (spice_weber2024.py for the conventions).

Benchmark (`ChangePointMoveModel`): the frame-level counterpart of foucault2026's change-point model
(benchmarking_foucault2026.BayesianObserverModel), with the paper's per-beam response (P(move), von Mises landing)
replaced by a choice among the three moves of every frame.
    Learner (no free parameters, as in the paper): the normative change-point learner of Foucault, Weber & Hunt (2026,
        eLife 15:RP110137). Bayesian filtering on a 1-degree grid of the hidden mean, with the block's true
        change-point rate (HAZARD) and the beam s.d. inferred among the task's two levels (NOISE_SD). After every beam,
        the ideal shield location A_t is the location that maximizes the expected catch of the next beam
        (`ideal_locations`). It is computed once per beam from each block's first beam (`ideal_location_column`,
        data_raw/data_processing.py, column 'ideal_location') and is the aim of every frame of the beam.
    Response (per frame f, softmax over [-1, stay, +1], stay anchored at logit 0): for a move a in {-1, +1},
        z_a = bias + beta_distance * a * wrap(A_t - s_f) / 180 + beta_continue * [m_f = a] + beta_reverse * [m_f = -a]
              + beta_duration * d_a + beta_duration2 * d_a^2
        with d_a the move duration of spice_weber2024 (frames the shield has been moving in direction a without a
        break, / MOVE_DURATION_SCALE, at most 1; 0 unless m_f = a): the inputs of spice_weber2024's move module, with
        the learner's aim in place of SPICE's belief. Free per participant: bias, beta_distance, beta_continue,
        beta_reverse, beta_duration, beta_duration2 (6).
Fitted by maximum likelihood on the training blocks (`fit_benchmark`, weinhardt2026/utils/mle.py). The logits are
linear in the parameters, so one start per participant suffices. The move count carries over calls in the state (a
rollout calls the model frame by frame).

GRU (`FrameGRU`): one GRU step per step (FRAMES_PER_BIN frames), over every session's valid steps in order (the beams' within-trial padding
is skipped, so the hidden state runs on from a beam's last frame into the next beam's onset). Inputs per frame: the
move into the frame (one-hot), shield and beam (sin, cos), onset indicator, frames since onset (/ 60, at most 1),
laser_caught, volatility and stochasticity; never the hidden mean or the learner's ideal location. Output: logits of
the next move [-1, stay, +1], scored by spice_weber2024.log_likelihood.
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from spice import SpiceDataset, csv_to_dataset, split_data_along_blockdim

from weinhardt2026.studies.weber2024.spice_weber2024 import (
    AI, ANGLE_SCALE, DATA_KWARGS, DIRECTIONS, FRAMES_PER_BIN, MAX_FRAMES, N_ACTIONS, STAY, log_likelihood,
    move_duration, prepare_dataset,
)
from weinhardt2026.utils.circular_response import wrap_degrees
from weinhardt2026.utils.mle import BoundedParameter, fit


TEST_BLOCKS = (3, 5, 9, 12)     # of 0-15: every volatility x stochasticity cell once per participant
PATH_DATA = 'weinhardt2026/studies/weber2024/data/weber2024.csv'
# csv_to_dataset takes minutes on 5M frames; one cache per resolution
PATH_CACHE = f'weinhardt2026/studies/weber2024/data/weber2024_frames{MAX_FRAMES}_bin{FRAMES_PER_BIN}.pt'

FRAME_SCALE = float(MAX_FRAMES)  # longest beam (frames)


# The task's generative process (estimated from the data: change points per beam 0.034 / 0.091, beam s.d. 10.2 / 20.3)
HAZARD = {0: 1 / 30, 1: 1 / 11}     # change-point rate per beam, by volatility
NOISE_SD = (10., 20.)               # beam s.d. (degrees), by stochasticity
CATCH_HALF_WIDTH = 10.              # degrees: the shield is 20 degrees wide
GRID_STEP = 1.                      # degrees


# -------------------------------------------------------------------------------------------
# NORMATIVE LEARNER (no free parameters): ideal shield location after every beam
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def ideal_locations(laser: torch.Tensor, hazard: torch.Tensor) -> torch.Tensor:
    """The change-point learner's ideal shield location after every beam.

    Args:
        laser: (B, T) beam positions in degrees, NaN after a block's end.
        hazard: (B,) change-point rate per beam of each block.
    Returns:
        (B, T) ideal locations in degrees (NaN where padded).
    """
    grid = torch.arange(0., 360., GRID_STEP, dtype=torch.float64)                       # (S,)
    sd = torch.tensor(NOISE_SD, dtype=torch.float64)                                    # (L,)
    n_blocks, n_beams = laser.shape
    prior = torch.full((n_blocks, len(sd), len(grid)), 1. / (len(sd) * len(grid)), dtype=torch.float64)
    offsets = wrap_degrees(grid)                                                        # catch kernel per offset
    normal = torch.distributions.Normal(torch.tensor(0., dtype=torch.float64), 1.)
    catch_kernel = normal.cdf((offsets + CATCH_HALF_WIDTH) / sd[:, None]) - normal.cdf((offsets - CATCH_HALF_WIDTH) / sd[:, None])
    catch_kernel_fft = torch.fft.rfft(catch_kernel, dim=-1)                             # (L, S/2+1)
    hazard = hazard.to(torch.float64)[:, None, None]

    ideal = torch.full((n_blocks, n_beams), float('nan'), dtype=torch.float64)
    for t in range(n_beams):
        valid = ~torch.isnan(laser[:, t])
        x = laser[:, t].nan_to_num(0.).to(torch.float64)
        # 1. inference: (B, L, S)
        log_likelihood = -0.5 * (wrap_degrees(x[:, None, None] - grid) / sd[:, None]) ** 2 - torch.log(sd)[:, None]
        log_posterior = log_likelihood + torch.log(prior.clamp(min=1e-300))
        posterior = torch.exp(log_posterior - log_posterior.amax(dim=(1, 2), keepdim=True))
        posterior = posterior / posterior.sum(dim=(1, 2), keepdim=True)
        # 2. prediction: a change point redraws the mean uniformly and keeps the noise level
        predicted = (1 - hazard) * posterior + hazard * posterior.sum(dim=2, keepdim=True) / len(grid)
        prior = torch.where(valid[:, None, None], predicted, prior)
        # 3. response: expected catch of the next beam per location, its argmax
        expected_catch = torch.fft.irfft((torch.fft.rfft(predicted, dim=-1) * catch_kernel_fft).sum(dim=1),
                                         n=len(grid), dim=-1)
        ideal[:, t] = torch.where(valid, grid[expected_catch.argmax(dim=-1)], ideal[:, t])
    return ideal.float()


def ideal_location_column(df: pd.DataFrame) -> np.ndarray:
    """The learner's ideal location for every row of the beam table (rows of a block in beam order, as
    data_raw/data_processing.py writes them; each block from its first beam)."""
    keys = ['participant', 'block']
    position = df.groupby(keys, sort=False).cumcount().to_numpy()
    block_index = df.groupby(keys, sort=False).ngroup().to_numpy()
    n_blocks, n_beams = block_index.max() + 1, position.max() + 1
    laser = torch.full((n_blocks, n_beams), float('nan'))
    laser[block_index, position] = torch.tensor(df['laserRotation'].to_numpy(), dtype=torch.float32)
    volatility = df.groupby(keys, sort=False)['volatility'].first().to_numpy()
    hazard = torch.tensor([HAZARD[int(v)] for v in volatility])
    return ideal_locations(laser, hazard)[block_index, position].numpy()


# -------------------------------------------------------------------------------------------
# BENCHMARK: NORMATIVE LEARNER + MOVE CHOICE PER FRAME
# -------------------------------------------------------------------------------------------

def compact_order(valid: torch.Tensor) -> torch.Tensor:
    """(B, L) validity -> (B, L) indices that put every row's valid positions first, in order."""
    return torch.argsort((~valid).int(), dim=1, stable=True)


# name: (low, high, initial); logits of a move relative to stay
MOVE_PARAMETERS = {
    'bias': (-20., 20., -3.),
    'beta_distance': (-500., 500., 50.),     # per unit of wrap(A_t - s_f) / 180
    'beta_continue': (-50., 50., 5.),
    'beta_reverse': (-20., 20., 0.),
    'beta_duration': (-100., 100., 0.),      # per unit of the move duration (spice_weber2024.move_duration)
    'beta_duration2': (-100., 100., 0.),
}


def move_steps_of_sessions(xs: torch.Tensor, state: dict = None) -> tuple[torch.Tensor, dict]:
    """Steps the shield has been moving in its current direction without a break, at every step of every session
    (0 at rest), continuing the move of the state's last step ({'move_steps': (B,), 'move': (B,)}, None: at rest).

    xs: (B, T, W, F) with NaN padding; returns (B, T, W) and the state after the last valid step.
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
    frame (simulation_weber2024.rollout) alike.
    """

    def __init__(self, n_participants: int = 1):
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
        """(B, 1, 1, 1): one value per session, broadcast over trials, frames and moves."""
        return self.parameters_[name](participant_ids)[:, None, None, None]

    def forward(self, xs: torch.Tensor, state=None):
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
                  + self.parameter('beta_duration', participant_ids) * duration
                  + self.parameter('beta_duration2', participant_ids) * duration ** 2)
        return logits * self.directions.abs(), state

    def count_parameters(self) -> int:
        return len(self.parameters_)


def fit_benchmark(dataset_train: SpiceDataset, n_participants: int = None, seed: int = 0, n_starts: int = 1,
                  verbose: bool = False) -> ChangePointMoveModel:
    """Maximum likelihood on the training blocks, all participants at once by full-batch L-BFGS (mle.fit)."""
    if n_participants is None:
        n_participants = int(dataset_train.xs[..., -1].nan_to_num(-1).max().item()) + 1
    model = ChangePointMoveModel(n_participants)
    return fit(model, dataset_train, log_likelihood, n_starts=n_starts, seed=seed, verbose=verbose)


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

class FrameGRU(nn.Module):

    def __init__(self, n_participants: int, hidden_size: int = 32, embedding_size: int = 8, dropout: float = 0.,
                 **kwargs):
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
        """(..., F) data -> (..., n_inputs) without the embedding."""
        xs = xs.nan_to_num(0.)
        shield, laser = (torch.deg2rad(xs[..., AI[name]]) for name in ('shield', 'laser'))
        frame = xs[..., AI['frame']]
        return torch.cat([
            xs[..., :N_ACTIONS],
            torch.stack((torch.sin(shield), torch.cos(shield), torch.sin(laser), torch.cos(laser),
                         (frame == 0).float(), (frame / FRAME_SCALE).clamp(max=1.)), dim=-1),
            xs[..., [AI['laser_caught'], AI['volatility'], AI['stochasticity']]],
        ], dim=-1)

    def forward(self, xs: torch.Tensor, state: torch.Tensor = None):
        """xs: (B, T, W, F) -> logits (B, T, W, 3) and the final hidden state."""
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
# DATA
# -------------------------------------------------------------------------------------------

def load_dataset(path_data: str = PATH_DATA, path_cache: str = PATH_CACHE) -> SpiceDataset:
    """The frame-level dataset with next-frame targets (cached as a tensor file next to the CSV)."""
    if path_cache is not None and os.path.exists(path_cache) and os.path.getmtime(path_cache) > os.path.getmtime(path_data):
        xs, ys = torch.load(path_cache)
        return SpiceDataset(xs, ys, n_reward_features=0)
    dataset = prepare_dataset(csv_to_dataset(file=pd.read_csv(path_data), **DATA_KWARGS))
    if path_cache is not None:
        torch.save((dataset.xs, dataset.ys), path_cache)
    return dataset


def get_dataset(path_data: str = None, test_blocks: tuple[int] = TEST_BLOCKS) -> tuple[SpiceDataset, SpiceDataset]:
    """Train/test split of the study's data (cached), or of another frame CSV (path_data, e.g. simulated; not cached)."""
    dataset = load_dataset() if path_data is None else load_dataset(path_data, path_cache=None)
    if test_blocks is not None:
        return split_data_along_blockdim(dataset, list(test_blocks))
    return dataset, None
