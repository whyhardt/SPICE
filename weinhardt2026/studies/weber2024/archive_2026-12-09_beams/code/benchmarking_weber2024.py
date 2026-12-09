"""weber2024 benchmark: the normative change-point learner of Foucault, Weber & Hunt (2026, eLife 15:RP110137) with the
paper's response model, the GRU baseline, data loading and behavior generation.

Benchmark (`ChangePointObserver`), as close as possible to the paper's change-point model:
    Learner (no free parameters, as in the paper): Bayesian filtering on a 1-degree grid of the hidden mean, with the
        block's true change-point rate (HAZARD, known as the paper's learner knows its environment's) and the beam s.d.
        inferred among the task's two levels (NOISE_SD; fixed within a block, so the level does not switch). As in the
        paper a change point draws the new mean uniformly from the circle. After every beam the ideal shield location
        maximizes the expected catch of the next beam, P(|x_t+1 - location| <= CATCH_HALF_WIDTH). Deterministic given
        the beams: computed once per beam by `ideal_location_column` (data_raw/data_processing.py, column
        'ideal_location'; the learner runs from each block's first beam, before the cropping to the first catch).
    Response: the paper's (weinhardt2026/utils/circular_response.py) with the shield's timing
        (spice_weber2024.log_likelihood): P(move) of a shield at rest from the observed error d_t with lapse and
        sigma_resp; the move starts after an exponential waiting time with mean tau_resp (seconds) and only if before the
        next beam, goes toward the ideal location until reached or cut by the next beam, and lands von Mises with
        kappa_move; a shield still moving at the beam's onset continues with P(continue). Free per participant: lapse,
        sigma_resp, kappa_move (the paper's; the lapse bounded by (1e-4, 1 - 1e-4) instead of the paper's 0.59, see
        BOUNDS), tau_resp and p_continue (tau_resp -> 0 and p_continue = P(move) recover the paper's model).
Fitted by maximum likelihood on the training blocks (`fit_benchmark`, weinhardt2026/utils/mle.py).
"""

import math
from typing import Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from spice import SpiceEstimator, SpiceDataset, csv_to_dataset, split_data_along_blockdim

from weinhardt2026.utils.mle import BoundedParameter
from weinhardt2026.utils.circular_response import (
    RESPONSE_PARAMETERS, ResponseGRU, degrees_to_sincos, move_probability, response_parameter, sincos_to_degrees,
    wrap_degrees,
)
from weinhardt2026.studies.weber2024.spice_weber2024_resp import (
    ADDITIONAL_INPUTS, AI, FRAME_RATE, N_ACTIONS, N_REWARDS, TAU_RESP_BOUNDS, TAU_RESP_INITIAL, log_likelihood,
    prepare_dataframe, prepare_dataset, sample_shield,
)


TEST_BLOCKS = (3, 5, 9, 12)     # of 0-15: every volatility x stochasticity cell once per participant

# The task's generative process (estimated from the data: change points per beam 0.034 / 0.091, beam s.d. 10.2 / 20.3)
HAZARD = {0: 1 / 30, 1: 1 / 11}     # change-point rate per beam, by volatility
NOISE_SD = (10., 20.)               # beam s.d. (degrees), by stochasticity
CATCH_HALF_WIDTH = 10.              # degrees: the shield is 20 degrees wide
GRID_STEP = 1.                      # degrees

# Lapse over its natural range instead of the paper's (1e-4, 0.59): weber2024 participants stay after large errors more
# often than the bound allows (the lapse sits at 0.59 for every participant), and SPICE's P(move) is not bounded either
BOUNDS = {'lapse': (1e-4, 1 - 1e-4)}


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
# BENCHMARK: NORMATIVE LEARNER + THE PAPER'S RESPONSE MODEL
# -------------------------------------------------------------------------------------------

class ChangePointObserver(nn.Module):
    """forward(xs, state) -> (prediction (B, T, 1, 6) = [sin, cos (ideal location), P(move), kappa_move, tau_resp
    (frames), P(continue)], state); scored by spice_weber2024.log_likelihood."""

    def __init__(self, n_participants: int = 1):
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = N_ACTIONS
        self.parameters_ = nn.ModuleDict({name: response_parameter(name, n_participants, BOUNDS)
                                          for name in RESPONSE_PARAMETERS})
        self.parameters_['tau_resp'] = BoundedParameter(n_participants, *TAU_RESP_BOUNDS, initial=TAU_RESP_INITIAL,
                                                        log_scale=True)
        self.parameters_['p_continue'] = BoundedParameter(n_participants, 1e-3, 1 - 1e-3, initial=0.5)

    def parameter(self, name: str, participant_ids: torch.Tensor) -> torch.Tensor:
        return self.parameters_[name](participant_ids)

    def forward(self, xs: torch.Tensor, state=None):
        participant_ids = xs[:, 0, 0, -1].nan_to_num(0.).long()
        xs = xs.nan_to_num(0.)
        shield = sincos_to_degrees(xs[:, :, 0, 0:N_ACTIONS])
        laser = sincos_to_degrees(xs[:, :, 0, N_ACTIONS:N_ACTIONS + N_REWARDS])
        p_move = move_probability(
            wrap_degrees(laser - shield).abs(),
            self.parameter('sigma_resp', participant_ids)[:, None],
            self.parameter('lapse', participant_ids)[:, None],
        )
        constant = lambda name, scale=1.: (self.parameter(name, participant_ids)[:, None] * scale).expand_as(p_move)
        target = degrees_to_sincos(xs[:, :, 0, AI['ideal_location']])
        outputs = [p_move, constant('kappa_move'), constant('tau_resp', FRAME_RATE), constant('p_continue')]
        return torch.cat([target] + [output[..., None] for output in outputs], dim=-1)[:, :, None], state

    def count_parameters(self) -> int:
        return len(self.parameters_)


def fit_benchmark(dataset_train: SpiceDataset, n_participants: int = None, seed: int = 0,
                  verbose: bool = False) -> ChangePointObserver:
    """Maximum likelihood on the training blocks: 10 starts per participant, all participants at once by L-BFGS."""
    from weinhardt2026.utils.mle import fit
    model = ChangePointObserver(n_participants or dataset_train.n_participants)
    return fit(model, dataset_train, log_likelihood, n_starts=10, seed=seed, verbose=verbose)


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

class WeberGRU(ResponseGRU):
    """GRU baseline with the response model's outputs (weinhardt2026/utils/circular_response.ResponseGRU) and the
    shield's timing: [sin, cos (aim), P(move), kappa_move, mean start time (frames, within TAU_RESP_BOUNDS), P(continue)],
    scored by spice_weber2024.log_likelihood. Inputs: shield and laser (sin, cos), laser_caught, volatility,
    stochasticity and the time until the next beam (frames / 90); never the hidden mean, the learner's ideal location
    or whether the shield is moving at the beam's onset (the likelihood's condition, as for the other models)."""

    def __init__(self, hidden_size: int = 32, dropout: float = 0., **kwargs):
        super().__init__(additional_inputs=4, additional_inputs_scale=(1., 1., 1., 90.),
                         hidden_size=hidden_size, dropout=dropout, **kwargs)
        self.linear_out = nn.Linear(in_features=hidden_size, out_features=6)
        self.log_start_bounds = tuple(math.log(bound * FRAME_RATE) for bound in TAU_RESP_BOUNDS)
        fraction = (math.log(TAU_RESP_INITIAL * FRAME_RATE) - self.log_start_bounds[0]) / \
            (self.log_start_bounds[1] - self.log_start_bounds[0])
        self.start_offset = math.log(fraction / (1 - fraction))

    def forward(self, inputs: torch.Tensor, state: torch.Tensor = None):
        outputs, state = super().forward(inputs, state)          # ResponseGRU: 4 response outputs, then raw columns
        low, high = self.log_start_bounds
        mean_start = torch.exp(low + (high - low) * torch.sigmoid(outputs[..., 4:5] + self.start_offset))
        return torch.cat([outputs[..., 0:4], mean_start, torch.sigmoid(outputs[..., 5:6])], dim=-1), state


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def get_dataset(path_data: str = None, test_blocks: tuple[int] = None) -> tuple[SpiceDataset, SpiceDataset]:
    """weber2024 as a continuous SpiceDataset (as run.py loads it with the registry's data kwargs).

    xs features: [sin, cos (shield_t), sin, cos (laser_t), *ADDITIONAL_INPUTS, 5 metadata columns]
    ys: [sin, cos (shield_t+1), sin, cos (shield_t), trial_duration_frames_t]
    """
    if path_data is None:
        path_data = 'weinhardt2026/studies/weber2024/data/weber2024.csv'
    dataset = csv_to_dataset(
        file=prepare_dataframe(pd.read_csv(path_data)),
        df_participant_id='participant',
        df_experiment_id='experiment',
        df_choice=['shield_sin', 'shield_cos'],
        df_feedback=['laser_sin', 'laser_cos'],
        df_block='block',
        additional_inputs=list(ADDITIONAL_INPUTS),
        continuous_action=True,
    )
    dataset = prepare_dataset(dataset)
    if test_blocks is not None:
        return split_data_along_blockdim(dataset, test_blocks)
    return dataset, None


# -------------------------------------------------------------------------------------------
# BEHAVIOR GENERATION
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def generate_behavior(
    model: Union[SpiceEstimator, nn.Module],
    dataset: SpiceDataset,
    seed: int = None,
) -> SpiceDataset:
    """Replay every block's beams and let the model hold the shield, beam by beam.

    On every beam the shield is drawn from the model's likelihood (spice_weber2024.sample_shield: start, reach and
    landing of a move, or an exact stay); a move cut by the next beam is still moving at its onset. The catch of the
    next beam is scored from the simulated shield. The learner's ideal locations depend only on the beams, so they stay valid. The first shield of a block is
    the participant's own (blocks start at the first catch). `seed`: torch seed of the draws; None keeps the caller's
    random state. Models are called in their current mode (SPICE: use_sindy as set by the caller).
    """
    if seed is not None:
        torch.manual_seed(seed)
    if isinstance(model, SpiceEstimator):
        inner_model = model.model
    elif hasattr(model, 'estimator'):           # EnsembleMember: its mode is set by the caller
        inner_model = model
    else:
        inner_model = model.eval()
    device = getattr(inner_model, 'device', None) or next(inner_model.parameters()).device

    xs, ys = dataset.xs.clone(), dataset.ys.clone()
    valid = ~torch.isnan(xs[:, :, 0, 0])
    xs[~valid] = 0.                               # padded trials: finite inputs, NaN again at the end
    shield = sincos_to_degrees(xs[:, 0, 0, 0:N_ACTIONS])
    moving = xs[:, 0, 0, AI['moving_at_onset']] > 0.5       # a block's first beam: the participant's own
    state = None
    for t in range(xs.shape[1]):
        laser = sincos_to_degrees(xs[:, t, 0, N_ACTIONS:N_ACTIONS + N_REWARDS])
        xs[:, t, 0, 0:N_ACTIONS] = degrees_to_sincos(shield)
        xs[:, t, 0, AI['laser_caught']] = (wrap_degrees(laser - shield).abs() <= CATCH_HALF_WIDTH).float()
        xs[:, t, 0, AI['moving_at_onset']] = moving.float()
        prediction, state = inner_model(xs[:, t:t + 1].to(device), state)
        prediction = prediction.cpu()
        if prediction.dim() == 5:                # SPICE: (members, B, T, W, outputs)
            prediction = prediction.mean(dim=0)
        next_shield, next_moving = sample_shield(prediction[:, -1, 0], shield, xs[:, t, 0, AI['trial_duration_frames']],
                                                 moving)
        ys[:, t, 0, 0:4] = torch.cat([degrees_to_sincos(next_shield), degrees_to_sincos(shield)], dim=-1)
        ys[:, t, 0, 5] = moving.float()
        shield = torch.where(valid[:, t], next_shield, shield)
        moving = torch.where(valid[:, t], next_moving, moving)

    xs[~valid] = float('nan')
    ys[~valid] = float('nan')
    return SpiceDataset(xs, ys, n_reward_features=N_REWARDS, continuous_action=True)
