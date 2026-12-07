"""foucault2026: data loading, the benchmark models of Foucault, Weber & Hunt (eLife 2026), and behavior generation.

Benchmark models share the paper's response model (`spice_foucault2026`); they differ in the learner that sets the
paddle's target:
    BayesianObserverModel('change_point' | 'random_walk')
        the paper's normative change-point or random-walk learner (fixed, as in the paper's main fits), whose
        ideal paddle location and width after every beam are precomputed with the authors' code
        (data_raw/data_processing.py). Scored on the joint location and width likelihood
        (`response_log_likelihood`), as in the paper's main comparison. Free per participant: lapse, sigma_resp,
        kappa_move, epsilon_w (4). With width=False: location only (`location_log_likelihood`), without epsilon_w
        (3), as the paper's Rescorla-Wagner comparison scores it.
    RescorlaWagnerModel
        the paper's delta-rule control: target_t+1 = target_t + alpha * wrap(beam_t - target_t), starting at the
        task's initial paddle location (0 degrees) in every block. It predicts no width, so as in the paper it is
        scored on the location only (`location_log_likelihood`). Free per participant: alpha, lapse, sigma_resp,
        kappa_move (4).

Fitting deviates from the paper only in the optimizer: all participants at once by full-batch L-BFGS (their
parameters are independent; weinhardt2026/utils/mle.py) instead of Powell per participant, and on the training blocks of the study's split instead of
5-fold cross-validation.
"""

import math
from typing import Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from spice import SpiceEstimator, SpiceDataset, csv_to_dataset, split_data_along_blockdim

from weinhardt2026.utils.circular_response import (
    RESPONSE_BOUNDS, RESPONSE_INITIAL, ResponseGRU as CircularResponseGRU, degrees_to_sincos, move_probability,
    response_parameter, sample_location, sincos_to_degrees, wrap_degrees,
)
from weinhardt2026.utils.mle import BoundedParameter
from weinhardt2026.studies.foucault2026.spice_foucault2026 import (
    ADDITIONAL_INPUTS, AI, N_ACTIONS, N_REWARDS, prepare_dataframe, prepare_dataset,
)


TEST_BLOCKS = (3, 6, 9, 12)     # of 15 (1-indexed): 4 blocks, 27% of the data
INITIAL_LOCATION = 0.           # degrees: the task's initial paddle location (config/task/*.yaml)


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def get_dataset(
    environment: str,
    path_data: str = None,
    test_blocks: tuple[int] = None,
) -> tuple[SpiceDataset, SpiceDataset]:
    """Load one environment ('changepoint' or 'randomwalk') as a continuous SpiceDataset.

    xs features: [sin, cos (paddle_t), sin, cos (beam_t), *ADDITIONAL_INPUTS, 5 metadata columns]
    ys: [sin, cos (paddle_t+1), sin, cos (paddle_t)]
    """
    if path_data is None:
        path_data = f'weinhardt2026/studies/foucault2026/data/foucault2026_{environment}.csv'

    dataset = csv_to_dataset(
        file=prepare_dataframe(pd.read_csv(path_data)),
        df_participant_id='participant',
        df_experiment_id='experiment',
        df_choice=['paddle_sin', 'paddle_cos'],
        df_feedback=['beam_sin', 'beam_cos'],
        df_block='block',
        additional_inputs=list(ADDITIONAL_INPUTS),
        continuous_action=True,
    )
    dataset = prepare_dataset(dataset)

    if test_blocks is not None:
        return split_data_along_blockdim(dataset, test_blocks)
    return dataset, None


# -------------------------------------------------------------------------------------------
# PARAMETER BOUNDS (the paper's, config/model_fitting/main_comparison_fits.yaml)
# -------------------------------------------------------------------------------------------

# lapse, sigma_resp, kappa_move: weinhardt2026/utils/circular_response.py
BOUNDS = {**RESPONSE_BOUNDS, 'epsilon_w': (1e-4, 0.5), 'alpha': (0.05, 0.95)}
INITIAL = {**RESPONSE_INITIAL, 'epsilon_w': 0.05, 'alpha': 0.2}
# Parameters fitted on a fixed grid, as in the paper (config/model_fitting/rescorla_wagner_control_fits.yaml): the
# likelihood is jagged in alpha (the prediction error wraps at 180 degrees), so gradient steps miss narrow optima
PROFILE_GRIDS = {'alpha': tuple(np.linspace(0.05, 0.95, 37))}


def bounded_parameter(name: str, n_participants: int) -> BoundedParameter:
    """The paper's bounds and initial value; random starts uniform on the sigmoid's raw scale."""
    return response_parameter(name, n_participants, BOUNDS, INITIAL)


# -------------------------------------------------------------------------------------------
# BENCHMARK MODELS
# -------------------------------------------------------------------------------------------

class ResponseModel(nn.Module):
    """The paper's response model on top of a learner's target (subclasses implement `targets`, and `ideal_wide` if
    they predict the width).

    forward(xs, state) -> (prediction, state); prediction (B, T, 1, 6) = [sin, cos (target), P(move), kappa_move,
    P(wide | move), P(wide | stay)], or (B, T, 1, 4) without the width outputs for a model without a width.
    """

    response_parameters = ('lapse', 'sigma_resp', 'kappa_move', 'epsilon_w')
    learner_parameters = ()

    def __init__(self, n_participants: int = 1):
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = N_ACTIONS
        self.parameters_ = nn.ModuleDict({
            name: bounded_parameter(name, n_participants) for name in self.response_parameters + self.learner_parameters
        })

    def parameter(self, name: str, participant_ids: torch.Tensor) -> torch.Tensor:
        return self.parameters_[name](participant_ids)

    def targets(self, xs: torch.Tensor, participant_ids: torch.Tensor, state):
        """The learner's target after every beam, (B, T) in degrees, and the state to carry on."""
        raise NotImplementedError

    def ideal_wide(self, xs: torch.Tensor) -> torch.Tensor:
        """The learner's ideal width after every beam is wide, (B, T) in {0, 1}; None without a width."""
        return None

    def forward(self, xs: torch.Tensor, state=None):
        participant_ids = xs[:, 0, 0, -1].nan_to_num(0.).long()
        xs = xs.nan_to_num(0.)
        target, state = self.targets(xs, participant_ids, state)                           # (B, T)
        paddle = sincos_to_degrees(xs[:, :, 0, 0:2])
        beam = sincos_to_degrees(xs[:, :, 0, N_ACTIONS:N_ACTIONS + 2])
        distance = wrap_degrees(beam - paddle).abs()                                       # observed prediction error
        p_move = move_probability(
            distance,
            self.parameter('sigma_resp', participant_ids)[:, None],
            self.parameter('lapse', participant_ids)[:, None],
        )
        kappa_move = self.parameter('kappa_move', participant_ids)[:, None].expand_as(p_move)
        outputs = [degrees_to_sincos(target), p_move[..., None], kappa_move[..., None]]
        ideal_wide = self.ideal_wide(xs)
        if ideal_wide is not None:
            # the width matches the ideal width (move) or the current width (stay) with probability 1 - epsilon_w
            epsilon_w = self.parameter('epsilon_w', participant_ids)[:, None]
            wide = xs[:, :, 0, AI['wide']]
            outputs += [(ideal_wide + epsilon_w - 2 * ideal_wide * epsilon_w)[..., None],
                        (wide + epsilon_w - 2 * wide * epsilon_w)[..., None]]
        return torch.cat(outputs, dim=-1)[:, :, None], state

    def count_parameters(self) -> int:
        return len(self.parameters_)


class BayesianObserverModel(ResponseModel):
    """The paper's normative change-point or random-walk learner (precomputed ideal paddle) + response model; with
    width=False location only."""

    def __init__(self, n_participants: int = 1, learner: str = 'change_point', width: bool = True):
        if not width:
            self.response_parameters = ResponseModel.response_parameters[:3]       # no epsilon_w
        super().__init__(n_participants)
        self.learner = learner
        self.width = width
        self.column = AI[f'ideal_loc_{learner}']

    def targets(self, xs, participant_ids, state):
        return xs[:, :, 0, self.column], state

    def ideal_wide(self, xs):
        return xs[:, :, 0, AI[f'ideal_wide_{self.learner}']] if self.width else None


class RescorlaWagnerModel(ResponseModel):
    """The paper's Rescorla-Wagner control: a delta rule with a constant learning rate + response model."""

    response_parameters = ('lapse', 'sigma_resp', 'kappa_move')     # no width: no epsilon_w
    learner_parameters = ('alpha',)

    def targets(self, xs, participant_ids, state):
        alpha = self.parameter('alpha', participant_ids)
        belief = torch.full_like(alpha, INITIAL_LOCATION) if state is None else state['belief'].to(xs.device)
        beam = sincos_to_degrees(xs[:, :, 0, N_ACTIONS:N_ACTIONS + 2])
        targets = []
        for t in range(xs.shape[1]):
            belief = (belief + alpha * wrap_degrees(beam[:, t] - belief)) % 360.
            targets.append(belief)
        return torch.stack(targets, dim=1), {'belief': belief.detach()}


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

class ResponseGRU(CircularResponseGRU):
    """GRU baseline with the response model's location outputs (weinhardt2026/utils/circular_response.ResponseGRU),
    scored by `location_log_likelihood`. Inputs: paddle and beam (sin, cos) and the current width ('wide', the first
    additional input; the GRU never sees the later ones: the next width, the hidden mean and s.d., the learners' ideal
    bets)."""

    def __init__(self, hidden_size: int = 32, dropout: float = 0., **kwargs):
        super().__init__(additional_inputs=1, hidden_size=hidden_size, dropout=dropout, **kwargs)


class CaughtResponseGRU(ResponseGRU):
    """ResponseGRU with the information of the SPICE model: paddle and beam (sin, cos) and whether the beam was caught
    (as spice_foucault2026: d_t <= width_t / 2) in place of the width itself."""

    def forward(self, inputs, state=None):
        paddle, beam = sincos_to_degrees(inputs[..., 0:2]), sincos_to_degrees(inputs[..., 2:4])
        width = 60. + 60. * inputs[..., AI['wide']]
        caught = (wrap_degrees(beam - paddle).abs() <= width / 2).to(inputs.dtype)
        inputs = inputs.clone()
        inputs[..., AI['wide']] = torch.where(inputs[..., AI['wide']].isnan(), inputs[..., AI['wide']], caught)
        return super().forward(inputs, state)


# -------------------------------------------------------------------------------------------
# BEHAVIOR GENERATION
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def generate_behavior(
    model: Union[SpiceEstimator, nn.Module],
    dataset: SpiceDataset,
    seed: int = None,
) -> SpiceDataset:
    """Replay every block's beam sequence and let the model place the paddle, trial by trial.

    The learners' targets depend only on the beams, so the precomputed ideal paddles stay valid. On every trial
    the paddle moves with the model's P(move) to a von Mises draw around its target (kappa_move), or stays within
    about 1 degree (KAPPA_STAY); the width is drawn from P(wide | move) or P(wide | stay) (a model without width
    outputs keeps the participant's widths). The first paddle and width of a block are the participant's own.
    `seed`: torch seed of the draws; None keeps the caller's random state. Models are called in their current mode
    (SPICE: use_sindy as set by the caller); SPICE outputs keep a member axis of 1 (utils/study_models.EnsembleMember).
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
    paddle = sincos_to_degrees(xs[:, 0, 0, 0:N_ACTIONS])
    state = None
    for t in range(xs.shape[1]):
        xs[:, t, 0, 0:N_ACTIONS] = degrees_to_sincos(paddle)
        prediction, state = inner_model(xs[:, t:t + 1].to(device), state)
        prediction = prediction.cpu()
        if prediction.dim() == 5:                # SPICE: (members, B, T, W, outputs)
            prediction = prediction.mean(dim=0)
        prediction = prediction[:, -1, 0]                                   # (B, 6), or (B, 4) without width
        next_paddle, move = sample_location(prediction, paddle)
        ys[:, t, 0, 0:4] = torch.cat([degrees_to_sincos(next_paddle), degrees_to_sincos(paddle)], dim=-1)
        paddle = torch.where(valid[:, t], next_paddle, paddle)
        if prediction.shape[-1] == 6:
            p_wide = torch.where(move, prediction[:, 4], prediction[:, 5])
            wide = (torch.rand(p_wide.shape) < p_wide).float()
            ys[:, t, 0, 4] = wide
            xs[:, t, 0, AI['wide_next']] = wide
            if t + 1 < xs.shape[1]:
                xs[:, t + 1, 0, AI['wide']] = wide

    xs[~valid] = float('nan')
    ys[~valid] = float('nan')
    return SpiceDataset(xs, ys, n_reward_features=N_REWARDS, continuous_action=True)
