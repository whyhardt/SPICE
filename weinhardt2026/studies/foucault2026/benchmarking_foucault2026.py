"""foucault2026: the benchmark model of Foucault, Weber & Hunt (eLife 2026), the GRU, and behavior generation.

The benchmark is the paper's normative learner (change-point or random walk; fixed, as in the paper's main fits), whose
ideal paddle location after every beam is precomputed with the authors' code (data_foucault2026.py), with the
paper's response model on top. It is scored on the paddle's location (`location_log_likelihood`), as the paper scores
its Rescorla-Wagner comparison. Free per participant: lapse, sigma_resp, kappa_move (3).

Fitting deviates from the paper only in the optimizer: all participants at once by full-batch L-BFGS (their
parameters are independent; weinhardt2026/utils/mle.py) instead of Powell per participant, and on the training blocks
of the study's split instead of 5-fold cross-validation.
"""

from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from spice import SpiceDataset

from weinhardt2026.utils.circular_response import (
    RESPONSE_BOUNDS, RESPONSE_INITIAL, ResponseGRU as CircularResponseGRU, degrees_to_sincos,
    location_log_likelihood, move_probability,
    response_parameter, sample_location, sincos_to_degrees, wrap_degrees,
)
from weinhardt2026.utils.mle import fit
from weinhardt2026.studies.foucault2026.data_foucault2026 import AI, N_ACTIONS, N_REWARDS


# -------------------------------------------------------------------------------------------
# BENCHMARK MODEL
# -------------------------------------------------------------------------------------------

class BayesianObserverModel(nn.Module):
    """The paper's normative learner ('change_point' or 'random_walk': precomputed ideal paddle) + response model.

    forward(xs, state) -> (prediction, state); prediction (B, T, 1, 4) = [sin, cos (target), P(move), kappa_move].
    """

    def __init__(self, n_participants: int = 1, learner: str = 'change_point'):
        """Create the parameters of the response model, one value per participant.

        Args:
            n_participants (int): Number of participants P.
            learner (str): Learner whose ideal paddle is the target: 'change_point' or 'random_walk'.
        """
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = N_ACTIONS
        self.target_column = AI[f'ideal_loc_{learner}']
        self.parameters_ = nn.ModuleDict({
            name: response_parameter(name, n_participants, RESPONSE_BOUNDS, RESPONSE_INITIAL)
            for name in ('lapse', 'sigma_resp', 'kappa_move')
        })

    def forward(self, xs: torch.Tensor, state: Any = None) -> tuple[torch.Tensor, Any]:
        """Predict the next paddle position of every trial.

        Args:
            xs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            state (Any): Returned as it is (the model has no state).

        Returns:
            prediction (torch.Tensor, float, (B, T, 1, 4)): Sine and cosine of the target, P(move), concentration of the
                moves.
            state (Any): As given.
        """
        participant_ids = xs[:, 0, 0, -1].nan_to_num(0.).long()
        lapse, sigma_resp, kappa_move = (parameter(participant_ids)[:, None] for parameter in self.parameters_.values())
        xs = xs.nan_to_num(0.)
        paddle = sincos_to_degrees(xs[:, :, 0, 0:2])
        beam = sincos_to_degrees(xs[:, :, 0, N_ACTIONS:N_ACTIONS + 2])
        distance = wrap_degrees(beam - paddle).abs()                                       # observed prediction error
        p_move = move_probability(distance, sigma_resp, lapse)
        target = degrees_to_sincos(xs[:, :, 0, self.target_column])
        prediction = torch.cat([target, p_move[..., None], kappa_move.expand_as(p_move)[..., None]], dim=-1)
        return prediction[:, :, None], state

    def count_parameters(self) -> int:
        """Count the free parameters per participant: lapse, sigma_resp, kappa_move.

        Returns:
            n_parameters (int): Number of parameters.
        """
        return len(self.parameters_)


def fit_benchmark(dataset_train: SpiceDataset, seed: int = 0, learner: str = 'change_point') -> BayesianObserverModel:
    """Fit the benchmark by maximum likelihood on the location likelihood.

    Args:
        dataset_train (SpiceDataset, xs: (B, T, 1, F)): Training data.
        seed (int): Seed of the random starts.
        learner (str): 'change_point' or 'random_walk'.

    Returns:
        model (BayesianObserverModel): The fitted model.
    """
    model = BayesianObserverModel(dataset_train.n_participants, learner)
    return fit(model, dataset_train, location_log_likelihood, seed=seed)


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

class ResponseGRU(CircularResponseGRU):
    """GRU baseline with the response model's location outputs (weinhardt2026/utils/circular_response.ResponseGRU),
    scored by `location_log_likelihood`. Inputs: paddle and beam (sin, cos) and the current width ('wide', the first
    additional input; the GRU never sees the later ones: the next width, the hidden mean and s.d., the learners' ideal
    bets)."""

    def __init__(self, hidden_size: int = 32, dropout: float = 0., **kwargs):
        """Create the GRU.

        Args:
            hidden_size (int): Hidden units.
            dropout (float): Dropout rate.
            **kwargs (Any): Further arguments of ``GRUModel``.
        """
        super().__init__(additional_inputs=1, hidden_size=hidden_size, dropout=dropout, **kwargs)


class CaughtResponseGRU(ResponseGRU):
    """ResponseGRU with the information of the SPICE model: paddle and beam (sin, cos) and whether the beam was caught
    (as spice_foucault2026: d_t <= width_t / 2) in place of the width itself."""

    def forward(self, inputs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the parameters of the next response from inputs that hold the catch instead of the paddle's width.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset; not changed.
            state (torch.Tensor | None, (1, B, hidden_size)): Hidden state to start from. None: 0.

        Returns:
            prediction (torch.Tensor, float, (B, T, 1, 4)): Sine and cosine of the target, P(move), concentration of the
                moves.
            state (torch.Tensor, float, (1, B, hidden_size)): Hidden state after the last trial.
        """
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
def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Replay every block's beam sequence and let the model place the paddle, trial by trial.

    The learners' targets depend only on the beams, so the precomputed ideal paddles stay valid. On every trial the
    paddle moves with the model's P(move) to a von Mises draw around its target (kappa_move), or stays. The first paddle
    of a block and all widths are the participant's own.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    device = model.device if hasattr(model, 'device') else next(model.parameters()).device
    xs, ys = dataset.xs.clone(), dataset.ys.clone()
    padded = torch.isnan(xs[:, :, 0, 0])
    xs[padded] = 0.                             # finite inputs for the model; NaN again at the end
    paddle = sincos_to_degrees(xs[:, 0, 0, 0:N_ACTIONS])
    state = None
    for t in tqdm(range(xs.shape[1])):
        xs[:, t, 0, 0:N_ACTIONS] = degrees_to_sincos(paddle)
        prediction, state = model(xs[:, t:t + 1].to(device), state)
        if prediction.dim() == 5:               # SPICE: (members, B, T, W, 4)
            prediction = prediction.mean(dim=0)
        next_paddle = sample_location(prediction[:, -1, 0].cpu(), paddle)
        ys[:, t, 0, 0:4] = torch.cat([degrees_to_sincos(next_paddle), degrees_to_sincos(paddle)], dim=-1)
        paddle = torch.where(padded[:, t], paddle, next_paddle)

    xs[padded] = float('nan')
    ys[padded] = float('nan')
    return SpiceDataset(xs, ys, n_reward_features=N_REWARDS, continuous_action=True)
