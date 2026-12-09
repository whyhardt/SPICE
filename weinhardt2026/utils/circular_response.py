"""The response model of Foucault, Weber & Hunt (2026, eLife) for responses on a circle: the move/stay mixture likelihood,
its free response parameters, a GRU with its outputs, and sampling from it (foucault2026; weber2024 uses wrap_degrees).

After the outcome x_t of trial t, the response s_t (paddle, shield) moves with

    P(move) = (1 - lapse) * [Phi(d_t / sigma_resp) - 1/2] / [Phi(180 / sigma_resp) - 1/2],   d_t = |wrap(x_t - s_t)|

(a normal CDF truncated to [0, 180] degrees of the observed error). If it moves, s_t+1 is von Mises around the model's
target (concentration kappa_move); if not, von Mises around s_t with a 1-degree circular s.d. (KAPPA_STAY):

    p(s_t+1) = P(move) vM(s_t+1; target_t, kappa_move) + (1 - P(move)) vM(s_t+1; s_t, KAPPA_STAY)

Every model outputs per trial [sin(target), cos(target), P(move), kappa_move] and is scored by
`location_log_likelihood(prediction, target)` with target = [sin(s_t+1), cos(s_t+1), sin(s_t), cos(s_t), ...].
Angles are in degrees; wrap maps a difference to [-180, 180).
"""

import math

import torch
import torch.nn as nn
from scipy.optimize import brentq
from scipy.special import i0e, i1e

from weinhardt2026.utils.benchmarking_gru import GRUModel
from weinhardt2026.utils.mle import BoundedParameter, masked_nll


# -------------------------------------------------------------------------------------------
# ANGLES
# -------------------------------------------------------------------------------------------

def wrap_degrees(angle: torch.Tensor) -> torch.Tensor:
    """Wrap an angle difference to [-180, 180)."""
    return (angle + 180.) % 360. - 180.


def sincos_to_degrees(sincos: torch.Tensor) -> torch.Tensor:
    """(..., 2) [sin, cos] -> (...) angle in degrees, [0, 360)."""
    return torch.rad2deg(torch.atan2(sincos[..., 0], sincos[..., 1])) % 360.


def degrees_to_sincos(angle: torch.Tensor) -> torch.Tensor:
    """(...) angle in degrees -> (..., 2) [sin, cos]."""
    radians = torch.deg2rad(angle)
    return torch.stack((torch.sin(radians), torch.cos(radians)), dim=-1)


# -------------------------------------------------------------------------------------------
# RESPONSE PARAMETERS (the paper's bounds, config/model_fitting/main_comparison_fits.yaml)
# -------------------------------------------------------------------------------------------

# Concentration of the no-movement component: about 1 degree circular s.d. (authors' DEFAULT_KAPPA_NO_MOVE)
KAPPA_STAY = 3283.0


def circular_sd_to_kappa(sd_deg: float) -> float:
    """Von Mises concentration with the given circular s.d. (degrees), as the authors convert it."""
    target = math.exp(-0.5 * math.radians(sd_deg) ** 2)
    return brentq(lambda kappa: i1e(kappa) / i0e(kappa) - target, 1e-12, 1e8)


# Concentration of the movement component: the paper's bounds (movement s.d. 40 to 0.5 degrees) and initial value (8)
KAPPA_MOVE_BOUNDS = (circular_sd_to_kappa(40.), circular_sd_to_kappa(0.5))
KAPPA_MOVE_INITIAL = circular_sd_to_kappa(8.)

RESPONSE_BOUNDS = {
    'lapse': (1e-4, 0.59),
    'sigma_resp': (1., 60.),                    # degrees
    'kappa_move': KAPPA_MOVE_BOUNDS,
}
RESPONSE_INITIAL = {'lapse': 0.05, 'sigma_resp': 8., 'kappa_move': KAPPA_MOVE_INITIAL}
RESPONSE_PARAMETERS = tuple(RESPONSE_BOUNDS)
LOG_SCALE = {'sigma_resp', 'kappa_move'}


def response_parameter(name: str, n_participants: int, bounds: dict = None, initial: dict = None) -> BoundedParameter:
    """A response parameter within the paper's bounds (or `bounds`/`initial` for study-specific ones); random starts
    uniform on the sigmoid's raw scale."""
    bounds, initial = {**RESPONSE_BOUNDS, **(bounds or {})}, {**RESPONSE_INITIAL, **(initial or {})}
    return BoundedParameter(n_participants, *bounds[name], initial=initial[name], log_scale=name in LOG_SCALE)


# -------------------------------------------------------------------------------------------
# LIKELIHOOD
# -------------------------------------------------------------------------------------------

def move_probability(distance: torch.Tensor, sigma_resp: torch.Tensor, lapse: torch.Tensor) -> torch.Tensor:
    """P(move): (1 - lapse) * normal CDF of the distance (degrees, [0, 180]) truncated to [0, 180], scale sigma_resp."""
    normal = torch.distributions.Normal(0., 1.)
    truncation = normal.cdf(180. / sigma_resp) - 0.5
    return (1. - lapse) * (normal.cdf(distance / sigma_resp) - 0.5) / truncation


def vonmises_log_density(angle: torch.Tensor, mean: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """Von Mises log density of angles in degrees, with respect to degrees."""
    kappa = torch.as_tensor(kappa, dtype=angle.dtype, device=angle.device)
    log_i0 = torch.log(torch.special.i0e(kappa)) + kappa      # exponentially scaled Bessel: no overflow at large kappa
    return kappa * torch.cos(torch.deg2rad(angle - mean)) - math.log(2 * math.pi) - log_i0 + math.log(math.pi / 180.)


def location_log_terms(prediction: torch.Tensor, target: torch.Tensor):
    """log P(move) + log vM(move) and log P(stay) + log vM(stay), per trial."""
    next_response = sincos_to_degrees(target[..., 0:2])
    response = sincos_to_degrees(target[..., 2:4])
    aim = sincos_to_degrees(prediction[..., 0:2])
    p_move = prediction[..., 2].clamp(1e-12, 1 - 1e-12)
    kappa_move = prediction[..., 3]
    log_move = torch.log(p_move) + vonmises_log_density(next_response, aim, kappa_move)
    log_stay = torch.log1p(-p_move) + vonmises_log_density(next_response, response, KAPPA_STAY)
    return log_move, log_stay


def location_log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-trial log likelihood of the next response location (prediction: [sin, cos (target), P(move), kappa_move])."""
    return torch.logsumexp(torch.stack(location_log_terms(prediction, target)), dim=0)   # logaddexp's 2nd derivative is NaN here


location_mixture_nll = masked_nll(location_log_likelihood)


# -------------------------------------------------------------------------------------------
# SAMPLING
# -------------------------------------------------------------------------------------------

def sample_location(prediction: torch.Tensor, response: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One draw of the next response (degrees): a move with probability P(move), von Mises around the target; otherwise
    the response stays exactly where it is (KAPPA_STAY only gives a stay a density in the likelihood).

    prediction: (B, 4) [sin, cos (target), P(move), kappa_move]; response: (B,) the current response in degrees.
    """
    aim, p_move, kappa_move = sincos_to_degrees(prediction[:, 0:2]), prediction[:, 2], prediction[:, 3]
    move = torch.rand(p_move.shape) < p_move
    moved = torch.rad2deg(torch.distributions.VonMises(torch.deg2rad(aim), kappa_move).sample()) % 360.
    return torch.where(move, moved, response), move


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

class ResponseGRU(GRUModel):
    """GRU baseline with the response model's outputs: [sin, cos (target), P(move), kappa_move] per trial.

    Inputs: response and outcome (sin, cos) and the first `additional_inputs` additional inputs. The target is the
    current response plus a learned offset (as a vector), P(move) a sigmoid, and kappa_move within the paper's bounds
    (movement s.d. 0.5 to 40 degrees), starting at 8 degrees. A subclass with more output units gets their raw values
    appended.
    """

    def __init__(self, additional_inputs: int, hidden_size: int = 32, dropout: float = 0., **kwargs):
        super().__init__(n_actions=2, additional_inputs=additional_inputs, n_reward_features=2,
                         hidden_size=hidden_size, dropout=dropout, **kwargs)
        self.linear_out = nn.Linear(in_features=hidden_size, out_features=4)
        self.log_kappa_bounds = tuple(math.log(kappa) for kappa in KAPPA_MOVE_BOUNDS)
        fraction = (math.log(KAPPA_MOVE_INITIAL) - self.log_kappa_bounds[0]) / \
            (self.log_kappa_bounds[1] - self.log_kappa_bounds[0])
        self.kappa_offset = math.log(fraction / (1 - fraction))

    def forward(self, inputs: torch.Tensor, state: torch.Tensor = None):
        raw, state = super().forward(inputs, state)                                      # (B, T, 1, 4)
        response = inputs[..., 0:2].nan_to_num(0.)
        target = response + raw[..., 0:2]                                                # direction: atan2 ignores the norm
        p_move = torch.sigmoid(raw[..., 2:3])
        low, high = self.log_kappa_bounds
        kappa_move = torch.exp(low + (high - low) * torch.sigmoid(raw[..., 3:4] + self.kappa_offset))
        return torch.cat([target, p_move, kappa_move, raw[..., 4:]], dim=-1), state    # raw columns beyond 4: subclasses
