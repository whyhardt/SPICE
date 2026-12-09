"""foucault2026: data conventions, the response likelihood, and the SPICE model (stage 1: location only).

Task (Foucault, Weber & Hunt, eLife 2026): on every trial the participant sets a paddle on a circle, then a beam
lands around a hidden mean. Experiment 1 (`changepoint`): the mean jumps at change points. Experiment 2
(`randomwalk`): the mean follows a random walk. In both, the beam s.d. switches between 10 and 30 degrees.
Different participants per environment; each environment is fitted as its own dataset.

Likelihood (the paper's response model, `observation_model.py` of the authors' code; the joint location and width
score of the paper's main model comparison): after the beam of trial t the paddle moves with probability

    P(move) = (1 - lapse) * [Phi(d / sigma_resp) - 1/2] / [Phi(180 / sigma_resp) - 1/2],   d = |beam_t - paddle_t|

(a normal CDF truncated to [0, 180] degrees of the observed prediction error). If it moves, the next paddle is von
Mises around the model's target (concentration kappa_move) and the next width is wide (120 degrees, else 60) with
probability P(wide | move); if not, the paddle is von Mises around the current paddle with a 1-degree circular s.d.
(KAPPA_STAY) and the width is wide with probability P(wide | stay):

    p(s_t+1, w_t+1) = P(move) vM(s_t+1; target_t, kappa_move) P(w_t+1 | move)
                      + (1 - P(move)) vM(s_t+1; s_t, KAPPA_STAY) P(w_t+1 | stay)

In the paper P(w | move) = 1 - epsilon_w if w is the learner's ideal width (else epsilon_w), and P(w | stay) =
1 - epsilon_w if w is the current width. Every model of this study (benchmarks, SPICE) outputs per trial
[sin(target), cos(target), P(move), kappa_move, P(wide | move), P(wide | stay)] and is scored with
`response_mixture_nll`. The paper's Rescorla-Wagner control predicts no width; as in the paper it outputs the first
four and is scored on the location only (`location_log_likelihood`).

SPICE model, stage 1: location only (`location_log_likelihood`; the width module follows in stage 2). Variables
(angles in degrees; wrap maps a difference to [-180, 180)):
    s_t         paddle location on trial t (the action); x_t the beam (the outcome)
    mu_t        the model's belief about the hidden mean; starts at 0 degrees (the task's initial paddle) per block
    delta_t     prediction error of the belief, wrap(x_t - mu_t)
    d_t         observed prediction error of the paddle, |wrap(x_t - s_t)| (the benchmark's P(move) input)
    caught_t    the beam fell inside the paddle: d_t <= width_t / 2 (60 or 120 degrees wide)

Modules, in the order of a trial (the benchmark's components, see benchmarking_foucault2026):
    1. learning_rate (discovered, state carried across trials): inputs |delta_t|, caught_t; alpha_t = sigmoid(state).
    2. belief_update (hard-coded delta rule on the circle): mu_t+1 = mu_t + alpha_t wrap(x_t - mu_t). The target of a
       move is the belief, target_t = mu_t+1 (as the benchmark's target is its learner's ideal location).
    3. move_probability (discovered, reset every trial): inputs d_t and |wrap(mu_t+1 - s_t)|; P(move) =
       sigmoid(state).
Response model constant (per participant): kappa_move, within the benchmark's bounds (movement s.d. 0.5 to 40
degrees).

Output per trial: [sin(mu_t+1), cos(mu_t+1), P(move), kappa_move], scored by `location_log_likelihood`.
"""

import math

import pandas as pd
import torch
from spice import BaseModel, SpiceConfig, SpiceDataset
from weinhardt2026.utils.circular_response import (
    KAPPA_MOVE_BOUNDS, KAPPA_MOVE_INITIAL, degrees_to_sincos, location_log_likelihood, location_log_terms,
    location_mixture_nll, sincos_to_degrees, wrap_degrees,
)
from weinhardt2026.utils.mle import masked_nll


ENVIRONMENTS = ('changepoint', 'randomwalk')

# Paddle and beam positions enter as (sin, cos) of the angle
N_ACTIONS = 2               # paddle: sin, cos
N_REWARDS = 2               # beam: sin, cos

ADDITIONAL_INPUTS = (
    'wide',                         # the paddle is wide (120 degrees) on trial t: 1, else (60 degrees) 0
    'wide_next',                    # ... on trial t+1 (the target of the width; packed into ys by prepare_dataset)
    'ideal_wide_change_point',      # the change-point learner's ideal width after this beam is wide: benchmark only
    'ideal_wide_random_walk',       # the random-walk learner's ideal width after this beam is wide: benchmark only
    'hmean',                        # generative mean (hidden from participants): diagnostics only
    'hsd',                          # generative s.d. (hidden from participants): diagnostics only
    'ideal_loc_change_point',       # the change-point learner's ideal paddle after this beam: benchmark only
    'ideal_loc_random_walk',        # the random-walk learner's ideal paddle after this beam: benchmark only
)
AI_START = N_ACTIONS + N_REWARDS    # column of the first additional input in xs
AI = {name: AI_START + index for index, name in enumerate(ADDITIONAL_INPUTS)}

WIDE = 120.                 # degrees; the narrow paddle is 60

# -------------------------------------------------------------------------------------------
# RESPONSE LIKELIHOOD (location: weinhardt2026/utils/circular_response.py; the width here)
# -------------------------------------------------------------------------------------------

def _width_log_probability(p_wide: torch.Tensor, wide: torch.Tensor) -> torch.Tensor:
    p_wide = p_wide.clamp(1e-12, 1 - 1e-12)
    return torch.where(wide > 0.5, torch.log(p_wide), torch.log1p(-p_wide))


def response_log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-trial joint log likelihood of the next paddle location and width under the move/stay mixture.

    Args:
        prediction: (..., 6) [sin(target), cos(target), P(move), kappa_move, P(wide | move), P(wide | stay)]
        target: (..., 5) [sin(paddle_t+1), cos(paddle_t+1), sin(paddle_t), cos(paddle_t), wide_t+1]
            (`prepare_dataset`)
    """
    log_move, log_stay = location_log_terms(prediction, target)
    wide_next = target[..., 4]
    log_move = log_move + _width_log_probability(prediction[..., 4], wide_next)
    log_stay = log_stay + _width_log_probability(prediction[..., 5], wide_next)
    return torch.logsumexp(torch.stack([log_move, log_stay]), dim=0)   # logaddexp's 2nd derivative can be NaN


response_mixture_nll = masked_nll(response_log_likelihood)


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Paddle (action) and beam (outcome) positions as (sin, cos); widths as wide indicators (current, next, the
    learners' ideal)."""
    df = df.copy()
    df['wide'] = (df['betwid'] == WIDE).astype(float)
    df['wide_next'] = df.groupby(['participant', 'block'])['wide'].shift(-1)
    for learner in ('change_point', 'random_walk'):
        df[f'ideal_wide_{learner}'] = (df[f'ideal_wid_{learner}'] == WIDE).astype(float)
    for column, name in (('betloc', 'paddle'), ('obs', 'beam')):
        radians = df[column] * (math.pi / 180.)
        df[f'{name}_sin'] = radians.apply(math.sin)
        df[f'{name}_cos'] = radians.apply(math.cos)
    return df


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the current paddle (the stay component's center) and the next width into ys:
    ys = [sin(paddle_t+1), cos(paddle_t+1), sin(paddle_t), cos(paddle_t), wide_t+1]."""
    ys = torch.cat([dataset.ys, dataset.xs[..., :N_ACTIONS], dataset.xs[..., AI['wide_next']:AI['wide_next'] + 1]],
                   dim=-1)
    return SpiceDataset(dataset.xs, ys, n_reward_features=N_REWARDS, continuous_action=True)


# -------------------------------------------------------------------------------------------
# SPICE MODEL (stage 1: location only)
# -------------------------------------------------------------------------------------------

# Prediction errors and distances on the circle are at most 180 degrees: divided by this they lie in [0, 1]
ANGLE_SCALE = 180.

# Binary indicator control signals (x^2 = x)
BINARY_SIGNALS = {'caught'}

_LOG_KAPPA_LOW, _LOG_KAPPA_HIGH = (math.log(kappa) for kappa in KAPPA_MOVE_BOUNDS)
_KAPPA_FRACTION = (math.log(KAPPA_MOVE_INITIAL) - _LOG_KAPPA_LOW) / (_LOG_KAPPA_HIGH - _LOG_KAPPA_LOW)
_KAPPA_OFFSET = math.log(_KAPPA_FRACTION / (1 - _KAPPA_FRACTION))


def belief_update(belief, learning_rate, outcome):
    """Hard-coded delta rule on the circle (degrees, wrapped to [0, 360))."""
    return (belief + learning_rate * wrap_degrees(outcome - belief)) % 360.


def kappa_move(raw):
    """kappa_move within the benchmark's bounds (log scale), at the paper's initial value (8 degrees s.d.) for raw = 0."""
    return torch.exp(_LOG_KAPPA_LOW + (_LOG_KAPPA_HIGH - _LOG_KAPPA_LOW) * torch.sigmoid(raw + _KAPPA_OFFSET))


CONFIG = SpiceConfig(
    discovered_modules={
        'learning_rate': ('|prediction_error|', 'caught'),
        'move_probability': ('|observed_error|', '|belief_paddle_distance|'),
    },
    fixed_modules={
        'belief_update': (belief_update, ('belief', 'learning_rate', 'outcome')),
    },
    constants={
        'kappa_move': kappa_move,
    },
    memory_state={
        'learning_rate_value': 0,   # alpha = sigmoid(value), initially 0.5
        'belief': 0,                # degrees; the task's initial paddle location
        'move_value': 0,            # P(move) = sigmoid(value); reset every trial
    },
    additional_inputs=ADDITIONAL_INPUTS,
)

# Hooks read by weinhardt2026/run.py
NORMALIZE_REWARDS = False       # beam positions are sin/cos, already in [-1, 1]
LOSS_FN = location_mixture_nll
LOG_LIKELIHOOD_FN = location_log_likelihood     # per-trial scoring in the paper analyses (utils/studies.py)
LOSS_FN_KWARGS = {}
# ys holds [paddle_t+1, paddle_t (sin, cos), wide_t+1]: n_actions is not ys.shape[-1]; one dataset per environment
ESTIMATOR_KWARGS = {'n_actions': N_ACTIONS, 'n_items': 1, 'n_experiments': 1}
N_OUTPUTS = 4                   # [sin(target), cos(target), P(move), kappa_move]


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size)

        # reset every trial: no own state in the library
        self.setup_module(key_module='move_probability', include_state=False)

        self.preprocess_coefficients()

    def preprocess_coefficients(self):
        """Zero out squared binary indicators (x^2 = x duplicates the linear term)."""
        candidate_terms = self.get_candidate_terms()
        for module in self.get_modules():
            binary_signals = [s for s in self.spice_config.discovered_modules[module] if s in BINARY_SIGNALS]
            for index_term, term in enumerate(candidate_terms[module]):
                factors = term.split('*')
                if any(signal + '^2' in factors for signal in binary_signals):
                    self.sindy_coefficients_presence[module][..., index_term] = 0
                    self.sindy_coefficients_prior_mask[module][..., index_term] = 0

    def forward(self, inputs, prev_state=None):

        spice_signals = self.init_forward_pass(inputs, prev_state)
        # four outputs per trial instead of the two action columns
        spice_signals.logits = spice_signals.logits.new_zeros(spice_signals.logits.shape[:-1] + (N_OUTPUTS,))

        paddle = sincos_to_degrees(spice_signals.actions)[..., None]                    # s_t, (T, W, E, B, 1)
        beam = sincos_to_degrees(spice_signals.feedback)[..., None]                     # x_t
        width = 60. + 60. * spice_signals.additional_inputs['wide']                     # degrees

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)
        embeddings = dict(
            participant_index=spice_signals.participant_ids,
            participant_embedding=participant_embedding,
        )

        # response model: per-participant constant
        kappa = self.call_module(key_module='kappa_move', participant_embedding=participant_embedding)

        for trial in spice_signals.trials:
            observed_error = wrap_degrees(beam[trial] - paddle[trial]).abs()           # d_t
            caught = (observed_error <= width[trial] / 2).float()

            # 1. learning rate from the surprise of the beam and the catch
            prediction_error = wrap_degrees(beam[trial] - self.state['belief'])        # delta_t
            self.call_module(
                key_module='learning_rate',
                key_state='learning_rate_value',
                inputs=(prediction_error.abs() / ANGLE_SCALE, caught),
                **embeddings,
            )
            learning_rate = torch.sigmoid(self.state['learning_rate_value'])

            # 2. hard-coded delta rule on the circle; the belief is the target of a move
            self.call_module(
                key_module='belief_update',
                key_state='belief',
                inputs=(self.state['belief'], learning_rate, beam[trial]),
            )
            target = self.state['belief']

            # 3. move probability from the observed error and the distance of the paddle to the belief
            self.state['move_value'] = torch.zeros_like(self.state['move_value'])
            self.call_module(
                key_module='move_probability',
                key_state='move_value',
                inputs=(
                    observed_error / ANGLE_SCALE,
                    wrap_degrees(target - paddle[trial]).abs() / ANGLE_SCALE,
                ),
                **embeddings,
            )
            p_move = torch.sigmoid(self.state['move_value'])

            spice_signals.logits[trial] = torch.cat(
                [degrees_to_sincos(target[..., 0]), p_move, kappa.expand_as(p_move)], dim=-1)

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()
