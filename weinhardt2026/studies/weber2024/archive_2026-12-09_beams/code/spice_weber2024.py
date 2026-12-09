"""weber2024 (laser-shield task): data conventions, the speed-limited response likelihood, and the SPICE model.

Task (Weber et al.): a laser beam lands on a circle around a hidden mean, which jumps at change points; the
participant holds a shield (20 degrees wide) in continuous time and catches a beam if it is within 10 degrees of the
shield's center when the beam appears. Blocks cross volatility (change-point rate per beam: 1/30 or 1/11) and
stochasticity (beam s.d.: 10 or 20 degrees); stochasticity is fixed per block. One step per beam; the target is the
shield position at the next beam. The shield moves at most MOVEMENT_SPEED degrees per frame (20 frames per second).

Variables (angles in degrees; wrap maps a difference to [-180, 180)):
    s_t         shield position at beam t (the action); x_t the beam (the outcome)
    d_t         observed error of the shield, |wrap(x_t - s_t)|
    caught_t    the beam fell on the shield: d_t <= 10 (additional input 'laser_caught', scored at the beam's onset)
    tau_t       time until the next beam: trial_duration_frames_t frames, tau_t / FRAME_RATE seconds

Likelihood (Foucault, Weber & Hunt, eLife 2026; weinhardt2026/utils/circular_response.py) with the speed limit: every
model outputs [sin(aim), cos(aim), P(move), kappa_move]; the target of a move is the aim, reached along the shortest
arc as far as the speed limit allows within tau_t (`speed_limited_target`), and the next shield is

    p(s_t+1) = P(move) vM(s_t+1; reached_t, kappa_move) + (1 - P(move)) vM(s_t+1; s_t, KAPPA_STAY)

The limit is applied in the likelihood (`log_likelihood`) and in the simulation (`benchmarking_weber2024.generate_behavior`),
so it is the same for the benchmark, the GRU and SPICE.

SPICE model (the benchmark's components, benchmarking_weber2024.ChangePointObserver, with the beam duration as an
input). Variables as above, and mu_t the model's belief about the hidden mean (set to the first shield of a block:
blocks start at a catch), delta_t = wrap(x_t - mu_t) its prediction error, and duration_t = tau_t in frames / 90 (the
longest beam), in [0, 1]. Modules, in the order of a beam:
    1. learning_rate (discovered, state carried across beams): inputs |delta_t|, caught_t, volatility and
       stochasticity (the benchmark's learner knows the change-point rate and infers the noise level, fixed per block)
       and duration_t; alpha_t = sigmoid(state).
    2. belief_update (hard-coded delta rule on the circle): mu_t+1 = mu_t + alpha_t wrap(x_t - mu_t); the aim of a move
       (as the benchmark's aim is its learner's ideal location).
    3. move_probability (discovered, reset every beam): inputs d_t, |wrap(mu_t+1 - s_t)| and duration_t (in the
       benchmark: the response time factor 1 - exp(-tau_t / tau_resp)); P(move) = sigmoid(state).
Response constant (per participant): kappa_move (the benchmark's bounds). Output per beam:
[sin(mu_t+1), cos(mu_t+1), P(move), kappa_move], scored by `log_likelihood`.
"""

import math

import pandas as pd
import torch

from spice import BaseModel, SpiceConfig, SpiceDataset
from weinhardt2026.utils.circular_response import (
    KAPPA_MOVE_BOUNDS, KAPPA_MOVE_INITIAL, degrees_to_sincos, location_log_likelihood, sincos_to_degrees, wrap_degrees,
)
from weinhardt2026.utils.mle import masked_nll


MOVEMENT_SPEED = 1.0        # degrees per frame
FRAME_RATE = 20.0           # frames per second

N_ACTIONS = 2               # shield: sin, cos
N_REWARDS = 2               # laser: sin, cos

ADDITIONAL_INPUTS = (
    'laser_caught',             # scored on the beam's onset frame (data_raw/data_processing.py)
    'volatility',               # 1: change-point rate 1/11 per beam, 0: 1/30
    'stochasticity',            # 1: beam s.d. 20 degrees, 0: 10
    'trial_duration_frames',    # frames until the next beam
    'trueMean',                 # generative mean (hidden from participants): diagnostics only
    'ideal_location',           # the normative change-point learner's ideal shield after this beam: benchmark only
)
AI_START = N_ACTIONS + N_REWARDS    # column of the first additional input in xs
AI = {name: AI_START + index for index, name in enumerate(ADDITIONAL_INPUTS)}


# -------------------------------------------------------------------------------------------
# SPEED-LIMITED RESPONSE LIKELIHOOD
# -------------------------------------------------------------------------------------------

def speed_limited_target(aim: torch.Tensor, shield: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """The position (degrees) reached from `shield` toward `aim` along the shortest arc within `frames` frames."""
    distance = wrap_degrees(aim - shield)
    return (shield + torch.sign(distance) * torch.minimum(distance.abs(), MOVEMENT_SPEED * frames)) % 360.


def speed_limited(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The prediction with its aim replaced by the reachable target (target: `prepare_dataset`'s ys)."""
    reached = speed_limited_target(sincos_to_degrees(prediction[..., 0:2]), sincos_to_degrees(target[..., 2:4]),
                                   target[..., 4])
    return torch.cat([degrees_to_sincos(reached), prediction[..., 2:4]], dim=-1)


def log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-beam log likelihood of the next shield position.

    Args:
        prediction: (..., 4) [sin(aim), cos(aim), P(move), kappa_move]
        target: (..., 5) [sin(s_t+1), cos(s_t+1), sin(s_t), cos(s_t), trial_duration_frames_t] (`prepare_dataset`)
    """
    return location_log_likelihood(speed_limited(prediction, target), target)


mixture_nll = masked_nll(log_likelihood)


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Shield (action) and laser (outcome) positions as (sin, cos)."""
    df = df.copy()
    for column, name in (('shieldRotation', 'shield'), ('laserRotation', 'laser')):
        radians = df[column] * (math.pi / 180.)
        df[f'{name}_sin'] = radians.apply(math.sin)
        df[f'{name}_cos'] = radians.apply(math.cos)
    return df


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the current shield (the stay component's center and the start of a move) and the time until the next beam
    (the speed limit) into ys: [sin(s_t+1), cos(s_t+1), sin(s_t), cos(s_t), trial_duration_frames_t]."""
    frames = AI['trial_duration_frames']
    ys = torch.cat([dataset.ys, dataset.xs[..., :N_ACTIONS], dataset.xs[..., frames:frames + 1]], dim=-1)
    return SpiceDataset(dataset.xs, ys, n_reward_features=N_REWARDS, continuous_action=True)


# -------------------------------------------------------------------------------------------
# SPICE MODEL
# -------------------------------------------------------------------------------------------

# Prediction errors and distances on the circle are at most 180 degrees: divided by this they lie in [0, 1]
ANGLE_SCALE = 180.

# Binary indicator control signals (x^2 = x)
BINARY_SIGNALS = {'caught', 'volatility', 'stochasticity'}

# Beam durations are 1 to 90 frames: divided by this they lie in [0, 1]
DURATION_SCALE = 90.


def _bounded_log_scale(bounds: tuple, initial: float):
    """A constant within `bounds` on the log scale, at `initial` for raw = 0."""
    low, high = (math.log(bound) for bound in bounds)
    fraction = (math.log(initial) - low) / (high - low)
    offset = math.log(fraction / (1 - fraction))
    return lambda raw: torch.exp(low + (high - low) * torch.sigmoid(raw + offset))


def belief_update(belief, learning_rate, outcome):
    """Hard-coded delta rule on the circle (degrees, wrapped to [0, 360))."""
    return (belief + learning_rate * wrap_degrees(outcome - belief)) % 360.


CONFIG = SpiceConfig(
    discovered_modules={
        'learning_rate': ('|prediction_error|', 'caught', 'volatility', 'stochasticity', 'duration'),
        'move_probability': ('|observed_error|', '|belief_shield_distance|', 'duration'),
    },
    fixed_modules={
        'belief_update': (belief_update, ('belief', 'learning_rate', 'outcome')),
    },
    constants={
        'kappa_move': _bounded_log_scale(KAPPA_MOVE_BOUNDS, KAPPA_MOVE_INITIAL),
    },
    memory_state={
        'learning_rate_value': 0,   # alpha = sigmoid(value), initially 0.5
        'belief': 0,                # degrees; set to the block's first shield on its first beam
        'started': 0,               # 0 before a block's first beam, then 1
        'move_value': 0,            # P(move) = sigmoid(value); reset every beam
    },
    additional_inputs=ADDITIONAL_INPUTS,
)


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size)

        # reset every beam: no own state in the library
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
        # four outputs per beam instead of the two action columns
        spice_signals.logits = spice_signals.logits.new_zeros(spice_signals.logits.shape[:-1] + (N_OUTPUTS,))

        shield = sincos_to_degrees(spice_signals.actions)[..., None]                    # s_t, (T, W, E, B, 1)
        laser = sincos_to_degrees(spice_signals.feedback)[..., None]                    # x_t
        caught = spice_signals.additional_inputs['laser_caught']
        volatility = spice_signals.additional_inputs['volatility']
        stochasticity = spice_signals.additional_inputs['stochasticity']
        duration = (spice_signals.additional_inputs['trial_duration_frames'] / DURATION_SCALE).clamp(max=1.)

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)
        embeddings = dict(
            participant_index=spice_signals.participant_ids,
            participant_embedding=participant_embedding,
        )

        # response model: per-participant constant
        kappa = self.call_module(key_module='kappa_move', participant_embedding=participant_embedding)

        for trial in spice_signals.trials:
            # a block's belief starts at its first shield (blocks start at a catch)
            self.state['belief'] = torch.where(self.state['started'] > 0, self.state['belief'], shield[trial])
            self.state['started'] = torch.ones_like(self.state['started'])
            observed_error = wrap_degrees(laser[trial] - shield[trial]).abs()          # d_t

            # 1. learning rate from the surprise of the beam, the catch, the conditions and the beam duration
            prediction_error = wrap_degrees(laser[trial] - self.state['belief'])       # delta_t
            self.call_module(
                key_module='learning_rate',
                key_state='learning_rate_value',
                inputs=(prediction_error.abs() / ANGLE_SCALE, caught[trial], volatility[trial], stochasticity[trial],
                        duration[trial]),
                **embeddings,
            )
            learning_rate = torch.sigmoid(self.state['learning_rate_value'])

            # 2. hard-coded delta rule on the circle; the belief is the aim of a move
            self.call_module(
                key_module='belief_update',
                key_state='belief',
                inputs=(self.state['belief'], learning_rate, laser[trial]),
            )
            aim = self.state['belief']

            # 3. move probability from the observed error, the distance of the shield to the belief and the beam
            # duration
            self.state['move_value'] = torch.zeros_like(self.state['move_value'])
            self.call_module(
                key_module='move_probability',
                key_state='move_value',
                inputs=(
                    observed_error / ANGLE_SCALE,
                    wrap_degrees(aim - shield[trial]).abs() / ANGLE_SCALE,
                    duration[trial],
                ),
                **embeddings,
            )
            p_move = torch.sigmoid(self.state['move_value'])

            spice_signals.logits[trial] = torch.cat(
                [degrees_to_sincos(aim[..., 0]), p_move, kappa.expand_as(p_move)], dim=-1)

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()


# Hooks read by weinhardt2026/run.py
NORMALIZE_REWARDS = False       # laser positions are sin/cos, already in [-1, 1]
LOSS_FN = mixture_nll
LOG_LIKELIHOOD_FN = log_likelihood      # per-beam scoring in the paper analyses (utils/studies.py)
LOSS_FN_KWARGS = {}
# ys carries 3 extra columns, so the action count cannot be inferred from it; the conditions are module inputs
ESTIMATOR_KWARGS = {'n_actions': N_ACTIONS, 'n_items': 1, 'n_experiments': 1}
N_OUTPUTS = 4                   # [sin(aim), cos(aim), P(move), kappa_move]
