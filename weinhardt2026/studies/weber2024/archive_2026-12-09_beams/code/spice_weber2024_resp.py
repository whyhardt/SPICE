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
    moving_t    the shield is still moving at beam t's onset (the key is held from the previous beam; additional input
                'moving_at_onset', used by the likelihood only)

Likelihood (the move/stay mixture of Foucault, Weber & Hunt, eLife 2026, weinhardt2026/utils/circular_response.py,
with the shield's timing): every model outputs [sin(aim), cos(aim), P(move), kappa_move, mean start time (frames),
P(continue)]. A beam starts either
    - with the shield still moving (moving_t = 1: the key is held from the previous beam): the move continues with
      P(continue) from t = 0, or
    - at rest: the participant decides to move with P(move) and starts after a waiting time RT ~ Exponential(mean start
      time); the move happens only if RT < tau_t.
A move goes along the shortest arc toward the aim at MOVEMENT_SPEED until the aim is reached or the next beam comes
(reach_t(RT) = min(|wrap(aim - s_t)|, (tau_t - RT) MOVEMENT_SPEED)) and lands von Mises around the reached position:

    p(s_t+1) = P(start) E_RT[vM(s_t+1; reached_t(RT), kappa_move) | started] + (1 - P(start)) vM(s_t+1; s_t, KAPPA_STAY)

with P(start) = P(continue) if moving_t, else P(move) P(RT < tau_t); the expectation over RT is exact where the whole
gap is reached and a midpoint quadrature (N_RT_NODES) where the move is cut by the next beam (`log_likelihood`).
Simulation (`sample_shield`) draws from the same model; a move cut by the next beam is still moving at its onset.
The same for the benchmark, the GRU and SPICE. A mean start time -> 0 and P(continue) = P(move) recover the paper's
model with the speed limit.

SPICE model (the benchmark's components, benchmarking_weber2024.ChangePointObserver, with the beam duration as an
input). Variables as above, and mu_t the model's belief about the hidden mean (set to the first shield of a block:
blocks start at a catch), delta_t = wrap(x_t - mu_t) its prediction error, and duration_t = tau_t in frames / 90 (the
longest beam), in [0, 1]. Modules, in the order of a beam:
    1. learning_rate (discovered, state carried across beams): inputs |delta_t|, caught_t, volatility and
       stochasticity (the benchmark's learner knows the change-point rate and infers the noise level, fixed per block)
       and duration_t; alpha_t = sigmoid(state).
    2. belief_update (hard-coded delta rule on the circle): mu_t+1 = mu_t + alpha_t wrap(x_t - mu_t); the aim of a move
       (as the benchmark's aim is its learner's ideal location).
    3. move_probability (discovered, reset every beam): inputs d_t, |wrap(mu_t+1 - s_t)| and duration_t; P(move) =
       sigmoid(state), the decision to move of a shield at rest (whether it starts before the next beam: tau_resp).
Response constants (per participant, as the benchmark's parameters): kappa_move, the mean start time tau_resp and
P(continue). Output per beam: [sin(mu_t+1), cos(mu_t+1), P(move), kappa_move, tau_resp (frames), P(continue)], scored
by `log_likelihood`.
"""

import math

import pandas as pd
import torch

from spice import BaseModel, SpiceConfig, SpiceDataset
from weinhardt2026.utils.circular_response import (
    KAPPA_MOVE_BOUNDS, KAPPA_MOVE_INITIAL, KAPPA_STAY, degrees_to_sincos, sincos_to_degrees, vonmises_log_density,
    wrap_degrees,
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
    'moving_at_onset',          # the shield is still moving at the beam's onset (likelihood and simulation only)
)
AI_START = N_ACTIONS + N_REWARDS    # column of the first additional input in xs
AI = {name: AI_START + index for index, name in enumerate(ADDITIONAL_INPUTS)}


# -------------------------------------------------------------------------------------------
# SPEED-LIMITED RESPONSE LIKELIHOOD
# -------------------------------------------------------------------------------------------

# Mean start time (seconds, log scale): bounds and initial value of every model's per-participant constant
TAU_RESP_BOUNDS = (0.01, 20.)
TAU_RESP_INITIAL = 1.

# Quadrature nodes for the start times at which a move is cut by the next beam
N_RT_NODES = 16


def _start_cdf(time: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """P(RT <= time) for RT ~ Exponential(rate)."""
    return -torch.expm1(-time.clamp(min=0.) * rate)


def log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-beam log likelihood of the next shield position.

    Args:
        prediction: (..., 6) [sin(aim), cos(aim), P(move), kappa_move, mean start time (frames), P(continue)]
        target: (..., 6) [sin(s_t+1), cos(s_t+1), sin(s_t), cos(s_t), trial_duration_frames_t, moving_t]
            (`prepare_dataset`)
    """
    next_shield, shield = sincos_to_degrees(target[..., 0:2]), sincos_to_degrees(target[..., 2:4])
    frames, moving = target[..., 4], target[..., 5] > 0.5
    aim = sincos_to_degrees(prediction[..., 0:2])
    p_move = prediction[..., 2].clamp(1e-12, 1 - 1e-12)
    kappa, mean_start, p_continue = prediction[..., 3], prediction[..., 4], prediction[..., 5].clamp(1e-12, 1 - 1e-12)
    gap = wrap_degrees(aim - shield)
    distance, direction = gap.abs(), torch.sign(gap)
    reach_time = distance / MOVEMENT_SPEED                                  # frames to cover the whole gap
    log_stay = vonmises_log_density(next_shield, shield, KAPPA_STAY)

    # continuing move: starts at once
    full_reach = shield + direction * torch.minimum(distance, MOVEMENT_SPEED * frames)
    # logsumexp, not logaddexp: logaddexp's 2nd derivative can be NaN
    log_continue = torch.logsumexp(torch.stack([torch.log(p_continue) + vonmises_log_density(next_shield, full_reach, kappa),
                                                torch.log1p(-p_continue) + log_stay]), dim=0)

    # new move: starts after RT; RT <= frames - reach_time reaches the aim, later starts are cut by the next beam
    rate = 1. / mean_start
    last_full = (frames - reach_time).clamp(min=0.)
    log_full = torch.log(_start_cdf(last_full, rate).clamp(min=1e-30)) + vonmises_log_density(next_shield, aim, kappa)
    edges = last_full[..., None] + (frames - last_full)[..., None] * torch.linspace(
        0., 1., N_RT_NODES + 1, dtype=frames.dtype, device=frames.device)
    weights = (_start_cdf(edges[..., 1:], rate[..., None]) - _start_cdf(edges[..., :-1], rate[..., None])).clamp(min=1e-30)
    cut_reach = shield[..., None] + direction[..., None] * MOVEMENT_SPEED * (
        frames[..., None] - 0.5 * (edges[..., 1:] + edges[..., :-1]))
    log_cut = torch.logsumexp(torch.log(weights) + vonmises_log_density(next_shield[..., None], cut_reach,
                                                                        kappa[..., None]), dim=-1)
    p_start = (p_move * _start_cdf(frames, rate)).clamp(max=1 - 1e-7)
    log_new = torch.logsumexp(torch.stack([torch.log(p_move) + torch.logsumexp(torch.stack([log_full, log_cut]), dim=0),
                                           torch.log1p(-p_start) + log_stay]), dim=0)

    return torch.where(moving, log_continue, log_new)


@torch.no_grad()
def sample_shield(prediction: torch.Tensor, shield: torch.Tensor, frames: torch.Tensor, moving: torch.Tensor):
    """One draw of the next shield from the likelihood's model, and whether it is still moving at the next beam.

    prediction: (B, 6) as in `log_likelihood`; shield, frames: (B,) degrees and frames; moving: (B,) bool.
    """
    aim, p_move, kappa = sincos_to_degrees(prediction[:, 0:2]), prediction[:, 2], prediction[:, 3]
    mean_start, p_continue = prediction[:, 4], prediction[:, 5]
    start = torch.where(moving, torch.zeros_like(frames), torch.distributions.Exponential(1. / mean_start).sample())
    decided = torch.rand(shield.shape) < torch.where(moving, p_continue, p_move)
    started = decided & (start < frames)
    gap = wrap_degrees(aim - shield)
    available = MOVEMENT_SPEED * (frames - start).clamp(min=0.)
    reached = shield + torch.sign(gap) * torch.minimum(gap.abs(), available)
    landed = torch.rad2deg(torch.distributions.VonMises(torch.deg2rad(reached), kappa).sample()) % 360.
    return torch.where(started, landed, shield), started & (gap.abs() > available)


mixture_nll = masked_nll(log_likelihood)


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Shield (action) and laser (outcome) positions as (sin, cos); moving_at_onset: the shield moved on the beam's
    first frame (data_raw/data_processing.py: reaction time 0 frames on a beam with a move)."""
    df = df.copy()
    df['moving_at_onset'] = ((df['reaction_time_frames'] == 0) & (df['action'] == 1)).astype(float)
    for column, name in (('shieldRotation', 'shield'), ('laserRotation', 'laser')):
        radians = df[column] * (math.pi / 180.)
        df[f'{name}_sin'] = radians.apply(math.sin)
        df[f'{name}_cos'] = radians.apply(math.cos)
    return df


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the current shield (the stay component's center and the start of a move), the time until the next beam
    and whether the shield is moving at the beam's onset into ys:
    [sin(s_t+1), cos(s_t+1), sin(s_t), cos(s_t), trial_duration_frames_t, moving_t]."""
    frames, moving = AI['trial_duration_frames'], AI['moving_at_onset']
    ys = torch.cat([dataset.ys, dataset.xs[..., :N_ACTIONS], dataset.xs[..., frames:frames + 1],
                    dataset.xs[..., moving:moving + 1]], dim=-1)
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
        'tau_resp': _bounded_log_scale(TAU_RESP_BOUNDS, TAU_RESP_INITIAL),     # mean start time (seconds)
        'p_continue': torch.sigmoid,                                            # P(continue) of a moving shield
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
        mean_start = self.call_module(key_module='tau_resp', participant_embedding=participant_embedding) * FRAME_RATE
        p_continue = self.call_module(key_module='p_continue', participant_embedding=participant_embedding)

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
                [degrees_to_sincos(aim[..., 0]), p_move, kappa.expand_as(p_move), mean_start.expand_as(p_move),
                 p_continue.expand_as(p_move)], dim=-1)

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()


# Hooks read by weinhardt2026/run.py
NORMALIZE_REWARDS = False       # laser positions are sin/cos, already in [-1, 1]
LOSS_FN = mixture_nll
LOG_LIKELIHOOD_FN = log_likelihood      # per-beam scoring in the paper analyses (utils/studies.py)
LOSS_FN_KWARGS = {}
# ys carries 3 extra columns, so the action count cannot be inferred from it; the conditions are module inputs
ESTIMATOR_KWARGS = {'n_actions': N_ACTIONS, 'n_items': 1, 'n_experiments': 1}
N_OUTPUTS = 6                   # [sin(aim), cos(aim), P(move), kappa_move, mean start time (frames), P(continue)]
