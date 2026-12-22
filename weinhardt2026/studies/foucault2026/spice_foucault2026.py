"""foucault2026: the SPICE model.

Task (Foucault, Weber & Hunt, eLife 2026): on every trial the participant sets a paddle on a circle, then a beam
lands around a hidden mean. Experiment 1 (`changepoint`): the mean jumps at change points. Experiment 2
(`randomwalk`): the mean follows a random walk. In both, the beam s.d. switches between 10 and 30 degrees.
Different participants per environment; each environment is fitted as its own dataset.

Likelihood (the paper's response model, `observation_model.py` of the authors' code, weinhardt2026/utils/circular_response.py, scored on the paddle's location;
`location_log_likelihood`): after the beam of trial t the paddle moves with probability

    P(move) = (1 - lapse) * [Phi(d / sigma_resp) - 1/2] / [Phi(180 / sigma_resp) - 1/2],   d = |beam_t - paddle_t|

(a normal CDF truncated to [0, 180] degrees of the observed prediction error). If it moves, the next paddle is von
Mises around the model's target (concentration kappa_move); if not, von Mises around the current paddle with a 1-degree
circular s.d. (KAPPA_STAY):

    p(s_t+1) = P(move) vM(s_t+1; target_t, kappa_move) + (1 - P(move)) vM(s_t+1; s_t, KAPPA_STAY)

Every model of this study (benchmark, GRU, SPICE) outputs per trial [sin(target), cos(target), P(move), kappa_move].

SPICE model. Variables (angles in degrees; wrap maps a difference to [-180, 180)):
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

import torch

from spice import BaseModel, SpiceConfig
from weinhardt2026.studies.foucault2026.data_foucault2026 import ADDITIONAL_INPUTS, NARROW, WIDE
from weinhardt2026.utils.circular_response import (
    KAPPA_MOVE_BOUNDS, KAPPA_MOVE_INITIAL, degrees_to_sincos, sincos_to_degrees, wrap_degrees,
)


BINARY_SIGNALS = ('caught',)    # 0/1 inputs: their squares are left out of the equations
N_OUTPUTS = 4                   # per trial: [sin(target), cos(target), P(move), kappa_move]
ANGLE_SCALE = 180.              # largest error or distance on the circle (degrees): scales them to [0, 1]

# kappa_move: its bounds on the log scale, and the raw value at which it equals the paper's initial value
_LOG_KAPPA_LOW, _LOG_KAPPA_HIGH = (math.log(kappa) for kappa in KAPPA_MOVE_BOUNDS)
_KAPPA_FRACTION = (math.log(KAPPA_MOVE_INITIAL) - _LOG_KAPPA_LOW) / (_LOG_KAPPA_HIGH - _LOG_KAPPA_LOW)
_KAPPA_OFFSET = math.log(_KAPPA_FRACTION / (1 - _KAPPA_FRACTION))


def belief_update(belief: torch.Tensor, learning_rate: torch.Tensor, outcome: torch.Tensor) -> torch.Tensor:
    """Hard-coded delta rule on the circle.

    Args:
        belief (torch.Tensor, float, any): Current belief (degrees).
        learning_rate (torch.Tensor, float, as `belief`): Learning rate.
        outcome (torch.Tensor, float, as `belief`): Beam position (degrees).

    Returns:
        belief (torch.Tensor, float, as `belief`): Updated belief in degrees, [0, 360).
    """
    return (belief + learning_rate * wrap_degrees(outcome - belief)) % 360.


def kappa_move(raw: torch.Tensor) -> torch.Tensor:
    """Map a raw value to kappa_move within the benchmark's bounds (log scale); 0 gives the paper's initial value (8
    degrees s.d.).

    Args:
        raw (torch.Tensor, float, any): Unbounded value.

    Returns:
        kappa (torch.Tensor, float, as `raw`): Concentration of the moves.
    """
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


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants)

        # reset every trial: no own state in the library
        self.setup_module(key_module='move_probability', include_state=False)

        self.mask_redundant_terms(BINARY_SIGNALS)

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F) or (E, B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (1, E, B, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, 4)): Sine and cosine of the target, P(move), concentration of the
                moves.
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """

        spice_signals = self.init_forward_pass(inputs, prev_state)
        # four outputs per trial instead of the two action columns
        spice_signals.logits = spice_signals.logits.new_zeros(spice_signals.logits.shape[:-1] + (N_OUTPUTS,))

        paddle = sincos_to_degrees(spice_signals.actions)[..., None]                    # s_t, (T, W, E, B, 1)
        beam = sincos_to_degrees(spice_signals.feedback)[..., None]                     # x_t
        width = NARROW + (WIDE - NARROW) * spice_signals.additional_inputs['wide']                     # degrees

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
