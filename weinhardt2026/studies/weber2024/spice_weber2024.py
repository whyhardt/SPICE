"""weber2024 at frame resolution (laser-shield task): data conventions, the per-frame likelihood and the SPICE model.

Task (Weber et al.): a laser beam lands on a circle around a hidden mean, which jumps at change points; the
participant holds a shield (20 degrees wide) in continuous time and catches a beam if it is within 10 degrees of the
shield's center when the beam appears. Blocks cross volatility (change-point rate per beam: 1/30 or 1/11) and
stochasticity (beam s.d.: 10 or 20 degrees). The shield moves exactly 1 degree per frame (20 frames per second) while a
key is held, so every frame is a choice among three moves: -1 degree, stay, +1 degree.

Data (data_raw/data_processing.py, data/weber2024.csv): one trial (outer step T) per beam, its frames
on the within-trial axis W (padded to the longest beam, cut at MAX_FRAMES = 60). The action of a frame is the move that brought the shield
there (the key state), its target the next frame's move (`prepare_dataset`), so the prediction of the move from frame
f to f+1 sees everything up to frame f. The model runs at FRAMES_PER_BIN = 2 frames per step (100 ms, `bin_frames`):
every second frame of a beam, with the net move since the previous step as its action; "frame" below means step. The last frame of a block's last scored beam has no target.

Variables (angles in degrees; wrap maps a difference to [-180, 180)):
    s_f         shield position at frame f (additional input 'shield'); x_t the beam (additional input 'laser')
    m_f         the move into frame f (the action): -1, 0 (stay), +1
    frame       frames since the beam's onset (0 = onset frame)
    caught_t    the beam fell on the shield at its onset (additional input 'laser_caught')

Likelihood: every model outputs log probabilities of the three moves per frame [-1, stay, +1], scored by the
categorical log likelihood of the next frame's move (`log_likelihood`, `frame_nll`); padded frames and frames without
target are not scored. Per beam: the sum over the beam's frames.

SPICE model (one trial per beam; the beam-level modules update on the beam's onset frame only, action_mask = onset;
the frame-level modules on every valid frame, action_mask = mask_valid_steps). Items are the three moves
[-1, stay, +1]; the beam-level states use only the first item. Variables as above, and mu_t the model's belief about
the hidden mean (set to the shield at a block's first onset: blocks start at a catch), delta_t = wrap(x_t - mu_t) its
prediction error. Modules:
    1. learning_rate (discovered, per beam, state carried across beams): inputs |delta_t|, caught_t, volatility,
       stochasticity; alpha_t = sigmoid(state).
    2. belief_update (hard-coded delta rule on the circle, per beam): mu_t+1 = mu_t + alpha_t wrap(x_t - mu_t); the
       aim of every frame of the beam.
    3. move_distance (discovered, per frame, items -1 and +1, state carried across frames and beams): input
       distance = a wrap(mu_t+1 - s_f) / 180 (the distance to the aim seen from the item's move a: > 0 if the move
       approaches the aim).
    4. move_choice (discovered, per frame, items -1 and +1, state carried across frames and beams): the current key
       only: move_continue (the shield is moving in the item's direction, m_f = a), move_other (it is moving in the
       opposite direction, m_f = -a) and move_duration (the frames the shield has been moving in the item's direction
       without a break, / MOVE_DURATION_SCALE frames, at most 1; 0 unless m_f = a). Not in the library:
       move_continue*move_other and move_duration*move_other (always 0), move_duration*move_continue (equals
       move_duration).
The logits of the items -1 and +1 are the sums of the two move states (value + perseveration, as in the bandit models);
stay is anchored at logit 0 (softmax in the loss).
The move count ('move_steps', steps per item) is bookkeeping of the observed key states, not a module: +1 per step the
shield keeps moving in the item's direction, 0 otherwise (`count_move_steps`).
"""

import pandas as pd
import torch

from spice import BaseModel, SpiceConfig, SpiceDataset
from weinhardt2026.utils.circular_response import wrap_degrees


N_ACTIONS = 3               # moves: -1 degree, stay, +1 degree
STAY = 1

ADDITIONAL_INPUTS = (
    'shield',                   # shield position at the frame (degrees)
    'laser',                    # the current beam's position (degrees)
    'frame',                    # frames since the beam's onset
    'laser_caught',             # the beam fell on the shield at its onset
    'volatility',               # 1: change-point rate 1/11 per beam, 0: 1/30
    'stochasticity',            # 1: beam s.d. 20 degrees, 0: 10
    'trueMean',                 # generative mean (hidden from participants): diagnostics only
    'ideal_location',           # the normative change-point learner's ideal shield after the beam: benchmark only
)
AI_START = N_ACTIONS        # no reward columns: the beam is an additional input
AI = {name: AI_START + index for index, name in enumerate(ADDITIONAL_INPUTS)}

# Beams are cut at 60 frames (3 s; 99th percentile 58, longest 90): bounds the within-trial loop that torch.compile
# unrolls (W = 90 took > 13 min to compile); the cut frames are mostly a held key or a resting shield
MAX_FRAMES = 60
# Time resolution of the model (2026-12-11): one step per FRAMES_PER_BIN frames (100 ms) halves the within-trial loop
# (W = 30); a key press changes within 1.3 % of the bins (8.8 % of the bins with a move), dated to 100 ms then
FRAMES_PER_BIN = 2
FRAMES_PER_SECOND = 20

DATA_KWARGS = dict(
    df_participant_id='participant', df_experiment_id='experiment', df_block='block',
    df_choice='move', df_feedback=None, df_trial='step', df_time='frame',
    additional_inputs=list(ADDITIONAL_INPUTS),
)


# -------------------------------------------------------------------------------------------
# LIKELIHOOD
# -------------------------------------------------------------------------------------------

def log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-frame log likelihood of the next move; NaN where the target is missing.

    Args:
        prediction: (..., 3) logits (log probabilities) of the moves [-1, stay, +1]
        target: (..., 3) one-hot next move (NaN: no target)
    """
    log_probability = torch.log_softmax(prediction, dim=-1)
    return (log_probability * target.nan_to_num(0.)).sum(dim=-1).masked_fill(torch.isnan(target).any(dim=-1), float('nan'))


def frame_nll(prediction: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
    """Mean negative log likelihood per scored frame (frames without target are dropped)."""
    scored = ~torch.isnan(target).any(dim=-1)
    return -(torch.log_softmax(prediction[scored], dim=-1) * target[scored]).sum(dim=-1).mean()


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def next_step_targets(xs: torch.Tensor, n_actions: int) -> torch.Tensor:
    """The action of the next valid (trial, within-trial step) of every session as the target of each step.

    xs: (B, T, W, F) with NaN padding; returns ys (B, T, W, n_actions), NaN where there is no next step.
    """
    B, T, W, _ = xs.shape
    actions = xs[..., :n_actions].reshape(B, T * W, n_actions)
    valid = ~torch.isnan(actions).any(dim=-1)
    order = torch.argsort((~valid).int(), dim=1, stable=True)                  # valid steps first, in time order
    compact = actions.gather(1, order.unsqueeze(-1).expand(-1, -1, n_actions))
    following = torch.cat((compact[:, 1:], torch.full_like(compact[:, :1], float('nan'))), dim=1)
    ys = torch.full_like(actions, float('nan'))
    ys.scatter_(1, order.unsqueeze(-1).expand(-1, -1, n_actions), following)
    ys[~valid] = float('nan')
    return ys.reshape(B, T, W, n_actions)


def bin_frames(xs: torch.Tensor, frames_per_bin: int) -> torch.Tensor:
    """Every frames_per_bin-th frame of each beam (frames 0, k, 2k, ... since the onset), with the net move since the
    session's previous kept frame as its action: the sign of the summed moves (-1, stay, +1), so a short press within
    a bin still counts as a move. A beam's last frames up to the next onset fall into the onset's bin.

    xs: (B, T, W, F) frames with NaN padding; returns (B, T, ceil(W / frames_per_bin), F).
    """
    if frames_per_bin == 1:
        return xs
    B, T, W, F = xs.shape
    actions = xs[..., :N_ACTIONS].reshape(B, T * W, N_ACTIONS)
    valid = ~torch.isnan(actions).any(dim=-1)
    order = torch.argsort((~valid).int(), dim=1, stable=True)                  # valid frames first, in time order
    moves = (actions.nan_to_num(0.).argmax(dim=-1) - STAY).float() * valid     # -1, 0, +1; 0 on padding
    moves_compact = moves.gather(1, order)
    kept = (torch.arange(W).expand(B, T, W) % frames_per_bin == 0).reshape(B, T * W) & valid
    kept_compact = kept.gather(1, order)

    # net move of each kept frame: cumulative moves at the frame minus those at the previous kept frame
    cumulative = moves_compact.cumsum(dim=1)
    position = torch.arange(T * W).expand(B, -1)
    last_kept = torch.where(kept_compact, position, -1).cummax(dim=1).values
    previous_kept = torch.cat((torch.full_like(last_kept[:, :1], -1), last_kept[:, :-1]), dim=1)
    net = cumulative - torch.where(previous_kept >= 0, cumulative.gather(1, previous_kept.clamp(min=0)), 0.)
    net_actions = torch.nn.functional.one_hot(net.sign().long() + STAY, N_ACTIONS).float()

    binned = xs.clone().reshape(B, T * W, F)
    binned_actions = binned[..., :N_ACTIONS].clone()
    binned_actions.scatter_(1, order.unsqueeze(-1).expand(-1, -1, N_ACTIONS), net_actions)
    binned[..., :N_ACTIONS] = torch.where(valid.unsqueeze(-1), binned_actions, binned[..., :N_ACTIONS])
    return binned.reshape(B, T, W, F)[:, :, ::frames_per_bin].contiguous()


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Beams cut at MAX_FRAMES frames and binned to FRAMES_PER_BIN frames per step (`bin_frames`); targets: the next
    step's move (csv_to_dataset's within-trial targets are the next trial's first action)."""
    xs = bin_frames(dataset.xs[:, :, :MAX_FRAMES], FRAMES_PER_BIN)
    return SpiceDataset(xs, next_step_targets(xs, N_ACTIONS), n_reward_features=0)


# -------------------------------------------------------------------------------------------
# SPICE MODEL
# -------------------------------------------------------------------------------------------

# Prediction errors and distances on the circle are at most 180 degrees: divided by this they lie in [0, 1]
ANGLE_SCALE = 180.

# Move durations are counted in frames up to this (1 s): participants rarely stop a press before ~8 frames, then stop
# at a roughly constant rate (~15 % per step); divided by this and capped, the input lies in [0, 1]
MOVE_DURATION_SCALE = 20.

# Binary indicator control signals (x^2 = x)
BINARY_SIGNALS = {'caught', 'volatility', 'stochasticity', 'move_continue', 'move_other'}

# Mutually exclusive signals (their product is always 0)
EXCLUSIVE_SIGNALS = {('move_continue', 'move_other'), ('move_duration', 'move_other')}

# Products equal to one of their factors (move_duration is 0 unless move_continue is 1)
REDUNDANT_PRODUCTS = {('move_duration', 'move_continue')}

# Items: the moves [-1, stay, +1]
DIRECTIONS = (-1., 0., 1.)
FIRST_ITEM = (True, False, False)       # beam-level states (learning rate, belief) live in the first item
MOVE_ITEMS = (True, False, True)        # the move modules update -1 and +1; stay stays at logit 0


def belief_update(belief, learning_rate, outcome):
    """Hard-coded delta rule on the circle (degrees, wrapped to [0, 360))."""
    return (belief + learning_rate * wrap_degrees(outcome - belief)) % 360.


def move_duration(move_steps: torch.Tensor) -> torch.Tensor:
    """Steps the shield has been moving in a direction -> frames / MOVE_DURATION_SCALE, capped at 1."""
    return (move_steps * FRAMES_PER_BIN / MOVE_DURATION_SCALE).clamp(max=1.)


def count_move_steps(previous: torch.Tensor, actions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Steps the shield has been moving in each item's direction without a break, per step of a trial: +1 while the
    step's move is the item's, 0 otherwise; padded steps keep the count.

    Args:
        previous: (1, E, B, I) count before the trial
        actions: (W, E, B, I) one-hot moves of the trial's steps
        valid: (W, E, B, 1) the step holds data
    Returns:
        (W, E, B, I)
    """
    counts, count = [], previous[0]
    for step in range(actions.shape[0]):
        count = torch.where(valid[step], (count + 1.) * actions[step], count)
        counts.append(count)
    return torch.stack(counts)


CONFIG = SpiceConfig(
    discovered_modules={
        'learning_rate': ('|prediction_error|', 'caught', 'volatility', 'stochasticity'),
        'move_distance': ('distance',),
        'move_choice': ('move_continue', 'move_other', 'move_duration'),
    },
    fixed_modules={
        'belief_update': (belief_update, ('belief', 'learning_rate', 'outcome')),
    },
    memory_state={
        'learning_rate_value': 0,   # alpha = sigmoid(value), initially 0.5
        'belief': 0,                # degrees; set to the block's first shield on its first onset
        'started': 0,               # 0 before a block's first onset, then 1
        'move_distance_value': 0,   # move logits from the distance to the aim; stay (item 1) stays 0
        'move_choice_value': 0,     # move logits from the current key; stay (item 1) stays 0
        'move_steps': 0,            # steps the shield has been moving in each item's direction (count_move_steps)
    },
    additional_inputs=ADDITIONAL_INPUTS,
)


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size)

        self.preprocess_coefficients()

    def preprocess_coefficients(self):
        """Zero out squared binary indicators (x^2 = x duplicates the linear term), products of mutually exclusive
        signals (always 0) and products equal to one of their factors (REDUNDANT_PRODUCTS)."""
        candidate_terms = self.get_candidate_terms()
        for module in self.get_modules():
            binary_signals = [s for s in self.spice_config.discovered_modules[module] if s in BINARY_SIGNALS]
            for index_term, term in enumerate(candidate_terms[module]):
                factors = term.split('*')
                squared = any(signal + '^2' in factors for signal in binary_signals)
                exclusive = any(first in factors and second in factors for first, second in EXCLUSIVE_SIGNALS)
                redundant = any(sorted(factors) == sorted(pair) for pair in REDUNDANT_PRODUCTS)
                if squared or exclusive or redundant:
                    self.sindy_coefficients_presence[module][..., index_term] = 0
                    self.sindy_coefficients_prior_mask[module][..., index_term] = 0

    def forward(self, inputs, prev_state=None):

        spice_signals = self.init_forward_pass(inputs, prev_state)
        T, W = spice_signals.actions.shape[:2]
        spice_signals.logits = spice_signals.logits.new_zeros((T, W, *spice_signals.logits.shape[2:]))

        device = spice_signals.actions.device
        items = dict(
            directions=torch.tensor(DIRECTIONS, device=device),                         # a per item
            first_item=torch.tensor(FIRST_ITEM, device=device),
            move_items=torch.tensor(MOVE_ITEMS, device=device),
        )
        participant_embedding = self.participant_embedding(spice_signals.participant_ids)
        embeddings = dict(
            participant_index=spice_signals.participant_ids,
            participant_embedding=participant_embedding,
        )

        for trial in spice_signals.trials:
            spice_signals.logits[trial] = self.run_trial(self.beam, trial, spice_signals, items, embeddings)

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()

    def beam(self, trial: torch.Tensor, spice_signals, items: dict, embeddings: dict) -> torch.Tensor:
        """One beam (trial) and its frames: updates the state and returns the move logits of its frames (W, E, B, 3)."""
        signals = spice_signals.additional_inputs
        actions = spice_signals.actions                                                 # (T, W, E, B, 3) one-hot m_f
        directions, first_item, move_items = items['directions'], items['first_item'], items['move_items']

        valid = spice_signals.mask_valid_steps[trial]                               # (W, E, B, 1)
        onset = (signals['frame'][trial][:1] == 0) & valid[:1]                      # (1, E, B, 1)
        onset_first = onset & first_item                                            # (1, E, B, 3)
        laser = signals['laser'][trial][:1]                                         # x_t, (1, E, B, 1)
        shield = signals['shield'][trial]                                           # s_f, (W, E, B, 1)

        # a block's belief starts at the shield of its first onset (blocks start at a catch)
        first = onset & (self.state['started'][-1:] == 0)
        self.state['belief'] = torch.where(first, shield[:1], self.state['belief'][-1:]).expand_as(self.state['belief'])
        self.state['started'] = torch.where(first, 1., self.state['started'][-1:]).expand_as(self.state['started'])
        belief = self.state['belief'][-1:, ..., :1]

        # 1. learning rate from the surprise of the beam, the catch and the conditions (on the onset)
        prediction_error = wrap_degrees(laser - belief)                            # delta_t
        self.call_module(
            key_module='learning_rate',
            key_state='learning_rate_value',
            action_mask=onset_first,
            inputs=(prediction_error.abs() / ANGLE_SCALE, signals['laser_caught'][trial][:1],
                    signals['volatility'][trial][:1], signals['stochasticity'][trial][:1]),
            **embeddings,
        )
        learning_rate = torch.sigmoid(self.state['learning_rate_value'][-1:, ..., :1])

        # 2. hard-coded delta rule on the circle (on the onset); the belief is the aim of the beam's frames
        self.call_module(
            key_module='belief_update',
            key_state='belief',
            action_mask=onset_first,
            inputs=(belief, learning_rate, laser),
        )
        distance = wrap_degrees(self.state['belief'][-1:, ..., :1] - shield)       # (W, E, B, 1)

        # 3. moves on every frame from the distance to the aim seen from each move
        self.call_module(
            key_module='move_distance',
            key_state='move_distance_value',
            action_mask=valid & move_items,
            inputs=(directions * distance / ANGLE_SCALE,),
            **embeddings,
        )

        # 4. moves on every frame from the current key: continuing or reversing it, and how long the shield has been
        # moving in the move's direction
        move_steps = count_move_steps(self.state['move_steps'][-1:], actions[trial], valid)
        self.state['move_steps'] = move_steps
        self.call_module(
            key_module='move_choice',
            key_state='move_choice_value',
            action_mask=valid & move_items,
            inputs=(
                actions[trial],
                actions[trial].flip(-1),
                move_duration(move_steps)),
            **embeddings,
        )
        return self.state['move_distance_value'] + self.state['move_choice_value']


# Hooks read by weinhardt2026/run.py
NORMALIZE_REWARDS = False       # no reward columns
LOSS_FN = frame_nll
LOG_LIKELIHOOD_FN = log_likelihood
LOSS_FN_KWARGS = {}
ESTIMATOR_KWARGS = {'n_actions': N_ACTIONS, 'n_items': N_ACTIONS, 'n_experiments': 1, 'n_reward_features': 0}
