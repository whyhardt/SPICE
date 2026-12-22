"""weber2024 at frame resolution (laser-shield task): the SPICE model.

Task (Weber et al.): a laser beam lands on a circle around a hidden mean, which jumps at change points; the
participant holds a shield (20 degrees wide) in continuous time and catches a beam if it is within 10 degrees of the
shield's center when the beam appears. Blocks cross volatility (change-point rate per beam: 1/30 or 1/11) and
stochasticity (beam s.d.: 10 or 20 degrees). The shield moves exactly 1 degree per frame (20 frames per second) while a
key is held, so every frame is a choice among three moves: -1 degree, stay, +1 degree.

Data (data_weber2024.py): one trial (outer step T) per beam, its frames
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
categorical log likelihood of the next frame's move (config_weber2024.py); padded frames and frames without
target are not scored. Per beam: the sum over the beam's frames.

SPICE model (one trial per beam; the beam-level modules update on the beam's onset frame only, action_mask = onset;
the frame-level module on every valid frame, action_mask = mask_valid_steps). Items are the three moves
[-1, stay, +1]; the beam-level states use only the first item. Variables as above, and mu_t the model's belief about
the hidden mean (set to the shield at a block's first onset: blocks start at a catch), delta_t = wrap(x_t - mu_t) its
prediction error. Modules:
    1. learning_rate (discovered, per beam, state carried across beams): inputs |delta_t|, caught_t, volatility,
       stochasticity; alpha_t = sigmoid(state).
    2. belief_update (hard-coded delta rule on the circle, per beam): mu_t+1 = mu_t + alpha_t wrap(x_t - mu_t); the
       aim of every frame of the beam.
    3. move (discovered, per frame, items -1 and +1, state carried across frames and beams): inputs
       distance = a wrap(mu_t+1 - s_f) / 180 (the distance to the aim seen from the item's move a: > 0 if the move
       approaches the aim), move_continue (the shield is moving in the item's direction, m_f = a), move_other (it is
       moving in the opposite direction, m_f = -a) and move_duration (the frames the shield has been moving in the
       item's direction without a break, / MOVE_DURATION_SCALE frames, at most 1; 0 unless m_f = a). Not in the
       library: move_continue*move_other and move_duration*move_other (always 0), move_duration*move_continue (equals
       move_duration).
The states of the items -1 and +1 are the logits of these moves; stay is anchored at logit 0 (softmax in the loss).
The move count ('move_steps', steps per item) is bookkeeping of the observed key states, not a module: +1 per step the
shield keeps moving in the item's direction, 0 otherwise (`count_move_steps`).
"""

import torch

from spice import BaseModel, SpiceConfig
from spice.resources.spice_utils import SpiceSignals
from weinhardt2026.studies.weber2024.data_weber2024 import ADDITIONAL_INPUTS, FRAMES_PER_BIN
from weinhardt2026.utils.circular_response import wrap_degrees


ANGLE_SCALE = 180.                  # largest error or distance on the circle (degrees): scales them to [0, 1]
MOVE_DURATION_SCALE = 20.           # frames (1 s): longer moves count as 1; presses last at least ~8 frames, then stop at a constant rate
DIRECTIONS = (-1., 0., 1.)          # items: the moves [-1 degree, stay, +1 degree]
FIRST_ITEM = (True, False, False)   # the beam-level states (learning rate, belief) live in the first item
MOVE_ITEMS = (True, False, True)    # the move module updates -1 and +1; stay stays at logit 0
BINARY_SIGNALS = ('caught', 'volatility', 'stochasticity', 'move_continue', 'move_other')       # 0/1: no squares in the equations
EXCLUSIVE_GROUPS = (('move_continue', 'move_other'), ('move_duration', 'move_other'))           # product always 0: left out
DUPLICATE_TERMS = ('move_duration*move_continue',)      # equals move_duration (0 unless move_continue is 1): left out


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


def move_duration(move_steps: torch.Tensor) -> torch.Tensor:
    """Scale the time that the shield has been moving.

    Args:
        move_steps (torch.Tensor, float, any): Steps in the current direction.

    Returns:
        duration (torch.Tensor, float, as `move_steps`): Frames divided by MOVE_DURATION_SCALE, at most 1.
    """
    return (move_steps * FRAMES_PER_BIN / MOVE_DURATION_SCALE).clamp(max=1.)


def count_move_steps(previous: torch.Tensor, actions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Count the steps that the shield has been moving in each item's direction without a break: +1 while the step's
    move is the item's, 0 otherwise. Padded steps keep the count.

    Args:
        previous (torch.Tensor, float, (1, E, B, I)): Count before the trial.
        actions (torch.Tensor, float, (W, E, B, I)): One-hot moves of the trial's steps.
        valid (torch.Tensor, bool, (W, E, B, 1)): The step holds data.

    Returns:
        counts (torch.Tensor, float, (W, E, B, I)): Count at every step.
    """
    counts, count = [], previous[0]
    for step in range(actions.shape[0]):
        count = torch.where(valid[step], (count + 1.) * actions[step], count)
        counts.append(count)
    return torch.stack(counts)


CONFIG = SpiceConfig(
    discovered_modules={
        'learning_rate': ('|prediction_error|', 'caught', 'volatility', 'stochasticity'),
        'move': ('distance', 'move_continue', 'move_other', 'move_duration'),
    },
    fixed_modules={
        'belief_update': (belief_update, ('belief', 'learning_rate', 'outcome')),
    },
    memory_state={
        'learning_rate_value': 0,   # alpha = sigmoid(value), initially 0.5
        'belief': 0,                # degrees; set to the block's first shield on its first onset
        'started': 0,               # 0 before a block's first onset, then 1
        'move_value': 0,            # logits of the moves; stay (item 1) stays 0
        'move_steps': 0,            # steps the shield has been moving in each item's direction (count_move_steps)
    },
    additional_inputs=ADDITIONAL_INPUTS,
)


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        """Create the participant embedding and remove redundant terms.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants)

        self.mask_redundant_terms(BINARY_SIGNALS, EXCLUSIVE_GROUPS, DUPLICATE_TERMS)

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, W, F) or (E, B, T, W, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (W, E, B, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, W, 3)): Logits of the moves [-1, stay, +1].
            state (dict[str, torch.Tensor], float, (W, E, B, I) per state): Memory states after the last trial.
        """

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

    def beam(self, trial: torch.Tensor, spice_signals: SpiceSignals, items: dict, embeddings: dict) -> torch.Tensor:
        """Run one beam (trial) with its frames; updates the memory states.

        Args:
            trial (torch.Tensor, int, scalar): Trial.
            spice_signals (SpiceSignals): Signals of ``init_forward_pass``.
            items (dict, (3,) per entry): Direction of each move ('directions') and masks of the items ('first_item',
                'move_items').
            embeddings (dict): Participant index and embedding, for ``call_module``.

        Returns:
            logits (torch.Tensor, float, (W, E, B, 3)): Logits of the moves at every frame.
        """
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

        # 3. moves on every frame: the distance to the aim seen from each move, continuing or reversing the key, and
        # how long the shield has been moving in the move's direction
        move_steps = count_move_steps(self.state['move_steps'][-1:], actions[trial], valid)
        self.state['move_steps'] = move_steps
        self.call_module(
            key_module='move',
            key_state='move_value',
            action_mask=valid & move_items,
            inputs=(
                directions * distance / ANGLE_SCALE,
                actions[trial],
                actions[trial].flip(-1),
                move_duration(move_steps)),
            **embeddings,
        )
        return self.state['move_value']
