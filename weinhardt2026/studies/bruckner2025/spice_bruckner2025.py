"""bruckner2025 (helicopter task): the SPICE model, a modular version of the authors' reduced Bayesian model.

Variables (positions normalized by POSITION_SCALE = 300 pixels, data_bruckner2025.py):
    b_t         bucket position: the participant's prediction on trial t (the action)
    x_t         outcome: where the bag landed (the feedback)
    delta_t     prediction error x_t - b_t
    caught_t    the bucket caught the bag (additional input 'catch')
    visible_t   the helicopter was visible (catch trial; additional input 'v_t'); mu^H_t its position
    y_t         push: z_{t+1} - b_t, how far the task moved the bucket away from b_t before the next prediction
                (push condition only; 0 without push and on the first trial of a block)
    a_t         the participant's update b_{t+1} - b_t; a_hat_t the model's predicted update

Modules, in the order of a trial (the benchmark's components, RationalResourceModel in benchmarking_bruckner2025.py):
    1. learning_rate (discovered, state carried across trials): inputs |delta_t|, caught_t, visible_t;
       alpha_t = sigmoid(state). visible_t lets it learn how far to trust the outcome when the helicopter is seen.
    2. belief_update (hard-coded delta rule): belief_t = b_t + alpha_t (x_t - b_t).
    3. anchoring (discovered, reset every trial) on the push and the helicopter: inputs y_t,
       visible_t (mu^H_t - x_t) and visible_t (mu^H_t - b_t) (both 0 while the helicopter is hidden);
       a_hat_t = belief_t - b_t + ANCHOR_SCALE anchor_t.
    4. perseveration (discovered, reset every trial, no-push condition only): input |a_hat_t|;
       lambda_t = sigmoid(state), 0 in the push condition (as in the benchmark).

The helicopter as an anchor matches the benchmark: there, on visible trials the belief is mixed with the
helicopter, a_hat_t = (1 - w_t) alpha_t delta_t + w_t (mu^H_t - b_t), and the belief restarts from the participant's
own bucket b_t on every trial, so mixing the belief and adding an anchor to the update are the same. The shrinkage
(1 - w_t) of the outcome's update is open to both the learning rate (input visible_t) and the anchoring
(mu^H_t - x_t = (mu^H_t - b_t) - delta_t).
Response model (the benchmark's, per-participant constants): update s.d. epsilon_t = omikron_0 + omikron_1 |a_hat_t|.

Output per trial: [b_t + a_hat_t, epsilon_t, lambda_t], scored by the authors' update likelihood
(config_bruckner2025.update_log_likelihood): the bucket stays at b_t with probability lambda_t, else a_t ~ N(a_hat_t, epsilon_t^2).
"""

import torch

from spice import BaseModel, SpiceConfig
from weinhardt2026.studies.bruckner2025.data_bruckner2025 import ADDITIONAL_INPUTS, POSITION_SCALE


BINARY_SIGNALS = ('caught', 'visible')      # 0/1 inputs: their squares are left out of the equations
N_OUTPUTS = 3                               # per trial: [b_t + a_hat_t, epsilon_t, lambda_t]

# Input scales (screen units; scaled inputs are clipped at 1). They spread the inputs over [0, 1], so that no term is pruned
# only because its input is tiny: the pruning threshold is compared with the raw coefficients.
PE_SCALE = 0.5                      # |delta_t| and |mu^H_t - b_t|: mostly < 0.2, 99th percentile 0.56 and 0.69
ANCHOR_SCALE = 0.3                  # push (mean 0.1, 99th percentile 0.30) and the anchor's output: a coefficient is the benchmark's d
PERSEVERATION_SCALE = 0.1           # |a_hat_t| (30 pixels): perseveration falls to 0 within 15 pixels; keeps its logit bounded
HELICOPTER_OUTCOME_SCALE = 0.15     # |mu^H_t - x_t|: mean 0.05, 99th percentile 0.15


def belief_update(bucket: torch.Tensor, learning_rate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Hard-coded delta rule on the participant's own prediction (the benchmark's eqs. 4-5).

    Args:
        bucket (torch.Tensor, float, any): Current prediction (bucket position).
        learning_rate (torch.Tensor, float, as `bucket`): Learning rate.
        target (torch.Tensor, float, as `bucket`): Outcome.

    Returns:
        belief (torch.Tensor, float, as `bucket`): Updated belief.
    """
    return bucket + learning_rate * (target - bucket)


def motor_noise(raw: torch.Tensor) -> torch.Tensor:
    """Map a raw value to omikron_0 within the benchmark's bounds (0.1, 10) pixels.

    Args:
        raw (torch.Tensor, float, any): Unbounded value.

    Returns:
        noise (torch.Tensor, float, as `raw`): S.d., normalized by POSITION_SCALE.
    """
    return (0.1 + 9.9 * torch.sigmoid(raw)) / POSITION_SCALE


def learning_rate_noise(raw: torch.Tensor) -> torch.Tensor:
    """Map a raw value to omikron_1 within the benchmark's bounds (0.001, 1).

    Args:
        raw (torch.Tensor, float, any): Unbounded value.

    Returns:
        noise (torch.Tensor, float, as `raw`): S.d. per unit of |a_hat|.
    """
    return 0.001 + 0.999 * torch.sigmoid(raw)


CONFIG = SpiceConfig(
    discovered_modules={
        'learning_rate': ('|prediction_error|', 'caught', 'visible'),
        'anchoring': ('push', 'helicopter_outcome_distance', 'helicopter_bucket_distance'),
        'perseveration': ('|predicted_update|',),
    },
    fixed_modules={
        'belief_update': (belief_update, ('bucket', 'learning_rate', 'target')),
    },
    constants={
        'motor_noise': motor_noise,
        'learning_rate_noise': learning_rate_noise,
    },
    memory_state={
        'learning_rate_value': 0,   # alpha = sigmoid(value), initially 0.5
        'belief': 0.5,              # b_t + alpha (target - b_t), written every trial
        'anchor_value': 0,          # reset every trial
        'perseveration_value': 0,   # lambda = sigmoid(value); reset every trial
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
        self.setup_module(key_module='anchoring', include_state=False)
        self.setup_module(key_module='perseveration', include_state=False)

        self.mask_redundant_terms(BINARY_SIGNALS)

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F) or (E, B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (1, E, B, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, 3)): [b_t + a_hat_t, epsilon_t, lambda_t]: next bucket position
                and its s.d. (normalized), P(perseveration).
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """

        spice_signals = self.init_forward_pass(inputs, prev_state)
        # three outputs per trial instead of one per action
        spice_signals.logits = spice_signals.logits.new_zeros(spice_signals.logits.shape[:-1] + (N_OUTPUTS,))

        outcome = spice_signals.feedback                                 # x_t
        bucket = spice_signals.actions                                   # b_t
        additional = spice_signals.additional_inputs

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)
        embeddings = dict(
            participant_index=spice_signals.participant_ids,
            participant_embedding=participant_embedding,
        )

        # response model: per-participant constants
        motor_noise = self.call_module(key_module='motor_noise', participant_embedding=participant_embedding)
        learning_rate_noise = self.call_module(key_module='learning_rate_noise', participant_embedding=participant_embedding)

        for trial in spice_signals.trials:
            visible = additional['v_t'][trial]
            no_push = 1 - additional['push_condition'][trial]

            # 1. learning rate from the surprise of the outcome, the catch and the helicopter's visibility
            self.call_module(
                key_module='learning_rate',
                key_state='learning_rate_value',
                inputs=(
                    ((outcome[trial] - bucket[trial]).abs() / PE_SCALE).clamp(max=1.),
                    additional['catch'][trial],
                    visible,
                ),
                **embeddings,
            )
            learning_rate = torch.sigmoid(self.state['learning_rate_value'])

            # 2. hard-coded delta rule toward the outcome
            self.call_module(
                key_module='belief_update',
                key_state='belief',
                inputs=(bucket[trial], learning_rate, outcome[trial]),
            )

            # 3. anchoring on the push (none on the first trial of a block, as in the benchmark) and on the helicopter
            # where it is visible (mu_t is NaN while hidden)
            push = additional['z_next'][trial].clamp(0., 1.) - bucket[trial]
            if prev_state is None and trial == 0:
                push = torch.zeros_like(push)
            helicopter = additional['mu_t'][trial].nan_to_num(0.)
            self.state['anchor_value'] = torch.zeros_like(self.state['anchor_value'])
            self.call_module(
                key_module='anchoring',
                key_state='anchor_value',
                inputs=(
                    (push / ANCHOR_SCALE).clamp(-1., 1.),
                    (visible * (helicopter - outcome[trial]) / HELICOPTER_OUTCOME_SCALE).clamp(-1., 1.),
                    (visible * (helicopter - bucket[trial]) / PE_SCALE).clamp(-1., 1.),
                ),
                **embeddings,
            )
            predicted_update = self.state['belief'] - bucket[trial] + ANCHOR_SCALE * self.state['anchor_value']

            # 4. perseveration from the size of the predicted update; switched off in the push condition
            self.state['perseveration_value'] = torch.zeros_like(self.state['perseveration_value'])
            self.call_module(
                key_module='perseveration',
                key_state='perseveration_value',
                action_mask=no_push,
                inputs=((predicted_update.abs() / PERSEVERATION_SCALE).clamp(max=1.),),
                **embeddings,
            )
            perseveration = torch.sigmoid(self.state['perseveration_value']) * no_push

            epsilon = motor_noise + learning_rate_noise * predicted_update.abs()

            spice_signals.logits[trial] = torch.cat([bucket[trial] + predicted_update, epsilon, perseveration], dim=-1)

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()
