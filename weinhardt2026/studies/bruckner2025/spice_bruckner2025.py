"""bruckner2025 (helicopter task): the SPICE model, a modular version of the authors' reduced Bayesian model.

Variables (positions normalized by POSITION_SCALE = 300 pixels):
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
(`update_log_likelihood`): the bucket stays at b_t with probability lambda_t, else a_t ~ N(a_hat_t, epsilon_t^2).
"""

import math

import pandas as pd
import torch

from spice import SpiceConfig, BaseModel, SpiceDataset
from weinhardt2026.utils.mle import masked_nll


# Screen positions (bucket, outcome, helicopter) are given in pixels and
# normalized to [0, 1] by this scale before training.
POSITION_SCALE = 300.0

# Binary indicator control signals (x^2 = x)
BINARY_SIGNALS = {'caught', 'visible'}


# Probability floor of the authors' likelihood (al_task_agent_int_rbm.py: corrected_0_p)
MIN_PROB = 1e-10
# scipy's norm.pdf underflows to exactly 0 below this log density; the authors then substitute MIN_PROB
LOG_PDF_UNDERFLOW = -745.13


def update_log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-trial log likelihood of the update a_t = b_{t+1} - b_t under the authors' perseveration mixture
    (Bruckner et al. 2025, eqs. 16-20; al_task_agent_int_rbm.py of the original code), in pixels:

        p(a_t) = lambda_t * delta(a_t) + (1 - lambda_t) * N(a_t; a_hat_t, epsilon_t^2)

    with delta(a_t) = 1 - MIN_PROB if a_t = 0 (perseveration: the bucket stays exactly at b_t), MIN_PROB otherwise,
    and lambda_t clipped to [MIN_PROB, 1 - MIN_PROB].

    Args:
        prediction: (..., 3) [predicted next bucket position b_t + a_hat_t, update s.d. epsilon_t, P(perseveration)
            lambda_t]; positions and s.d. normalized by POSITION_SCALE
        target: (..., 2) [b_{t+1}, b_t], normalized (`with_update_targets`)
    """
    update = (target[..., 0] - target[..., 1]) * POSITION_SCALE
    predicted_update = (prediction[..., 0] - target[..., 1]) * POSITION_SCALE
    epsilon = prediction[..., 1] * POSITION_SCALE
    perseveration = prediction[..., 2].clamp(MIN_PROB, 1 - MIN_PROB)

    log_normal = -0.5 * ((update - predicted_update) / epsilon) ** 2 - torch.log(epsilon) - 0.5 * math.log(2 * math.pi)
    log_normal = torch.where(log_normal < LOG_PDF_UNDERFLOW, torch.full_like(log_normal, math.log(MIN_PROB)), log_normal)
    log_delta = torch.where(update == 0, math.log1p(-MIN_PROB), math.log(MIN_PROB))
    # logsumexp, not logaddexp: logaddexp's 2nd derivative can be NaN
    return torch.logsumexp(torch.stack([log_delta + torch.log(perseveration), torch.log1p(-perseveration) + log_normal]), dim=0)


update_mixture_nll = masked_nll(update_log_likelihood)


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the current bucket position into ys, which the update likelihood needs: ys = [b_{t+1}, b_t]."""
    ys = torch.cat([dataset.ys, dataset.xs[..., :1]], dim=-1)
    return SpiceDataset(dataset.xs, ys, n_reward_features=dataset.n_reward_features, continuous_action=True)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 'z_next', 'v_next', 'mu_next' and 'push_condition', normalize screen positions and mask unobserved
    helicopter positions."""
    # next trial's initial bucket position (within each block)
    df['z_next'] = df.groupby(['participant', 'experiment', 'block'])['z_t'].shift(-1)

    # normalize positions to [0, 1]
    for col in ['b_t', 'x_t', 'mu_t', 'z_next', 'sigma']:
        df[col] = df[col] / POSITION_SCALE

    # participants can only observe the helicopter position when v_t = 1
    df.loc[df['v_t'] != 1, 'mu_t'] = float('nan')

    # the upcoming trial's visibility and helicopter (seen before b_{t+1} is placed); mu_next NaN unless visible
    blocks = df.groupby(['participant', 'experiment', 'block'])
    df['v_next'] = blocks['v_t'].shift(-1)
    df['mu_next'] = blocks['mu_t'].shift(-1)

    # shifting-bucket (push) condition
    df['push_condition'] = (df['experiment'] == 'main_push').astype(float)

    return df


# |PE| is mostly < 0.2 in screen units (p99 ~ 0.56); dividing by this scale (and clipping
# at 1) spreads it over [0, 1] so squared/interaction terms are not pruned for being tiny.
PE_SCALE = 0.5

# The push |z_{t+1} - b_t| is ~0.1 on average in screen units (p99 ~ 0.30). Scaled by this and clipped to [-1, 1].
# The anchor enters the update multiplied by the same scale: anchors are a few pixels (~0.02 in screen units), so
# unscaled their coefficients would be too small to survive the pruning threshold, which is compared with the raw
# coefficients. With both scalings the push coefficient is the benchmark's d.
ANCHOR_SCALE = 0.3

# Perseveration falls from ~0.9 to ~0 within ~15 px of predicted update (|a_hat| ~0.05 in screen units): scaled by
# this (30 px -> 1, clipped beyond) the logit's slope stays moderate and the logit bounded, instead of running into
# the state clip where perseveration is ~0 anyway (which made it dominate the stage-2 trajectory loss).
PERSEVERATION_SCALE = 0.1

# On visible trials |mu^H_t - x_t| is ~0.05 on average (p99 ~ 0.15, max 0.21; the outcome's spread around the
# helicopter): scaled by this and clipped to [-1, 1]. |mu^H_t - b_t| is spread like |delta_t| (p99 ~ 0.69): PE_SCALE.
HELICOPTER_OUTCOME_SCALE = 0.15


def belief_update(bucket, learning_rate, target):
    """Hard-coded delta rule on the participant's own prediction (the benchmark's eqs. 4-5)."""
    return bucket + learning_rate * (target - bucket)


def motor_noise(raw):
    """omikron_0 within the benchmark's bounds (0.1, 10) pixels, normalized."""
    return (0.1 + 9.9 * torch.sigmoid(raw)) / POSITION_SCALE


def learning_rate_noise(raw):
    """omikron_1 within the benchmark's bounds (0.001, 1) (noise s.d. per unit of |a_hat|)."""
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
    # the order of the first seven is used by the benchmark (benchmarking_bruckner2025._AI_*)
    additional_inputs=(
        'z_next',
        'catch',
        'v_t',
        'sigma',
        'r_t',
        'mu_t',
        'c_t',
        'v_next',
        'mu_next',
        'push_condition',
    ),
)


# Hooks read by weinhardt2026/run.py
NORMALIZE_REWARDS = False       # outcomes are positions, already scaled by prepare_dataframe
LOSS_FN = update_mixture_nll
LOG_LIKELIHOOD_FN = update_log_likelihood   # per-trial scoring in the paper analyses (utils/studies.py)
LOSS_FN_KWARGS = {}
# ys holds [b_{t+1}, b_t]: n_actions is not ys.shape[-1]; the push condition is a module input (an if-else in the
# forward pass), so both experiments share one coefficient set
ESTIMATOR_KWARGS = {'n_actions': 1, 'n_items': 1, 'n_experiments': 1}
N_OUTPUTS = 3                   # [b_t + a_hat_t, epsilon_t, lambda_t]


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size)

        # reset every trial: no own state in the library
        self.setup_module(key_module='anchoring', include_state=False)
        self.setup_module(key_module='perseveration', include_state=False)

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
