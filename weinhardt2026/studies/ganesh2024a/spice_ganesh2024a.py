"""ganesh2024a (perceptual bandit): the SPICE model."""

import torch

from spice import BaseModel, SpiceConfig


BINARY_SIGNALS = ('reward[t]', 'choice[t]')     # 0/1 inputs: their squares are left out of the equations
UNBIASED_MODULES = ('value_reward_chosen', 'value_reward_not_chosen', 'value_choice')      # without a constant (SpiceModel)


CONFIG = SpiceConfig(
    discovered_modules={
        'perception_certainty': ['contr_diff[t]'],
        'value_reward_chosen': ['reward[t]', 'uncertainty[t]'],
        'value_reward_not_chosen': ['uncertainty[t]'],
        'value_choice': ['choice[t]', 'uncertainty[t]', 'uncertainty_next[t+1]'],
    },
    memory_state={
        'value_reward': 0,
        'value_choice': 0,
    },
    additional_inputs=('contrast_difference', 'contrast_difference_next'),
)


class SpiceModel(BaseModel):
    """Perception certainty, reward values (chosen / not chosen) and a choice value in item space (low, high).

    The value modules get the uncertainty 1 - certainty (certainty has median 0.999: as an input it acted as a second
    bias); the item-to-action mixing at decision time uses the certainty. The value modules have no bias (no RNN
    feature bias, no SINDy constant; 2026-12-15): constants of modules adding into one logit are only identified as a
    sum, and a reward-agnostic shift of the chosen item is left to the choice module (choice[t]). The perception keeps
    its bias.
    """

    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants)

        # the certainty is the sigmoid of this output (input: |contrast difference|)
        self.setup_module(key_module='perception_certainty', include_state=False)
        for module in UNBIASED_MODULES:
            self.setup_module(key_module=module, include_bias=False)

        self.mask_redundant_terms(BINARY_SIGNALS)

    def forward(self, inputs: torch.Tensor,
                state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F) or (E, B, T, 1, F)): Input features, xs of a SpiceDataset.
            state (dict[str, torch.Tensor] | None, (1, E, B, I) per state): Memory states to start from. None: initial
                states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, A)): Logits of the next choice.
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """
        spice_signals = self.init_forward_pass(inputs, state)

        # feature extraction
        cd_current = spice_signals.additional_inputs['contrast_difference'].squeeze(-1)  # (T, W, E, B)
        cd_next = spice_signals.additional_inputs['contrast_difference_next']            # (T, W, E, B, 1)
        # repeated to n_actions for module inputs (T, W, E, B, n_actions)
        contr_diff_current = cd_current.unsqueeze(-1).repeat(1, 1, 1, 1, self.n_actions)
        contr_diff_next = cd_next.repeat(1, 1, 1, 1, self.n_actions)

        # Map actions: position space (left=0, right=1) → item space (low=0, high=1)
        # cd <= 0: left=low, right=high;  cd > 0: left=high, right=low
        chose = spice_signals.actions.argmax(dim=-1)  # (T, W, E, B)
        action_contrast = torch.zeros_like(spice_signals.actions)
        # chose_low: chose left when left=low (cd<=0), OR chose right when right=low (cd>0)
        action_contrast[..., 0] = (((cd_current <= 0) & (chose == 0)) | ((cd_current > 0) & (chose == 1))).float()
        # chose_high: chose right when right=high (cd<=0), OR chose left when left=high (cd>0)
        action_contrast[..., 1] = (((cd_current <= 0) & (chose == 1)) | ((cd_current > 0) & (chose == 0))).float()

        # Scalar reward per trial (sum over one-hot reward vector)
        reward_scalar = spice_signals.feedback.sum(dim=-1, keepdim=True).expand_as(spice_signals.actions)

        participant_embeddings = self.participant_embedding(spice_signals.participant_ids)

        for trial in spice_signals.trials:

            # --- PERCEPTION: certainty about the current trial's item assignment ---
            certainty_current = torch.nn.functional.sigmoid(self.call_module(
                key_module='perception_certainty',
                inputs=contr_diff_current[trial].abs(),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embeddings,
            ))

            # Item-space hard masks use the deterministic contrast mapping; certainty is an
            # input so updates can be attenuated when that assignment is unreliable.

            # --- REWARD VALUE UPDATES ---
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=action_contrast[trial],
                inputs=(
                    reward_scalar[trial],
                    1 - certainty_current,
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embeddings,
            )

            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1 - action_contrast[trial],
                inputs=(1 - certainty_current,),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embeddings,
            )

            # --- PERCEPTION: certainty about the next trial's item assignment ---
            certainty_next = torch.nn.functional.sigmoid(self.call_module(
                key_module='perception_certainty',
                inputs=contr_diff_next[trial].abs(),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embeddings,
            ))

            # --- CHOICE VALUE UPDATES ---
            self.call_module(
                key_module='value_choice',
                key_state='value_choice',
                inputs=(
                    action_contrast[trial],
                    1 - certainty_current,
                    1 - certainty_next,
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embeddings,
            )

            # --- LOGITS ---
            logits_item_space = (
                self.state['value_reward']
                + self.state['value_choice']
            )

            # p(assignment correct) from contrast-difference-based certainty; range=(0.5, 1.0)
            certainty_next = certainty_next / 2 + 0.5
            mixed_logits_item_space = logits_item_space * certainty_next + logits_item_space.flip(-1) * (1 - certainty_next)

            # map mixed logits from item space (low, high) into action space (left, right)
            spice_signals.logits[trial] = torch.where(cd_next[trial] < 0, mixed_logits_item_space, mixed_logits_item_space.flip(-1))

        spice_signals = self.post_forward_pass(spice_signals)

        return spice_signals.logits, self.get_state()
