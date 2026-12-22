"""dezfouli2019 (two-armed bandit): the SPICE model.

Per option: a reward memory for the last outcome (value_wm_reward), a learned reward value and a choice value. The logit
of an option is their sum.
"""

import torch

from spice import BaseModel, SpiceConfig


BINARY_SIGNALS = ('reward[t]', 'choice[t]')     # 0/1 inputs: their squares are left out of the equations


CONFIG = SpiceConfig(
    discovered_modules={
        'value_wm_reward_chosen': [
            'reward[t]',
        ],
        'value_wm_reward_not_chosen': [],
        'value_reward_chosen': [
            'reward[t]',
        ],
        'value_reward_not_chosen': [],
        'value_choice': [
            'choice[t]',
        ],
    },
    memory_state={
        'value_wm_reward': 0,
        'value_reward': 0,
        'value_choice': 0,
    },
)


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants)

        self.setup_module(key_module='value_wm_reward_chosen', include_state=False)

        # no bias in the value modules (no RNN feature bias, no SINDy constant; 2026-12-15): on action-masked states
        # their constants mimic a choice kernel next to the choice module; the working-memory modules keep their bias
        for module in ('value_reward_chosen', 'value_reward_not_chosen', 'value_choice'):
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

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        for trial in spice_signals.trials:

            # --- WORKING MEMORY UPDATES ---
            self.call_module(
                key_module='value_wm_reward_chosen',
                key_state='value_wm_reward',
                action_mask=spice_signals.actions[trial],
                inputs=(
                    spice_signals.feedback[trial],
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='value_wm_reward_not_chosen',
                key_state='value_wm_reward',
                action_mask=1 - spice_signals.actions[trial],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- REWARD VALUE UPDATES ---
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=spice_signals.actions[trial],
                inputs=(
                    spice_signals.feedback[trial],
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1 - spice_signals.actions[trial],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- CHOICE VALUE UPDATES ---
            self.call_module(
                key_module='value_choice',
                key_state='value_choice',
                inputs=spice_signals.actions[trial],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- LOGITS ---
            spice_signals.logits[trial] = (
                self.state['value_reward']
                + self.state['value_wm_reward']
                + self.state['value_choice']
            )

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()
