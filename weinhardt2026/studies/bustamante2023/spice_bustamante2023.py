"""bustamante2023 (patch foraging): the SPICE model.

The architecture of the bandit studies (dezfouli2019, eckstein2026, ganesh2024a). Only the harvest item carries a value; the
exit item stays at 0 as the reference point (as in the MVT). Harvesting takes the role of "chosen" and exiting the role of
"not chosen" for the harvest value. The leave threshold depends on the block's effort condition (travel task x effort
level), as the fixed per-condition MVT threshold in Bustamante et al. (2023, Eqs. 2-5): its SINDy terms b0 + b1*is_msit +
b2*is_high + b3*is_msit*is_high are the four condition thresholds, with b2 the extra cost of high-effort travel.
"""

import torch

from spice import BaseModel, SpiceConfig
from weinhardt2026.studies.bustamante2023.data_bustamante2023 import ADDITIONAL_INPUTS


BINARY_SIGNALS = ('choice[t]', 'is_msit', 'is_high')    # 0/1 inputs: their squares are left out of the equations


CONFIG = SpiceConfig(
    discovered_modules={
        'value_reward_chosen': ['reward[t]'],
        'value_reward_not_chosen': [],
        'value_choice': ['choice[t]'],
        'leave_threshold': ['is_msit', 'is_high'],
    },
    memory_state={
        'value_reward': 0,
        'value_choice': 0,
        'leave_threshold': 0,       # per-trial leave threshold (reset each trial)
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

        # leave_threshold: stateless (reset each trial), a function of the block's effort condition only
        self.setup_module(key_module='leave_threshold', include_state=False)

        # no bias in the value modules (no RNN feature bias, no SINDy constant; 2026-12-15): their constants were
        # only identified as a sum with the leave threshold's, which keeps its bias (the base leave rate)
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
            logits (torch.Tensor, float, (E, B, T, 1, 2)): Logits of harvest and exit.
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """
        spice_signals = self.init_forward_pass(inputs, state)

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        # only the harvest item (index 0) is updated; the exit item is kept at 0 as reference
        mask_harvest_value = torch.zeros_like(spice_signals.actions[0])
        mask_harvest_value[..., 0] = 1

        action_harvest = spice_signals.actions[..., 0].unsqueeze(-1).expand_as(spice_signals.actions)
        action_exit = spice_signals.actions[..., 1].unsqueeze(-1).expand_as(spice_signals.actions)
        rewards = spice_signals.feedback[..., 0].unsqueeze(-1).expand_as(spice_signals.actions)

        for trial in spice_signals.trials:

            harvested = action_harvest[trial] * mask_harvest_value
            exited = action_exit[trial] * mask_harvest_value

            # --- REWARD VALUE UPDATES (patch value) ---
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=harvested,
                inputs=(rewards[trial],),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=exited,
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- CHOICE VALUE UPDATES (continuation) ---
            self.call_module(
                key_module='value_choice',
                key_state='value_choice',
                action_mask=mask_harvest_value,
                inputs=harvested,
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- LEAVE THRESHOLD (effort condition of the block; harvest item only, reset each trial) ---
            self.state['leave_threshold'] = torch.zeros_like(self.state['leave_threshold'])
            self.call_module(
                key_module='leave_threshold',
                key_state='leave_threshold',
                action_mask=mask_harvest_value,
                inputs=(
                    spice_signals.additional_inputs['is_msit'][trial],
                    spice_signals.additional_inputs['is_high'][trial],
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- LOGITS ---
            spice_signals.logits[trial] = (
                + self.state['value_reward']
                + self.state['value_choice']
                - self.state['leave_threshold']
            )

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()
