"""braun2018 (task switching): the SPICE model.

As in bustamante2023, only the switch item (index 1) carries a value; the repeat item stays at 0 as the anchor. Since only
the logit difference switch - repeat is identifiable under a softmax, the switch value alone describes the dynamics of
switching (as EVC(switch) - EVC(repeat) in the benchmark).

The switch logit is the sum of the three states and a switch bias (SpiceConfig.constants, from the participant embedding;
2026-12-15). The stateless reward and fatigue modules have no constant (no RNN feature bias, no SINDy constant): their
constants are pure offsets of the switch logit, so only their sum is identified, and the switch bias replaces them. The
stateful task_switch module keeps its constant: added every trial, it accumulates in the state and is no offset.
"""

import torch

from spice import BaseModel, SpiceConfig


BINARY_SIGNALS = ('switch',)        # 0/1 inputs: their squares are left out of the equations
MAX_VALUE_DIFFERENCE = 10.          # task values are integers in [0, 10]: scales their difference to [-1, 1]
EXCLUDED_TERMS = ('task_switch^2',)  # not a candidate in the reported fits (kept out of the library)
N_BLOCKS = 12                       # blocks per participant: scales the block number to [0, 1]


CONFIG = SpiceConfig(
    discovered_modules={
        'reward_switch': ('dreward_tasks',),
        'task_switch': ('switch',),
        'fatigue_switch': ('block',),
    },
    memory_state={
        'value_reward': 0,
        'value_control': 0,
        'value_fatigue': 0,
    },
    additional_inputs=('difference', 'current', 'other'),
    constants={'switch_bias': None},
)


class SpiceModel(BaseModel):
    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants)

        self.setup_module(key_module='reward_switch', include_state=False, include_bias=False)
        self.setup_module(key_module='task_switch')
        self.setup_module(key_module='fatigue_switch', include_state=False, include_bias=False)

        self.mask_redundant_terms(BINARY_SIGNALS, duplicate_terms=EXCLUDED_TERMS)

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F) or (E, B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (1, E, B, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, 2)): Logits of repeat and switch.
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """

        spice_signals = self.init_forward_pass(inputs, prev_state)

        blocks = spice_signals.blocks.unsqueeze(0).unsqueeze(-1).expand_as(spice_signals.actions[0]) / N_BLOCKS
        # difference = other - current task value = what switching gains
        dreward_switch = spice_signals.additional_inputs['difference'] / MAX_VALUE_DIFFERENCE

        # switch[t]: whether the last trial was a switch (broadcast to all items, only item 1 is updated)
        switch = torch.zeros_like(spice_signals.actions)
        switch += spice_signals.actions[..., 1:2]

        # only the switch item (index 1) is updated; the repeat item is kept at 0 as anchor
        switch_mask = torch.zeros_like(spice_signals.actions[0])
        switch_mask[..., 1] = 1

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        # [1, E, B, 1] -> on the switch logit only; repeat stays at logit 0
        switch_bias = self.call_module(key_module='switch_bias', participant_embedding=participant_embedding)[0] * switch_mask

        for trial in spice_signals.trials:

            # reward difference of switching vs. repeating
            self.call_module(
                key_module='reward_switch',
                key_state='value_reward',
                action_mask=switch_mask,
                inputs=dreward_switch[trial],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # control value of switching (switch-cost dynamics)
            self.call_module(
                key_module='task_switch',
                key_state='value_control',
                action_mask=switch_mask,
                inputs=switch[trial],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # fatigue as a function of the block number
            self.call_module(
                key_module='fatigue_switch',
                key_state='value_fatigue',
                action_mask=switch_mask,
                inputs=blocks,
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            spice_signals.logits[trial] = (
                switch_bias
                + self.state['value_reward']
                + self.state['value_control']
                + self.state['value_fatigue']
                )

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.state
