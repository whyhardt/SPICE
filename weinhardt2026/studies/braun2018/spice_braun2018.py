import torch

from spice import SpiceConfig, BaseModel


# As in bustamante2023, only the switch item (index 1)
# carries a value; the repeat item stays at 0 as the anchor. Since only the logit difference
# switch - repeat is identifiable under a softmax, the switch value alone describes the dynamics of
# switching (as EVC(switch) - EVC(repeat) in the benchmark).
#
# The switch logit is the sum of the three states and a switch bias (SpiceConfig.constants, from the participant
# embedding; 2026-12-15). The stateless reward and fatigue modules have no constant (no RNN feature bias, no SINDy
# constant): their constants are pure offsets of the switch logit, so only their sum is identified, and the switch
# bias replaces them. The stateful task_switch module keeps its constant: added every trial, it accumulates in the
# state and is no offset.


BINARY_SIGNALS = {'switch'}

# Task values are integers in [0, 10], so their difference lies in [-10, 10]; scaled to [-1, 1]
MAX_VALUE_DIFFERENCE = 10.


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
        super().__init__(**kwargs)

        self.dropout = 0.1
        self.n_blocks = 12

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size, dropout=self.dropout)

        self.setup_module(key_module='reward_switch', input_size=1, dropout=self.dropout, include_state=False, include_bias=False)
        self.setup_module(key_module='task_switch', input_size=1, dropout=self.dropout)
        self.setup_module(key_module='fatigue_switch', input_size=1, dropout=self.dropout, include_state=False, include_bias=False)

        self.preprocess_coefficients()

    def preprocess_coefficients(self):
        """Zero out redundant SINDy terms for binary indicator control signals.

        Binary indicators satisfy x^2 = x, so squared terms are redundant.
        """
        candidate_terms = self.get_candidate_terms()
        for module in self.get_modules():
            control_signals = self.spice_config.discovered_modules[module]
            if not control_signals:
                continue
            binary_cs = [cs for cs in control_signals if cs in BINARY_SIGNALS]
            for ict, ct in enumerate(candidate_terms[module]):
                for cs in binary_cs:
                    if cs + '^' in ct:
                        self.sindy_coefficients_presence[module][..., ict] = 0
                        self.sindy_coefficients_prior_mask[module][..., ict] = 0
                        break

    def forward(self, inputs, prev_state=None):

        spice_signals = self.init_forward_pass(inputs, prev_state)

        blocks = spice_signals.blocks.unsqueeze(0).unsqueeze(-1).expand_as(spice_signals.actions[0]) / self.n_blocks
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
