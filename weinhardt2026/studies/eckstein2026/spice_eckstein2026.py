import torch

from spice import BaseModel
from spice import SpiceConfig


CONFIG = SpiceConfig(
    discovered_modules={
        'value_wm_reward_chosen': ['reward[t]'],
        'value_wm_reward_not_chosen': [],
        'value_reward_chosen': ['reward[t]'],
        'value_reward_not_chosen': [],
        'value_choice': ['choice[t]'],
        # 'value_choice_chosen': [],
        # 'value_choice_not_chosen': [],
        'bias_attention': ['is_adjacent','is_opposite'],
    },
    memory_state={
        'value_wm_reward': 0,
        'value_reward': 0,
        'value_choice': 0,
        'bias_attention': 0,
    },
)


# Binary indicator control signals (x^2 = x) and mutually exclusive signal groups
# (x_i * x_j = 0): with 4 options no item is both adjacent and opposite to the choice,
# and the sign-split value change satisfies relu(dvalue) * relu(-dvalue) = 0. The squares
# of the sign-split signals are kept — unlike indicators, they are continuous.
BINARY_SIGNALS = {'is_adjacent', 'is_opposite', 'choice[t]'}
EXCLUSIVE_GROUPS = [{'is_adjacent', 'is_opposite'}]


class SpiceModel(BaseModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(
            num_embeddings=self.n_participants, dropout=self.dropout,
        )
        
        self.setup_module(key_module='value_wm_reward_chosen', include_state=False)
        # no bias in the value and attention modules (no RNN feature bias, no SINDy constant; 2026-12-15): value_choice
        # and bias_attention update all items, so a constant shifts all four equally; on the action-masked reward value
        # a constant mimics a choice kernel next to the choice module. The working-memory modules keep their bias
        for module in ('value_reward_chosen', 'value_reward_not_chosen', 'value_choice', 'bias_attention'):
            self.setup_module(key_module=module, include_bias=False)

        self.preprocess_coefficients()

    def preprocess_coefficients(self):
        """Zero out SINDy terms that are structurally redundant for binary indicators.

        Binary indicators satisfy x^2 = x, so the squared term duplicates the linear one.
        Two indicators of the same mutually exclusive group satisfy x_i * x_j = 0.
        """
        candidate_terms = self.get_candidate_terms()
        for module in self.get_modules():
            control_signals = self.spice_config.discovered_modules[module]
            binary_signals = [s for s in control_signals if s in BINARY_SIGNALS]
            for index_term, term in enumerate(candidate_terms[module]):
                factors = term.split('*')
                redundant = any(signal + '^2' in factors for signal in binary_signals)
                for group in EXCLUSIVE_GROUPS:
                    redundant |= sum(signal in factors for signal in group if signal in control_signals) > 1
                if redundant:
                    self.sindy_coefficients_presence[module][..., index_term] = 0
                    self.sindy_coefficients_prior_mask[module][..., index_term] = 0
    
    def forward(self, inputs, state=None):
        spice_signals = self.init_forward_pass(inputs, state)

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        item_indices = torch.arange(self.n_actions, device=self.device)
        
        for trial in spice_signals.trials:
            
            # --- WORKING MEMORY UPDATES ---
            self.call_module(
                key_module='value_wm_reward_chosen',
                key_state='value_wm_reward',
                action_mask=spice_signals.actions[trial],
                inputs=(
                    spice_signals.feedback[trial],
                    # self.state['reward[t-1]'],
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )
            
            self.call_module(
                key_module='value_wm_reward_not_chosen',
                key_state='value_wm_reward',
                action_mask=1-spice_signals.actions[trial],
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
                # inputs=(
                # ),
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
            
            # self.call_module(
            #     key_module='value_choice_chosen',
            #     key_state='value_choice',
            #     action_mask=spice_signals.actions[trial],
            #     # inputs=self.state['action[t-1]'],
            #     participant_index=spice_signals.participant_ids,
            #     participant_embedding=participant_embedding,
            # )

            # self.call_module(
            #     key_module='value_choice_not_chosen',
            #     key_state='value_choice',
            #     action_mask=1 - spice_signals.actions[trial],
            #     # inputs=self.state['action[t-1]'],
            #     participant_index=spice_signals.participant_ids,
            #     participant_embedding=participant_embedding,
            # )
            
            # --- ATTENTION BIAS UPDATE ---
            chosen_idx = spice_signals.actions[trial].argmax(dim=-1, keepdim=True)
            items = item_indices.expand_as(spice_signals.actions[trial])
            raw_dist = torch.abs(items - chosen_idx)
            circ_dist = torch.min(raw_dist, self.n_actions - raw_dist)
            is_adjacent = (circ_dist == 1).float()
            is_opposite = (circ_dist == (self.n_actions // 2)).float()
            
            self.call_module(
                key_module='bias_attention',
                key_state='bias_attention',
                inputs=(
                    is_adjacent,
                    is_opposite,
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # --- BUFFER UPDATES ---
            # self.state['action[t-1]'] = spice_signals.actions[trial]

            # --- LOGITS ---
            spice_signals.logits[trial] = (
                self.state['value_reward']
                + self.state['value_wm_reward']
                + self.state['value_choice']
                + self.state['bias_attention']
            )

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()
