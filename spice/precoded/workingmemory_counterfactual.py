from ..resources.estimator import SpiceConfig
from ..resources.model import BaseModel

import torch


# -------------------------------------------------------------------------------
# RL MODEL WITH 
# 1) BUFFER-BASED REWARD AND CHOICE MEMORY FOR 3 TIMESTEPS (could be easily extended)
# 2) Two time-scales for reward values
# -------------------------------------------------------------------------------

CONFIG = SpiceConfig(
    discovered_modules={
        # Value learning can depend on recent reward sequence (working memory)
        'value_reward_chosen': [
            'reward[t]',           
            'reward[t-1]', 
            'reward[t-2]',
            'reward[t-3]',
        ],
        'value_reward_not_chosen': [
            'reward_counterfactual[t]',
            'reward[t-1]', 
            'reward[t-2]',
            'reward[t-3]',
            ],
        'value_choice': [
            'choice[t]',
            'choice[t-1]', 
            'choice[t-2]',
            'choice[t-3]',
            ],
        # 'value_choice_chosen': [
        #     # 'choice[t]',
        #     'choice[t-1]', 
        #     'choice[t-2]',
        #     'choice[t-3]',
        #     ],
        # 'value_choice_not_chosen': [
        #     # 'choice[t]',
        #     'choice[t-1]',
        #     'choice[t-2]',
        #     'choice[t-3]',
        #     ],
    },
    
    memory_state = {
        'value_reward': 0.,      # reward value (enables slow learning)
        'value_choice': 0.,      # choice value (enables slow learning)
        'buffer_reward_1': 0.,   # t-1 reward
        'buffer_reward_2': 0.,   # t-2 reward
        'buffer_reward_3': 0.,   # t-3 reward
        'buffer_choice_1': 0.,   # t-1 choice
        'buffer_choice_2': 0.,   # t-2 choice
        'buffer_choice_3': 0.,   # t-3 choice
    },
    
)


class SpiceModel(BaseModel):
    """
    Working memory as explicit buffer of recent rewards.
    
    Key difference from value learning:
    - Stores individual past rewards (not aggregated statistics)
    - Fixed capacity (buffer size)
    - Perfect memory for items in buffer
    - Items fall out of buffer (discrete forgetting)
    """
    
    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)
        
        dropout = 0.1
        
        self.participant_embedding = self.setup_embedding(self.n_participants, self.embedding_size, dropout=dropout)
        
        # Value learning module (slow updates)
        # Can use recent reward history to modulate learning
        self.setup_module(key_module='value_reward_chosen', input_size=4, dropout=dropout)  # -> 21 terms
        self.setup_module(key_module='value_reward_not_chosen', input_size=4, dropout=dropout)  # -> 21 terms
        self.setup_module(key_module='value_choice', input_size=4, dropout=dropout) # -> 21 terms; bias not necessary when module is applied equally to all options
        # self.setup_module(key_module='value_choice_chosen', input_size=3, dropout=dropout) # -> 21 terms; bias not necessary when module is applied equally to all options
        # self.setup_module(key_module='value_choice_not_chosen', input_size=3, dropout=dropout) # -> 21 terms; bias not necessary when module is applied equally to all options

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F) or (E, B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (1, E, B, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, A)): Logits of the next choice.
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """
        spice_signals = self.init_forward_pass(inputs, prev_state)
        
        # perform time-invariant computations
        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        # perform time-variant computations
        for timestep in spice_signals.trials:
            
            actions_t = spice_signals.actions[timestep]
            rewards_t = spice_signals.feedback[timestep]

            # REWARD VALUE UPDATES
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=actions_t,
                inputs=(
                    rewards_t,
                    self.state['buffer_reward_1'],  # Recent reward history
                    self.state['buffer_reward_2'],
                    self.state['buffer_reward_3'],
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1-actions_t,
                inputs=(
                    rewards_t.flip(-1),
                    self.state['buffer_reward_1'],  # Recent reward history
                    self.state['buffer_reward_2'],
                    self.state['buffer_reward_3'],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            # CHOICE VALUE UPDATES
            self.call_module(
                key_module='value_choice',
                key_state='value_choice',
                inputs=(
                    actions_t,
                    self.state['buffer_choice_1'],  # Recent choice history
                    self.state['buffer_choice_2'],
                    self.state['buffer_choice_3'],
                ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )
            
            # self.call_module(
            #     key_module='value_choice_chosen',
            #     key_state='value_choice',
            #     action_mask=spice_signals.actions[timestep],
            #     inputs=(
            #         self.state['buffer_choice_1'],  # Recent choice history
            #         self.state['buffer_choice_2'],
            #         self.state['buffer_choice_3'],
            #     ),
            #     participant_index=spice_signals.participant_ids,
            #     participant_embedding=participant_embedding,
            # )
            
            # self.call_module(
            #     key_module='value_choice_not_chosen',
            #     key_state='value_choice',
            #     action_mask=1-spice_signals.actions[timestep],
            #     inputs=(
            #         self.state['buffer_choice_1'],  # Recent choice history
            #         self.state['buffer_choice_2'],
            #         self.state['buffer_choice_3'],
            #     ),
            #     participant_index=spice_signals.participant_ids,
            #     participant_embedding=participant_embedding,
            # )
            
            # BUFFER UPDATES:
            # REWARD BUFFER UPDATES: Shift reward buffer for chosen action, keep for not chosen action (NOTE: deterministic; not learned by SPICE -> Could be made learnable: e.g. decay-rate for not chosen action)
            # CHOICE BUFFER UPDATES: Shift all buffer entries according to action
            self.state['buffer_reward_3'] = self.state['buffer_reward_2'] * actions_t + self.state['buffer_reward_3'] * (1-actions_t)
            self.state['buffer_reward_2'] = self.state['buffer_reward_1'] * actions_t + self.state['buffer_reward_2'] * (1-actions_t)
            self.state['buffer_reward_1'] = torch.where(actions_t==1, rewards_t, 0) + torch.where(actions_t==0, self.state['buffer_reward_1'], 0)  # updating buffer_reward[t-1] with reward for chosen action and keeping values for not-chosen actions
            self.state['buffer_choice_3'] = self.state['buffer_choice_2']
            self.state['buffer_choice_2'] = self.state['buffer_choice_1']
            self.state['buffer_choice_1'] = actions_t
            
            # compute logits for current timestep
            spice_signals.logits[timestep] = self.state['value_reward'] + self.state['value_choice']
            
            
        spice_signals = self.post_forward_pass(spice_signals)
        
        return spice_signals.logits, self.get_state()
