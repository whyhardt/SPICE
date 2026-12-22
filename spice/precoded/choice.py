import torch

from ..resources.estimator import SpiceConfig
from ..resources.model import BaseModel


# -------------------------------------------------------------------------------
# RL MODEL WITH 
# 1) PARTICIPANT-EMBEDDING
# 2) FLEXIBLE VALUE UPDATES FOR REWARD-BASED VALUES (CHOSEN + NOT CHOSEN) 
# 3) FLEXIBLE VALUE UPDATES FOR CHOICE-BASED VALUES (CHOSEN + NOT CHOSEN)
# -------------------------------------------------------------------------------

CONFIG = SpiceConfig(
    discovered_modules = {
        'value_reward_chosen': ['reward'],  # --> n_terms = 6
        'value_reward_not_chosen': [],      # --> n_terms = 3
        'value_choice': ['choice'],  # --> n_terms = 6
        # 'value_choice_chosen': [],  # --> n_terms = 6
        # 'value_choice_not_chosen': [],
        },                                  # --> n_terms_total = 15
    memory_state={
            'value_reward': 0.,
            'value_choice': 0.,
            },
)

class SpiceModel(BaseModel):
    
    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)
        
        dropout = 0.1
        
        # set up the participant-embedding layer
        self.participant_embedding = self.setup_embedding(self.n_participants, self.embedding_size, dropout=dropout)
        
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
        
        # First, we have to initialize all the inputs and outputs (i.e. logits)
        spice_signals = self.init_forward_pass(inputs, prev_state)
        
        # We compute now the participant embeddings and inverse noise temperatures before the for-loop because they are anyways time-invariant
        participant_embedding = self.participant_embedding(spice_signals.participant_ids)
        
        for timestep in spice_signals.trials:
            
            # updates for value_reward
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=spice_signals.actions[timestep],
                inputs=spice_signals.feedback[timestep],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                experiment_index=spice_signals.experiment_ids,
                )

            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1-spice_signals.actions[timestep],
                inputs=None,
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                experiment_index=spice_signals.experiment_ids,
                )

            # updates for value_choice
            self.call_module(
                key_module='value_choice',
                key_state='value_choice',
                inputs=spice_signals.actions[timestep],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                experiment_index=spice_signals.experiment_ids,
                )
            # self.call_module(
            #     key_module='value_choice_chosen',
            #     key_state='value_choice',
            #     action_mask=spice_signals.actions[timestep],
            #     participant_index=spice_signals.participant_ids,
            #     participant_embedding=participant_embedding,
            #     experiment_index=spice_signals.experiment_ids,
            #     )
            
            # self.call_module(
            #     key_module='value_choice_not_chosen',
            #     key_state='value_choice',
            #     action_mask=1-spice_signals.actions[timestep],
            #     participant_index=spice_signals.participant_ids,
            #     participant_embedding=participant_embedding,
            #     experiment_index=spice_signals.experiment_ids,
            #     )
            
            # Now keep track of the logit in the output array
            # spice_signals.logits[timestep] = self.state['value_reward'] * beta_reward + self.state['value_choice'] * beta_choice
            spice_signals.logits[timestep] = self.state['value_reward'] + self.state['value_choice']
            
        # post-process the forward pass
        spice_signals = self.post_forward_pass(spice_signals)
        
        return spice_signals.logits, self.get_state()