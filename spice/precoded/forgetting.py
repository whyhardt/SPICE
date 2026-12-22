import torch

from ..resources.estimator import SpiceConfig
from ..resources.model import BaseModel


# -------------------------------------------------------------------------------
# RESCORLA-WAGNER MODEL WITH VALUE FORGETTING OVER TIME FOR NOT-CHOSEN ACTION
# -------------------------------------------------------------------------------

CONFIG = SpiceConfig(
    # The new module which handles the not-chosen value, does not need any additional inputs except for the value
    discovered_modules={
        'value_reward_chosen': ['reward'],
        'value_reward_not_chosen': [],
    },
    memory_state={
        'value_reward': 0.5,
    }
)

class SpiceModel(BaseModel):
    
    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        
        super().__init__(**kwargs)
        
        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size, dropout=0.1)
        
        # set up the submodules
        self.setup_module(key_module='value_reward_chosen', input_size=1)
        self.setup_module(key_module='value_reward_not_chosen', input_size=0)
        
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
        
        participant_embedding = self.participant_embedding(spice_signals.participant_ids)
        
        for timestep in spice_signals.trials:
            
            # Let's perform the belief update for the reward-based value of the chosen option
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=spice_signals.actions[timestep],
                inputs=spice_signals.feedback[timestep],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
)

            # Now a RNN-module updates the not-chosen reward-based value instead of keeping it the same
            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1-spice_signals.actions[timestep],
                inputs=None,
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                )
            
            # Now keep track of this value in the output array
            spice_signals.logits[timestep] = self.state['value_reward']

        # post-process the forward pass
        spice_signals = self.post_forward_pass(spice_signals)
        
        return spice_signals.logits, self.get_state()