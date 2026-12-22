from ..resources.estimator import SpiceConfig
from ..resources.model import BaseModel

import torch


# -------------------------------------------------------------------------------
# RL MODEL WITH 
# 1) PARTICIPANT-EMBEDDING
# 2) FLEXIBLE VALUE UPDATE FOR CHOSEN ACTION 
# 3) VALUE FORGETTING OVER TIME FOR NOT-CHOSEN ACTION
# -------------------------------------------------------------------------------

# The participant embedding RNN is basically the learning rate RNN with an additional participant embedding layer
CONFIG = SpiceConfig(
    discovered_modules={
        'value_reward_chosen': ['reward'],
        'value_reward_not_chosen': [],
    },
    # per-participant inverse noise temperature, positive by softplus
    constants={
        'inverse_temperature': torch.nn.functional.softplus,
    },
    memory_state={
            'value_reward': 0.5,
        }
)


class SpiceModel(BaseModel):
    
    def __init__(
        self,
        spice_config: SpiceConfig,
        n_actions: int,
        n_participants: int,
        sindy_polynomial_degree: int = 2,
        ensemble_size: int = 10,
        use_sindy: bool = False,
        **kwargs,
    ):
        """Create the participant embedding and the modules.

        Args:
            spice_config (SpiceConfig): Modules, memory states and inputs of the model.
            n_actions (int): Number of actions.
            n_participants (int): Number of participants.
            sindy_polynomial_degree (int): Highest polynomial degree of the candidate terms.
            ensemble_size (int): Number of ensemble members.
            use_sindy (bool): Run forward passes through the equations instead of the RNN.
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(
            spice_config=spice_config,
            n_actions=n_actions,
            n_participants=n_participants,
            use_sindy=use_sindy,
            sindy_polynomial_degree=sindy_polynomial_degree,
            ensemble_size=ensemble_size,
        )
        
        # specify here the participant embedding
        self.participant_embedding = self.setup_embedding(n_participants, self.embedding_size)
        
        # and here we specify the general module architecture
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

        # Here we compute now the participant embeddings for each entry in the batch
        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        # scaling factor (inverse noise temperature) for each participant, computed from the participant embedding
        inverse_temperature = self.call_module(
            key_module='inverse_temperature',
            participant_embedding=participant_embedding,
        )
        
        for timestep in spice_signals.trials:
            
            # Let's perform the belief update for the reward-based value of the chosen option            
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=spice_signals.actions[timestep],
                inputs=spice_signals.feedback[timestep],
                # add participant-embedding (for RNN-modules) and participant-index (later for SINDy-modules)
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                )

            # Update of the not-chosen reward-based value
            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1-spice_signals.actions[timestep],
                inputs=None,
                participant_embedding=participant_embedding,
                participant_index=spice_signals.participant_ids,
                )
                        
            # Now keep track of the logit in the output array
            spice_signals.logits[timestep] = self.state['value_reward'] * inverse_temperature
        
        # post-process the forward pass
        spice_signals = self.post_forward_pass(spice_signals)
        
        return spice_signals.logits, self.get_state()