import torch

from ..resources.estimator import SpiceConfig
from ..resources.model import BaseModel


# -------------------------------------------------------------------------------
# RL MODEL WITH INTERACTIONS BETWEEN REWARD-BASED AND CHOICE-BASED MODULES
# -------------------------------------------------------------------------------

CONFIG = SpiceConfig(
    # we are enabling interactions between modules by adding the respectively other memory state variable to the library setup of each module
    discovered_modules = {
        'value_reward_chosen': ['reward', 'value_choice'],
        'value_reward_not_chosen': ['value_choice'],
        'value_choice_chosen': ['value_reward'],
        'value_choice_not_chosen': ['value_reward'],
    },
    memory_state={
            'value_reward': 0.5,
            'value_choice': 0.,
        },
)


class SpiceModel(BaseModel):
    
    def __init__(
        self,
        spice_config: SpiceConfig,
        n_actions: int,
        n_participants: int,
        embedding_size: int = 32,
        sindy_polynomial_degree: int = 2,
        ensemble_size: int = 1,
        use_sindy: bool = False,
        **kwargs,
    ):
        """Create the participant embedding and the modules.

        Args:
            spice_config (SpiceConfig): Modules, memory states and inputs of the model.
            n_actions (int): Number of actions.
            n_participants (int): Number of participants.
            embedding_size (int): Size of the participant embedding.
            sindy_polynomial_degree (int): Highest polynomial degree of the candidate terms.
            ensemble_size (int): Number of ensemble members.
            use_sindy (bool): Run forward passes through the equations instead of the RNN.
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        
        super().__init__(
            n_actions=n_actions,
            n_participants=n_participants,
            embedding_size=embedding_size,
            spice_config=spice_config,
            use_sindy=use_sindy,
            sindy_polynomial_degree = sindy_polynomial_degree,
            ensemble_size=ensemble_size,
        )
        
        # set up the participant-embedding layer
        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants, embedding_size=self.embedding_size)
        
        # set up the submodules
        self.setup_module(key_module='value_reward_chosen', input_size=2)
        self.setup_module(key_module='value_reward_not_chosen', input_size=1)
        self.setup_module(key_module='value_choice_chosen', input_size=1)
        self.setup_module(key_module='value_choice_not_chosen', input_size=1)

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
        
        for timestep in spice_signals.trials: #, rewards_not_chosen
            
            # updates for value_reward
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                action_mask=spice_signals.actions[timestep],
                inputs=(
                    spice_signals.feedback[timestep],
                    self.state['value_choice'],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                )

            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                action_mask=1-spice_signals.actions[timestep],
                inputs=(
                    self.state['value_choice'],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                )

            # updates for value_choice
            self.call_module(
                key_module='value_choice_chosen',
                key_state='value_choice',
                action_mask=spice_signals.actions[timestep],
                inputs=(self.state['value_reward']),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                )

            self.call_module(
                key_module='value_choice_not_chosen',
                key_state='value_choice',
                action_mask=1-spice_signals.actions[timestep],
                inputs=self.state['value_reward'],
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
                )
            
            # Now keep track of the logit in the output array
            spice_signals.logits[timestep] = self.state['value_reward'] + self.state['value_choice']
            
        # post-process the forward pass
        spice_signals = self.post_forward_pass(spice_signals)
                
        return spice_signals.logits, self.get_state()
