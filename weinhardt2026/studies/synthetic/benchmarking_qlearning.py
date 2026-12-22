from typing import Self, Union
import torch

from spice import BaseModel, SpiceConfig


class QLearning(BaseModel):
    
    def __init__(self,
                 n_actions: int = 2,
                 n_participants: int = 1,
                 n_experiments: int = 1,
                 beta_reward: Union[float, torch.Tensor] = 1.0,
                 alpha_reward: Union[float, torch.Tensor] = 0.5,
                 alpha_penalty: Union[float, torch.Tensor] = 0.5,
                 forget_rate: Union[float, torch.Tensor] = 0.,
                 beta_choice: Union[float, torch.Tensor] = 0.,
                 alpha_choice: Union[float, torch.Tensor] = 1.,
                 counterfactual_learning: Union[float, torch.Tensor] = 0.,
                 fit_full_model: bool = False,
                 **kwargs,
        ):
        """Create a Q-learning model written as a SPICE model: its parameters are the coefficients of its equations.
        Every parameter is one value for all, or one per participant and experiment.

        Args:
            n_actions (int): Number of actions A.
            n_participants (int): Number of participants P.
            n_experiments (int): Number of experiments X.
            beta_reward (Union[float, torch.Tensor], (P, X)): Inverse temperature of the reward values.
            alpha_reward (Union[float, torch.Tensor], (P, X)): Learning rate after a reward.
            alpha_penalty (Union[float, torch.Tensor], (P, X)): Learning rate after no reward.
            forget_rate (Union[float, torch.Tensor], (P, X)): Forgetting rate of the unchosen values.
            beta_choice (Union[float, torch.Tensor], (P, X)): Inverse temperature of the choice values.
            alpha_choice (Union[float, torch.Tensor], (P, X)): Learning rate of the choice values.
            counterfactual_learning (Union[float, torch.Tensor], (P, X)): Stored, but not used by the equations.
            fit_full_model (bool): Do not write the parameters into the coefficients.
            **kwargs (Any): Ignored.
        """
        
        spice_config = SpiceConfig(
            discovered_modules={
                'value_reward_chosen': ['reward[t]'],
                'value_reward_not_chosen': [],
                'value_choice': ['choice[t]'],
            },
            memory_state=['value_reward', 'value_choice'],
        )
        
        super().__init__(
            spice_config=spice_config, 
            n_actions=n_actions, 
            n_participants=n_participants,
            n_experiments=n_experiments, 
            use_sindy=True, 
            sindy_polynomial_degree=2,
            ensemble_size=1)

        self.beta_reward = torch.full((self.n_participants, self.n_experiments), beta_reward) if isinstance(beta_reward, float) else beta_reward.reshape(n_participants, n_experiments)
        self.alpha_reward = torch.full((self.n_participants, self.n_experiments), alpha_reward) if isinstance(alpha_reward, float) else alpha_reward.reshape(n_participants, n_experiments)
        self.alpha_penalty = torch.full((self.n_participants, self.n_experiments), alpha_penalty) if isinstance(alpha_penalty, float) else alpha_penalty.reshape(n_participants, n_experiments)
        self.forget_rate = torch.full((self.n_participants, self.n_experiments), forget_rate) if isinstance(forget_rate, float) else forget_rate.reshape(n_participants, n_experiments)
        self.beta_choice = torch.full((self.n_participants, self.n_experiments), beta_choice) if isinstance(beta_choice, float) else beta_choice.reshape(n_participants, n_experiments)
        self.alpha_choice = torch.full((self.n_participants, self.n_experiments), alpha_choice) if isinstance(alpha_choice, float) else alpha_choice.reshape(n_participants, n_experiments)
        self.countefactual_learning = torch.full((self.n_participants, self.n_experiments), counterfactual_learning) if isinstance(counterfactual_learning, float) else counterfactual_learning.reshape(n_participants, n_experiments)
        
        # basic SPICE stuff
        self.setup_module(key_module='value_reward_chosen', input_size=1, embedding_size=0)
        self.setup_module(key_module='value_reward_not_chosen', input_size=0, embedding_size=0)
        
        self.setup_module(key_module='value_choice', input_size=1, embedding_size=0)
        
        if not fit_full_model:
            self.update_coefficients(
                parameters={
                    'beta_reward': self.beta_reward.clone(),
                    'alpha_reward': self.alpha_reward.clone(),
                    'alpha_penalty': self.alpha_penalty.clone(),
                    'forget_rate': self.forget_rate.clone(),
                    'beta_choice': self.beta_choice.clone(),
                    'alpha_choice': self.alpha_choice.clone(),
                    'countefactual_learning': self.countefactual_learning.clone(),
                },
                participant_id=torch.arange(0, self.n_participants),
                experiment_id=torch.arange(0, self.n_experiments),
            )

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (1, 1, B, A) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (1, B, T, 1, A)): Logits of the next choice.
            state (dict[str, torch.Tensor], float, (1, 1, B, A) per state): Memory states after the last trial.
        """
        
        spice_signals = self.init_forward_pass(inputs, prev_state)
        
        # chosen_reward_success = spice_signals.rewards.sum(dim=-1, keepdim=True).repeat(1, 1, 1, self.n_actions) == 1
        # chosen_reward_fail = spice_signals.rewards.sum(dim=-1, keepdim=True).repeat(1, 1, 1, self.n_actions) != 1
        
        for timestep in spice_signals.trials:
            
            # perform reward update for chosen action
            self.call_module(
                key_module='value_reward_chosen',
                key_state='value_reward',
                inputs=(
                    spice_signals.feedback[timestep],
                ),
                action_mask=spice_signals.actions[timestep],
                participant_index=spice_signals.participant_ids,
            )
            
            # perform forget update for unchosen action
            self.call_module(
                key_module='value_reward_not_chosen',
                key_state='value_reward',
                inputs=(
                    # chosen_reward_success[timestep],
                    # chosen_reward_fail[timestep],
                ),
                action_mask=1-spice_signals.actions[timestep],
                participant_index=spice_signals.participant_ids,
            )
            
            # perform update for choice perseverance
            self.call_module(
                key_module='value_choice',
                key_state='value_choice',
                inputs=(
                    spice_signals.actions[timestep],
                ),
                participant_index=spice_signals.participant_ids,
            )
            
            spice_signals.logits[timestep] = self.state['value_reward'] + self.state['value_choice']
            
        spice_signals = self.post_forward_pass(spice_signals)
        
        return spice_signals.logits, self.state

    def update_coefficients(self, parameters: dict, participant_id: Union[int, torch.Tensor] = None, experiment_id: Union[int, torch.Tensor] = None):
        """Set parameters and write all of them into the coefficients of the equations.

        Args:
            parameters (dict, (n_participants, n_experiments) per parameter): New values.
            participant_id (Union[int, torch.Tensor], int, (n_participants,)): Participants to change. None: all.
            experiment_id (Union[int, torch.Tensor], int, (n_experiments,)): Experiments to change. None: all.

        Raises:
            KeyError: If the model has no such parameter.
        """
        if participant_id is None:
            participant_id = torch.arange(0, self.n_participants)
        
        if experiment_id is None:
            experiment_id = torch.arange(0, self.n_experiments)
        
        for parameter in parameters:
            if hasattr(self, parameter):
                model_parameters = getattr(self, parameter)
                model_parameters[participant_id.unsqueeze(1), experiment_id] = parameters[parameter]
                setattr(self, parameter, model_parameters)
            else:
                raise KeyError(f"The QLearning model has no attribute {parameter}.")
            
        # specific to spice-based q-learning model
        coefficient_maps = {
            # asymmetric learning rate: 
            #   update = (alpha_penalty + (alpha_reward - alpha_penalty)*reward)*(reward-value_reward_chosen[t])
            #   update = -alpha_penalty value_reward_chosen[t] + alpha_reward reward + (alpha_reward-alpha_penalty) value_reward_chosen[t]*reward
            'value_reward_chosen': (
                ('value_reward_chosen', -self.alpha_penalty[participant_id.unsqueeze(1), experiment_id] * (self.beta_reward[participant_id.unsqueeze(1), experiment_id] > 0) ),
                ('reward[t]', self.beta_reward[participant_id.unsqueeze(1), experiment_id]*self.alpha_reward[participant_id.unsqueeze(1), experiment_id]),
                ('value_reward_chosen*reward[t]', (self.alpha_penalty[participant_id.unsqueeze(1), experiment_id]-self.alpha_reward[participant_id.unsqueeze(1), experiment_id]) * (self.beta_reward[participant_id.unsqueeze(1), experiment_id] > 0) ),
                ),
            # forgetting:
            #   update = forget_rate*(self.state['value_reward']|_{t=0}-value_reward_not_chosen[t])
            #   update = forget_rate*Q_init + -forget_rate value_reward_not_chosen[t]
            'value_reward_not_chosen': (
                # ('1', self.beta_reward[participant_id.unsqueeze(1), experiment_id]*self.forget_rate[participant_id.unsqueeze(1), experiment_id]*self.state['value_reward'][0, 0]),
                ('value_reward_not_chosen', -self.forget_rate[participant_id.unsqueeze(1), experiment_id] * (self.beta_reward[participant_id.unsqueeze(1), experiment_id] > 0) ),
                # ('reward_chosen_success', -self.beta_reward[participant_id.unsqueeze(1), experiment_id]*self.countefactual_learning[participant_id.unsqueeze(1), experiment_id]),
                # ('reward_chosen_fail', self.beta_reward[participant_id.unsqueeze(1), experiment_id]*self.countefactual_learning[participant_id.unsqueeze(1), experiment_id]),
            ),
            # choice perseverance:
            #   update = alpha_choice*(beta_choice*choice - value_choice)
            #   update = -alpha_choice value_choice + beta_choice*alpha_choice choice
            'value_choice': (
                ('value_choice', -self.alpha_choice[participant_id.unsqueeze(1), experiment_id] * (self.beta_choice[participant_id.unsqueeze(1), experiment_id] > 0) ),
                ('choice[t]', self.beta_choice[participant_id.unsqueeze(1), experiment_id]*self.alpha_choice[participant_id.unsqueeze(1), experiment_id]),
            ),
        }
        
        for module in self.get_modules():
            self.sindy_coefficients[module].requires_grad = False
            self.sindy_coefficients[module].data[0, participant_id.unsqueeze(1), experiment_id] = torch.nn.Parameter(torch.zeros_like(self.sindy_coefficients[module][0, participant_id.unsqueeze(1), experiment_id]))
            for candidate_term, value in coefficient_maps[module]:
                self.sindy_coefficients[module].data[0, participant_id.unsqueeze(1), experiment_id, self.sindy_candidate_terms[module].index(candidate_term)] = value
            self.sindy_coefficients_presence[module] = torch.where(self.sindy_coefficients[module] != 0, 1, 0)
            
    def eval(self, *args, **kwargs) -> Self:
        """Set the model to evaluation; it always runs with its equations.

        Args:
            *args (Any): Ignored.
            **kwargs (Any): Ignored.

        Returns:
            self (Self): The model.
        """
        super().eval()
        self.use_sindy=True
        return self
        
    def train(self, mode: bool = True) -> Self:
        """Set the training mode; the model always runs with its equations.

        Args:
            mode (bool): Training (True) or evaluation (False).

        Returns:
            self (Self): The model.
        """
        super().train(mode)
        self.use_sindy=True
        return self
    