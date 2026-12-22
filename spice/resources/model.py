import gc
import torch
import torch.nn as nn
import torch.utils.checkpoint
from typing import Callable, Dict, Iterable, List, Optional, Self, Tuple, Union
import numpy as np

from .sindy_differentiable import compute_library_size, compute_polynomial_library, get_library_feature_names, get_library_term_degrees
from .spice_utils import SpiceConfig, SpiceSignals

# EnsembleGRUModule instances with different input_size share one dynamo cache.
# Allow dynamic parameter and input shapes so all instances reuse a single
# shape-generic compiled graph per train/eval mode (~2 cache entries total).
torch._dynamo.config.force_parameter_static_shapes = False

# Penalty norms of Stage 1: 'l1' (linear: indifferent to how an effect is split over several gates/weights) or
# 'log' (concave: one large value is cheaper than several small ones -> concentrated gates/weights)
PENALTY_NORMS = ('l1', 'log')
LOG_PENALTY_EPS = 0.1

# Standard deviation of the noise on every RNN module's output state in training (not in evaluation, Stage 2 or the
# saved model). A module without a constant (include_bias=False) maps an exactly-0 state to 0, e.g. after a stateless
# module with closed gates wrote an exact 0; its slope at 0 then never shows in the forward pass and is left
# unconstrained, and the gradient through long chains of such states can overflow (inf * 0 = NaN). The noise keeps
# states off an exact 0 in training, so an unstable slope there shows in the predictions and the loss constrains it.
OUTPUT_NOISE = 1e-3


def log_penalty(x: torch.Tensor, eps: float = LOG_PENALTY_EPS) -> torch.Tensor:
    """Concave sparsity penalty log(1 + |x|/eps), normalized to cost 1 at |x| = 1 (as L1 does).

    Args:
        x (torch.Tensor, float, any): Values to penalize.
        eps (float): Scale below which the penalty is about linear.

    Returns:
        penalty (torch.Tensor, as x): Penalty of each value.
    """
    return torch.log1p(x.abs() / eps) / np.log1p(1. / eps)


class EnsembleLinear(nn.Module):
    """Linear layer with independent parameters per ensemble member.

    Parameters have shape (ensemble_size, out_features, in_features).
    Forward uses einsum for vectorized computation across ensemble.
    """
    def __init__(self, ensemble_size: int, in_features: int, out_features: int):
        """Create the weights (E, out_features, in_features) and biases (E, out_features).

        Args:
            ensemble_size (int): Number of ensemble members E.
            in_features (int): Number of inputs.
            out_features (int): Number of outputs.
        """
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, out_features))
        # Xavier uniform initialization
        nn.init.xavier_uniform_(self.weight.view(ensemble_size, out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply each member's linear map to its inputs.

        Args:
            x (torch.Tensor, float, (..., E, in_features)): Inputs.

        Returns:
            y (torch.Tensor, float, (..., E, out_features)): Outputs.
        """
        # x: (..., E, *, in_features) -> (..., E, *, out_features)
        # Supports (E, B, F), (W, E, B, F), etc.
        return torch.einsum('eoi,...ei->...eo', self.weight, x) + self.bias


class EnsembleEmbedding(nn.Module):
    """Embedding layer with independent parameters per ensemble member.

    Parameters have shape (ensemble_size, num_embeddings, embedding_dim).
    """
    def __init__(self, ensemble_size: int, num_embeddings: int, embedding_dim: int, n_additional_inputs: int = 0,
                 dropout: float = 0.):
        """Create the embedding table (E, num_embeddings, embedding_dim) and, with additional inputs, the layers that
        mix them in.

        Args:
            ensemble_size (int): Number of ensemble members E.
            num_embeddings (int): Number of entries, e.g. participants.
            embedding_dim (int): Size D of an embedding.
            n_additional_inputs (int): Number of features of the additional inputs. 0: a plain table.
            dropout (float): Dropout rate on the embedding.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, num_embeddings, embedding_dim))
        if n_additional_inputs > 0:
            self.lin_ai = EnsembleLinear(ensemble_size, n_additional_inputs, embedding_dim)
            self.embedding_fusion = EnsembleLinear(ensemble_size, embedding_dim*2, embedding_dim)
        else:
            self.embedding_fusion = None
        self.dropout = nn.Dropout(p=dropout)
        nn.init.normal_(self.weight)

    def forward(self, indices: torch.Tensor, additional_inputs: list[torch.Tensor] = None) -> torch.Tensor:
        """Look up the embeddings.

        Args:
            indices (torch.Tensor, int, (E, B) or (B,)): Entry of every session.
            additional_inputs (list[torch.Tensor], (T, W, E, B, 1) per input): Signals that are constant over a session;
                only their first step is used. None: the table alone.

        Returns:
            embedding (torch.Tensor, float, (E, B, D)): Embedding of every session.
        """
        # indices: (E, B) -> (E, B, D) using per-ensemble advanced indexing
        if indices.dim() == 2:
            E_idx = torch.arange(self.weight.shape[0], device=self.weight.device).unsqueeze(1)  # (E, 1)
            embedded = self.weight[E_idx, indices]  # (E, B, D)
        else:
            # indices: (B,) -> (E, B, D)
            embedded = self.weight[:, indices]
        
        if additional_inputs is not None and self.embedding_fusion is not None:
            additional_inputs = torch.concat([a[0, 0] for a in additional_inputs], dim=-1)
            embedded_ai = torch.nn.functional.gelu(self.lin_ai(additional_inputs))
            embedded = torch.nn.functional.gelu(embedded)
            embedded = self.embedding_fusion(torch.concat((embedded, embedded_ai), dim=-1))   
            
        return self.dropout(embedded)


class EnsembleEmbeddingFusion(nn.Module):
    """Linear layer with independent parameters per ensemble member.

    Parameters have shape (ensemble_size, out_features, in_features).
    Forward uses einsum for vectorized computation across ensemble.
    """
    def __init__(self, ensemble_size: int, in_features: int, out_features: int):
        """Create the weights (E, out_features, in_features) and biases (E, out_features).

        Args:
            ensemble_size (int): Number of ensemble members E.
            in_features (int): Summed size of the embeddings to fuse.
            out_features (int): Size of the fused embedding.
        """
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, out_features))
        # Xavier uniform initialization
        nn.init.xavier_uniform_(self.weight.view(ensemble_size, out_features, in_features))

    def forward(self, *args) -> torch.Tensor:
        """Fuse several embeddings into one.

        Args:
            *args (torch.Tensor, float, (E, B, D_i) each): Embeddings, e.g. of the participant and the experiment.

        Returns:
            embedding (torch.Tensor, float, (E, B, out_features)): Fused embedding.
        """
        # args: each (E, B, F_i) -> concat along features -> (E, B, sum(F_i))
        # weight: (E, O, F), output: (E, B, O)
        x = torch.cat([torch.nn.functional.gelu(a) for a in args], dim=-1)
        return torch.einsum('eof,ebf->ebo', self.weight, x) + self.bias.unsqueeze(1)
    

class EnsembleRNNModule(nn.Module):
    """GRU module with independent parameters per ensemble member.
    
    Uses manual GRU cell implementation with einsum for vectorized
    computation across ensemble members.

    Input:  (within_ts, ensemble, batch, n_items, features)
    Output: (within_ts, ensemble, batch, n_items, 1)
    """
    def __init__(self, ensemble_size: int, input_size: int, embedding_size: int, dropout: float = 0.,
                 compiled_forward: bool = True, dt: float = 1., include_state: bool = True, include_bias: bool = True,
                 **kwargs):
        """Create the weights of one module: group-level features of the inputs and the state, individual-level gates on
        them, and the readout to the state update.

        Args:
            ensemble_size (int): Number of ensemble members E.
            input_size (int): Number of input signals, without the state.
            embedding_size (int): Size of the participant embedding; 0 for a module without individual differences.
            dropout (float): Dropout rate on the features.
            compiled_forward (bool): Compile the forward pass with torch.compile.
            dt (float): Time step by which every update is scaled.
            include_state (bool): The state is an input of its own update.
            include_bias (bool): The features have a constant.
            **kwargs (Any): Ignored.
        """
        super().__init__()

        proj_size = 8 + input_size + embedding_size

        self.input_size = input_size
        self.embedding_size = embedding_size
        self._compile = compiled_forward
        self.dropout = nn.Dropout(p=dropout)
        self.dt = dt
        self.include_state = include_state
        self.include_bias = include_bias
        self.use_module_gate = True  # False: the module gate is fixed to 1, only the feature gates switch (set_regularization)

        # Linear projection: (E, proj_size, input_size)
        self.weight_context = nn.Parameter(torch.empty(ensemble_size, proj_size, embedding_size))
        self.weight_feature = nn.Parameter(torch.empty(ensemble_size, proj_size, input_size+1))
        self.bias_feature = nn.Parameter(torch.zeros(ensemble_size, proj_size))
        nn.init.xavier_uniform_(self.weight_feature.view(ensemble_size, proj_size, input_size+1))
        if embedding_size > 0:  # modules without embedding (e.g. QLearning ground truth) have an empty context
            nn.init.xavier_uniform_(self.weight_context.view(ensemble_size, proj_size, embedding_size))

        # module gate -> individual on/off of the whole module (all its features at once)
        self.weight_module_gate = nn.Parameter(torch.empty(ensemble_size, 1, embedding_size))
        if embedding_size > 0:
            nn.init.xavier_uniform_(self.weight_module_gate.view(ensemble_size, 1, embedding_size))
        
        # GRU cell parameters: 3 gates (reset, update, new) x hidden_size
        self.weight_n = nn.Parameter(torch.empty(ensemble_size, 1, proj_size))
        nn.init.xavier_uniform_(self.weight_n.view(ensemble_size, 1, proj_size))

        # Output rescaling layer: learns to rescale bounded [-1,1] values
        # Shape: (E, 1, 1) - learnable scale per ensemble member
        self.weight_out_scale = nn.Parameter(torch.ones(ensemble_size, 1, 1))


        if compiled_forward:
            self._compiled_forward = torch.compile(self._uncompiled_forward, dynamic=True)

    def _uncompiled_forward(self, inputs: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        """Update the state over all within-trial steps.

        Args:
            inputs (torch.Tensor, float, (W, E, B, I, input_size + embedding_size)): Input signals, followed by the
                embedding.
            state (torch.Tensor | None, float, (W, E, B, I)): Current state; its last step is used. None: 0.

        Returns:
            output (torch.Tensor, float, (W, E, B, I, 1)): State after every within-trial step.
        """
        # inputs: (W, E, B, I, F)
        # state:  (W, E, B, I) — last row is current hidden state
        W, E, B, I, F = inputs.shape

        inputs = inputs.reshape(W, E, B * I, F)
        embedding = inputs[0, ..., self.input_size:]
        x = inputs[..., :self.input_size]
        h = state[-1].contiguous().reshape(E, B * I, 1) if self.include_state and state is not None else torch.zeros(E, B * I, 1, device=inputs.device)

        # context computation -> individual mechanism activation
        # no dropout on the gates (the embedding and the group-level features keep theirs)
        context = self.compute_gates(embedding)
        # (E, B*I, 1); no dropout: would switch the whole module off at random
        module_gate = self.compute_module_gate(embedding) if self.use_module_gate else torch.ones_like(embedding[..., :1])
        
        # GRU cell over within-trial timesteps
        outputs = []
        for t in range(W):
            
            # -------- GROUP LEVEL FEATURE COMPUTATION ---------            
            # include_state=False: this module's own state is never a valid
            # input to its dynamics -- not just at the first within-trial step
            # but at every step, so a W>1 module doesn't silently become
            # self-referential after step 0 while its output still accumulates.
            h_in = h if self.include_state else torch.zeros_like(h)
            x_t = torch.concat((x[t], h_in), dim=-1)
            y_t = torch.einsum('eoi,ebi->ebo', self.weight_feature, x_t)      # (E, B*I, proj)
            if self.include_bias:
                y_t = y_t + self.bias_feature.unsqueeze(1)
            y_t = self.dropout(torch.nn.functional.gelu(y_t))
            
            # -------- INDIVIDUAL LEVEL FEATURE EXTRACTION ---------
            y_t = y_t * context
            
            # New candidate
            n = torch.einsum('ego,ebo->ebg', self.weight_n, y_t) * module_gate       # (E, B*I, 1)

            # New hidden state: bounded + learnable rescaling
            h = h + self.dt * n
            if self.training:
                h = h + OUTPUT_NOISE * torch.randn_like(h)
            
            outputs.append(h)
            
        output = torch.stack(outputs)              # (W, E, B*I, H)
        return output.reshape(W, E, B, I, 1)

    def compute_gates(self, embedding: torch.Tensor) -> torch.Tensor:
        """Individual-level gates on the group-level features.

        Args:
            embedding (torch.Tensor, float, (E, N, embedding_size)): Embedding of each of N samples.

        Returns:
            gates (torch.Tensor, float, (E, N, n_features)): Values in [0, 1]; 0 switches a feature off for that
                individual.
        """
        return self.hard_gate(torch.einsum('eoi,ebi->ebo', self.weight_context, embedding))

    def compute_module_gate(self, embedding: torch.Tensor) -> torch.Tensor:
        """Individual-level gate of the whole module.

        Args:
            embedding (torch.Tensor, float, (E, N, embedding_size)): Embedding of each of N samples.

        Returns:
            gate (torch.Tensor, float, (E, N, 1)): Value in [0, 1]; 0 switches the module off for that individual.
        """
        return self.hard_gate(torch.einsum('eoi,ebi->ebo', self.weight_module_gate, embedding))

    @staticmethod
    def hard_gate(x: torch.Tensor) -> torch.Tensor:
        """Hard sigmoid with the gradient of the sigmoid: exact 0 and 1 in the forward pass, gradient sigmoid'(x)
        everywhere, so that closed gates can reopen.

        Args:
            x (torch.Tensor, float, any): Values before the gate.

        Returns:
            gate (torch.Tensor, as x): Values in [0, 1].
        """
        soft = torch.sigmoid(x)
        hard = torch.nn.functional.hardsigmoid(x)
        return hard + (soft - soft.detach())


    def forward(self, inputs: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        """Run the compiled or uncompiled forward pass (see ``_uncompiled_forward``).

        Args:
            inputs (torch.Tensor, float, (W, E, B, I, input_size + embedding_size)): Input signals, followed by the
                embedding.
            state (torch.Tensor | None, float, (W, E, B, I)): Current state.

        Returns:
            output (torch.Tensor, float, (W, E, B, I, 1)): State after every within-trial step.
        """
        if self._compile:
            return self._compiled_forward(inputs, state)
        else:
            return self._uncompiled_forward(inputs, state)
           
            
class BaseModel(nn.Module):
    
    def __init__(self, spice_config: SpiceConfig, n_actions: int, n_participants: int = 1, n_experiments: int = 1,
                 n_items: int = None, n_reward_features: int = None, ensemble_size: int = 1, embedding_size: int = 32,
                 dropout: float = 0., use_sindy: bool = False, sindy_polynomial_degree: int = 1,
                 sindy_alpha: float = 1e-4, fit_sindy: bool = True, device: torch.device = torch.device('cpu'),
                 compiled_forward: bool = True, batch_first: bool = True, **kwargs):
        """Create the memory states and the modules of the config.

        Args:
            spice_config (SpiceConfig): Modules, memory states and inputs of the model.
            n_actions (int): Number of observable actions A.
            n_participants (int): Number of participants P; 1 pools all participants.
            n_experiments (int): Number of experiments X; 1 pools all experiments.
            n_items (int): Number of internal items I. None: n_actions.
            n_reward_features (int): Number of reward columns. None: n_actions.
            ensemble_size (int): Number of ensemble members E.
            embedding_size (int): Size of the participant embedding.
            dropout (float): Dropout rate of the modules and embeddings.
            use_sindy (bool): Run forward passes through the equations instead of the RNN.
            sindy_polynomial_degree (int): Highest polynomial degree of the candidate terms.
            sindy_alpha (float): Strength of the ridge penalty in the closed-form solve.
            fit_sindy (bool): Compute the SINDy losses while the RNN trains.
            device (torch.device): Device of the model.
            compiled_forward (bool): Compile the forward pass of the modules with torch.compile.
            batch_first (bool): Data come as (E, B, T, W, F) instead of (T, W, E, B, F).
            **kwargs (Any): Ignored.
        """
        super().__init__()

        # Dimension Dictionary:
        # T: TRIAL
        # W: WITHIN_TRIAL_TIMESTEPS
        # E: ENSEMBLE MEMBERS
        # B: BATCH
        # F: FEATURES
        # I: ITEMS
        # A: ACTIONS
        # P: PARTICIPANTS
        # X: EXPERIMENTS
        # C: CANDIDATE TERMS
        
        # define general network parameters
        self.spice_config = spice_config
        self.device = device
        self.batch_first = batch_first
        self.n_actions = n_actions
        self.n_reward_features = n_reward_features if n_reward_features is not None else n_actions
        self.embedding_size = embedding_size
        self.n_participants = n_participants
        self.n_experiments = n_experiments
        self.n_sessions = n_participants * n_experiments
        self.use_sindy = use_sindy
        self.ridge_mode = False
        # memory states written by a discovered module in call_module; filled during the forward pass
        # and used as the Stage-2 refit targets. States written only by fixed modules or set by hand in
        # forward() are never added. discovered_item_mask[state] marks, per item, whether the last write
        # in the current forward pass came from a discovered module (reset in init_forward_pass).
        self.discovered_states = set()
        self.discovered_item_mask = {}
        self.ridge_sample_mask = None  # (E, B) validity of the current ridge chunk; None = all valid
        self._ridge_accumulators = {}
        self.n_items = n_items if n_items is not None else n_actions
        self.ensemble_size = ensemble_size
        self.compiled_forward = compiled_forward
        self.fit_sindy = fit_sindy
        self.dropout = dropout

        # session recording; used for sindy training; training variables start with 'x' and control parameters with 'c'
        self.recording = {}
        self.submodules_rnn = nn.ModuleDict()
        self.embedding_fusion = lambda *embeddings: torch.cat(embeddings, dim=-1)
        self.total_embedding_size = 0

        # Differentiable SINDy coefficients
        self.sindy_polynomial_degree = sindy_polynomial_degree
        self.sindy_coefficients = nn.ParameterDict()
        self.sindy_coefficients_presence = {}  # Binary masks to permanently zero out coefficients
        self.sindy_coefficients_prior_mask = {}  # Theory-driven masks (e.g. binary^2=0); never reset by pruning
        self.sindy_candidate_terms = {}
        self.sindy_degree_weights = {}  # Weights of the ridge penalty, by polynomial degree
        self.sindy_pruning_patience_counters = {}  # Patience counters for thresholding
        self.sindy_specs = {}  # sindy-specific specifications for each module (e.g. include_bias, interaction_only, ...)
        self.sindy_damping_raw = nn.ParameterDict()  # Per-module learnable damping: sigmoid(raw) -> gamma in (0,1)
        self.sindy_alpha = sindy_alpha
        
        # Learnable initial state values: for memory_state entries set to None,
        # create per-participant learnable parameters instead of fixed scalars.
        self.learnable_initial_values = nn.ParameterDict()
        for key, val in self.spice_config.memory_state.items():
            if val is None:
                self.learnable_initial_values[key] = nn.Parameter(
                    torch.zeros(self.ensemble_size, self.n_participants)
                )

        # Setup initial values of RNN
        self.sindy_loss_reg = torch.tensor(0, requires_grad=True, device=device, dtype=torch.float32)
        self.gate_loss = torch.tensor(0, requires_grad=True, device=device, dtype=torch.float32)
        self._modules_gate_penalized = set()
        self.sindy_loss_fit = torch.tensor(0, requires_grad=True, device=device, dtype=torch.float32)
        self.state = None
        self.gate_norm = 'l1'  # Stage 1 penalty norm on the individual-level gates (set_regularization)
        self.init_state()  # initial memory state

        # gradient checkpointing of the trials a model runs through run_trial (set by fit_spice for Stage 1)
        self.checkpoint_trials = False
        
        # setup default modules from config
        self.setup_modules_from_config()
        
    def forward(self, inputs: torch.Tensor, state: dict[str, torch.Tensor] | None):
        """Forward pass over all trials; to be written by every model.

        Args:
            inputs (torch.Tensor, float, (B, T, W, F) or (E, B, T, W, F)): Input features, xs of a SpiceDataset.
            state (dict[str, torch.Tensor] | None, (W, E, B, I) per state): Memory states to start from. None: initial
                states.

        Raises:
            NotImplementedError: Always; subclasses replace this method and return the logits and the final state.
        """
        raise NotImplementedError('This method is not implemented.')
    
    def init_forward_pass(self, inputs: torch.Tensor, prev_state: Dict[str, torch.Tensor]) -> SpiceSignals:
        """Prepare a forward pass: split the inputs into named signals, reset the losses and set the memory states. NaN
        in the inputs (padding) becomes 0.

        Args:
            inputs (torch.Tensor, float, (B, T, W, F) or (E, B, T, W, F)): Input features, xs of a SpiceDataset.
            prev_state (Dict[str, torch.Tensor], (W, E, B, I) per state): Memory states to start from. None: initial
                states.

        Returns:
            spice_signals (SpiceSignals, (T, W, E, B, n) per signal, ids (E, B), logits (T, 1, E, B, A)): Actions,
                feedback, additional inputs, ids, masks of the valid steps and trials, and logits filled with 0.

        Raises:
            ValueError: If the number of additional inputs differs from the config.
        """
        # Promote 4D -> 5D by adding ensemble dimension
        if inputs.dim() == 4:
            # (B, T, W, F) -> (E, B, T, W, F)
            if self.batch_first:
                inputs = inputs.unsqueeze(0).expand(self.ensemble_size, -1, -1, -1, -1)
            else:
                # (T, W, B, F) -> (T, W, E, B, F)
                inputs = inputs.unsqueeze(2).expand(-1, -1, self.ensemble_size, -1, -1)

        # canonical shape: (outer_ts, within_ts, ensemble, batch, features)
        if self.batch_first:
            inputs = inputs.permute(2, 3, 0, 1, 4)  # (E, B, T, W, F) -> (T, W, E, B, F)

        self.sindy_loss_reg = torch.tensor(0, requires_grad=True, device=self.device, dtype=torch.float32)
        self.gate_loss = torch.tensor(0, requires_grad=True, device=self.device, dtype=torch.float32)
        self._modules_gate_penalized = set()
        self.sindy_loss_fit = torch.tensor(0, requires_grad=True, device=self.device, dtype=torch.float32)
        self.discovered_item_mask = {}

        spice_signals = SpiceSignals()

        # members sharing one copy of the data (an expanded view, stride 0): the steps below work on that copy
        # and expand the result again -- on the view, every out-of-place op would write out one copy per member
        n_members = inputs.shape[2]
        shared_data = n_members > 1 and inputs.stride(2) == 0
        if shared_data:
            inputs = inputs[:, :, :1]

        # valid (non-padded) steps, before padding is zeroed: [outer_ts, within_ts, ensemble, batch, 1]
        spice_signals.mask_valid_steps = ~torch.isnan(inputs[..., :self.n_actions].sum(dim=-1, keepdim=True))

        inputs = inputs.nan_to_num(0.)

        if shared_data:
            spice_signals.mask_valid_steps = spice_signals.mask_valid_steps.expand(-1, -1, n_members, -1, -1)
            inputs = inputs.expand(-1, -1, n_members, -1, -1)

        # create a mask of valid trials: [outer_ts, ensemble, batch, 1]
        spice_signals.mask_valid_trials = inputs[:, :, :, :, :self.n_actions].sum(dim=(1, 4)).unsqueeze(-1) > 0

        reward_end = self.n_actions + self.n_reward_features

        # item-specific signals: [outer_ts, within_ts, ensemble, batch, n_actions/n_rewards]
        spice_signals.actions = inputs[:, :, :, :, :self.n_actions].float()
        spice_signals.feedback = inputs[:, :, :, :, self.n_actions:reward_end].float()

        # additional signals: [outer_ts, within_ts, ensemble, batch, n_additional]
        if len(self.spice_config.additional_inputs) > 0:
            spice_signals.additional_inputs = {}
            additional_inputs = inputs[:, :, :, :, reward_end:-5].float()
            if additional_inputs.shape[-1] != len(self.spice_config.additional_inputs):
                raise ValueError(f"The number of additional inputs in the inputs tensor (dim=-1; index={reward_end}:-5) is different from the list of additional inputs given in SpiceConfig.") 
            for index_ai, ai in enumerate(self.spice_config.additional_inputs):
                spice_signals.additional_inputs[ai] = additional_inputs[..., index_ai].unsqueeze(-1)

        # static identifiers — (E, B) shaped
        spice_signals.time_trial = inputs[0, :, :, :, -5].int()       # [within_ts, ensemble, batch]
        spice_signals.trials = inputs[:, 0, :, :, -4].int()           # [outer_ts, ensemble, batch]
        spice_signals.blocks = inputs[0, 0, :, :, -3].int()           # [outer_ts, ensemble, batch]
        spice_signals.experiment_ids = self.map_experiment_ids(inputs[0, 0, :, :, -2].int())   # [ensemble, batch]
        spice_signals.participant_ids = self.map_participant_ids(inputs[0, 0, :, :, -1].int())  # [ensemble, batch]

        # use previous state or initialize state if not given
        if prev_state is not None:
            self.set_state(prev_state)
        else:
            self.init_state(batch_size=inputs.shape[3], within_ts=inputs.shape[1])

            # Override learnable initial states with per-participant values
            if self.learnable_initial_values:
                W = inputs.shape[1]
                E_idx = torch.arange(self.ensemble_size, device=self.device).unsqueeze(1)
                for key, param in self.learnable_initial_values.items():
                    init_val = param[E_idx, spice_signals.participant_ids]  # [E, B]
                    self.state[key] = init_val.unsqueeze(0).unsqueeze(-1).expand(
                        W, -1, -1, self.n_items,
                    ).clone()

        # output signals
        spice_signals.trials = torch.arange(inputs.shape[0], device=self.device)
        spice_signals.logits = torch.zeros((inputs.shape[0], 1, self.ensemble_size, inputs.shape[3], self.n_actions), device=self.device)

        return spice_signals

    def run_trial(self, trial_step: Callable, *args) -> torch.Tensor:
        """Run one trial of the model's forward loop, which reads and writes self.state (via ``call_module``).

        With self.checkpoint_trials, while the model trains with gradients, the trial runs under gradient checkpointing:
        its intermediate results are not kept for the backward pass but recomputed in it from the state the trial
        started with. The gradients are the same (dropout draws are reproduced), the memory of the backward pass shrinks
        from all trials to one. The state carried into the trial is its last within-trial step (the step ``call_module``
        carries over), expanded over the within-trial steps.

        Args:
            trial_step (Callable): Function of one trial that returns its logits.
            *args (Any): Arguments of `trial_step`.

        Returns:
            logits (torch.Tensor, float, as returned by `trial_step`): Logits of the trial.
        """
        if not (self.checkpoint_trials and self.training and torch.is_grad_enabled()):
            return trial_step(*args)

        # only the last within-trial step is carried over: a copy of it, so the previous trial's full
        # within-trial trajectory is not kept alive for the backward pass (same for the item mask, read by Stage 2)
        carried = {key: value[-1:].clone() for key, value in self.state.items()}
        within_ts = {key: value.shape[0] for key, value in self.state.items()}
        penalized = set(self._modules_gate_penalized)
        item_mask = {key: (value[-1:].clone(), value.shape[0]) for key, value in self.discovered_item_mask.items()}

        def step(carried: dict[str, torch.Tensor], gate_loss: torch.Tensor, sindy_loss_reg: torch.Tensor,
                 sindy_loss_fit: torch.Tensor) -> tuple:
            """One trial as a function of its inputs only: everything it reads from or writes to the model is passed in
            and returned. The attributes of the model are restored at the end, also after an error.

            Args:
                carried (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states before the trial.
                gate_loss (torch.Tensor, float, scalar): Gate penalty so far.
                sindy_loss_reg (torch.Tensor, float, scalar): SINDy loss of the RNN so far.
                sindy_loss_fit (torch.Tensor, float, scalar): SINDy loss of the coefficients so far.

            Returns:
                outputs (tuple): Logits, memory states, the three losses, the modules whose gates are already penalized
                    and the item masks, after the trial.
            """
            # the recomputation in the backward pass has to see the same model attributes as the first pass,
            # and must not change them: set them from the arguments, restore them afterwards
            attributes = (self.state, self.gate_loss, self.sindy_loss_reg, self.sindy_loss_fit,
                          self._modules_gate_penalized, self.discovered_item_mask)
            try:
                self.state = {key: value.expand(within_ts[key], *value.shape[1:]) for key, value in carried.items()}
                self.gate_loss, self.sindy_loss_reg, self.sindy_loss_fit = gate_loss, sindy_loss_reg, sindy_loss_fit
                self._modules_gate_penalized = set(penalized)
                self.discovered_item_mask = {key: last.expand(w, *last.shape[1:]) for key, (last, w) in item_mask.items()}
                logits = trial_step(*args)
                return (logits, dict(self.state), self.gate_loss, self.sindy_loss_reg, self.sindy_loss_fit,
                        set(self._modules_gate_penalized), dict(self.discovered_item_mask))
            finally:
                (self.state, self.gate_loss, self.sindy_loss_reg, self.sindy_loss_fit,
                 self._modules_gate_penalized, self.discovered_item_mask) = attributes

        (logits, self.state, self.gate_loss, self.sindy_loss_reg, self.sindy_loss_fit,
         self._modules_gate_penalized, self.discovered_item_mask) = torch.utils.checkpoint.checkpoint(
            step, carried, self.gate_loss, self.sindy_loss_reg, self.sindy_loss_fit, use_reentrant=False)
        return logits

    def map_participant_ids(self, participant_ids: torch.Tensor) -> torch.Tensor:
        """Map the participant ids of the dataset onto the participants of the model. A model with n_participants == 1
        is a pooled model: every session belongs to participant 0.

        Args:
            participant_ids (torch.Tensor, int, any): Ids of the dataset.

        Returns:
            participant_ids (torch.Tensor, as given): Ids of the model.
        """
        if self.n_participants == 1:
            return torch.zeros_like(participant_ids)
        return participant_ids

    def map_experiment_ids(self, experiment_ids: torch.Tensor) -> torch.Tensor:
        """Map the experiment ids of the dataset onto the experiments of the model. A model with n_experiments == 1
        pools all experiments: every session belongs to experiment 0.

        Args:
            experiment_ids (torch.Tensor, int, any): Ids of the dataset.

        Returns:
            experiment_ids (torch.Tensor, as given): Ids of the model.
        """
        if self.n_experiments == 1:
            return torch.zeros_like(experiment_ids)
        return experiment_ids

    def post_forward_pass(self, spice_signals: SpiceSignals) -> SpiceSignals:
        """Bring the logits into the order of the data, in place.

        Args:
            spice_signals (SpiceSignals, logits: (T, 1, E, B, A)): Signals of the forward pass.

        Returns:
            spice_signals (SpiceSignals, logits: (E, B, T, 1, A) if batch_first): The same signals.
        """

        if self.batch_first:
            # (T, 1, E, B, A) -> (E, B, T, 1, A)
            spice_signals.logits = spice_signals.logits.permute(2, 3, 0, 1, 4)

        return spice_signals
    
    def init_state(self, batch_size: int = 1, within_ts: int = 1) -> dict[str, torch.Tensor]:
        """Set the memory states to their initial values. States that are learned (None in the config) start at 0 here;
        ``init_forward_pass`` sets each participant's value.

        Args:
            batch_size (int): Number of sessions B.
            within_ts (int): Number of within-trial steps W.

        Returns:
            state (dict[str, torch.Tensor], float, (W, E, B, I) per state): Memory states.
        """

        state = {
            key: torch.full(
                size=[within_ts, self.ensemble_size, batch_size, self.n_items],
                fill_value=val if val is not None else 0.,
                dtype=torch.float32, device=self.device,
            )
            for key, val in self.spice_config.memory_state.items()
        }

        self.set_state(state)
        return self.get_state()
        
    def set_state(self, state_dict: dict[str, torch.Tensor]):
        """Replace the memory states.

        Args:
            state_dict (dict[str, torch.Tensor], float, (W, E, B, I) per state): New memory states.
        """
        
        self.state = state_dict
      
    def get_state(self, detach: bool = False) -> dict[str, torch.Tensor]:
        """Return the memory states.

        Args:
            detach (bool): Cut the states off from the gradient.

        Returns:
            state (dict[str, torch.Tensor], float, (W, E, B, I) per state): Memory states.
        """
        
        state = self.state
        if detach:
            state = {key: state[key].detach() for key in state}

        return state
    
    def to(self, device: torch.device) -> Self:
        """Move the model with its masks, counters and losses, which are no parameters.

        Args:
            device (torch.device): Target device.

        Returns:
            self (Self): The model.
        """
        self.device = device
        super().to(device=device)
        self.sindy_loss_reg = self.sindy_loss_reg.to(device)
        self.sindy_loss_fit = self.sindy_loss_fit.to(device)
        # Move masks, weights, and patience counters to the correct device
        for module_name in self.sindy_coefficients_presence:
            self.sindy_coefficients_presence[module_name] = self.sindy_coefficients_presence[module_name].to(device)
            self.sindy_coefficients_prior_mask[module_name] = self.sindy_coefficients_prior_mask[module_name].to(device)
            self.sindy_degree_weights[module_name] = self.sindy_degree_weights[module_name].to(device)
            self.sindy_pruning_patience_counters[module_name] = self.sindy_pruning_patience_counters[module_name].to(device)

        return self
        
    def setup_embedding(self, num_embeddings: int, embedding_size: int = None, dropout: float = None,
                        target_embedding_size_fusion: int = None, n_additional_inputs: int = 0) -> EnsembleEmbedding:
        """Create an embedding, e.g. of the participants. From the second embedding on, ``call_module`` fuses them with
        a learned layer.

        Args:
            num_embeddings (int): Number of entries.
            embedding_size (int): Size of an embedding. None: the model's embedding_size.
            dropout (float): Dropout rate. None: the model's dropout.
            target_embedding_size_fusion (int): Size of the fused embedding. None: embedding_size.
            n_additional_inputs (int): Number of features mixed into the embedding.

        Returns:
            embedding (EnsembleEmbedding): The embedding layer.
        """
        if embedding_size is None:
            embedding_size = self.embedding_size
        if dropout is None:
            dropout = self.dropout
        self.setup_embedding_fusion(embedding_size=embedding_size, target_embedding_size=embedding_size if target_embedding_size_fusion is None else target_embedding_size_fusion)
        return EnsembleEmbedding(self.ensemble_size, num_embeddings, embedding_size, dropout=dropout, n_additional_inputs=n_additional_inputs)
    
    def setup_embedding_fusion(self, embedding_size: int, target_embedding_size: int):
        """Count the embedding and, if it is not the first one, create the layer that fuses all of them.

        Args:
            embedding_size (int): Size of the new embedding.
            target_embedding_size (int): Size of the fused embedding.
        """
        self.total_embedding_size += embedding_size
        # For a single embedding the default concat lambda suffices; for multiple
        # embeddings a learned linear layer fuses them in call_module().
        if self.total_embedding_size > embedding_size:
            self.embedding_fusion = EnsembleEmbeddingFusion(self.ensemble_size, self.total_embedding_size, target_embedding_size)

    def set_regularization(self, gate_norm: str = 'l1', dictionary_bias: bool = False, module_gate: bool = True):
        """Choose the Stage 1 regularization of the individual-level gates and the shared dictionary; call it after the
        modules exist.

        Args:
            gate_norm (str): Penalty norm on the module and feature gates: 'l1' or 'log' (concentrated gates).
            dictionary_bias (bool): The dictionary penalty covers the feature biases as well (concentrated offsets).
            module_gate (bool): Use the individual-level module gate. False fixes it to 1 (closing all feature gates
                still switches a module off) and drops it from the gate penalty.

        Raises:
            AssertionError: If `gate_norm` is unknown.
        """
        assert gate_norm in PENALTY_NORMS, f'gate_norm must be one of {PENALTY_NORMS}, not {gate_norm!r}'
        self.gate_norm = gate_norm
        self.dictionary_bias = dictionary_bias
        for rnn_module in self.submodules_rnn.values():
            rnn_module.use_module_gate = module_gate

    def dictionary_parameters(self, rnn_module: EnsembleRNNModule) -> List[torch.Tensor]:
        """The shared dictionary of one module: its feature weights, and with dictionary_bias its feature biases (if the
        module has a constant).

        Args:
            rnn_module (EnsembleRNNModule): Module.

        Returns:
            parameters (List[torch.Tensor], (E, n_features, input_size + 1) and (E, n_features)): One or two parameters.
        """
        parameters = [rnn_module.weight_feature]
        if getattr(self, 'dictionary_bias', False) and rnn_module.include_bias:
            parameters.append(rnn_module.bias_feature)
        return parameters

    def compute_dictionary_penalty(self) -> torch.Tensor:
        """Log penalty on the shared dictionary, averaged over its parameters and over the modules. It concentrates
        every feature on few inputs and, with the biases, offsets on few features.

        Returns:
            penalty (torch.Tensor, float, scalar): Penalty, not weighted.
        """
        penalties = []
        for rnn_module in self.submodules_rnn.values():
            parameters = torch.nn.utils.parameters_to_vector(self.dictionary_parameters(rnn_module))
            penalties.append(log_penalty(parameters).mean())
        return torch.stack(penalties).mean()

    def setup_modules_from_config(self, dropout: float = None):
        """Create all discovered modules and constants of the config.

        Args:
            dropout (float): Dropout rate of the modules. None: the model's dropout.
        """
        if dropout is None:
            dropout = self.dropout
            
        for module in self.spice_config.discovered_modules:
            self.setup_module(key_module=module, dropout=dropout)

        self.constants = nn.ModuleDict({
            key: EnsembleLinear(self.ensemble_size, self.embedding_size, 1)
            for key in self.spice_config.constants
        })
    
    def setup_module(self, key_module: str, input_size: int = None, embedding_size: int = None, dropout: float = None,
                     polynomial_degree: int = None, include_bias: bool = True, include_state: bool = True,
                     interaction_only: bool = False, dt: float = 1.):
        """Create a discovered module: its RNN and its library of candidate terms. An existing module of this name is
        replaced.

        A module steps along the within-trial axis W whenever its inputs have W > 1 rows. A module that updates once per
        trial in a model with W > 1 (e.g. a value updated at a stimulus onset followed by within-trial dynamics) takes
        one row of inputs and an action_mask marking the steps on which it updates (``call_module``); on the other steps
        its state holds, and Stage 2 leaves those steps out of its fit.

        Args:
            key_module (str): Name of the module.
            input_size (int): Number of input signals, without the state. None: as in the config.
            embedding_size (int): Size of the embedding. None: the model's embedding_size.
            dropout (float): Dropout rate. None: the model's dropout.
            polynomial_degree (int): Highest polynomial degree of the candidate terms. None: the model's degree.
            include_bias (bool): The RNN and the equation have a constant.
            include_state (bool): The state is an input of its own update. False: a stateless module.
            interaction_only (bool): Leave powers of single features out of the candidate terms.
            dt (float): Physical time step of one update. The RNN's and the equation's update are both scaled by it, so
                that coefficients read as rates per unit of time instead of shrinking with the step.
        """

        # GRU network
        if polynomial_degree is None:
            polynomial_degree = self.sindy_polynomial_degree

        if embedding_size is None:
            embedding_size = self.embedding_size

        if input_size is None:
            input_size = len(self.spice_config.discovered_modules[key_module])

        if dropout is None:
            dropout = self.dropout
        
        self.submodules_rnn[key_module] = EnsembleRNNModule(
            ensemble_size=self.ensemble_size, 
            input_size=input_size, 
            embedding_size=embedding_size, 
            dropout=dropout, 
            compiled_forward=self.compiled_forward, 
            dt=dt, 
            include_state=include_state, 
            include_bias=include_bias,
            )
        self.sindy_specs[key_module] = {}
        self.sindy_specs[key_module]['include_bias'] = include_bias
        self.sindy_specs[key_module]['interaction_only'] = interaction_only
        self.sindy_specs[key_module]['include_state'] = include_state
        self.sindy_specs[key_module]['polynomial_degree'] = polynomial_degree
        self.sindy_specs[key_module]['dt'] = dt
        self.setup_sindy_coefficients(key_module=key_module, polynomial_degree=polynomial_degree)
        
        # set name of each input variable which are then used in the library as features
        input_names = []
        if polynomial_degree > 0:
            start_index = 0
            end_index = np.argmax(
                np.array(
                    [('*' in term) or ('^' in term) for term in self.sindy_candidate_terms[key_module]]
                    )
                )
            if end_index == 0:
                end_index = len(self.sindy_candidate_terms[key_module])
            if self.sindy_specs[key_module]['include_bias']:
                start_index += 1
            if self.sindy_specs[key_module]['include_state']:
                input_names.append(key_module)
                start_index += 1
            input_names += self.sindy_candidate_terms[key_module][start_index:end_index]
        self.sindy_specs[key_module]['input_names'] = tuple(input_names)
        
    def call_module(self, key_module: str, key_state: Optional[str] = None, action_mask: torch.Tensor = None,
                    inputs: Union[torch.Tensor, Tuple[torch.Tensor]] = None, participant_embedding: torch.Tensor = None,
                    participant_index: torch.Tensor = None, experiment_embedding: torch.Tensor = None,
                    experiment_index: torch.Tensor = None) -> torch.Tensor:
        """Compute and store the next value of a memory state, or a constant per participant.

        Three kinds of modules (see SpiceConfig):
            - discovered (RNN / SINDy): `discovered_modules`; its own state enters implicitly.
            - fixed (hand-coded function): `fixed_modules`; called as function(*inputs) on every
              within-trial step, its own state has to be given explicitly as one of the inputs.
            - constant: `constants`; activation(FFN(embedding)), computed from the embeddings only
              (no inputs, action_mask or key_state). Call it once before the trial loop and pass it
              as input to other modules.

        Modules act on raw values and the memory holds raw values only: apply activations (e.g. a sigmoid for a learning
        rate) where the value is used, not on the module output -- SINDy cannot recover an equation behind a nonlinear
        output activation reliably.

        Where the action_mask is 0 the state holds its last value: the value of the last updated step of this call, else
        the state before the call. A mask over W therefore also masks within-trial padding (e.g.
        spice_signals.mask_valid_steps), and the carried-over state is the last valid step's. A state whose module ran
        on a single within-trial step (W = 1) while the state spans W > 1 steps is broadcast over them. Outside RNN
        training (SINDy branch, ridge solve, frozen RNN) a discovered module is computed only on the batch rows its mask
        updates (``active_rows``).

        Args:
            key_module (str): Name of the module.
            key_state (Optional[str]): Memory state the module reads and writes. None: a stateless module whose value is
                only returned.
            action_mask (torch.Tensor, 0/1, (E, B, I) or (W or 1, E, B, I)): Items and within-trial steps the module
                updates. None: all.
            inputs (Union[torch.Tensor, Tuple[torch.Tensor]], float, (W, E, B, I) each, or fewer dimensions): Input
                signals in the order of the config; broadcast to the full shape.
            participant_embedding (torch.Tensor, float, (E, B, D)): Embedding of the participants. None: an empty one.
            participant_index (torch.Tensor, int, (E, B)): Participant of every session. None: 0.
            experiment_embedding (torch.Tensor, float, (E, B, D)): Embedding of the experiments. None: an empty one.
            experiment_index (torch.Tensor, int, (E, B)): Experiment of every session. None: 0.

        Returns:
            next_value (torch.Tensor, float, (W, E, B, I); (1, E, B, 1) for a constant): Value after every within-trial
                step.

        Raises:
            ValueError: If the module is unknown, or neither a state nor inputs are given.
            KeyError: If `key_state` is not a memory state.
        """

        E = self.ensemble_size
        B = self.state[list(self.state.keys())[0]].shape[2]
        I = self.n_items
        W = 1  # corrected after inputs processing

        if participant_embedding is None:
            participant_embedding = torch.zeros(E, B, 0, dtype=torch.float32, device=self.device)
        if experiment_embedding is None:
            experiment_embedding = torch.zeros(E, B, 0, dtype=torch.float32, device=self.device)

        if key_module in self.constants:
            return self.compute_constant(key_module, self.embedding_fusion(participant_embedding, experiment_embedding))

        is_discovered = key_module in self.submodules_rnn
        is_fixed = key_module in self.spice_config.fixed_modules
        if not (is_discovered or is_fixed):
            raise ValueError(f'Invalid module key {key_module}.')

        if key_state is not None:
            if key_state not in self.state:
                raise KeyError(f"key_state {key_state} is not in BaseModel's state ({list(self.state.keys())}).")
            if is_discovered:
                self.discovered_states.add(key_state)
        if key_state is not None and is_discovered and self.sindy_specs[key_module]['include_state']:
            value = self.get_state()[key_state]  # [W, E, B, I]
        else:
            # include_state=False: the module is stateless and starts from zeros, but still writes its
            # output to the state for tracking (e.g. Stage 2 shooting). Fixed modules get their own
            # state as an explicit input.
            value = None

        if inputs is None or (isinstance(inputs, tuple) and len(inputs) == 0):
            if value is None:
                raise ValueError("When using BaseModel.call_module you have to give at least a the state variable or inputs. Currently both are None.")
            inputs = torch.zeros((W, E, B, I, 0), dtype=torch.float32, device=self.device)
        elif isinstance(inputs, tuple):
            expanded = []
            for inp in inputs:
                if inp.shape[-1] == self.n_items:
                    pass
                elif inp.shape[-1] == 1 and self.n_items > 1:
                    inp = inp.expand(-1, -1, -1, self.n_items)
                expanded.append(inp.unsqueeze(-1))
            inputs = torch.cat(expanded, dim=-1)
        elif isinstance(inputs, torch.Tensor):
            if inputs.shape[-1] == self.n_items:
                    pass
            elif inputs.shape[-1] == 1 and self.n_items > 1:
                inputs = inputs.expand(-1, -1, -1, self.n_items)
            inputs = inputs.unsqueeze(-1)

        W = inputs.shape[0]

        # action mask as [W or 1, E, B, I] booleans
        if action_mask is not None:
            action_mask = (action_mask == 1)
            if action_mask.dim() == 3:
                action_mask = action_mask.unsqueeze(0)
            action_mask = action_mask.expand(-1, E, B, I)

        if participant_index is None:
            participant_index = torch.zeros(E, B, dtype=torch.int, device=self.device)
        if experiment_index is None:
            experiment_index = torch.zeros(E, B, dtype=torch.int, device=self.device)

        embedding = self.embedding_fusion(participant_embedding, experiment_embedding)
        embedding = embedding.view(1, E, B, 1, -1).expand(W, -1, -1, I, -1)  # [W, E, B, I, emb]
        
        # Replace NaN in inputs
        inputs = torch.nan_to_num(inputs, nan=0.0)
        
        if is_discovered:
            rows = self.active_rows(key_module, action_mask)
            arguments = (key_module, inputs, embedding, value, participant_index, experiment_index, action_mask,
                         self.ridge_sample_mask)
            if rows is None:
                next_value = self.compute_discovered(*arguments)
            else:
                # compute only the batch rows the module updates; the others hold their state (below)
                next_value = torch.zeros(inputs.shape[:-1], device=inputs.device)  # [W, E, B, I]
                if len(rows) > 0:
                    subset = [None if argument is None else argument.index_select(1 if argument.dim() == 2 else 2, rows)
                              for argument in arguments[1:]]
                    next_value = next_value.index_copy(2, rows, self.compute_discovered(key_module, *subset))

        else:
            # fixed module: hand-coded function of the inputs (in the order of its input labels)
            function = self.spice_config.fixed_modules[key_module][0]
            next_value = function(*inputs.unbind(dim=-1))  # [W, E, B, I]

        # SINDy loss (uses unclipped values, last within-trial step)
        if (self.fit_sindy
            and key_module in self.submodules_rnn
            and self.training
            and not self.use_sindy
            and participant_index is not None
            ):
            value_0 = value[-1].unsqueeze(0) if value is not None else torch.zeros(1, E, B, I, device=self.device)
            sindy_loss_reg, sindy_loss_fit = self.compute_sindy_loss_for_module(
                    module_name=key_module,
                    h_current=torch.concat((value_0, next_value[:-1])),
                    h_next_rnn=next_value,
                    controls=inputs,#.detach(),
                    action_mask=action_mask,
                    participant_ids=participant_index,
                    experiment_ids=experiment_index,
                    polynomial_degree=self.sindy_polynomial_degree,
                )
            self.sindy_loss_reg = self.sindy_loss_reg + sindy_loss_reg
            self.sindy_loss_fit = self.sindy_loss_fit + sindy_loss_fit

        # clip discovered dynamics to a specific range; fixed modules keep the range of their equation
        if is_discovered:
            next_value = torch.clip(input=next_value, min=-1e1, max=1e1)

        if action_mask is not None:
            previous_value = self.get_state()[key_state][-1] if key_state is not None else torch.zeros(E, B, I, device=self.device)
            next_value = self.hold_unmasked(next_value, action_mask, previous_value)

        if key_state is not None:
            written = action_mask.expand_as(next_value) if action_mask is not None else torch.ones_like(next_value, dtype=torch.bool)
            W_state = self.state[key_state].shape[0]
            if next_value.shape[0] == 1 and W_state > 1:
                # a single-step update of a state that spans W steps holds over all of them
                next_value = next_value.expand(W_state, -1, -1, -1)
                written = written.expand(W_state, -1, -1, -1)
            self.state[key_state] = next_value
            # per item and step: was the last write to this state made by a discovered module?
            previous = self.discovered_item_mask.get(key_state, torch.zeros_like(next_value, dtype=torch.bool))
            self.discovered_item_mask[key_state] = torch.where(written, is_discovered, previous)

        return next_value  # [W, E, B, I]
    
    def active_rows(self, key_module: str, action_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Batch rows a discovered module has to compute: those its action_mask updates on any step, member or item.

        Args:
            key_module (str): Name of the module.
            action_mask (Optional[torch.Tensor], 0/1, (W or 1, E, B, I)): Items and steps the module updates.

        Returns:
            rows (Optional[torch.Tensor], int, (n_active,)): Indices of the rows. None: compute every row -- without a
                mask, when all rows are active, and while the module's RNN trains (its dropout draws depend on the
                number of rows).
        """
        if action_mask is None:
            return None
        if not (self.use_sindy or self.ridge_mode or not self.submodules_rnn[key_module].training):
            return None
        active = action_mask.any(dim=3).any(dim=1).any(dim=0)  # (B,)
        if bool(active.all()):
            return None
        return active.nonzero().squeeze(-1)

    def compute_discovered(self, key_module: str, inputs: torch.Tensor, embedding: torch.Tensor,
                           value: Optional[torch.Tensor], participant_index: torch.Tensor,
                           experiment_index: torch.Tensor, action_mask: Optional[torch.Tensor],
                           ridge_sample_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Next value of a discovered module, from its RNN or its equation; in ridge mode it also collects the data of
        the ridge solve.

        Args:
            key_module (str): Name of the module.
            inputs (torch.Tensor, float, (W, E, B, I, n_controls)): Input signals.
            embedding (torch.Tensor, float, (W, E, B, I, D)): Embedding of the participants (and experiments).
            value (Optional[torch.Tensor], float, (W, E, B, I)): Current state. None: a stateless module.
            participant_index (torch.Tensor, int, (E, B)): Participant of every session.
            experiment_index (torch.Tensor, int, (E, B)): Experiment of every session.
            action_mask (Optional[torch.Tensor], bool, (W or 1, E, B, I)): Items and steps the module updates. None:
                all.
            ridge_sample_mask (Optional[torch.Tensor], bool, (E, B)): Valid samples of the ridge solve. None: all.

        Returns:
            next_value (torch.Tensor, float, (W, E, B, I)): Value after every within-trial step.
        """
        W, E, B, I = inputs.shape[:4]
        if not self.use_sindy or self.ridge_mode:
            # penalty on the individual-level gates (time-invariant -> once per forward pass and module);
            # gates are non-negative, so for 'l1' their mean is the L1 norm
            rnn_module = self.submodules_rnn[key_module]
            if self.training and rnn_module.embedding_size > 0 and key_module not in self._modules_gate_penalized:
                gates = rnn_module.compute_gates(embedding[0, :, :, 0])  # (E, B, n_features)
                if self.gate_norm == 'log':
                    gates = log_penalty(gates)
                gate_loss = gates.mean()
                if rnn_module.use_module_gate:
                    module_gate = rnn_module.compute_module_gate(embedding[0, :, :, 0])  # (E, B, 1)
                    gate_loss = gate_loss + (log_penalty(module_gate) if self.gate_norm == 'log' else module_gate).mean()
                self.gate_loss = self.gate_loss + gate_loss / len(self.submodules_rnn)
                self._modules_gate_penalized.add(key_module)

            # Get RNN module prediction
            inputs_rnn = torch.cat((inputs, embedding), dim=-1)  # [W, E, B, I, feat+emb]
            next_value = self.submodules_rnn[key_module](inputs_rnn, state=value).squeeze(-1)  # [W, E, B, I]
            if self.ridge_mode:
                # Accumulate this chunk's normal-equation contribution for sindy coefficients.
                # h_current must be the per-step preceding value (value[-1] for w=0,
                # next_value[w-1] for w>0), matching compute_sindy_loss_for_module below --
                # `value` alone is the constant state entering this call, wrong
                # for every w>0 whenever W>1 (within-trial dynamics).
                value_0 = value[-1].unsqueeze(0) if value is not None else torch.zeros(1, E, B, I, device=self.device)
                self.sindy_ridge_accumulate(
                    key_module=key_module,
                    participant_ids=participant_index,
                    experiment_ids=experiment_index,
                    h_next=next_value,
                    h_current=torch.concat((value_0, next_value[:-1])),
                    controls=inputs,
                    sample_mask=ridge_sample_mask,
                    action_mask=action_mask,
                )
        
        if self.use_sindy:
            # Get SINDy module prediction — operates per within-trial step
            next_value = torch.zeros((inputs.shape[:-1]), device=inputs.device)  # [W, E, B, I]
            if value is not None:
                next_value_t = value[-1]  # [E, B, I]
            else:
                next_value_t = torch.zeros(E, B, I, device=self.device)
            for timestep in range(inputs.shape[0]):
                next_value_t = self.forward_sindy(
                    h_current=next_value_t.unsqueeze(0), # [W=1, E, B, I, F=1]
                    key_module=key_module,
                    participant_ids=participant_index,
                    experiment_ids=experiment_index,
                    controls=inputs[timestep].unsqueeze(0),  # [W=1, E, B, I, F=n_controls]
                    polynomial_degree=self.sindy_polynomial_degree,
                ).squeeze(0)  # [E, B, I]
                next_value[timestep] += next_value_t

        return next_value

    @staticmethod
    def hold_unmasked(next_value: torch.Tensor, mask: torch.Tensor, previous_value: torch.Tensor) -> torch.Tensor:
        """Keep the new value where the mask is True; elsewhere hold the last kept value along W, or the previous value
        before the first kept step.

        Args:
            next_value (torch.Tensor, float, (W, E, B, I)): New values.
            mask (torch.Tensor, bool, broadcastable to next_value): Steps and items to update.
            previous_value (torch.Tensor, float, (E, B, I)): State before this call.

        Returns:
            value (torch.Tensor, float, (W, E, B, I)): Values after holding.
        """
        W = next_value.shape[0]
        mask = mask.expand_as(next_value)
        steps = torch.arange(1, W + 1, device=next_value.device).view(W, 1, 1, 1)
        last_kept = torch.cummax(torch.where(mask, steps, 0), dim=0).values             # 0: none kept yet
        candidates = torch.cat((previous_value.unsqueeze(0).expand(1, *next_value.shape[1:]), next_value), dim=0)
        return candidates.gather(0, last_kept)

    def compute_constant(self, key_module: str, embedding: torch.Tensor) -> torch.Tensor:
        """Constant of every participant: activation(FFN(embedding)).

        Args:
            key_module (str): Name of the constant.
            embedding (torch.Tensor, float, (E, B, D)): Embedding of the participants (and experiments).

        Returns:
            constant (torch.Tensor, float, (1, E, B, 1)): Constant of every session.
        """
        layer = self.constants[key_module]
        constant = torch.einsum('eoi,ebi->ebo', layer.weight, embedding) + layer.bias.unsqueeze(1)  # (E, B, 1)
        activation = self.spice_config.constants[key_module]
        if activation is not None:
            constant = activation(constant)
        return constant.unsqueeze(0)

    def setup_sindy_coefficients(self, key_module: str, polynomial_degree: int = None):
        """Create the candidate terms of a module, their coefficients (E, P, X, n_terms) and the masks and counters of
        the pruning.

        Args:
            key_module (str): Name of the module; its sindy_specs have to be set.
            polynomial_degree (int): Highest polynomial degree. None: the model's degree.
        """

        if polynomial_degree is None:
            polynomial_degree = self.sindy_polynomial_degree

        control_features = self.spice_config.discovered_modules[key_module]
        sindy_specs = self.sindy_specs[key_module]

        # Count features for this module: state + relevant controls
        n_state_features = 1  # Current state value
        n_control_features = len(control_features)
        n_total_features = n_state_features + n_control_features

        # Store library feature names
        feature_names = tuple([key_module]) + control_features
        self.sindy_candidate_terms[key_module] = get_library_feature_names(feature_names, polynomial_degree)

        # apply sindy_specs
        n_removed = 0
        if not sindy_specs['include_bias']:
            self.sindy_candidate_terms[key_module].remove('1')
            n_removed += 1

        if sindy_specs['interaction_only']:
            for index_term, term in enumerate(self.sindy_candidate_terms[key_module]):
                if '^' in term and not '*' in term:
                    self.sindy_candidate_terms[key_module].remove(term)
                    n_removed += 1

        if not sindy_specs['include_state']:
            terms_remove = []
            for index_term, term in enumerate(self.sindy_candidate_terms[key_module]):
                # match whole factors: an input named e.g. '<key_module>_distance' is not the state
                if key_module in [factor.split('^')[0] for factor in term.split('*')]:
                    terms_remove.append(term)
                    n_removed += 1
            for index_term, term in enumerate(terms_remove):
                self.sindy_candidate_terms[key_module].remove(term)

        # Compute library size
        n_library_terms = compute_library_size(n_total_features, polynomial_degree) - n_removed

        # Initialize coefficients: (E, P, X, terms)
        init_coeffs = torch.randn(self.ensemble_size, self.n_participants, self.n_experiments, n_library_terms) * 0.001
        self.sindy_coefficients[key_module] = nn.Parameter(init_coeffs)

        # Initialize mask to all ones (all coefficients active)
        self.sindy_coefficients_presence[key_module] = torch.ones(
            self.ensemble_size, self.n_participants, self.n_experiments, n_library_terms,
            dtype=torch.bool, device=self.device
        )

        # Initialize prior mask (theory-driven, never reset by pruning).
        # Always re-initialize here so the shape matches the current library;
        # mask_redundant_terms() runs after all setup_module() calls and
        # will set the correct mask entries afterward.
        self.sindy_coefficients_prior_mask[key_module] = torch.ones(
            self.ensemble_size, self.n_participants, self.n_experiments, n_library_terms,
            dtype=torch.bool, device=self.device
        )

        # Compute degree-based weights for coefficient penalty
        term_degrees = get_library_term_degrees(self.sindy_candidate_terms[key_module])
        degree_weights = torch.tensor([max(1,d*2) for d in term_degrees], dtype=torch.float32, device=self.device)
        self.sindy_degree_weights[key_module] = degree_weights

        # Initialize per-module damping: sigmoid(5.0) ≈ 0.993 (near no-damping)
        self.sindy_damping_raw[key_module] = nn.Parameter(
            torch.full((self.ensemble_size, self.n_participants, self.n_experiments), 5.0)
        )

        # Initialize patience counters to zero
        self.sindy_pruning_patience_counters[key_module] = torch.zeros(
            self.ensemble_size, self.n_participants, self.n_experiments, n_library_terms,
            dtype=torch.int32, device=self.device
        )
    
    def forward_sindy(self, h_current: torch.Tensor, key_module: str, participant_ids: torch.Tensor,
                      experiment_ids: torch.Tensor, controls: torch.Tensor, polynomial_degree: int) -> torch.Tensor:
        """Next state from the equation of a module.

        Args:
            h_current (torch.Tensor, float, (W, E, B, I)): Current state.
            key_module (str): Name of the module.
            participant_ids (torch.Tensor, int, (E, B)): Participant of every session.
            experiment_ids (torch.Tensor, int, (E, B)): Experiment of every session.
            controls (torch.Tensor, float, (W, E, B, I, n_controls)): Input signals.
            polynomial_degree (int): Highest polynomial degree.

        Returns:
            h_next_sindy (torch.Tensor, float, (W, E, B, I)): Next state.
        """
        E = self.ensemble_size
        B = participant_ids.shape[-1]

        # Advanced indexing: coefficients (E, P, X, terms) -> (E, B, terms)
        E_idx = torch.arange(E, device=self.device).unsqueeze(1)  # (E, 1)
        sindy_coeffs = self.sindy_coefficients[key_module][E_idx, participant_ids, experiment_ids]  # (E, B, terms)
        mask = self.sindy_coefficients_presence[key_module][E_idx, participant_ids, experiment_ids]  # (E, B, terms)

        # Apply sparsity mask
        sindy_coeffs = sindy_coeffs * mask.float()

        # Compute polynomial library — fold E*B for compatibility with compute_polynomial_library
        W = h_current.shape[0]
        I = h_current.shape[-1]
        h_folded = h_current.reshape(W, E * B, I)
        controls_folded = controls.reshape(W, E * B, I, -1)

        library_folded = compute_polynomial_library(
            h_folded,
            controls_folded,
            degree=polynomial_degree,
            feature_names=self.sindy_specs[key_module]['input_names'],
            library=self.sindy_candidate_terms[key_module],
        )  # (W, E*B, I, terms)

        library = library_folded.reshape(W, E, B, I, -1)  # (W, E, B, I, terms)

        # Compute predictions: library (W, E, B, I, C) @ coeffs (E, B, C) -> (W, E, B, I)
        dt = self.sindy_specs[key_module].get('dt', 1.)
        h_next_sindy = h_current + dt * torch.einsum('webic,ebc->webi', library, sindy_coeffs)

        return h_next_sindy
    
    def compute_sindy_loss_for_module(
        self,
        module_name: str,
        h_current: torch.Tensor,
        h_next_rnn: torch.Tensor,
        controls: torch.Tensor,
        action_mask: torch.Tensor,
        participant_ids: torch.Tensor,
        experiment_ids: torch.Tensor,
        polynomial_degree: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Difference between the RNN's update and the equation's update of one module, compared within every ensemble
        member. The two losses have the same value but different gradients.

        Args:
            module_name (str): Name of the module.
            h_current (torch.Tensor, float, (W, E, B, I)): Current state.
            h_next_rnn (torch.Tensor, float, (W, E, B, I)): Next state of the RNN.
            controls (torch.Tensor, float, (W, E, B, I, n_controls)): Input signals.
            action_mask (torch.Tensor, bool, (W or 1, E, B, I)): Items and steps the module updates. None: all.
            participant_ids (torch.Tensor, int, (E, B)): Participant of every session.
            experiment_ids (torch.Tensor, int, (E, B)): Experiment of every session.
            polynomial_degree (int): Highest polynomial degree.

        Returns:
            sindy_loss_reg (torch.Tensor, float, scalar): Gradients reach only the RNN: pulls it towards the current
                equations. Scaled by sindy_weight in the training loop.
            sindy_loss_fit (torch.Tensor, float, scalar): Gradients reach only the coefficients: fits the equations to
                the RNN. Not weighted, so that the balance of fit and L1 (sindy_alpha) does not depend on sindy_weight.
        """

        if module_name not in self.sindy_coefficients:
            zero = torch.tensor(0.0, device=self.device)
            return zero, zero

        # The equations read the RNN's state and controls as fixed data: their fit must not reach
        # the RNN through its inputs either (sindy_loss_reg detaches h_next_sindy anyway).
        h_next_sindy = self.forward_sindy(
            h_current=h_current.detach(),
            key_module=module_name,
            participant_ids=participant_ids,
            experiment_ids=experiment_ids,
            controls=controls.detach() if controls is not None else None,
            polynomial_degree=polynomial_degree,
        )  # [W, E, B, I]

        # Decoupled: diff_reg detaches the SINDy side (gradients → RNN only), diff_fit detaches
        # the RNN side (gradients → SINDy coefficients only).
        # Both h_next_rnn and h_next_sindy are h_current + dt*(...), so their raw
        # difference carries a factor of dt that gets squared away to dt^2 -- for
        # dt << 1 this silently attenuates sindy_weight by ~dt^2, well below any
        # value tuned for dt=1 modules. Divide by dt first to compare in rate space,
        # consistent with sindy_ridge_accumulate's target normalization.
        dt = self.sindy_specs[module_name].get('dt', 1.)
        diff_reg = ((h_next_rnn - h_next_sindy.detach()) / dt) ** 2  # gradients → RNN only
        diff_fit = ((h_next_rnn.detach() - h_next_sindy) / dt) ** 2  # gradients → SINDy coefficients only

        if action_mask is not None:
            action_mask = action_mask.expand_as(diff_reg)
            masked_diff_reg = torch.where(action_mask, diff_reg, 0)
            masked_diff_fit = torch.where(action_mask, diff_fit, 0)
            n_masked = action_mask.sum(dim=-1).clamp(min=1)  # (W, E, B)
        else:
            masked_diff_reg = diff_reg
            masked_diff_fit = diff_fit
            n_masked = diff_reg.shape[-1]

        n_modules = len(self.submodules_rnn)
        sindy_loss_reg = torch.clamp(torch.mean(masked_diff_reg.sum(dim=-1) / n_masked) / n_modules, max=100.0)
        sindy_loss_fit = torch.clamp(torch.mean(masked_diff_fit.sum(dim=-1) / n_masked) / n_modules, max=100.0)

        return sindy_loss_reg, sindy_loss_fit
    
    def reset_ridge_accumulators(self) -> None:
        """Forget the collected data of all modules. Call it once before the first chunk of a ridge solve
        (``sindy_ridge_accumulate``, ``sindy_ridge_finalize``)."""
        self._ridge_accumulators = {}

    def sindy_ridge_accumulate(self, key_module: str, participant_ids: torch.Tensor, experiment_ids: torch.Tensor,
                          h_next: torch.Tensor, h_current: torch.Tensor, controls: torch.Tensor,
                          sample_mask: torch.Tensor = None, action_mask: torch.Tensor = None) -> None:
        """Add one chunk of data to the normal equations of a module's ridge solve.

        The library of candidate terms A is computed for this chunk and its A^T A and A^T b are added up per participant
        and experiment. Accumulating chunks and then calling ``sindy_ridge_finalize`` is equivalent to solving on the
        whole dataset, without holding its forward pass in memory (needed for models with a large state per sample, e.g.
        the evidence grid of the DDM).

        Args:
            key_module (str): Name of the module.
            participant_ids (torch.Tensor, int, (E, B)): Participant of every sample.
            experiment_ids (torch.Tensor, int, (E, B)): Experiment of every sample.
            h_next (torch.Tensor, float, (W, E, B, I)): Next state of the RNN (target).
            h_current (torch.Tensor, float, (W, E, B, I)): Current state. None: 0.
            controls (torch.Tensor, float, (W, E, B, I, n_controls)): Input signals.
            sample_mask (torch.Tensor, bool, (E, B)): Valid samples; the others (e.g. NaN padding of one member's
                bootstrapped session) contribute nothing. None: all.
            action_mask (torch.Tensor, bool, (W or 1, E, B, I)): Items and steps the module updated; steps where it held
                the state contribute nothing. None: all.
        """
        W, E, B, I = h_next.shape
        P = self.n_participants
        X = self.n_experiments
        T = self.sindy_coefficients[key_module].shape[-1]

        if h_current is None:
            h_current = torch.zeros_like(h_next)

        library = compute_polynomial_library(
            h_current.reshape(W, B*E, I),
            controls.reshape(W, B*E, I, -1),
            degree=self.sindy_specs[key_module]['polynomial_degree'],
            feature_names=self.sindy_specs[key_module]['input_names'],
            library=self.sindy_candidate_terms[key_module],
        )  # (W, E*B, I, T)

        # Reshape to (W, E, B, I, T). float64: condition numbers of 1e8-1e13 are
        # routine here, and float32 can misreport such matrices as singular.
        library = library.reshape(W, E, B, I, T).double()
        dt = self.sindy_specs[key_module].get('dt', 1.)
        target = ((h_next - h_current) / dt).double()  # (W, E, B, I) -- per-unit-time rate, not per-step delta

        # Apply presence mask: zero out pruned library columns per (E, P, X) group
        # mask: (E, P, X, T) -> gather per-sample mask via participant/experiment ids
        E_idx = torch.arange(E, device=self.device).unsqueeze(1)  # (E, 1)
        presence_mask = self.sindy_coefficients_presence[key_module][E_idx, participant_ids, experiment_ids]  # (E, B, T)
        library = library * presence_mask.float().unsqueeze(0).unsqueeze(3)  # (1, E, B, 1, T) -> broadcasts to (W, E, B, I, T)

        # Zero out invalid samples entirely (library rows and targets)
        if sample_mask is None:
            sample_weight = torch.ones(E, B, device=self.device, dtype=library.dtype)
        else:
            sample_weight = sample_mask.to(device=self.device, dtype=library.dtype)  # (E, B)
        sample_weight = sample_weight.view(1, E, B, 1)
        if action_mask is not None:
            sample_weight = sample_weight * action_mask.to(dtype=library.dtype)
        sample_weight = sample_weight.expand(W, E, B, I)
        library = library * sample_weight.unsqueeze(-1)
        target = target * sample_weight

        # Build group index for each (ensemble, batch) sample -> (participant, experiment) pair
        # participant_ids, experiment_ids: (E, B)
        group_ids = (participant_ids * X + experiment_ids).long()  # (E, B)
        n_groups = P * X

        # Flatten W and I into the "samples" dimension per (E, B) pair
        # library: (W, E, B, I, T) -> (E, B, W*I, T)
        library = library.permute(1, 2, 0, 3, 4).reshape(E, B, W * I, T)
        # target: (W, E, B, I) -> (E, B, W*I, 1)
        target = target.permute(1, 2, 0, 3).reshape(E, B, W * I, 1)

        # Compute per-sample outer products and cross terms
        # AtA_samples: (E, B, T, T), Atb_samples: (E, B, T, 1)
        AtA_samples = library.transpose(-2, -1) @ library  # (E, B, T, T)
        Atb_samples = library.transpose(-2, -1) @ target   # (E, B, T, 1)

        # Scatter-accumulate into this module's persistent (E, n_groups, T, T) / (E, n_groups, T, 1)
        # accumulators, creating them on first use. Expand group_ids to broadcast: (E, B) -> (E, B, 1, 1)
        group_idx = group_ids.unsqueeze(-1).unsqueeze(-1)  # (E, B, 1, 1)

        # b^T b and the row count complete the sufficient statistics: with them,
        # RSS(c) = c^T A^T A c - 2 c^T A^T b + b^T b is computable in closed form
        # from the accumulators alone, with no forward pass. sindy_ridge_finalize
        # ignores both -- they exist for consumers that need absolute (not just
        # relative) residuals, e.g. the noise-scale estimate a Gaussian BIC needs.
        btb_samples = (target ** 2).sum(dim=2).squeeze(-1)  # (E, B)
        n_rows_samples = sample_weight.sum(dim=(0, 3))  # (E, B) rows that entered the solve
        sample_count = (n_rows_samples > 0).to(dtype=library.dtype)  # (E, B)

        accum = self._ridge_accumulators.get(key_module)
        if accum is None:
            accum = {
                'AtA': torch.zeros(E, n_groups, T, T, device=library.device, dtype=library.dtype),
                'Atb': torch.zeros(E, n_groups, T, 1, device=library.device, dtype=library.dtype),
                'count': torch.zeros(E, n_groups, device=library.device, dtype=library.dtype),
                'btb': torch.zeros(E, n_groups, device=library.device, dtype=library.dtype),
                'n_rows': torch.zeros(E, n_groups, device=library.device, dtype=library.dtype),
            }
            self._ridge_accumulators[key_module] = accum

        accum['AtA'].scatter_add_(1, group_idx.expand_as(AtA_samples), AtA_samples)
        accum['Atb'].scatter_add_(1, group_idx.expand_as(Atb_samples), Atb_samples)
        accum['count'].scatter_add_(1, group_ids, sample_count)
        accum['btb'].scatter_add_(1, group_ids, btb_samples)
        accum['n_rows'].scatter_add_(1, group_ids, n_rows_samples)

    def sindy_ridge_finalize(self, key_module: str, ridge_alpha: float = None) -> bool:
        """Solve the collected normal equations of a module per participant and experiment and write the result into its
        coefficients. Call it once per module after all chunks.

        Args:
            key_module (str): Name of the module.
            ridge_alpha (float): Strength of the ridge penalty. None: self.sindy_alpha.

        Returns:
            success (bool): False if the solve failed (e.g. a singular matrix, whose LinAlgError is caught here). True
                if it worked or no data were collected.
        """
        accum = self._ridge_accumulators.get(key_module)
        if accum is None:
            return True

        P = self.n_participants
        X = self.n_experiments
        T = self.sindy_coefficients[key_module].shape[-1]
        E = accum['AtA'].shape[0]
        alpha = ridge_alpha if ridge_alpha is not None else self.sindy_alpha

        AtA_accum = accum['AtA'].reshape(E, P, X, T, T)
        Atb_accum = accum['Atb'].reshape(E, P, X, T, 1)
        has_data = accum['count'].reshape(E, P, X) > 0  # (E, P, X)

        # Add ridge penalty: alpha * diag(degree_weights) + eps*I for numerical stability
        penalty_diag = torch.diag(alpha * self.sindy_degree_weights[key_module]).double()  # (T, T)
        penalty_diag += 1e-4 * torch.eye(T, device=AtA_accum.device, dtype=AtA_accum.dtype)
        AtA_accum = AtA_accum + penalty_diag  # broadcasts over (E, P, X)

        # Solve; return False on failure (singular matrix, etc.)
        try:
            if has_data.all():
                coefficients = torch.linalg.solve(AtA_accum, Atb_accum).squeeze(-1)
                self.sindy_coefficients[key_module].data.copy_(coefficients)
            else:
                coefficients = torch.linalg.solve(AtA_accum[has_data], Atb_accum[has_data]).squeeze(-1)
                self.sindy_coefficients[key_module].data[has_data] = coefficients.to(self.sindy_coefficients[key_module].dtype)
        except torch.linalg.LinAlgError:
            return False

        # Zero out pruned coefficients explicitly
        self.sindy_coefficients[key_module].data *= self.sindy_coefficients_presence[key_module].float()

        return True


    def sindy_coefficient_pruning(self, patience: int = 1, n_terms_pruning: int = None):
        """Remove the terms that have been below the threshold for `patience` calls of ``sindy_coefficient_patience`` in
        a row, separately for every member, participant and experiment.

        Args:
            patience (int): Calls in a row a coefficient must have been below the threshold.
            n_terms_pruning (int): Remove at most this many terms (the smallest ones) across all modules. None: all that
                qualify.
        """
        
        module_list = list(self.submodules_rnn.keys())
        
        # Collect all coefficients, masks, and patience counters across modules
        # Shape: [ensemble, n_participants, n_experiments, total_library_terms]
        all_coeffs_abs = torch.cat([self.sindy_coefficients[m].abs() for m in module_list], dim=-1)
        all_masks = torch.cat([self.sindy_coefficients_presence[m] for m in module_list], dim=-1)
        all_patience = torch.cat([self.sindy_pruning_patience_counters[m] for m in module_list], dim=-1)

        # Identify candidates: active coefficients that have exceeded patience (excluding protected terms)
        is_candidate = (all_patience >= patience) & (all_masks == 1)

        # For n_terms_pruning, only consider coefficients that exceed patience
        temp_coeffs = all_coeffs_abs.clone()
        temp_coeffs[~is_candidate] = torch.inf

        # Find k smallest per [participant, ensemble]
        n_terms_pruning = all_coeffs_abs.shape[-1] if n_terms_pruning is None else n_terms_pruning
        _, indices = torch.topk(temp_coeffs, min(n_terms_pruning, is_candidate.sum().item()), dim=-1, largest=False)
        # Shape: [n_participants, n_ensemble, k]

        # Create pruning mask
        pruning_mask = torch.zeros_like(all_coeffs_abs, dtype=torch.bool)
        pruning_mask.scatter_(dim=-1, index=indices, src=torch.ones_like(indices, dtype=torch.bool))
        pruning_mask &= is_candidate  # Safety: only cut actual candidates

        # Split back to modules and update
        start_idx = 0
        with torch.no_grad():
            for module in module_list:
                n_terms = self.sindy_coefficients[module].shape[-1]
                keep_mask = ~pruning_mask[..., start_idx:start_idx + n_terms]
                # Update the permanent mask
                self.sindy_coefficients_presence[module] &= keep_mask
                # Zero out the coefficients
                self.sindy_coefficients[module] *= keep_mask.float()
                # Reset patience counters for thresholded coefficients
                self.sindy_pruning_patience_counters[module] *= keep_mask.int()

                start_idx += n_terms
                
    def sindy_coefficient_patience(self, threshold: float):
        """Count for every active coefficient how many calls in a row it has been below the threshold.

        Args:
            threshold (float): Smallest |coefficient| that resets the counter to 0.
        """
        
        module_list = list(self.submodules_rnn.keys())
        
        # Collect all coefficients, masks, and patience counters across modules
        # Shape: [ensemble, n_participants, n_experiments, total_library_terms]
        all_coeffs_abs = torch.cat([self.sindy_coefficients[m].abs() for m in module_list], dim=-1)
        all_masks = torch.cat([self.sindy_coefficients_presence[m] for m in module_list], dim=-1)
        all_patience = torch.cat([self.sindy_pruning_patience_counters[m] for m in module_list], dim=-1)

        # Update patience counters for all coefficients (excluding protected terms)
        below_threshold = (all_coeffs_abs < threshold) & (all_masks == 1)
        all_patience = torch.where(
            below_threshold,
            all_patience + 1,  # increase patience counter by one if below threshold 
            torch.zeros_like(all_patience)  # Reset to 0 if above threshold
        )
        
        # Split back to modules and update patience counters for each module
        start_idx = 0
        for module in module_list:
            n_terms = self.sindy_coefficients[module].shape[-1]
            self.sindy_pruning_patience_counters[module] = all_patience[..., start_idx:start_idx + n_terms]
            start_idx += n_terms
            
    def count_sindy_coefficients(self, aggregate: bool = True) -> torch.Tensor:
        """Number of active coefficients. A state coefficient of about -1 cancels the identity of the update (the state
        drops out of the model) and is not counted.

        Args:
            aggregate (bool): Count in the ensemble-averaged equations instead of each member's.

        Returns:
            counts (torch.Tensor, float, (P, X) with `aggregate`, else (E, P, X)): Active coefficients per participant
                and experiment.
        """
        sindy_coefs = self.get_sindy_coefficients(aggregate=aggregate)
        coefficients = torch.zeros(sindy_coefs[next(iter(self.submodules_rnn))].shape[:-1], device=self.device)
        for module in self.submodules_rnn:
            coefficients += (sindy_coefs[module] != 0).sum(dim=-1)
            if self.sindy_specs[module]['include_state']:
                # a state coefficient of ~-1 cancels the implicit identity: the state drops out of the model
                index_state = 1 if self.sindy_specs[module]['include_bias'] else 0
                coefficient_state = sindy_coefs[module][..., index_state]
                coefficients -= torch.logical_and(coefficient_state < -0.95, coefficient_state > -1.05).float()
        return coefficients

    def count_parameters(self, aggregate: bool = True) -> torch.Tensor:
        """Free parameters of the equations: the active coefficients (``count_sindy_coefficients``) plus one value per
        constant.

        Args:
            aggregate (bool): Count in the ensemble-averaged equations instead of each member's.

        Returns:
            counts (torch.Tensor, float, (P, X) with `aggregate`, else (E, P, X)): Parameters per participant and
                experiment.
        """
        return self.count_sindy_coefficients(aggregate=aggregate) + len(self.constants)

    def compute_coefficient_penalty(self, sindy_alpha: float) -> torch.Tensor:
        """L1 norm of the coefficients times `sindy_alpha`: summed over the terms of a module, averaged over members,
        participants and experiments, summed over modules.

        Args:
            sindy_alpha (float): Strength of the penalty.

        Returns:
            penalty (torch.Tensor, float, scalar): Penalty.
        """
        penalty = torch.tensor(0.0, device=self.device)
        if sindy_alpha == 0:
            return penalty
        for coefficients in self.sindy_coefficients.values():
            penalty += coefficients.abs().sum(dim=-1).mean()
        return penalty * sindy_alpha

    def get_spice_model_string(self, participant_id: int = 0, experiment_id: int = 0) -> str:
        """Equations of one participant (averaged over the ensemble) as text.

        Args:
            participant_id (int): Index of the participant.
            experiment_id (int): Index of the experiment.

        Returns:
            text (str): One line per module.
        """
        lines = []
        max_len_module = max([len(module) for module in self.get_modules()])
        coefs_dict = self.get_sindy_coefficients(aggregate=True)
        for module in self.submodules_rnn:
            sparse_coefs = coefs_dict[module][participant_id, experiment_id].detach().cpu().numpy()
            space_filler = " "+" "*(max_len_module-len(module)) if max_len_module > len(module) else " "
            equation_str = module + "[t+1]" + space_filler + "= "
            for index_term, term in enumerate(self.sindy_candidate_terms[module]):
                if term == module:
                    sparse_coefs[index_term] += 1
                if np.abs(sparse_coefs[index_term]) != 0:
                    if equation_str[-3:] != " = ":
                        equation_str += "+ "
                    equation_str += str(np.round(sparse_coefs[index_term], 3)) + " " + term
                    equation_str += "[t] " if term == module else " "
            if equation_str[-3:] == " = ":
                equation_str += "0"
            lines.append(equation_str)
            
        return "\n".join(lines)

    def print(self, participant_id: int = 0, experiment_id: int = 0) -> None:
        """Print the equations of one participant.

        Args:
            participant_id (int): Index of the participant.
            experiment_id (int): Index of the experiment.
        """
        print(self.get_spice_model_string(participant_id=participant_id, experiment_id=experiment_id))
    
    def get_modules(self) -> list[str]:
        """Names of the discovered modules.

        Returns:
            modules (list[str], n_modules entries): Module names.
        """
        return [module for module in self.submodules_rnn]
    
    def mask_redundant_terms(self, binary_signals: Iterable[str] = (), exclusive_groups: Iterable[Iterable[str]] = (),
                             duplicate_terms: Iterable[str] = ()):
        """Take candidate terms that carry no information of their own out of every library, for the whole training.
        Call it at the end of the model's __init__, after the last ``setup_module``.

        Args:
            binary_signals (Iterable[str]): 0/1 signals; their powers equal the signal itself (x^2 = x).
            exclusive_groups (Iterable[Iterable[str]]): Groups of signals of which at most one is nonzero at a time;
                their products are always 0.
            duplicate_terms (Iterable[str]): Products 'x*y' that equal one of their factors.
        """
        # products as sets of factors, so that their order does not matter
        duplicates = set()
        for term in duplicate_terms:
            duplicates.add(frozenset(term.split('*')))

        def is_redundant(factors: frozenset[str]) -> bool:
            """Does the product of these factors carry no information of its own?

            Args:
                factors (frozenset[str]): Factors of a term, e.g. {'x', 'y^2'}.

            Returns:
                redundant (bool): True if the term can be left out.
            """
            for factor in factors:
                name, _, power = factor.partition('^')
                # power of a 0/1 signal
                if power and name in binary_signals:
                    return True
            for group in exclusive_groups:
                # product of two signals that are never nonzero together
                if len(set(group) & factors) > 1:
                    return True
            return factors in duplicates

        for module, terms in self.get_candidate_terms().items():
            for index_term, term in enumerate(terms):
                if is_redundant(frozenset(term.split('*'))):
                    self.sindy_coefficients_presence[module][..., index_term] = 0
                    self.sindy_coefficients_prior_mask[module][..., index_term] = 0

    def get_candidate_terms(self, key_module: Optional[str] = None) -> Union[Dict[str, List[str]], List[str]]:
        """Candidate terms of the equations.

        Args:
            key_module (Optional[str]): Module to return. None: all modules.

        Returns:
            terms (Union[Dict[str, List[str]], List[str]], n_terms entries per module): Term names of the module, or a
                dict of them for all modules.
        """
        if key_module is None:
            return self.sindy_candidate_terms
        else:
            return self.sindy_candidate_terms[key_module]
    
    def get_sindy_coefficients(self, key_module: Optional[str] = None,
                               aggregate: bool = False) -> dict[str, torch.Tensor]:
        """Coefficients of the equations, 0 for removed terms.

        Args:
            key_module (Optional[str]): Module to return. None: all modules.
            aggregate (bool): Average the coefficients over the ensemble members that hold the term.

        Returns:
            coefficients (dict[str, torch.Tensor], float, (E, P, X, n_terms) per module; (P, X, n_terms) with
                `aggregate`): Coefficients of each module.
        """
        if key_module is None:
            key_module = self.get_modules()  
        elif isinstance(key_module, str):
            key_module = [key_module]

        sindy_coefficients = {}
        for module in key_module:
            coeffs = self.sindy_coefficients[module].detach()  # (E, P, X, T)
            presence = self.sindy_coefficients_presence[module].float()  # (E, P, X, T)

            # Masked median: only aggregate over ensemble members where term is active
            masked_coeffs = coeffs * presence  # zero out inactive
            
            # Average across ensemble members without respecting 0
            if aggregate:
                masked_coeffs[presence == 0] = float('nan')  # mark inactive as NaN so median ignores them
                aggregated = torch.nanmean(masked_coeffs, dim=0)  # (E, P, X, C) -> (P, X, C)
                sindy_coefficients[module] = torch.nan_to_num(aggregated, nan=0.0)  # terms inactive in all members -> 0
            else:
                sindy_coefficients[module] = masked_coeffs

        return sindy_coefficients

    def module_cleanup(self, xs: torch.Tensor, ys: torch.Tensor, tolerance: float = 1e-6, seed: int = 0, softmax_outputs: bool = True) -> Dict[str, torch.Tensor]:
        """Remove active terms without influence on the predictions.

        One backward pass of the equations over the data: the gradient of the random projection sum_t r_t . z_t of the
        outputs z_t is zero (almost surely) for a coefficient iff the coefficient changes no prediction. For softmax
        outputs z_t are the centered logits (softmax is invariant only to a shift common to all options); continuous
        outputs are used as they are -- centering a single output would zero it and remove every term. This catches e.g.
        decay terms on states that are never driven away from a fixed initial value, modules whose updates never reach
        the outputs, and (softmax) constants that shift all options equally.

        A term is removed per ensemble member and participant if its gradient is below `tolerance` relative to the
        largest gradient of that member and participant (float precision).

        Args:
            xs (torch.Tensor, float, (B, T, W, F)): Input features.
            ys (torch.Tensor, float, (B, T, W, A)): Targets; NaN marks padded trials.
            tolerance (float): Relative gradient below which a term counts as without influence.
            seed (int): Seed of the random projection.
            softmax_outputs (bool): The outputs are logits of a softmax (centre them); False for continuous outputs.

        Returns:
            removed (Dict[str, torch.Tensor], bool, (E, P, X, n_terms) per module): Removed terms.

        Raises:
            torch.cuda.OutOfMemoryError: If even one session does not fit into the GPU memory; before that, the number
                of sessions per pass is halved.
        """
        was_training, use_sindy = self.training, self.use_sindy
        valid = ~torch.isnan(ys).any(-1)  # (B, T, W)
        n_sessions = xs.shape[0]

        coefficients = {module: self.sindy_coefficients[module] for module in self.get_modules()}
        requires_grad = {module: c.requires_grad for module, c in coefficients.items()}
        for c in coefficients.values():
            c.requires_grad_(True)

        self.eval(use_sindy=True)
        # The projected sum is a sum over sessions: its gradient is accumulated over session batches.
        # All sessions in one batch first; the batch is halved on out-of-memory.
        batch_size, projection = n_sessions, None
        while True:
            out_of_memory = False
            for c in coefficients.values():
                c.grad = None
            try:
                for start in range(0, n_sessions, batch_size):
                    end = min(start + batch_size, n_sessions)
                    logits = self(xs[start:end].to(self.device))[0]  # (E, b, T, W, A)
                    if softmax_outputs:
                        logits = logits - logits.mean(dim=-1, keepdim=True)
                    if projection is None:
                        shape = (logits.shape[0], n_sessions, *logits.shape[2:])
                        projection = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
                    mask = valid[start:end].to(self.device).unsqueeze(0).unsqueeze(-1)
                    (projection[:, start:end].to(self.device) * logits * mask).sum().backward()
                    del logits
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                out_of_memory = True
            if out_of_memory:  # outside the except block: the traceback holds the tensors
                self.state = None
                gc.collect()
                torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)

        influence = {module: c.grad.abs() * self.sindy_coefficients_presence[module].float() for module, c in coefficients.items()}
        scale = torch.stack([g.amax(dim=-1) for g in influence.values()]).amax(dim=0).clamp(min=1e-30)  # (E, P, X)

        removed = {}
        with torch.no_grad():
            for module, c in coefficients.items():
                c.grad = None
                c.requires_grad_(requires_grad[module])
                presence = self.sindy_coefficients_presence[module]
                removed[module] = (presence > 0) & (influence[module] / scale.unsqueeze(-1) < tolerance)
                presence[removed[module]] = 0
                c[removed[module]] = 0

        self.train(was_training, use_sindy=use_sindy)
        return removed

    def eval(self, use_sindy: bool = True) -> Self:
        """Set the model to evaluation.

        Args:
            use_sindy (bool): Run forward passes through the equations (True) or the RNN (False).

        Returns:
            self (Self): The model.
        """
        super().eval()
        self.use_sindy = use_sindy
        return self
        
    def train(self, mode: bool = True, use_sindy: bool = False) -> Self:
        """Set the model to training.

        Args:
            mode (bool): True: training, False: evaluation.
            use_sindy (bool): Run forward passes through the equations (True) or the RNN (False).

        Returns:
            self (Self): The model.
        """
        super().train(mode)
        # if training mode activate (mode=True) -> do not use sindy for forward pass (self.use_sindy=False)
        self.use_sindy = use_sindy
        return self
    
    def __call__(self, *args, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the forward pass of the model.

        Args:
            *args (Any): Arguments of ``forward``.
            **kwargs (Any): Arguments of ``forward``.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, A)): Outputs of every ensemble member.
            state (dict[str, torch.Tensor], float, (W, E, B, I) per state): Memory states after the last trial.
        """
        logits, state = super().__call__(*args, **kwargs)
        return logits, state