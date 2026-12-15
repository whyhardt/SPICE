import gc
import torch
import torch.nn as nn
import torch.utils.checkpoint
from typing import Optional, Tuple, Dict, Iterable, Callable, Union, List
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
    """Concave sparsity penalty log(1 + |x|/eps), normalized to cost 1 at |x| = 1 (as L1 does)."""
    return torch.log1p(x.abs() / eps) / np.log1p(1. / eps)


class EnsembleLinear(nn.Module):
    """Linear layer with independent parameters per ensemble member.

    Parameters have shape (ensemble_size, out_features, in_features).
    Forward uses einsum for vectorized computation across ensemble.
    """
    def __init__(self, ensemble_size, in_features, out_features):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, out_features))
        # Xavier uniform initialization
        nn.init.xavier_uniform_(self.weight.view(ensemble_size, out_features, in_features))

    def forward(self, x):
        # x: (..., E, *, in_features) -> (..., E, *, out_features)
        # Supports (E, B, F), (W, E, B, F), etc.
        return torch.einsum('eoi,...ei->...eo', self.weight, x) + self.bias


class EnsembleEmbedding(nn.Module):
    """Embedding layer with independent parameters per ensemble member.

    Parameters have shape (ensemble_size, num_embeddings, embedding_dim).
    """
    def __init__(self, ensemble_size, num_embeddings, embedding_dim, n_additional_inputs: int = 0, dropout: float = 0.):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, num_embeddings, embedding_dim))
        if n_additional_inputs > 0:
            self.lin_ai = EnsembleLinear(ensemble_size, n_additional_inputs, embedding_dim)
            self.embedding_fusion = EnsembleLinear(ensemble_size, embedding_dim*2, embedding_dim)
        else:
            self.embedding_fusion = None
        self.dropout = nn.Dropout(p=dropout)
        nn.init.normal_(self.weight)

    def forward(self, indices, additional_inputs: list[torch.Tensor] = None):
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
    def __init__(self, ensemble_size, in_features, out_features):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, out_features))
        # Xavier uniform initialization
        nn.init.xavier_uniform_(self.weight.view(ensemble_size, out_features, in_features))

    def forward(self, *args):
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
    def __init__(
        self, 
        ensemble_size, 
        input_size, 
        embedding_size, 
        dropout=0., 
        compiled_forward=True, 
        dt: float = 1., 
        include_state: bool = True, 
        include_bias: bool = True,
        **kwargs):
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
        # self.bias_n = nn.Parameter(torch.zeros(ensemble_size, 1))
        nn.init.xavier_uniform_(self.weight_n.view(ensemble_size, 1, proj_size))

        # Output rescaling layer: learns to rescale bounded [-1,1] values
        # Shape: (E, 1, 1) - learnable scale per ensemble member
        self.weight_out_scale = nn.Parameter(torch.ones(ensemble_size, 1, 1))


        if compiled_forward:
            self._compiled_forward = torch.compile(self._uncompiled_forward, dynamic=True)

    def _uncompiled_forward(self, inputs, state):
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
            # if self.include_bias:
            #     n = n + self.bias_n.unsqueeze(1)

            # New hidden state: bounded + learnable rescaling
            h = h + self.dt * n
            if self.training:
                h = h + OUTPUT_NOISE * torch.randn_like(h)
            # h_bounded = torch.nn.functional.tanh(h + n)     # (E, B*I, 1) in [-1, 1]
            # h = h_bounded * self.weight_out_scale           # (E, B*I, 1) rescaled by (E, 1, 1)
            
            outputs.append(h)
            
        output = torch.stack(outputs)              # (W, E, B*I, H)
        return output.reshape(W, E, B, I, 1)

    def compute_gates(self, embedding):
        """Individual-level gates over the group-level features: sigmoid(U @ embedding) in (0, 1).

        Args:
            embedding: (E, N, embedding_size)

        Returns:
            (E, N, n_features); gates near 0 switch a feature off for that individual
        """
        return self.hard_gate(torch.einsum('eoi,ebi->ebo', self.weight_context, embedding))

    def compute_module_gate(self, embedding):
        """Individual-level gate of the whole module: one value in [0, 1] per individual; 0 = module off.

        Args:
            embedding: (E, N, embedding_size)

        Returns:
            (E, N, 1)
        """
        return self.hard_gate(torch.einsum('eoi,ebi->ebo', self.weight_module_gate, embedding))

    @staticmethod
    def hard_gate(x):
        """Hard sigmoid with straight-through sigmoid gradient: exact 0 / 1 in the forward pass,
        gradient sigmoid'(x) everywhere (closed gates can reopen)."""
        soft = torch.sigmoid(x)
        hard = torch.nn.functional.hardsigmoid(x)
        return hard + (soft - soft.detach())


    def forward(self, inputs, state):
        if self._compile:
            return self._compiled_forward(inputs, state)
        else:
            return self._uncompiled_forward(inputs, state)
           
            
class ParameterModule(nn.Module):
    def __init__(self, n_ensemble, n_participants, n_experiments):
        super().__init__()
        self.parameter = nn.Parameter(torch.ones((n_ensemble, n_participants, n_experiments)))

    def forward(self, *args, **kwargs):
        return self.parameter

        
class BaseModel(nn.Module):
    
    def __init__(
        self,
        spice_config: SpiceConfig,
        
        n_actions,
        n_participants: int = 1,
        n_experiments: int = 1,
        n_items: int = None,
        n_reward_features: int = None,
        
        ensemble_size: int = 1,
        embedding_size: int = 32,
        
        dropout: float = 0.,
        
        use_sindy: bool = False,
        sindy_polynomial_degree: int = 1,
        sindy_alpha: float = 1e-4,
        fit_sindy: bool = True,
        
        device=torch.device('cpu'),
        compiled_forward=True,
        batch_first: bool = True,

        **kwargs,
        ):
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
        self.sindy_degree_weights = {}  # Weights for coefficient penalty based on polynomial degree
        self.sindy_pruning_patience_counters = {}  # Patience counters for thresholding
        self.sindy_specs = {}  # sindy-specific specifications for each module (e.g. include_bias, interaction_only, ...)
        self.sindy_damping_raw = nn.ParameterDict()  # Per-module learnable damping: sigmoid(raw) -> gamma in (0,1)
        self.sindy_alpha = sindy_alpha
        self.sindy_norm = 1
        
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
        
    def forward(self, inputs, state):
        raise NotImplementedError('This method is not implemented.')
    
    def init_forward_pass(self, inputs: torch.Tensor, prev_state: Dict[str, torch.Tensor]) -> SpiceSignals:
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
        """Runs trial_step(*args): one trial of the model's forward loop, which reads and writes self.state (via
        call_module) and returns the trial's logits.

        With self.checkpoint_trials while the model trains with gradients, the trial runs under gradient
        checkpointing: its intermediate results are not kept for the backward pass but recomputed in it from the
        state the trial started with. The gradients are the same (dropout draws are reproduced), the memory of
        the backward pass shrinks from all trials to one. The state carried into the trial is its last
        within-trial step (the step call_module carries over), expanded over the within-trial steps.
        """
        if not (self.checkpoint_trials and self.training and torch.is_grad_enabled()):
            return trial_step(*args)

        # only the last within-trial step is carried over: a copy of it, so the previous trial's full
        # within-trial trajectory is not kept alive for the backward pass (same for the item mask, read by Stage 2)
        carried = {key: value[-1:].clone() for key, value in self.state.items()}
        within_ts = {key: value.shape[0] for key, value in self.state.items()}
        penalized = set(self._modules_gate_penalized)
        item_mask = {key: (value[-1:].clone(), value.shape[0]) for key, value in self.discovered_item_mask.items()}

        def step(carried, gate_loss, sindy_loss_reg, sindy_loss_fit):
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
        """Map dataset participant ids onto the model's participant parameters.

        A model with n_participants == 1 is a pooled model: every session is mapped to participant 0,
        regardless of how many participants the dataset contains.
        """
        if self.n_participants == 1:
            return torch.zeros_like(participant_ids)
        return participant_ids

    def map_experiment_ids(self, experiment_ids: torch.Tensor) -> torch.Tensor:
        """Map dataset experiment ids onto the model's experiment parameters.

        A model with n_experiments == 1 pools all experiments: every session is mapped to experiment 0,
        regardless of how many experiments the dataset contains.
        """
        if self.n_experiments == 1:
            return torch.zeros_like(experiment_ids)
        return experiment_ids

    def post_forward_pass(self, spice_signals: SpiceSignals) -> SpiceSignals:

        if self.batch_first:
            # (T, 1, E, B, A) -> (E, B, T, 1, A)
            spice_signals.logits = spice_signals.logits.permute(2, 3, 0, 1, 4)

        return spice_signals
    
    def init_state(self, batch_size=1, within_ts=1):
        """Initialize the hidden state with shape (within_ts, ensemble, batch, n_items).

        States with None initial value in the config use 0. as placeholder;
        they are overridden with learnable per-participant values in init_forward_pass.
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
        
    def set_state(self, state_dict):
        """this method sets the latent variables
        
        Args:
            state (Dict[str, torch.Tensor]): hidden state
        """
        
        # self.state = dict(hidden_habit=habit_state, hidden_value=value_state, habit=habit, value=value)
        self.state = state_dict
      
    def get_state(self, detach=False):
        """this method returns the memory state
        
        Returns:
            Dict[str, torch.Tensor]: Dict of latent variables corresponding to the memory state
        """
        
        state = self.state
        if detach:
            state = {key: state[key].detach() for key in state}

        return state
    
    def to(self, device: torch.device):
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
        
    def setup_embedding(
        self, 
        num_embeddings: int, 
        embedding_size: int = None, 
        dropout: float = None, 
        target_embedding_size_fusion: int = None, 
        n_additional_inputs: int = 0,
        ):
        if embedding_size is None:
            embedding_size = self.embedding_size
        if dropout is None:
            dropout = self.dropout
        self.setup_embedding_fusion(embedding_size=embedding_size, target_embedding_size=embedding_size if target_embedding_size_fusion is None else target_embedding_size_fusion)
        return EnsembleEmbedding(self.ensemble_size, num_embeddings, embedding_size, dropout=dropout, n_additional_inputs=n_additional_inputs)
    
    def setup_embedding_fusion(self, embedding_size: int, target_embedding_size: int):
        self.total_embedding_size += embedding_size
        # For a single embedding the default concat lambda suffices; for multiple
        # embeddings a learned linear layer fuses them in call_module().
        if self.total_embedding_size > embedding_size:
            self.embedding_fusion = EnsembleEmbeddingFusion(self.ensemble_size, self.total_embedding_size, target_embedding_size)

    def set_regularization(self, gate_norm: str = 'l1', dictionary_bias: bool = False, module_gate: bool = True):
        """Stage 1 regularization of the individual-level gates and the shared dictionary, set after the modules exist.

        Args:
            gate_norm: penalty norm on the module and feature gates, 'l1' or 'log' (concentrated gates)
            dictionary_bias: the dictionary penalty covers the feature biases as well (concentrated offsets)
            module_gate: the individual-level module gate; False fixes it to 1 (closing all feature gates still
                switches a module off) and drops it from the gate penalty
        """
        assert gate_norm in PENALTY_NORMS, f'gate_norm must be one of {PENALTY_NORMS}, not {gate_norm!r}'
        self.gate_norm = gate_norm
        self.dictionary_bias = dictionary_bias
        for rnn_module in self.submodules_rnn.values():
            rnn_module.use_module_gate = module_gate

    def dictionary_parameters(self, rnn_module) -> List[torch.Tensor]:
        """The shared dictionary of one module: its feature weights, and its feature biases with dictionary_bias
        (a module without bias, include_bias=False, has none)."""
        parameters = [rnn_module.weight_feature]
        if getattr(self, 'dictionary_bias', False) and rnn_module.include_bias:
            parameters.append(rnn_module.bias_feature)
        return parameters

    def compute_dictionary_penalty(self) -> torch.Tensor:
        """Log penalty on the shared dictionary (feature weights: inputs and state -> features; with dictionary_bias
        also the feature biases), mean over its parameters, averaged over modules; concentrates every feature on few
        inputs (and, with the biases, offsets on few features)."""
        penalties = [log_penalty(torch.cat([p.flatten() for p in self.dictionary_parameters(rnn_module)])).mean()
                     for rnn_module in self.submodules_rnn.values()]
        return torch.stack(penalties).mean()

    def setup_modules_from_config(self, dropout: float = None):
        if dropout is None:
            dropout = self.dropout
            
        for module in self.spice_config.discovered_modules:
            self.setup_module(key_module=module, dropout=dropout)

        self.constants = nn.ModuleDict({
            key: EnsembleLinear(self.ensemble_size, self.embedding_size, 1)
            for key in self.spice_config.constants
        })
    
    def setup_module(
        self,
        key_module: str,
        input_size: int = None,
        embedding_size: int = None,
        dropout: float = None,
        polynomial_degree: int = None,
        include_bias = True,
        include_state = True,
        interaction_only = False,
        dt: float = 1.,
        ):
        """This method creates the standard RNN-module used in computational discovery of cognitive dynamics

        Args:
            input_size (_type_): The number of inputs (excluding the memory state); Default to None -> takes input_size from SpiceConfig
            dropout (_type_): Dropout rate before output layer
            dt: Physical time step this module's state update represents (default 1. = a unit
                step, matching prior behavior). Both the RNN's residual update and the SINDy
                fit/execution scale their increment by `dt`, so discovered coefficients read as
                per-unit-time rates rather than per-step deltas that shrink as `dt` shrinks.

        A module steps along the within-trial axis W whenever its inputs have W > 1 rows. A module
        that updates once per trial in a model with W > 1 (e.g. a value updated at a stimulus onset
        followed by within-trial dynamics) takes one row of inputs and an action_mask marking the
        steps on which it updates (call_module); on the other steps its state holds, and Stage 2
        leaves those steps out of its fit.

        Returns:
            torch.nn.Module: A torch module which can be called by one line and returns state update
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
        
    def call_module(
        self,
        key_module: str,
        key_state: Optional[str] = None,
        action_mask: torch.Tensor = None,
        inputs: Union[torch.Tensor, Tuple[torch.Tensor]] = None,
        participant_embedding: torch.Tensor = None,
        participant_index: torch.Tensor = None,
        experiment_embedding: torch.Tensor = None,
        experiment_index: torch.Tensor = None,
        ):
        """Call a module to compute the next state value (or a per-participant constant).

        Three kinds of modules (see SpiceConfig):
            - discovered (RNN / SINDy): `discovered_modules`; its own state enters implicitly.
            - fixed (hand-coded function): `fixed_modules`; called as function(*inputs) on every
              within-trial step, its own state has to be given explicitly as one of the inputs.
            - constant: `constants`; activation(FFN(embedding)) of shape [1, E, B, 1], computed from
              the embeddings only (no inputs, action_mask or key_state). Call it once before the
              trial loop and pass it as input to other modules.

        Modules act on raw values and the memory holds raw values only: apply activations
        (e.g. a sigmoid for a learning rate) where the value is used, not on the module output --
        SINDy cannot recover an equation behind a nonlinear output activation reliably.

        Inputs are of shape [W, E, B, I].
        Lower-dim inputs are broadcast to match.

        action_mask ([E, B, I] or [W, E, B, I] with W = 1 or the inputs' W): items and within-trial steps
        the module updates. Where it is 0 the state holds its last value: the value of the last updated
        step of this call, else the state before the call. A [W, E, B, I] mask therefore also masks
        within-trial padding (e.g. spice_signals.mask_valid_steps), and the carried-over state is the
        last valid step's. A state whose module ran on a single within-trial step (W = 1) while the state
        spans W > 1 steps is broadcast over them. Outside RNN training (SINDy branch, ridge solve, frozen RNN)
        a discovered module is computed only on the batch rows its mask updates (active_rows): e.g. a module
        updating once per trial is not evaluated on Stage 2's one-step samples of later within-trial steps.

        Returns:
            torch.Tensor: [within_ts, ensemble, batch, n_items] — full within-trial trajectory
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
                raise ValueError(f"When using BaseModel.call_module you have to give at least a the state variable or inputs. Currently both are None.")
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

        # embedding = torch.cat((experiment_embedding, participant_embedding), dim=-1)  # [E, B, emb]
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
        """Batch rows a discovered module updates (its action_mask is set on any step, member or item), or None to
        compute every row: without a mask, when all rows are active, and while the module's RNN trains (its
        dropout draws depend on the number of rows, so skipping rows there would change Stage 1)."""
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
        """Next value of a discovered module (RNN or SINDy branch, ridge accumulation in ridge mode).

        Args:
            inputs: [W, E, B, I, n_controls]; embedding: [W, E, B, I, emb]; value: [W, E, B, I] or None (stateless)
            participant_index, experiment_index: [E, B]; action_mask: [W or 1, E, B, I] or None;
            ridge_sample_mask: [E, B] or None

        Returns:
            [W, E, B, I]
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
        """Keep next_value where mask is True; elsewhere hold the last kept value along W (dim 0), or
        previous_value before the first kept step.

        Args:
            next_value: [W, E, B, I]
            mask: boolean, broadcastable to next_value
            previous_value: [E, B, I], the state before this call
        """
        W = next_value.shape[0]
        mask = mask.expand_as(next_value)
        steps = torch.arange(1, W + 1, device=next_value.device).view(W, 1, 1, 1)
        last_kept = torch.cummax(torch.where(mask, steps, 0), dim=0).values             # 0: none kept yet
        candidates = torch.cat((previous_value.unsqueeze(0).expand(1, *next_value.shape[1:]), next_value), dim=0)
        return candidates.gather(0, last_kept)

    def compute_constant(self, key_module: str, embedding: torch.Tensor) -> torch.Tensor:
        """Per-participant constant activation(FFN(embedding)): (E, B, D) -> [1, E, B, 1]."""
        layer = self.constants[key_module]
        constant = torch.einsum('eoi,ebi->ebo', layer.weight, embedding) + layer.bias.unsqueeze(1)  # (E, B, 1)
        activation = self.spice_config.constants[key_module]
        if activation is not None:
            constant = activation(constant)
        return constant.unsqueeze(0)

    def setup_sindy_coefficients(self, key_module: str, polynomial_degree: int = None):
        """
        Initialize learnable SINDy coefficients for each module.
        Shape: (ensemble_size, n_participants, n_experiments, n_library_terms)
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
        # preprocess_coefficients() runs after all setup_module() calls and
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
    
    def forward_sindy(self, h_current: torch.Tensor, key_module: str, participant_ids: torch.Tensor, experiment_ids: torch.Tensor, controls: torch.Tensor, polynomial_degree: int):
        """
        Forward pass using SINDy model.

        Args:
            h_current: Current hidden state [W, E, B, I]
            key_module: Name of the module
            participant_ids: Participant indices [E, B]
            experiment_ids: Experiment indices [E, B]
            controls: Control inputs [W, E, B, I, n_controls]
            polynomial_degree: Polynomial degree

        Returns:
            h_next_sindy: Next hidden state [W, E, B, I]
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

        # Learnable damping: gamma in (0, 1) per module/ensemble/participant/experiment
        # gamma = torch.sigmoid(self.sindy_damping_raw[key_module][E_idx, participant_ids, experiment_ids])  # (E, B)
        # gamma = gamma.unsqueeze(0).unsqueeze(-1)  # (1, E, B, 1) for broadcasting with (W, E, B, I)

        # Compute predictions: library (W, E, B, I, C) @ coeffs (E, B, C) -> (W, E, B, I)
        # h_next_sindy = gamma * h_current + torch.einsum('webic,ebc->webi', library, sindy_coeffs)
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
        """
        Compute differentiable SINDy reconstruction loss for one module.
        Direct comparison per ensemble member (no cross-ensemble averaging).

        Returns two loss terms:
        - sindy_loss_reg: gradients flow only to the RNN (h_next_sindy detached): pulls the RNN
          towards the current equations. Scaled by sindy_weight in the training loop.
        - sindy_loss_fit: gradients flow only to the SINDy coefficients (h_next_rnn detached): fits
          the equations to the RNN's dynamics. Unweighted and not warmed up, so the
          coefficients' balance of fit vs. L1 (sindy_alpha) does not depend on sindy_weight.

        Args:
            module_name: Name of the RNN module
            h_current: Current hidden state [W, E, B, I]
            h_next_rnn: RNN's predicted next state [W, E, B, I]
            controls: Control inputs [W, E, B, I, n_controls]
            action_mask: Boolean mask [W or 1, E, B, I] or None
            participant_ids: Participant indices [E, B]
            experiment_ids: Experiment indices [E, B]
            polynomial_degree: Polynomial degree

        Returns:
            Tuple of (sindy_loss_reg, sindy_loss_fit) scalar tensors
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
        """Clear accumulated ridge normal equations for all modules.

        Call once before the first chunk of a new (possibly multi-chunk) ridge solve --
        see sindy_ridge_accumulate/sindy_ridge_finalize.
        """
        self._ridge_accumulators = {}

    def sindy_ridge_accumulate(self, key_module: str, participant_ids: torch.Tensor, experiment_ids: torch.Tensor,
                          h_next: torch.Tensor, h_current: torch.Tensor, controls: torch.Tensor,
                          sample_mask: torch.Tensor = None, action_mask: torch.Tensor = None) -> None:
        """Accumulate one chunk's normal-equation contribution toward key_module's ridge solve.

        Builds the polynomial library from (h_current, controls) for this chunk and scatter-adds
        its A^T A / A^T b contributions into self._ridge_accumulators[key_module], per
        (participant, experiment) group. Calling this repeatedly over chunks of a dataset (each
        with reset_ridge_accumulators() called once beforehand) and then sindy_ridge_finalize()
        is mathematically equivalent to solving on the whole dataset at once, but never needs to
        materialize the full dataset's forward pass in memory simultaneously -- necessary for
        architectures with large per-sample state (e.g. SpiceDDM's evidence_pdf grid).

        Args:
            key_module: Module name (key in sindy_coefficients).
            participant_ids: (E, B) participant indices.
            experiment_ids: (E, B) experiment indices.
            h_next: (W, E, B, I) RNN target states.
            h_current: (W, E, B, I) current states (or None → zeros).
            controls: (W, E, B, I, n_controls) control signals.
            sample_mask: (E, B) boolean validity per (member, sample), or None (all valid).
                Invalid samples (e.g. NaN padding of one member's bootstrapped session)
                contribute nothing to any accumulator.
            action_mask: boolean (W or 1, E, B, I) items and steps the module updated (call_module's
                action_mask), or None (all). Steps where it held the state contribute nothing.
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
        """Solve the ridge-regularized normal equations accumulated via sindy_ridge_accumulate.

        Adds the ridge penalty to the accumulated A^T A, solves per (participant, experiment)
        group, and writes the result into self.sindy_coefficients[key_module]. Call once per
        module after all chunks of a solve have been accumulated.

        Args:
            key_module: Module name (key in sindy_coefficients).
            ridge_alpha: Ridge penalty strength. Defaults to self.sindy_alpha.

        Returns:
            True if the solve succeeded, False if it failed (e.g. singular matrix). True if no
            data was accumulated for this module (nothing to solve).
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
        """
        Apply hard thresholding to SINDy coefficients with patience counter.
        A coefficient is only thresholded out if it has been below threshold for 'patience' consecutive calls.

        Args:
            threshold (float): Base threshold value
            n_terms_pruning (int, optional): Number of smallest terms below threshold to be pruned across all modules
                                        for each participant and ensemble member. If None, all terms below threshold are cut.
            base_threshold (float): Additive base threshold (default: 0.0)
            patience (int): Number of consecutive epochs a coefficient must be below threshold before being cut (default: 1)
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
        """Returns count of active coefficients per (participant, experiment) of the ensemble-aggregated
        model, or per (ensemble, participant, experiment) when ``aggregate=False``."""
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
        """Free parameters of the SPICE-EQ model per (participant, experiment): the active SINDy coefficients
        (count_sindy_coefficients) plus one value per constant (SpiceConfig.constants). Shape as
        count_sindy_coefficients."""
        return self.count_sindy_coefficients(aggregate=aggregate) + len(self.constants)

    def compute_weighted_coefficient_penalty(self, sindy_alpha: float) -> torch.Tensor:
        """
        Compute weighted coefficient penalty on SINDy coefficients based on polynomial degree.
        Each term is penalized according to its degree: d=0 -> 1*coeff^2, d=1 -> 2*coeff^2, d=2 -> 3*coeff^2, etc.

        Args:
            sindy_alpha: Base coefficient regularization weight
            norm: Norm type (1 for L1, 2 for L2)

        Returns:
            Weighted coefficient penalty (scalar tensor)
        """

        assert self.sindy_norm == 1 or self.sindy_norm == 2, "Only L1-norm or L2-norm are allowed."

        penalty = torch.tensor(0.0, device=self.device)
        
        if sindy_alpha == 0:
            return penalty

        for module_name in self.submodules_rnn:
            if module_name not in self.sindy_coefficients:
                continue
                
            # Get coefficients: [n_participants, n_ensemble, n_library_terms]
            coeffs = self.sindy_coefficients[module_name]

            # Get degree weights: [n_library_terms]
            degree_weights = self.sindy_degree_weights[module_name].clone()
            # -------------------------------------------------------
            # TODO: REMOVE IF NOT HELPING TO RECOVER ASYM LEARNING!!!
            # -------------------------------------------------------
            degree_weights = torch.ones_like(degree_weights)

            # Compute weighted coefficient penalty for each term
            # For each coefficient, penalty = (degree + 1) * |coeff|^norm
            # degree_weights already contains (degree + 1) for each term
            if self.sindy_norm == 2:
                # Sum across coefficient dimension, mean over participants and ensemble
                weighted_penalty = ((coeffs ** 2) * degree_weights).sum(dim=-1).mean()
            else:
                # Sum across coefficient dimension, mean over participants and ensemble
                weighted_penalty = (coeffs.abs() * degree_weights).sum(dim=-1).mean()

            penalty += weighted_penalty

        # Penalize any learnable constants (e.g. switch biases) with unweighted L1/L2
        if hasattr(self, 'constants') and isinstance(self.constants, torch.nn.ParameterDict):
            for param in self.constants.values():
                if self.sindy_norm == 2:
                    penalty += (param ** 2).mean()
                else:
                    penalty += param.abs().mean()

        return penalty * sindy_alpha
                    
    def get_spice_model_string(self, participant_id: int = 0, experiment_id: int = 0) -> str:
        """
        Get the learned SPICE features and equations as a string.

        Args:
            ensemble_idx: Ensemble member index (default: 0)
            participant_id: Participant index
            experiment_id: Experiment index

        Returns:
            String representation of the SPICE model equations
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
        print(self.get_spice_model_string(participant_id=participant_id, experiment_id=experiment_id))
    
    def get_modules(self):
        return [module for module in self.submodules_rnn]
    
    def get_candidate_terms(self, key_module: Optional[str] = None) -> Union[Dict[str, List[str]], List[str]]:
        if key_module is None:
            return self.sindy_candidate_terms
        else:
            return self.sindy_candidate_terms[key_module]
    
    def get_sindy_coefficients(self, key_module: Optional[str] = None, aggregate: bool = False):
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
            
            # Presence: term is active if majority of ensemble members have it
            # aggregated_presence = (presence.sum(dim=0) > (self.ensemble_size / 2)).float()
            # sindy_coefficients[module] = (aggregated * aggregated_presence).cpu().numpy()

            # Add implicit +1 for the identity term (h_next = h_current + library @ coeffs)
            # identity_idx = self.sindy_candidate_terms[module].index(module)
            # sindy_coefficients[module][..., identity_idx] += 1
            
        return sindy_coefficients

    def module_cleanup(self, xs: torch.Tensor, ys: torch.Tensor, tolerance: float = 1e-6, seed: int = 0, softmax_outputs: bool = True) -> Dict[str, torch.Tensor]:
        """Remove active SINDy terms without influence on the predictions.

        One backward pass of the SINDy model over the data: the gradient of the random projection
        sum_t r_t . z_t of the outputs z_t is zero (almost surely) for a coefficient iff the coefficient
        changes no prediction. For softmax outputs z_t are the centered logits (softmax is invariant only
        to a shift common to all options); continuous outputs are used as they are -- centering a single
        output would zero it and remove every term.
        This catches e.g. decay terms on states that are never driven away from a pinned initial value,
        modules whose updates never reach the outputs, and (softmax) constants that shift all options equally.

        A term is removed per ensemble member and participant if its gradient is below `tolerance`
        relative to the largest gradient of that member and participant (float precision).

        Args:
            xs: Input data (B, T, W, F)
            ys: Targets (B, T, W, A); NaN marks padded trials
            tolerance: Relative gradient below which a term counts as without influence
            seed: Seed of the random projection
            softmax_outputs: Outputs are logits of a softmax (center them); False for continuous outputs

        Returns:
            Dict of bool masks (E, P, X, T) per module: removed terms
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

    def eval(self, use_sindy=True):
        super().eval()
        self.use_sindy = use_sindy
        return self
        
    def train(self, mode=True, use_sindy=False):
        super().train(mode)
        # if training mode activate (mode=True) -> do not use sindy for forward pass (self.use_sindy=False)
        self.use_sindy = use_sindy
        return self
    
    def __call__(self, *args, **kwargs):
        logits, state = super().__call__(*args, **kwargs)
        return logits, state