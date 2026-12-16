"""
SPICE training pipeline as a scikit-learn estimator
"""
import warnings
import time
import torch
import numpy as np
from sklearn.base import BaseEstimator
from typing import Dict, Optional, Tuple, List, Union
from copy import copy

from .spice_resume import ResumeState
from .spice_training import fit_spice, cross_entropy_loss
from .model import BaseModel
from .spice_utils import SpiceConfig, SpiceDataset


warnings.filterwarnings("ignore")

class SpiceEstimator(BaseEstimator):
    """
    Scikit-learn estimator for fitting the SPICE model and making predictions.
    
    Combines an RNN for predicting behavioral choices with SPICE for discovering
    the underlying dynamical equations of cognitive mechanisms.
    """
    
    def __init__(
        self,
        
        # RNN class and SPICE configuration. Can be one of the precoded models in rnn.py or a custom implementation.
        spice_class: BaseModel,
        spice_config: SpiceConfig,
        
        # Data/Environment parameters
        n_actions: int = 2,
        n_participants: int = 1,
        n_experiments: int = 1,
        n_items: int = None,
        n_reward_features: int = None,
        
        # RNN training parameters
        epochs: Optional[int] = 1,
        warmup_steps: Optional[int] = 0,
        bootstrap: Optional[bool] = True,
        n_steps_per_call: Optional[int] = None,  # number of timesteps in one backward-call; -1 for full sequence
        subblock_trials: Optional[int] = None,  # Stage 1 on sub-blocks of this many trials (None: whole sessions)
        subblock_warmup: Optional[int] = 0,  # warm-up trials before every sub-block, not in the loss
        checkpoint_trials: Optional[bool] = False,  # gradient checkpointing of the trials in Stage 1
        batch_size: Optional[int] = None,  # -1 for a batch-size equal to the number of participants in the data
        learning_rate: Optional[float] = 1e-2,
        convergence_threshold: Optional[float] = 0,
        device: Optional[torch.device] = torch.device('cpu'),
        ensemble_size: Optional[int] = 10,
        l2_rnn: Optional[float] = 0,
        feature_penalty: Optional[float] = 1e-4,  # L2 weight decay on the RNN modules' group-level weights
        gate_penalty: Optional[float] = 1e-2,  # L1 on the RNN modules' individual-level gates
        gate_norm: Optional[str] = 'l1',  # norm of the gate penalty: 'l1' or 'log' (concentrated gates)
        dictionary_penalty: Optional[float] = 0.,  # log penalty on the shared feature weights (0 = L2 via feature_penalty)
        dictionary_bias: Optional[bool] = False,  # the dictionary penalty covers the feature biases as well
        module_gate: Optional[bool] = True,  # individual-level module gates (False: only the feature gates switch)
        dropout: Optional[float] = 0.1,
        loss_fn: Optional[callable] = cross_entropy_loss,
        loss_fn_kwargs: Optional[dict] = {'label_smoothing': 0.01},
        embedding_size: Optional[int] = 8,

        # SPICE training parameters
        use_sindy: Optional[bool] = False,
        sindy_weight: Optional[float] = 0,  # Weight for SINDy regularization loss
        sindy_alpha: Optional[float] = 5e-4,  # Degree-weighted coefficient penalty strength (ridge alpha)
        sindy_library_polynomial_degree: Optional[int] = 2,
        sindy_pruning_frequency: Optional[int] = 100,  # Epochs between pruning events
        sindy_threshold_pruning: Optional[float] = 0.05,  # Optional per-member threshold pruning (None to disable)
        sindy_ensemble_pruning: Optional[float] = 0.5,  # Minimum ensemble ratio for a term to survive (primary pruning mechanism)
        sindy_pruning_terms: Optional[int] = None, # Number of pruned terms per pruning event (Defaults to None: Computed automatically such that n_coefficients can reach 0 within 'epochs-epochs_warmup' epochs)
        sindy_reconditioning_epochs: Optional[int] = 3,  # Pure SINDy SGD epochs after ridge recalibration
        sindy_refit: Optional[bool] = True,  # Enable Stage 2 Training (SINDy refit on frozen RNN parameters)
        sindy_ridge: Optional[bool] = True,  # Use ridge regression initialization in Stage 2.2 (falls back to SGD on failure)
        sindy_shooting_steps: Optional[int] = 100,  # Multi-step shooting horizon for Stage 2 (1 = one-step-ahead)
        sindy_refit_epochs: Optional[int] = 1000,  # SGD epochs of Stage 2.2 (coefficient estimation)

        verbose: Optional[bool] = False,
        keep_log: Optional[bool] = False,
        save_path_spice: Optional[str] = None,
        compiled_forward: Optional[bool] = True,
        
        kwargs_spice_class: Optional[dict] = {},
    ):
        """
        Args:
            spice_class: RNN class. Can be one of the precoded models or a custom BaseModel subclass.
            spice_config: SpiceConfig defining submodules, memory states, and logit mapping.
            n_actions: Number of observable actions.
            n_items: Number of internal item representations (defaults to n_actions if None).
            n_participants: Number of participants in the dataset.
            n_experiments: Number of experiments.
            n_reward_features: Number of reward feature columns in the dataset.
            epochs: Number of training epochs.
            warmup_steps: Epochs of exponential SINDy weight warmup (no pruning during warmup).
            bootstrap: Resample training sessions with replacement per ensemble member
                (only when ensemble_size > 1). False = every member sees the full dataset.
            n_steps_per_call: BPTT truncation length (None = full sequence).
            subblock_trials: Stage 1 trains on sub-blocks of this many trials, run in parallel, instead of whole
                sessions (see fit_spice). None = whole sessions.
            subblock_warmup: Warm-up trials before every sub-block that do not count in the loss.
            checkpoint_trials: Gradient checkpointing of the trials in Stage 1, for models that run their trials
                through BaseModel.run_trial (same gradients, far less memory, one extra forward pass).
            batch_size: Training batch size (None = auto-detect max via GPU probing).
            learning_rate: Learning rate for RNN parameters.
            convergence_threshold: Early stopping threshold (0 = disabled).
            device: Compute device (default: 'cpu').
            ensemble_size: Number of independent RNN ensemble members.
            l2_rnn: L2 weight decay for RNN parameters.
            feature_penalty: Additional L2 weight decay on the RNN modules' group-level weights (feature
                weights/biases, readout weights/bias); keeps shrinking individual-level gates from being
                compensated by larger group-level weights and favors the minimum-norm solution among
                behaviorally equivalent ones (e.g. constant drives equal for all options).
            gate_penalty: L1 penalty on the individual-level gates sigmoid(U @ embedding) in Stage 1;
                gates near 0 switch features (and with all of them the module) off per individual.
            gate_norm: Norm of the gate penalty: 'l1' (indifferent to how an effect is split over gates) or
                'log' (normalized log(1 + g/0.1): one open gate is cheaper than several half-open ones).
            dictionary_penalty: Strength of a normalized log penalty on the group-level feature weights
                (inputs and state -> features, the shared dictionary), which then leave feature_penalty's L2;
                concentrates every feature on few inputs. 0 = disabled (L2 via feature_penalty).
            dictionary_bias: With dictionary_penalty > 0, the feature biases get the log penalty as well (and leave
                feature_penalty's L2): an offset is then carried by few features (and modules), not spread.
            module_gate: Individual-level module gates. False fixes them to 1 and drops them from the gate penalty:
                a module is then switched off by closing all its feature gates, at no extra cost per module.
            dropout: Dropout rate in GRU modules.
            loss_fn: Behavioral loss function (prediction, target) -> scalar.
            use_sindy: Enable SINDy integration.
            sindy_weight: Lambda for SINDy regularization loss.
            sindy_alpha: Degree-weighted L1 penalty strength.
            sindy_library_polynomial_degree: Max polynomial degree for SINDy candidate library.
            sindy_pruning_frequency: Epochs between pruning events.
            sindy_threshold_pruning: Minimum |coefficient| for a member to count as
                supporting a term in the ensemble ratio test (None = disabled).
            sindy_ensemble_pruning: Minimum fraction of ensemble members that must
                exceed sindy_threshold_pruning for a term to survive. Primary pruning mechanism.
            sindy_reconditioning_epochs: Pure SINDy SGD epochs after ridge recalibration to warm-start the optimizer (0 = disable).
            sindy_ridge: Use closed-form ridge regression to initialize SINDy coefficients in Stage 2.2.
                Falls back to SGD on failure. Set False to use pure SGD. (default: True)
            sindy_shooting_steps: Multi-step shooting horizon for Stage 2 SINDy refit.
                1 = one-step-ahead. Values > 1 roll out K steps to penalize compounding error. (default: 20)
            sindy_refit_epochs: SGD epochs of Stage 2.2 (coefficient estimation). (default: 1000)
            verbose: Print training progress.
            keep_log: Keep full training log (vs. live terminal update).
            save_path_spice: File path (.pkl) to auto-save SPICE model after training.
            compiled_forward: Use @torch.compile for forward loops.
            kwargs_rnn_class: Extra keyword arguments forwarded to spice_class.__init__().
        """
        
        super(BaseEstimator, self).__init__()
        
        # Training parameters
        self.epochs = epochs
        self.warmup_steps = warmup_steps
        self.bootstrap = bootstrap
        self.n_steps_per_call = n_steps_per_call
        self.subblock_trials = subblock_trials
        self.subblock_warmup = subblock_warmup
        self.checkpoint_trials = checkpoint_trials
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.convergence_threshold = convergence_threshold
        self.device = device
        self.verbose = verbose
        self.keep_log = keep_log
        self.deterministic = False
        self.loss_fn = loss_fn
        self.loss_fn_kwargs = loss_fn_kwargs
        self.compiled_forward = compiled_forward

        # Save parameters
        self.save_path_spice = save_path_spice

        # SINDy training parameters
        self.sindy_weight = sindy_weight
        self.sindy_alpha = sindy_alpha
        self.gate_penalty = gate_penalty
        self.dictionary_penalty = dictionary_penalty
        self.sindy_library_polynomial_degree = sindy_library_polynomial_degree
        self.sindy_pruning_frequency = sindy_pruning_frequency
        self.sindy_threshold_pruning = sindy_threshold_pruning
        self.sindy_ensemble_pruning = sindy_ensemble_pruning
        self.sindy_pruning_terms = sindy_pruning_terms
        self.sindy_reconditioning_epochs = sindy_reconditioning_epochs
        self.sindy_refit = sindy_refit
        self.sindy_ridge = sindy_ridge
        self.sindy_shooting_steps = sindy_shooting_steps
        self.sindy_refit_epochs = sindy_refit_epochs
        
        # Data parameters
        self.n_actions = n_actions
        self.n_items = n_items
        self.n_reward_features = n_reward_features
        self.n_participants = n_participants
        self.n_experiments = n_experiments
        
        # RNN parameters
        self.l2_rnn = l2_rnn
        self.dropout = dropout
        self.ensemble_size = ensemble_size
        self.embedding_size = embedding_size
        
        # SPICE attributes
        self.spice_config = spice_config
        self.spice_class = spice_class
        self.spice_features = None
        self.kwargs_spice_class = kwargs_spice_class
        self.model = spice_class(
            n_actions=n_actions,
            n_participants=n_participants,
            n_experiments=n_experiments,
            dropout=dropout,
            spice_config=spice_config,
            sindy_polynomial_degree=sindy_library_polynomial_degree,
            sindy_alpha=sindy_alpha,
            ensemble_size=ensemble_size,
            embedding_size=embedding_size,
            n_items=n_items,
            n_reward_features=n_reward_features,
            device=device,
            compiled_forward=compiled_forward,
            fit_sindy=sindy_weight > 0,
            **kwargs_spice_class,
        ).to(device)

        self.feature_penalty = feature_penalty
        self.set_use_sindy(use_sindy)
        self.model.set_regularization(gate_norm=gate_norm, module_gate=module_gate,
                                      dictionary_bias=dictionary_bias and dictionary_penalty > 0)

        # group-level weights of the RNN modules (shared features and readout) get the additional feature_penalty;
        # the individual-level gates (weight_context, embeddings) stay in rnn_params; with a dictionary penalty
        # the feature weights get the log penalty instead (spice_training) and stay in rnn_params as well
        dictionary_names = (('weight_feature',) + (('bias_feature',) if dictionary_bias else ())) if dictionary_penalty > 0 else ()
        group_level_names = tuple(name for name in ('weight_feature', 'bias_feature', 'weight_n', 'bias_n') if name not in dictionary_names)
        sindy_params = []
        rnn_params = []
        rnn_group_params = []
        for name, param in self.model.named_parameters():
            if 'sindy' in name:
                sindy_params.append(param)
            elif name.startswith('submodules_rnn.') and name.split('.')[-1] in group_level_names:
                rnn_group_params.append(param)
            else:
                rnn_params.append(param)
        # Separate optimizer param groups: SINDy coefficients get fixed lr, RNN params get configurable lr + weight decay
        self.rnn_optimizer = torch.optim.AdamW(
            [
            {'params': sindy_params, 'weight_decay': 0, 'lr': 0.01},
            {'params': rnn_params, 'weight_decay': l2_rnn, 'lr': learning_rate},
            {'params': rnn_group_params, 'weight_decay': l2_rnn + feature_penalty, 'lr': learning_rate},
            ],
            )
        
    def fit(self, data: np.ndarray, targets: np.ndarray, data_test: np.ndarray = None, target_test: np.ndarray = None):
        """
        Fit the RNN and SPICE models to given data.
        
        Args:
            conditions: Array of shape (n_participants, n_trials, n_features)
            targets: Array of shape (n_participants, n_trials, n_actions)
        """
        
        dataset = SpiceDataset(data, targets)
        dataset_test = SpiceDataset(data_test, target_test) if data_test is not None and target_test is not None else None
        
        start_time = time.time()
        
        # ------------------------------------------------------------------------
        # Fit RNN
        # ------------------------------------------------------------------------
        
        rnn_model, rnn_optimizer = fit_spice(
            model=self.model,
            optimizer=self.rnn_optimizer,
            dataset_train=dataset,
            dataset_test=dataset_test,

            epochs=self.epochs,
            n_warmup_steps=self.warmup_steps,
            bootstrap=self.bootstrap,
            batch_size=self.batch_size,
            n_steps=self.n_steps_per_call,
            subblock_trials=self.subblock_trials,
            subblock_warmup=self.subblock_warmup,
            checkpoint_trials=self.checkpoint_trials,

            convergence_threshold=self.convergence_threshold,
            loss_fn=self.loss_fn,
            loss_fn_kwargs = self.loss_fn_kwargs,

            sindy_weight=self.sindy_weight,
            sindy_alpha=self.sindy_alpha,
            gate_penalty=self.gate_penalty,
            dictionary_penalty=self.dictionary_penalty,
            sindy_pruning_frequency=self.sindy_pruning_frequency,
            sindy_threshold_pruning=self.sindy_threshold_pruning,
            sindy_ensemble_pruning=self.sindy_ensemble_pruning,
            sindy_pruning_terms=self.sindy_pruning_terms,
            sindy_reconditioning_epochs=self.sindy_reconditioning_epochs,
            sindy_refit=self.sindy_refit,
            sindy_ridge=self.sindy_ridge,
            sindy_shooting_steps=self.sindy_shooting_steps,
            sindy_refit_epochs=self.sindy_refit_epochs,

            verbose=self.verbose,
            keep_log=self.keep_log,
            path_save_checkpoints=self.save_path_spice,
        )

        self.model = rnn_model
        self.rnn_optimizer = rnn_optimizer
        
        if self.verbose:
            print('\nRNN training finished.')
            print(f'Training took {time.time() - start_time:.2f} seconds.')

        if self.save_path_spice is not None:
            print(f'Saving SPICE model to {self.save_path_spice}...')
            self.save_spice(self.save_path_spice)
            ResumeState(self.save_path_spice).clear()   # the fit is complete: no resume state needed
   
    def predict(self, conditions: np.ndarray) -> np.ndarray:
        """
        Make predictions using both RNN and SPICE models.
        
        Args:
            conditions: Array of shape (n_participants, n_trials, n_features)
            
        Returns:
            Tuple containing:
            - RNN predictions
            - SPICE predictions
        """
        
        if isinstance(conditions, np.ndarray):
            conditions = torch.tensor(conditions, dtype=torch.float32, device=self.device)
        elif isinstance(conditions, torch.Tensor):
            pass
        else:
            raise TypeError(f"conditions must be either of type numpy.ndarray or torch.Tensor.")
        
        logits = self.model(conditions)[0]
        # SINDy mode: use member 0 (all members fitted to consensus targets)
        # RNN mode: use ensemble mean (no single member saw all data)
        if logits.dim() == 5:
            prediction = logits[0] if self.model.use_sindy else logits.mean(dim=0)
        else:
            prediction = logits
        prediction = prediction.detach().cpu().numpy()
        return prediction
    
    def print_spice_model(self, participant_id: int = 0, experiment_id: int = 0) -> None:
        """
        Get the learned SPICE features and equations.
        """
        
        self.model.print(participant_id=participant_id, experiment_id=experiment_id)

    def get_participant_embeddings(self, ensemble_id: int = 0) -> Dict:
        if hasattr(self.model, 'participant_embedding'):
            participant_ids = torch.arange(self.n_participants, device=self.device, dtype=torch.int32)
            embeddings = self.model.participant_embedding(participant_ids)  # (E, P, D)
            embeddings = embeddings[ensemble_id]  # (P, D)
            return {pid: embeddings[pid] for pid in range(self.n_participants)}
        else:
            print(f'RNN model has no participant_embedding module.')
            return None

    def get_sindy_coefficients(self, key_module: Optional[str] = None, aggregate: bool = False) -> Dict[str, np.ndarray]:
        """Returns a dict of modules holding a numpy array with the sindy coefficients of shape (ensemble, participant, experiment, coefficient)."""
        
        return self.model.get_sindy_coefficients(key_module=key_module, aggregate=aggregate)
    
    def count_sindy_coefficients(self, aggregate: bool = True):
        return self.model.count_sindy_coefficients(aggregate=aggregate)

    def count_parameters(self, aggregate: bool = True):
        """Active SINDy coefficients plus constants per (participant, experiment)."""
        return self.model.count_parameters(aggregate=aggregate)

    def get_modules(self):
        return self.model.get_modules()
    
    def get_candidate_terms(self, key_module: Optional[str] = None) -> Union[Dict[str, List[str]], List[str]]:
        return self.model.get_candidate_terms(key_module=key_module)
        
    def load_spice(self, path_model: str, deterministic: bool = True):
        
        # LOAD RNN MODEL AND OPTIMIZER
                
        # load trained parameters
        loaded_parameters = torch.load(path_model, map_location=torch.device('cpu'))
        
        # Infer ensemble_size from saved coefficient shape: (E, P, X, terms)
        self.model.ensemble_size = loaded_parameters['model']['sindy_coefficients.'+next(iter(self.model.submodules_rnn))].shape[0]
        self.ensemble_size = self.model.ensemble_size
        
        self.model = self.spice_class(
            spice_config=self.spice_config,
            n_actions=self.model.n_actions,
            n_items=self.model.n_items,
            n_reward_features=self.model.n_reward_features,
            n_participants=self.model.n_participants,
            n_experiments=self.model.n_experiments,
            sindy_polynomial_degree=self.model.sindy_polynomial_degree,
            ensemble_size=self.model.ensemble_size,
            use_sindy=True,
            device=self.model.device,
            embedding_size=self.model.embedding_size,
            compiled_forward=self.model.compiled_forward,
            **self.kwargs_spice_class,
            )
        
        # the model built above holds its theory-driven prior mask (set in its __init__, e.g. preprocess_coefficients); a
        # mask saved with the checkpoint can only narrow it further (checkpoints saved before the mask was kept in
        # them carry none, or an all-ones one)
        self.model.sindy_coefficients_presence = loaded_parameters['sindy_coefficients_presence']
        for module, saved_mask in loaded_parameters.get('sindy_coefficients_prior_mask', {}).items():
            self.model.sindy_coefficients_prior_mask[module] &= saved_mask.to(self.model.sindy_coefficients_prior_mask[module].device)

        self.model.load_state_dict(loaded_parameters['model'])
        # checkpoints saved before the module gate could be switched off carry none: module gates on
        for name, use_module_gate in loaded_parameters.get('module_gate', {}).items():
            self.model.submodules_rnn[name].use_module_gate = use_module_gate
        self.model.init_state(batch_size=self.model.n_participants)

        self.model = self.model.to(self.model.device)
        self.model.eval()
            
    def save_spice(self, path_rnn: str):
        """
        Save the SPICE model (RNN weights, optimizer state, and SINDy coefficient masks) to a .pkl file.

        Args:
            path_rnn: File path to save the model.
        """
        
        # Save RNN model
        state_dict = {
            'model': self.model.state_dict(),
            'optimizer': self.rnn_optimizer.state_dict(),
            'sindy_coefficients_presence': self.model.sindy_coefficients_presence,
            'sindy_coefficients_prior_mask': self.model.sindy_coefficients_prior_mask,
            # module gates switched off (set_regularization(module_gate=False)) are not in the state dict
            'module_gate': {name: rnn_module.use_module_gate for name, rnn_module in self.model.submodules_rnn.items()},
            }
        torch.save(state_dict, path_rnn)
        
    def set_device(self, device: torch.device):
        self.model.to(device)
        self.device = device
    
    def set_use_sindy(self, mode: bool = True):
        """Forward passes through the SINDy equations (True) or the RNN (False)."""
        self.use_sindy = mode
        self.model.use_sindy = mode
    
    def eval(self, use_sindy: bool = True):
        self.model.eval(use_sindy=use_sindy)
        self.set_use_sindy(mode=use_sindy)
        
    def train(self, mode: bool = True, use_sindy: bool = False):
        self.model.train(mode=mode, use_sindy=use_sindy)
        self.set_use_sindy(mode=use_sindy)
    
    def __call__(self, conditions: torch.Tensor, state: torch.Tensor = None) -> torch.Tensor:
        return self.model(conditions, state)