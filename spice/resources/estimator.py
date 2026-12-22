"""
SPICE training pipeline as a scikit-learn estimator
"""
import warnings
import time
import torch
import numpy as np
from sklearn.base import BaseEstimator
from typing import Dict, List, Optional, Union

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
        """Create the model and its optimizer.

        Args:
            spice_class (BaseModel): Class of the model: a precoded model or your own subclass of BaseModel.
            spice_config (SpiceConfig): Modules, memory states and inputs of the model.
            n_actions (int): Number of observable actions.
            n_participants (int): Number of participants in the dataset.
            n_experiments (int): Number of experiments in the dataset.
            n_items (int): Number of internal item representations. None: n_actions.
            n_reward_features (int): Number of reward columns in the dataset. None: n_actions.
            epochs (Optional[int]): Epochs of Stage 1.
            warmup_steps (Optional[int]): Epochs over which the SINDy weight rises exponentially; no pruning during the
                warm-up.
            bootstrap (Optional[bool]): Resample the training sessions with replacement for every ensemble member (only
                if ensemble_size > 1). False: every member sees the full dataset.
            n_steps_per_call (Optional[int]): Trials per backward pass (truncated BPTT). None: the full sequence.
            subblock_trials (Optional[int]): Stage 1 trains on sub-blocks of this many trials, run in parallel, instead
                of whole sessions (see ``fit_spice``). None: whole sessions.
            subblock_warmup (Optional[int]): Warm-up trials before every sub-block that do not count in the loss.
            checkpoint_trials (Optional[bool]): Gradient checkpointing of the trials in Stage 1, for models that run
                their trials through ``BaseModel.run_trial`` (same gradients, far less memory, one extra forward pass).
            batch_size (Optional[int]): Sessions per training batch. None: all sessions, halved until they fit into the
                GPU memory.
            learning_rate (Optional[float]): Learning rate of the RNN parameters.
            convergence_threshold (Optional[float]): Stage 1 stops early once the smoothed change of the loss falls
                below this value; 0: never.
            device (Optional[torch.device]): Device of the model.
            ensemble_size (Optional[int]): Number of ensemble members.
            l2_rnn (Optional[float]): L2 weight decay on the RNN parameters.
            feature_penalty (Optional[float]): Additional L2 weight decay on the group-level weights of the RNN modules
                (feature weights and biases, readout weights and bias). It keeps shrinking gates from being compensated
                by larger group-level weights and favours the solution with the smallest weights among those with equal
                behaviour.
            gate_penalty (Optional[float]): Penalty on the individual-level gates sigmoid(U @ embedding) in Stage 1.
                Gates near 0 switch features (and with all of them the module) off for a participant.
            gate_norm (Optional[str]): Norm of the gate penalty: 'l1' (indifferent to how an effect is split over gates)
                or 'log' (normalized log(1 + g/0.1): one open gate is cheaper than several half-open ones).
            dictionary_penalty (Optional[float]): Strength of a normalized log penalty on the group-level feature
                weights (inputs and state -> features, the shared dictionary), which then leave the L2 of
                `feature_penalty`; concentrates every feature on few inputs. 0: off.
            dictionary_bias (Optional[bool]): With dictionary_penalty > 0 the feature biases get the log penalty as well
                (and leave the L2 of `feature_penalty`), so that an offset is carried by few features and modules.
            module_gate (Optional[bool]): Individual-level gates of whole modules. False fixes them to 1 and leaves them
                out of the gate penalty: a module is then switched off by closing all its feature gates, at no extra
                cost per module.
            dropout (Optional[float]): Dropout rate of the RNN modules and embeddings.
            loss_fn (Optional[callable]): Loss of the behaviour, (prediction, target, **loss_fn_kwargs) -> scalar.
            loss_fn_kwargs (Optional[dict]): Further arguments of `loss_fn`.
            embedding_size (Optional[int]): Size of the participant embedding.
            use_sindy (Optional[bool]): Forward passes run through the equations instead of the RNN.
            sindy_weight (Optional[float]): Weight of the SINDy regularization of the RNN in Stage 1.
            sindy_alpha (Optional[float]): Strength of the L1 penalty on the SINDy coefficients.
            sindy_library_polynomial_degree (Optional[int]): Highest polynomial degree of the candidate terms.
            sindy_pruning_frequency (Optional[int]): Epochs between two pruning events.
            sindy_threshold_pruning (Optional[float]): Smallest |coefficient| with which a member counts as supporting a
                term in the ensemble ratio test. None: no threshold.
            sindy_ensemble_pruning (Optional[float]): Share of ensemble members that must support a term for it to
                survive; the main pruning mechanism.
            sindy_pruning_terms (Optional[int]): Terms removed at most per pruning event. None: chosen such that all
                terms could be removed within the epochs after the warm-up.
            sindy_refit (Optional[bool]): Run Stage 2 (refit of the equations on the frozen RNN).
            sindy_ridge (Optional[bool]): Start the coefficients of Stage 2.2 from a closed-form ridge regression; falls
                back to SGD from a random start if it fails. False: only SGD.
            sindy_shooting_steps (Optional[int]): Trials rolled out in Stage 2.2 before the error is measured. 1: one
                step ahead; larger values penalize errors that add up.
            sindy_refit_epochs (Optional[int]): SGD epochs of Stage 2.2 (coefficient estimation).
            verbose (Optional[bool]): Print the progress of the training.
            keep_log (Optional[bool]): Keep every line of the training log instead of updating one block.
            save_path_spice (Optional[str]): File (.pkl) to save the model to after the training.
            compiled_forward (Optional[bool]): Compile the forward pass of the modules with torch.compile.
            kwargs_spice_class (Optional[dict]): Further arguments of `spice_class`.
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
        """Fit the RNN and its equations (``fit_spice``) and save the model if `save_path_spice` is set.

        Args:
            data (np.ndarray, float, (sessions, outer_ts, within_ts, features)): Training inputs, xs of a SpiceDataset.
            targets (np.ndarray, float, (sessions, outer_ts, within_ts, n_actions)): Training targets, ys of a
                SpiceDataset.
            data_test (np.ndarray, float, (test sessions, outer_ts, within_ts, features)): Held-out inputs, scored
                during the training. None: no scoring.
            target_test (np.ndarray, float, (test sessions, outer_ts, within_ts, n_actions)): Held-out targets.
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
   
    def predict(self, conditions: np.ndarray) -> np.ndarray:
        """Outputs of the model (logits of the next choice), from the equations or the RNN (see ``eval``).

        Predictions of the equations are those of ensemble member 0, predictions of the RNN the mean over the members.

        Args:
            conditions (np.ndarray, float, (sessions, outer_ts, within_ts, features)): Inputs, xs of a SpiceDataset;
                array or tensor.

        Returns:
            prediction (np.ndarray, float, (sessions, outer_ts, 1, n_actions)): Logits (or the outputs of the model at
                hand).

        Raises:
            TypeError: If `conditions` is neither an array nor a tensor.
        """
        
        if isinstance(conditions, np.ndarray):
            conditions = torch.tensor(conditions, dtype=torch.float32, device=self.device)
        elif isinstance(conditions, torch.Tensor):
            pass
        else:
            raise TypeError("conditions must be either of type numpy.ndarray or torch.Tensor.")
        
        logits = self.model(conditions)[0]
        # SINDy mode: use member 0
        # RNN mode: use ensemble mean (no single member saw all data)
        if logits.dim() == 5:
            prediction = logits[0] if self.model.use_sindy else logits.mean(dim=0)
        else:
            prediction = logits
        prediction = prediction.detach().cpu().numpy()
        return prediction
    
    def print_spice_model(self, participant_id: int = 0, experiment_id: int = 0) -> None:
        """Print the equations of one participant.

        Args:
            participant_id (int): Index of the participant.
            experiment_id (int): Index of the experiment.
        """
        
        self.model.print(participant_id=participant_id, experiment_id=experiment_id)

    def get_sindy_coefficients(self, key_module: Optional[str] = None, aggregate: bool = False) -> Dict[str, np.ndarray]:
        """Coefficients of the equations, 0 for removed terms.

        Args:
            key_module (Optional[str]): Module to return. None: all modules.
            aggregate (bool): Average the coefficients over the ensemble members that hold the term.

        Returns:
            coefficients (dict[str, torch.Tensor], float, (E, P, X, n_terms) per module; (P, X, n_terms) with
                `aggregate`): Coefficients of each module.
        """
        
        return self.model.get_sindy_coefficients(key_module=key_module, aggregate=aggregate)
    
    def count_sindy_coefficients(self, aggregate: bool = True) -> torch.Tensor:
        """Number of active coefficients.

        Args:
            aggregate (bool): Count in the ensemble-averaged equations instead of each member's.

        Returns:
            counts (torch.Tensor, float, (P, X) with `aggregate`, else (E, P, X)): Active coefficients per participant
                and experiment.
        """
        return self.model.count_sindy_coefficients(aggregate=aggregate)

    def count_parameters(self, aggregate: bool = True) -> torch.Tensor:
        """Number of free parameters: the active coefficients plus the constants.

        Args:
            aggregate (bool): Count in the ensemble-averaged equations instead of each member's.

        Returns:
            counts (torch.Tensor, float, (P, X) with `aggregate`, else (E, P, X)): Parameters per participant and
                experiment.
        """
        return self.model.count_parameters(aggregate=aggregate)

    def get_modules(self) -> list[str]:
        """Names of the discovered modules.

        Returns:
            modules (list[str], n_modules entries): Module names.
        """
        return self.model.get_modules()
    
    def get_candidate_terms(self, key_module: Optional[str] = None) -> Union[Dict[str, List[str]], List[str]]:
        """Candidate terms of the equations.

        Args:
            key_module (Optional[str]): Module to return. None: all modules.

        Returns:
            terms (Union[Dict[str, List[str]], List[str]], n_terms entries per module): Term names of the module, or a
                dict of them for all modules.
        """
        return self.model.get_candidate_terms(key_module=key_module)
        
    def load_spice(self, path_model: str):
        """Load a saved model (``save_spice``). The model is rebuilt with the ensemble size of the file and set to
        evaluation with its equations.

        Args:
            path_model (str): Path of the .pkl file.
        """
        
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
        
        # the model built above holds its theory-driven prior mask (set in its __init__, mask_redundant_terms); a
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
            
    def save_spice(self, path: str):
        """Save the weights, the state of the optimizer and the masks of the active terms.

        Args:
            path (str): Path of the .pkl file.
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
        torch.save(state_dict, path)
        
    def set_use_sindy(self, mode: bool = True):
        """Choose whether forward passes run through the equations or the RNN.

        Args:
            mode (bool): True: equations, False: RNN.
        """
        self.use_sindy = mode
        self.model.use_sindy = mode
    
    def eval(self, use_sindy: bool = True):
        """Set the model to evaluation.

        Args:
            use_sindy (bool): Run forward passes through the equations (True) or the RNN (False).
        """
        self.model.eval(use_sindy=use_sindy)
        self.set_use_sindy(mode=use_sindy)
        
    def train(self, mode: bool = True, use_sindy: bool = False):
        """Set the model to training.

        Args:
            mode (bool): True: training, False: evaluation.
            use_sindy (bool): Run forward passes through the equations (True) or the RNN (False).
        """
        self.model.train(mode=mode, use_sindy=use_sindy)
        self.set_use_sindy(mode=use_sindy)
    
    def __call__(self, conditions: torch.Tensor, state: torch.Tensor = None) -> torch.Tensor:
        """Run the model.

        Args:
            conditions (torch.Tensor, float, (sessions, outer_ts, within_ts, features) or with a leading E): Inputs, xs
                of a SpiceDataset.
            state (dict[str, torch.Tensor] | None, (W, E, sessions, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, sessions, outer_ts, 1, n_actions)): Outputs of every ensemble member.
            state (dict[str, torch.Tensor], float, (W, E, sessions, I) per state): Memory states after the last trial.
        """
        return self.model(conditions, state)