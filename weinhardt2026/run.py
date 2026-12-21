"""
Test script for end-to-end differentiable SPICE training.
This runs the full pipeline with SINDy regularization during RNN training.
"""
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import json
import importlib
from pathlib import Path

# repository root on the path: study modules import weinhardt2026.utils (bruckner2025, foucault2026, weber2024)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spice import SpiceEstimator, SpiceDataset, csv_to_dataset, split_data_along_blockdim, split_data_along_timedim
from spice.resources.spice_training import cross_entropy_loss
from spice.resources.spice_training import _get_terminal_width

from studies.synthetic.benchmarking_qlearning import QLearning
from analysis.evaluation.model_evaluation import analysis_model_evaluation, categorical_log_likelihood


if __name__=='__main__':

    parser = argparse.ArgumentParser(description='Trains a SPICE-RNN with end-to-end differentiable SINDy on behavioral data.')
    
    # necessary parameters
    parser.add_argument('--module', type=str, default='spice.precoded.workingmemory', help='Module which holds the SPICE model and configuration')
    parser.add_argument('--model', type=str, default=None, help='Model name to load from and/or save to parameters of RNN')
    parser.add_argument('--data', type=str, default=None, help='Path to dataset')
    parser.add_argument('--model_kwargs', type=json.loads, default='{}', help='Additional kwargs for the SPICE model in JSON format, e.g. \'{"kwarg1": value1, "kwarg2": true}\'')
    
    # RNN training parameters
    parser.add_argument('--epochs', type=int, default=1000, help='Number of training epochs')
    parser.add_argument('--epochs_warmup', type=int, default=500, help='Number of training epochs for warmup (exp increase of sindy-weight; no pruning)')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--rnn_l2_lambda', type=float, default=0., help='L2 Reg of the RNN parameters')
    parser.add_argument('--feature_penalty', type=float, default=1e-4, help='L2 weight decay on the group-level RNN weights (features, readout incl. bias)')
    parser.add_argument('--gate_penalty', type=float, default=1e-2, help='L1 penalty on the individual-level gates of the RNN modules')
    parser.add_argument('--gate_norm', type=str, default='log', choices=('l1', 'log'), help="Norm of the gate penalty: 'l1' or 'log' (concentrated gates)")
    parser.add_argument('--dictionary_penalty', type=float, default=1e-2, help='Log penalty on the group-level feature weights, replacing their feature_penalty L2 (0 = disabled)')
    parser.add_argument('--no_module_gate', action='store_true', help='No individual-level module gates (fixed to 1): modules switch off via their feature gates only')
    parser.add_argument('--dictionary_bias', action=argparse.BooleanOptionalAction, default=True, help='The dictionary penalty covers the feature biases as well (they leave feature_penalty L2); --no-dictionary_bias keeps them under feature_penalty')
    parser.add_argument('--loss_kwargs', type=json.loads, default='{"label_smoothing": 0.01}', help='Learning rate')
    parser.add_argument('--ensemble', type=int, default=10, help='Number of independent members in the ensemble setup')
    parser.add_argument('--embedding', type=int, default=8, help='Embedding size of participants')

    # SINDy training parameters
    parser.add_argument('--sindy_skip_refit', action='store_false', help='Refits the SINDy coefficients in Stage 2 training (default: True)')
    parser.add_argument('--shooting_steps', type=int, default=100, help='Multi-step shooting horizon for Stage 2 SINDy refit (1=one-step-ahead, default: 100)')
    parser.add_argument('--sindy_refit_epochs', type=int, default=1000, help='SGD epochs of Stage 2.2 (coefficient estimation, default: 1000)')
    parser.add_argument('--sindy_weight', type=float, default=0., help='Weight for SINDy regularization during RNN training')
    parser.add_argument('--sindy_alpha', type=float, default=5e-4, help='Degree-weighted coefficient penalty strength (ridge alpha)')
    parser.add_argument('--polynomial_degree', type=int, default=2, help='Polynomial degree of the SINDy candidate library')
    parser.add_argument('--pruning_test', type=float, default=0.5, help='Minimum fraction of ensemble members that must exceed pruning_threshold for a term to survive (ensemble ratio test)')
    parser.add_argument('--pruning_threshold', type=float, default=0.05, help='Significance threshold value for SINDy coefficients')
    parser.add_argument('--pruning_frequency', type=int, default=100, help='Epochs between pruning events')
    parser.add_argument('--pruning_terms', type=int, default=None, help='Max terms pruned per event. None=auto-compute so coefficients can reach 0 within training.')
    
    # Data setup parameters
    parser.add_argument('--data_kwargs', type=json.loads, default='{}', help='additional kwargs for csv_to_dataset for loading the data correctly.')
    parser.add_argument('--n_items', type=int, default=None, help='Number of items in dataset; Default None: As many items as actions (automatically detected from dataset);')
    parser.add_argument('--n_participants', type=int, default=None, help='Number of participant parameter sets; Default None: one per participant in the training data. 1 trains a group model (all sessions pooled).')
    parser.add_argument('--train_ratio_time', type=float, default=None, help='Ratio of data used for training. Split along time dimension. Not combinable with test_blocks')
    parser.add_argument('--test_blocks', type=str, default=None, help='Comma-separated list of integeres which indicate test sessions. Not combinable with train_ratio_time')

    parser.add_argument('--seed', type=int, default=None, help='Random seed for weight initialization and training. Default None: no seeding. Set it to compare model configurations on identical initialization.')
    parser.add_argument('--bootstrap', action='store_true', help='Bootstrap the data for each ensemble member (Only active if ensemble>1)')
    parser.add_argument('--subblock_trials', type=int, default=None, help='Stage 1 on sub-blocks of this many trials, run in parallel, instead of whole sessions (default: whole sessions)')
    parser.add_argument('--subblock_warmup', type=int, default=0, help='Warm-up trials before every sub-block, not counted in the loss')
    parser.add_argument('--checkpoint_trials', action='store_true', help='Gradient checkpointing of the trials in Stage 1 (models with BaseModel.run_trial): same gradients, far less memory')
    parser.add_argument('--no_compile', action='store_true', help='Run the RNN modules eagerly instead of through torch.compile (compilation unrolls the within-trial loop; slow for large W)')
    parser.add_argument('--prototyping', action='store_true', help='Rapid prototyping: truncate the data to the first 100 trials and 50 participants.')
    parser.add_argument('--results', action='store_true', help='Shows the results using a fitted SPICE model. The results are value-dynamics-over-time plot, a parameter distribution histogram, and the corresponding symbolic SPICE model.')
    
    args = parser.parse_args()
    
    # ----------------------------------------------------------------------------------------------------------------------------------
    # DEBUG CONFIGURATION
    # ----------------------------------------------------------------------------------------------------------------------------------
    
    
    # args.data = "weinhardt2026/data/synthetic/synthetic_256p_0_0.csv"
    # args.model = args.data.replace("data", "params").replace("/synthetic_", "/spice_synthetic_test_").replace(".csv", ".pkl")
    
    # args.model = "weinhardt2026/params/eckstein2022/spice_eckstein2022.pkl"
    # args.data = "weinhardt2026/data/eckstein2022/eckstein2022.csv"
    # args.train_ratio_time = 0.8
    
    # args.module = "studies.eckstein2026.spice_eckstein2026_2"
    # args.model = "weinhardt2026/studies/eckstein2026/params/spice_eckstein2026.pkl"
    # args.data = "weinhardt2026/studies/eckstein2026/data/eckstein2024.csv"
    # args.test_blocks = "1,3"
    
    # args.model = "weinhardt2026/params/dezfouli2019/spice_dezfouli2019_test.pkl"
    # args.data = "weinhardt2026/data/dezfouli2019/dezfouli2019.csv"
    # args.test_blocks = "3,6,9"
    
    # args.data="weinhardt2026/data/sugawara2021/sugawara2021.csv" 
    # args.model="weinhardt2026/params/sugawara2021/spice_sugawara2021.pkl" 
    # args.additional_columns="shown_at_0,shown_at_1,shown_at_0_next,shown_at_1_next"
    # args.n_items=8
    # args.test_blocks="1"
    
    # args.data = "weinhardt2026/data/weber2024/weber2024.csv" 
    # args.model = "weinhardt2026/params/weber2024/spice_weber2024.pkl" 
    # args.additional_columns = None,
    # args.test_blocks = "4,8,12"
    # ----------------------------------------------------------------------------------------------------------------------------------
    
    example_participant = 2
    plot_coef_dist = True
    
    if args.train_ratio_time and args.test_blocks:
        raise ValueError("kwargs train_ratio_time and test_blocks cannot be assigned at the same time.")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        print(f"Random seed: {args.seed}")
    
    print("\n"+"="*_get_terminal_width())
    print(f"Module: {args.module}")
    print(f"Dataset: {args.data}")

    # The study module is the single source of truth for everything task-specific.
    # Besides SpiceModel and CONFIG it may define these optional hooks, which keep
    # studies that need preprocessing runnable through this generic entry point:
    #   prepare_dataframe(df) -> df        applied to the raw CSV before csv_to_dataset
    #   prepare_dataset(dataset) -> dataset applied to the SpiceDataset before splitting
    #   NORMALIZE_REWARDS: bool            skip reward normalization (continuous tasks)
    #   LOSS_FN / LOSS_FN_KWARGS           behavioral loss (defaults to cross-entropy)
    #   LOG_LIKELIHOOD_FN                  log likelihood per trial for the evaluation (defaults to categorical)
    #   ESTIMATOR_KWARGS: dict             overrides for auto-detected estimator kwargs
    spice_module = importlib.import_module(args.module)
    spice_model = spice_module.SpiceModel
    spice_config = spice_module.CONFIG
    prepare_dataframe = getattr(spice_module, 'prepare_dataframe', None)
    prepare_dataset = getattr(spice_module, 'prepare_dataset', None)

    data = args.data
    if prepare_dataframe is not None:
        print(f"Preprocessing: {args.module}.prepare_dataframe")
        data = prepare_dataframe(pd.read_csv(args.data))

    dataset = csv_to_dataset(
        file=data,
        **args.data_kwargs,
    )
    if getattr(spice_module, 'NORMALIZE_REWARDS', True):
        dataset.normalize_rewards()
    if prepare_dataset is not None:
        print(f"Preprocessing: {args.module}.prepare_dataset")
        dataset = prepare_dataset(dataset)
    
    if args.train_ratio_time:
        args.test_blocks = None
        dataset_train, dataset_test = split_data_along_timedim(dataset, args.train_ratio_time)
    elif args.test_blocks:
        args.test_blocks = [int(item) for item in args.test_blocks.split(',')]
        dataset_train, dataset_test = split_data_along_blockdim(dataset, args.test_blocks)
    else:
        print("Training/test split: None")
        dataset_train, dataset_test = dataset, dataset    
    
    
    # --------------------------------------------------------------------------------------------
    # RAPID PROTOTYPING
    if args.prototyping:
        print("Rapid prototyping: truncating to 100 trials and 50 participants")

        def truncate(dataset):
            return SpiceDataset(
                dataset.xs[:, :100], dataset.ys[:, :100],
                n_reward_features=dataset.n_reward_features,
                continuous_action=dataset.continuous_action,
            )

        def keep_subset(dataset, subset):
            participant_ids = dataset.xs[:, 0, 0, -1]
            mask = torch.isin(participant_ids, subset)
            return SpiceDataset(
                dataset.xs[mask], dataset.ys[mask],
                n_reward_features=dataset.n_reward_features,
                continuous_action=dataset.continuous_action,
            )

        keep_participants = torch.arange(0, 50)
        dataset_train = keep_subset(truncate(dataset_train), keep_participants)
        dataset_test = keep_subset(truncate(dataset_test), keep_participants)
    # --------------------------------------------------------------------------------------------
    
    
    dataset_tuple = dataset_train.xs, dataset_train.ys, dataset_test.xs, dataset_test.ys
    
    n_actions = dataset_train.ys.shape[-1]
    n_participants = args.n_participants if args.n_participants else len(dataset_train.xs[..., -1].unique())
    n_experiments = len(dataset_train.xs[..., -2].unique())
    n_items = args.n_items if args.n_items else n_actions
    n_sessions = dataset.xs.shape[0]

    # Studies whose ys carry extra columns (e.g. loss metadata) declare the true
    # action/item count themselves; everything else is inferred from the data.
    estimator_kwargs = dict(
        n_actions=n_actions,
        n_items=n_items,
        n_experiments=n_experiments,
        n_reward_features=dataset_train.n_reward_features,
        loss_fn=getattr(spice_module, 'LOSS_FN', cross_entropy_loss),
        loss_fn_kwargs=getattr(spice_module, 'LOSS_FN_KWARGS', args.loss_kwargs),
    )
    estimator_kwargs.update(getattr(spice_module, 'ESTIMATOR_KWARGS', {}))
    n_actions, n_items = estimator_kwargs['n_actions'], estimator_kwargs['n_items']

    print(f"Dataset size: {n_participants} participants, {n_actions} actions, {n_items} items")
    
    estimator = SpiceEstimator(
        
        # model paramaeters
        spice_class=spice_model,
        spice_config=spice_config,
        n_participants=n_participants,
        kwargs_spice_class=args.model_kwargs,
        **estimator_kwargs,
        
        # rnn training parameters
        epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=args.epochs_warmup,
        ensemble_size=args.ensemble,
        l2_rnn=args.rnn_l2_lambda,
        feature_penalty=args.feature_penalty,
        gate_penalty=args.gate_penalty,
        gate_norm=args.gate_norm,
        dictionary_penalty=args.dictionary_penalty,
        dictionary_bias=args.dictionary_bias,
        module_gate=not args.no_module_gate,
        dropout=0.1,
        embedding_size=args.embedding,
        bootstrap=args.bootstrap,
        subblock_trials=args.subblock_trials,
        subblock_warmup=args.subblock_warmup,
        checkpoint_trials=args.checkpoint_trials,

        # sindy fitting parameters
        sindy_weight=args.sindy_weight,
        sindy_alpha=args.sindy_alpha,
        sindy_library_polynomial_degree=args.polynomial_degree,
        sindy_pruning_frequency=args.pruning_frequency,
        sindy_threshold_pruning=args.pruning_threshold,
        sindy_ensemble_pruning=args.pruning_test,
        sindy_pruning_terms=args.pruning_terms,
        sindy_shooting_steps=args.shooting_steps,
        sindy_refit_epochs=args.sindy_refit_epochs,
        sindy_ridge=True,

        # other parameters
        compiled_forward=not args.no_compile,
        verbose=True,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        save_path_spice=args.model,
    )
    
    if args.epochs == 0:
        estimator.load_spice(args.model)
    estimator.sindy_refit = args.sindy_skip_refit
    
    if estimator.epochs > 0 or estimator.sindy_refit:
        training_device_str = "CUDA" if estimator.device == torch.device('cuda') else "CPU"
        print("Training device:", training_device_str)
        print("="*_get_terminal_width())
        # if args.epochs > 0:
        estimator.fit(*dataset_tuple)
        
        print("\nTraining complete!")
        
        print(f"\nModel saved to: {args.model}")
    
    if args.results:
        
        print("\nEvaluation (train: likelihood, AIC, BIC; test: likelihood):")
        analysis_model_evaluation(
            dataset_train=dataset_train,
            dataset_test=dataset_test,
            spice_model=estimator,
            verbose=True,
            log_likelihood_fn=getattr(spice_module, 'LOG_LIKELIHOOD_FN', categorical_log_likelihood),
        )

        # agents={
        #     'rnn': estimator.rnn_agent,
        #     }
        
        # mask_participant = dataset.xs[:, 0, 0, -1] == example_participant
        
        # if args.sindy_weight > 0:
            
        #     agents['spice'] = estimator.spice_agent
            
        #     # Print example SPICE model for first participant
        #     print(f"\nExample SPICE model (participant {example_participant}; n_parameters = {int(estimator.spice_agent.count_parameters()[example_participant, 0])}):")
        #     print("-" * _get_terminal_width())
        #     estimator.print_spice_model(participant_id=example_participant)
        #     print("-" * _get_terminal_width())

        # if 'synthetic' in args.data:
        #     rl_parameters = ['beta_reward', 'beta_choice', 'alpha_reward', 'alpha_penalty', 'alpha_choice', 'forget_rate']
        #     dataset = csv_to_dataset(
        #         file=args.data,
        #         additional_inputs=rl_parameters,
        #     )
            
        #     agents['groundtruth'] = Agent(QLearning(
        #         n_actions=2,
        #         n_participants=n_participants,
        #         n_experiments=n_experiments,
        #         beta_reward=dataset.xs[mask_participant][0, 0, 0, n_actions*2+0].item(),
        #         beta_choice=dataset.xs[mask_participant][0, 0, 0, n_actions*2+1].item(),
        #         alpha_reward=dataset.xs[mask_participant][0, 0, 0, n_actions*2+2].item(),
        #         alpha_penalty=dataset.xs[mask_participant][0, 0, 0, n_actions*2+3].item(),
        #         alpha_choice=dataset.xs[mask_participant][0, 0, 0, n_actions*2+4].item(),
        #         forget_rate=dataset.xs[mask_participant][0, 0, 0, n_actions*2+5].item(),
        #     ), use_sindy=True, deterministic=True)

        # fig, axs = plot_session(
        #     agents,
        #     experiment=dataset.xs[mask_participant][0],
        #     signals_to_plot=['value_reward', 'value_choice'],
        #     )

        # plt.show()

        # # =====================================================================
        # # Plotting section: SINDy coefficients across participants
        # # =====================================================================
        # if args.sindy_weight > 0 and plot_coef_dist:
        #     print("\nGenerating coefficient variance plots across participants...")

        #     # Extract coefficients for all participants
        #     ensemble_idx = 0  # Use first ensemble member
        #     coeff_data = {}

        #     # load ground truth model if given in data
        #     if 'synthetic' in args.data:
        #         # dataset with ground truth parameters has already been loaded
        #         # extract parameters for each participant
        #         rl_parameter_dict = {param: torch.zeros(n_participants, n_experiments) for param in rl_parameters}
        #         for index_participant in dataset.xs[:, 0, -1].unique().long():
        #             mask_participant = dataset.xs[:, 0, -1] == index_participant
        #             params_participant = dataset.xs[mask_participant][0, 0, n_actions*2:-3]
        #             for index_param, param in enumerate(rl_parameters):
        #                 rl_parameter_dict[param][index_participant, 0] = params_participant[index_param]
                        
        #         # initialize the model
        #         qlearning = QLearning(
        #             n_actions=n_actions,
        #             n_participants=n_participants,
        #             n_experiments=n_experiments,
        #             **rl_parameter_dict,
        #         )
        #     else:
        #         qlearning = None
            
        #     for module_name in estimator.model.submodules_rnn:
        #         # Get coefficients: [n_participants, n_experiments, n_library_terms]
        #         coeffs = estimator.model.sindy_coefficients[module_name][ensemble_idx].detach().cpu().numpy()
        #         mask = estimator.model.sindy_coefficients_presence[module_name][ensemble_idx].cpu().numpy()

        #         # Apply mask and adjust identity terms
        #         sparse_coeffs = coeffs * mask

        #         # Add 1 to the identity term (where term == module_name)
        #         term_names = estimator.model.sindy_candidate_terms[module_name]
        #         for idx, term in enumerate(term_names):
        #             if term == module_name:
        #                 sparse_coeffs[..., idx] += 1

        #         coeff_data[module_name] = {
        #             'coeffs': sparse_coeffs,
        #             'terms': term_names
        #         }

        #         # Map ground truth coefficients from qlearning to SPICE positions
        #         if qlearning is not None:
        #             gt_coeffs = np.zeros((n_participants, len(term_names)))
        #             candidate_terms_qlearning = qlearning.sindy_candidate_terms[module_name]
        #             for term in candidate_terms_qlearning:
        #                 if term not in term_names:
        #                     raise ValueError(f"Candidate term {term} of the ground truth model was not found among the candidate terms of the fitted model ({term_names}).")
        #                 idx_spice = term_names.index(term)
        #                 idx_qlearning = candidate_terms_qlearning.index(term)
        #                 gt_coeffs[:, idx_spice] = qlearning.sindy_coefficients[module_name][0, :, 0, idx_qlearning].detach().cpu().numpy()

        #             # Add 1 to identity terms (same transformation as SPICE)
        #             for idx, term in enumerate(term_names):
        #                 if term == module_name:
        #                     gt_coeffs[:, idx] += 1

        #             coeff_data[module_name]['gt_coeffs'] = gt_coeffs

        #     # Collect all coefficients for one figure
        #     all_terms = []
        #     all_coeffs_list = []
        #     all_gt_coeffs_list = []

        #     for module_name, data in coeff_data.items():
        #         coeffs = data['coeffs']
        #         terms = data['terms']
        #         gt_coeffs = data.get('gt_coeffs', None)

        #         for idx, term in enumerate(terms):
        #             all_terms.append(f"{module_name}: {term}")
        #             all_coeffs_list.append(coeffs[..., idx])
        #             if gt_coeffs is not None:
        #                 all_gt_coeffs_list.append(gt_coeffs[..., idx])
        #             else:
        #                 all_gt_coeffs_list.append(None)

        #     n_total_terms = len(all_terms)

        #     # Create single figure with all coefficient histograms
        #     n_cols = min(4, n_total_terms)
        #     n_rows = (n_total_terms + n_cols - 1) // n_cols

        #     fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
        #     fig.suptitle('Coefficient Distribution Across Participants (Normalized)', fontsize=14, fontweight='bold')

        #     if n_total_terms == 1:
        #         axes = [axes]
        #     else:
        #         axes = axes.flatten()

        #     for idx, (term_name, coeff_values) in enumerate(zip(all_terms, all_coeffs_list)):
        #         ax = axes[idx]
        #         gt_coeff_values = all_gt_coeffs_list[idx]

        #         # Calculate mean and std for normalization (using SPICE values as reference)
        #         mean_val = coeff_values.mean()
        #         std_val = coeff_values.std()

        #         # Normalize SPICE coefficients: (x - mean) / std
        #         if std_val > 0:
        #             normalized_coeffs = (coeff_values - mean_val) / std_val
        #         else:
        #             normalized_coeffs = coeff_values - mean_val

        #         # Normalize ground truth and plot both with shared bin edges
        #         if gt_coeff_values is not None:
        #             if std_val > 0:
        #                 normalized_gt = (gt_coeff_values - mean_val) / std_val
        #             else:
        #                 normalized_gt = gt_coeff_values - mean_val
        #             # Compute shared bin edges for both distributions
        #             all_vals = np.concatenate([normalized_coeffs.flatten(), normalized_gt.flatten()])
        #             bin_edges = np.linspace(all_vals.min(), all_vals.max(), 16)
        #             ax.hist(normalized_gt, bins=bin_edges, color='tab:blue', alpha=0.7, edgecolor='black', label='Ground Truth')
        #             ax.hist(normalized_coeffs, bins=bin_edges, color='tab:orange', alpha=0.7, edgecolor='black', label='SPICE-EQ')
        #         else:
        #             # Plot SPICE histogram only (orange)
        #             ax.hist(normalized_coeffs, bins=15, color='tab:orange', alpha=0.7, edgecolor='black', label='SPICE-EQ')

        #         # Add vertical line at mean (which should be 0 after normalization)
        #         ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Mean')

        #         ax.set_title(f'{term_name}', fontsize=9)
        #         ax.grid(True, alpha=0.3, axis='y')
        #         ax.legend(fontsize=8)

        #     # Hide unused subplots
        #     for idx in range(n_total_terms, len(axes)):
        #         axes[idx].axis('off')

        #     plt.tight_layout()
        #     plt.show()

        #     print(f"Coefficient distribution plot generated with {n_total_terms} coefficients from {len(coeff_data)} modules.")
