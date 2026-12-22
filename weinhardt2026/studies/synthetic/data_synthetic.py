import numpy as np
import torch

from spice.resources.spice_utils import SpiceDataset
from spice.utils.convert_dataset import dataset_to_csv

import sys, os
from typing import Callable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from weinhardt2026.studies.synthetic.benchmarking_qlearning import QLearning


# --- Configuration ---
list_n_participants = [32, 64, 128, 256, 512]
n_trials_per_block = 100
n_blocks_per_participant = 4
n_iterations_per_participant = 8
n_actions = 2
sigma = [0.2]
seed = 42  # parameters, environment and choices are reproducible across regenerations

# 'raw': parameters sampled independently; model types (active mechanisms) occur with the resulting
#            frequencies (e.g. ~90% with choice perseveration)
# 'balanced': model type sampled uniformly from MODEL_TYPES first, then parameters conditional on it
sampling =  'balanced' #'raw'

base_name = 'weinhardt2026/studies/synthetic/data/synthetic_*.csv' if sampling == 'raw' else 'weinhardt2026/studies/synthetic/data/synthetic_balanced_*.csv'

zero_threshold = 0.2
parameter_variance = 0.2
parameters_mean = {
    'beta_reward': 3.0,
    'beta_choice': 1.0,
    'alpha_reward': 0.5,
    'alpha_penalty': 0.5,
    'forget_rate': 0.2,
    'alpha_choice': 0.5,
}


# Model types for balanced sampling: active mechanisms per type (definitions as in parameter_recovery.py):
# Reward: beta_reward > 0; Asymmetry: alpha_penalty != alpha_reward; Forgetting: forget_rate > 0;
# Choice: beta_choice > 0 and alpha_choice > 0. Asymmetry and Forgetting require Reward.
MODEL_TYPES = (
    ('Reward',),
    ('Choice',),
    ('Reward', 'Asymmetry'),
    ('Reward', 'Forgetting'),
    ('Reward', 'Choice'),
    ('Reward', 'Asymmetry', 'Forgetting'),
    ('Reward', 'Asymmetry', 'Choice'),
    ('Reward', 'Forgetting', 'Choice'),
    ('Reward', 'Asymmetry', 'Forgetting', 'Choice'),
)


# --- Utility functions ---

def compute_beta_dist_params(mean: float, var: float) -> tuple[float, float]:
    """Parameters of a Beta distribution with a given mean and spread.

    Args:
        mean (float): Mean.
        var (float): Spread; used squared, so close to a standard deviation.

    Returns:
        a (float): First parameter.
        b (float): Second parameter.
    """
    n = mean * (1 - mean) / var ** 2
    a = mean * n
    b = (1 - mean) * n
    return a, b


def sample_parameters_for_n(n_participants: int) -> dict:
    """Sample Q-learning parameters within their valid ranges, as the original generator:

        beta_reward, beta_choice: Beta(0.5, var) scaled by 2 * mean, zero-thresholded, at least one non-zero per participant
        forget_rate, alpha_choice: Beta(mean, var), zero-thresholded
        alpha_reward, alpha_penalty: Beta(mean, var), set to their mean when close

    Args:
        n_participants (int): Number of participants.

    Returns:
        parameters (dict, (n_participants,) per parameter): The parameters.
    """
    parameters = {}

    # Scale parameters: ensure at least one of beta_reward, beta_choice is non-zero
    parameters['beta_reward'] = np.zeros(n_participants)
    parameters['beta_choice'] = np.zeros(n_participants)

    while np.any((parameters['beta_reward'] == 0) & (parameters['beta_choice'] == 0)):
        mask = (parameters['beta_reward'] == 0) & (parameters['beta_choice'] == 0)
        n_resample = mask.sum()
        parameters['beta_reward'][mask] = np.random.beta(
            *compute_beta_dist_params(0.5, parameter_variance), n_resample)
        parameters['beta_choice'][mask] = np.random.beta(
            *compute_beta_dist_params(0.5, parameter_variance), n_resample)
        parameters['beta_reward'][mask] *= (
            2 * parameters_mean['beta_reward']
            * (parameters['beta_reward'][mask] > zero_threshold))
        parameters['beta_choice'][mask] *= (
            2 * parameters_mean['beta_choice']
            * (parameters['beta_choice'][mask] > zero_threshold))

    # Auxiliary parameters with zero-threshold
    parameters['forget_rate'] = np.random.beta(
        *compute_beta_dist_params(parameters_mean['forget_rate'], parameter_variance),
        n_participants)
    parameters['forget_rate'] *= (parameters['forget_rate'] > zero_threshold)

    parameters['alpha_choice'] = np.random.beta(
        *compute_beta_dist_params(parameters_mean['alpha_choice'], parameter_variance),
        n_participants)
    parameters['alpha_choice'] *= (parameters['alpha_choice'] > zero_threshold)

    # Learning rates: no zero-threshold, symmetrize when close
    parameters['alpha_reward'] = np.random.beta(
        *compute_beta_dist_params(parameters_mean['alpha_reward'], parameter_variance),
        n_participants)
    parameters['alpha_penalty'] = np.random.beta(
        *compute_beta_dist_params(parameters_mean['alpha_penalty'], parameter_variance),
        n_participants)
    idx_sym = np.abs(parameters['alpha_reward'] - parameters['alpha_penalty']) < zero_threshold
    mean_alpha = (parameters['alpha_reward'][idx_sym] + parameters['alpha_penalty'][idx_sym]) / 2
    parameters['alpha_reward'][idx_sym] = mean_alpha
    parameters['alpha_penalty'][idx_sym] = mean_alpha

    return parameters


def sample_above_threshold(sampler: Callable[[int], np.ndarray], n: int) -> np.ndarray:
    """Draw values above zero_threshold by rejection.

    Args:
        sampler (Callable[[int], np.ndarray]): k -> k draws, (k,).
        n (int): Number of values.

    Returns:
        values (np.ndarray, (n,)): The values.
    """
    values = np.empty(0)
    while len(values) < n:
        draws = sampler(2 * (n - len(values)) + 1)
        values = np.concatenate([values, draws[draws > zero_threshold]])
    return values[:n]


def sample_parameters_balanced(n_participants: int) -> dict:
    """Sample Q-learning parameters with model types (active mechanisms) balanced across participants.

    Each model type of MODEL_TYPES is assigned to n_participants / len(MODEL_TYPES) participants (as evenly as possible,
    in random order). Parameters of active mechanisms come from the same distributions as in
    ``sample_parameters_for_n``, restricted to the active range (above zero_threshold, or asymmetric by at least
    zero_threshold); parameters of inactive mechanisms are switched off.

    Args:
        n_participants (int): Number of participants.

    Returns:
        parameters (dict, (n_participants,) per parameter): The parameters.
    """
    types = np.random.permutation(np.resize(np.arange(len(MODEL_TYPES)), n_participants))
    # per mechanism: which participants have it
    active = {}
    for mechanism in ('Reward', 'Asymmetry', 'Forgetting', 'Choice'):
        active[mechanism] = np.zeros(n_participants, dtype=bool)
        for participant, model_type in enumerate(types):
            active[mechanism][participant] = mechanism in MODEL_TYPES[model_type]
    # inverse temperatures: threshold on the unscaled Beta(0.5, var) draw, then scaled by 2*mean (as in sample_parameters_for_n)
    beta_raw_sampler = lambda k: np.random.beta(*compute_beta_dist_params(0.5, parameter_variance), k)
    rate_sampler = lambda mean: lambda k: np.random.beta(*compute_beta_dist_params(mean, parameter_variance), k)

    parameters = {key: np.zeros(n_participants) for key in parameters_mean}

    # Reward: inverse temperature above threshold; symmetric learning rate unless Asymmetry
    n_reward = active['Reward'].sum()
    parameters['beta_reward'][active['Reward']] = 2 * parameters_mean['beta_reward'] * sample_above_threshold(beta_raw_sampler, n_reward)
    alpha = rate_sampler(parameters_mean['alpha_reward'])(n_participants)
    parameters['alpha_reward'] = alpha.copy()
    parameters['alpha_penalty'] = alpha.copy()

    # Asymmetry: redraw the pair until the learning rates differ by at least zero_threshold
    for idx in np.where(active['Asymmetry'])[0]:
        while True:
            a_reward = rate_sampler(parameters_mean['alpha_reward'])(1)[0]
            a_penalty = rate_sampler(parameters_mean['alpha_penalty'])(1)[0]
            if abs(a_reward - a_penalty) >= zero_threshold:
                parameters['alpha_reward'][idx], parameters['alpha_penalty'][idx] = a_reward, a_penalty
                break

    # Forgetting
    parameters['forget_rate'][active['Forgetting']] = sample_above_threshold(
        rate_sampler(parameters_mean['forget_rate']), active['Forgetting'].sum())

    # Choice perseveration: inverse temperature and learning rate above threshold
    n_choice = active['Choice'].sum()
    parameters['beta_choice'][active['Choice']] = 2 * parameters_mean['beta_choice'] * sample_above_threshold(beta_raw_sampler, n_choice)
    parameters['alpha_choice'][active['Choice']] = sample_above_threshold(rate_sampler(parameters_mean['alpha_choice']), n_choice)

    return parameters


class VectorizedBanditsDrift:
    """Vectorized drifting two-armed bandit for all sessions in parallel."""

    def __init__(self, n_sessions: int, drift_sigma: float, n_actions: int = 2):
        """Create the bandits; ``new_sess`` must be called before the first step.

        Args:
            n_sessions (int): Number of sessions.
            drift_sigma (float): S.d. of the drift of the reward probabilities per trial.
            n_actions (int): Number of arms.
        """
        self.n_sessions = n_sessions
        self.drift_sigma = drift_sigma
        self.n_actions = n_actions
        self.reward_probs = None

    def new_sess(self):
        """Sample new reward probabilities for all sessions."""
        self.reward_probs = np.random.rand(self.n_sessions, self.n_actions)

    def step(self, choices: np.ndarray) -> np.ndarray:
        """Sample the rewards of one trial and let the reward probabilities drift.

        Args:
            choices (np.ndarray, int, (n_sessions,)): Chosen arms.

        Returns:
            rewards (np.ndarray, (n_sessions, n_actions)): 0 or 1 for the chosen arm, NaN for the others.
        """
        # Sample binary rewards based on current probabilities
        all_rewards = (np.random.rand(self.n_sessions, self.n_actions)
                       < self.reward_probs).astype(float)

        # Partial feedback: only reveal chosen arm
        rewards = np.full((self.n_sessions, self.n_actions), np.nan)
        idx = np.arange(self.n_sessions)
        rewards[idx, choices] = all_rewards[idx, choices]

        # Apply Gaussian drift and clip
        drift = np.random.normal(0, self.drift_sigma, (self.n_sessions, self.n_actions))
        self.reward_probs = np.clip(self.reward_probs + drift, 0, 1)

        return rewards


def build_single_step_input(
    choice_onehot: np.ndarray,
    rewards: np.ndarray,
    block: int,
    experiment_id: int,
    participant_ids: np.ndarray,
) -> torch.Tensor:
    """Build the input of the QLearning model for one trial.

    Args:
        choice_onehot (np.ndarray, (B, A)): One-hot choices.
        rewards (np.ndarray, (B, A)): Rewards; NaN for unchosen arms.
        block (int): Block.
        experiment_id (int): Experiment.
        participant_ids (np.ndarray, int, (B,)): Participants.

    Returns:
        xs (torch.Tensor, float, (B, 1, 1, 2 * A + 5)): Input features.
    """
    B = choice_onehot.shape[0]
    metadata = np.stack([
        np.zeros(B),                                  # time_trial
        np.zeros(B),                                  # trials (overwritten by init_forward_pass)
        np.full(B, block, dtype=float),               # block
        np.full(B, experiment_id, dtype=float),        # experiment_id
        participant_ids.astype(float),                 # participant_id
    ], axis=-1)  # (B, 5)

    xs = np.concatenate([choice_onehot, rewards, metadata], axis=-1)  # (B, 9)
    xs = torch.tensor(xs, dtype=torch.float32).unsqueeze(1).unsqueeze(1)  # (B, 1, 1, 9)
    return xs


def build_output_xs(
    choices_onehot: np.ndarray,
    rewards: np.ndarray,
    params: dict,
    block: int,
    experiment_id: int,
    participant_ids: np.ndarray,
) -> torch.Tensor:
    """Build the features of a simulated block with the generating parameters as columns.

    Args:
        choices_onehot (np.ndarray, (B, T, A)): One-hot choices.
        rewards (np.ndarray, (B, T, A)): Rewards; NaN for unchosen arms.
        params (dict, (n_participants,) per parameter): Parameters of all participants.
        block (int): Block.
        experiment_id (int): Experiment.
        participant_ids (np.ndarray, int, (B,)): Participants; indices into `params`.

    Returns:
        xs (torch.Tensor, float, (B, T, 1, 2 * A + 2 * n_params + 5)): [actions, rewards, params, mean_params,
            time_trial, trials, block, experiment_id, participant_id].
    """
    B, T, A = choices_onehot.shape

    # Build parameter columns (constant across trials)
    param_cols = []
    mean_param_cols = []
    for key in params:
        param_vals = params[key][participant_ids]  # (B,)
        param_cols.append(np.broadcast_to(param_vals[:, None], (B, T)))
        mean_param_cols.append(np.broadcast_to(
            np.full((B, T), parameters_mean[key]), (B, T)))

    params_block = np.stack(param_cols, axis=-1)          # (B, T, n_params)
    means_block = np.stack(mean_param_cols, axis=-1)      # (B, T, n_params)

    # Metadata
    metadata = np.zeros((B, T, 5), dtype=np.float32)
    metadata[:, :, 0] = 0                                  # time_trial
    metadata[:, :, 1] = 0                                  # trials
    metadata[:, :, 2] = block                              # block
    metadata[:, :, 3] = experiment_id                      # experiment_id
    metadata[:, :, 4] = participant_ids[:, None]           # participant_id

    xs = np.concatenate([
        choices_onehot,
        rewards,
        params_block,
        means_block,
        metadata,
    ], axis=-1)  # (B, T, 2*A + 2*n_params + 5)

    return torch.tensor(xs, dtype=torch.float32).unsqueeze(2)  # (B, T, W=1, F)


# --- Main generation ---

def generate_all():
    """Generate and save the synthetic datasets for all participant counts, iterations and experiments. All participants
    are simulated together in one batch and split per dataset at the end."""

    # Total participant pool
    total_participants = sum(list_n_participants) * n_iterations_per_participant

    # Build index mapping: (start_idx, end_idx, n_p, iteration)
    participant_groups = []
    idx = 0
    for iteration in range(n_iterations_per_participant):
        for n_p in list_n_participants:
            participant_groups.append((idx, idx + n_p, n_p, iteration))
            idx += n_p

    # Participant IDs for the full pool (0..total-1)
    pool_participant_ids = np.arange(total_participants)

    for experiment_id in range(len(sigma)):

        # Sample parameters for the entire pool; balanced sampling per dataset (participant group)
        if sampling == 'balanced':
            group_params = [sample_parameters_balanced(n_p) for _, _, n_p, _ in participant_groups]
            # participants of all groups one after the other
            params = {}
            for key in parameters_mean:
                values = []
                for parameters in group_params:
                    values.append(parameters[key])
                params[key] = np.concatenate(values)
        else:
            params = sample_parameters_for_n(total_participants)

        # Create the QLearning model with all participants
        model = QLearning(
            n_actions=n_actions,
            n_participants=total_participants,
            **{k: torch.tensor(v.reshape(-1, 1), dtype=torch.float32)
               for k, v in params.items()},
        )
        model.eval()

        # Vectorized environment
        env = VectorizedBanditsDrift(total_participants, sigma[experiment_id], n_actions)

        # Storage: list of (xs, ys) per block, each (total_participants, T, ...)
        all_xs_blocks = []
        all_ys_blocks = []

        for block_idx in range(n_blocks_per_participant):
            # Reset environment and model state
            env.new_sess()
            model.init_state(batch_size=total_participants)

            # Storage for this block
            T = n_trials_per_block
            choices_block = np.zeros((T + 1, total_participants), dtype=int)
            rewards_block = np.full((T + 1, total_participants, n_actions), np.nan)

            # Initial logits = zeros (from initial state value_reward=0, value_choice=0)
            logits = torch.zeros(total_participants, n_actions)

            for trial in range(T + 1):
                # Sample choices from softmax over logits
                probs = torch.softmax(logits, dim=-1).numpy()
                cumprobs = np.cumsum(probs, axis=-1)
                u = np.random.rand(total_participants, 1)
                choices = (u >= cumprobs).sum(axis=-1).astype(int)
                choices = np.clip(choices, 0, n_actions - 1)

                # Get rewards from environment
                rewards = env.step(choices)

                # Store
                choices_block[trial] = choices
                rewards_block[trial] = rewards

                # Build single-timestep input and run model forward
                choice_onehot = np.eye(n_actions, dtype=np.float32)[choices]  # (B, A)
                xs_step = build_single_step_input(
                    choice_onehot, rewards, block_idx, experiment_id, pool_participant_ids)

                with torch.no_grad():
                    model_logits, _ = model(
                        xs_step, model.get_state(detach=True))

                # model_logits shape: (E=1, B, T=1, W=1, A)
                logits = model_logits[0, :, 0, 0, :]  # (B, A)

            # Build output xs and ys from stored data
            # xs[t] = (choice[t], reward[t], params, means, metadata) for t=0..T-1
            # ys[t] = choice[t+1] for t=0..T-1
            choices_onehot_all = np.eye(n_actions, dtype=np.float32)[choices_block]  # (T+1, B, A)

            xs_choices = choices_onehot_all[:-1].transpose(1, 0, 2)   # (B, T, A)
            xs_rewards = rewards_block[:-1].transpose(1, 0, 2)        # (B, T, A)
            ys_block = choices_onehot_all[1:].transpose(1, 0, 2)      # (B, T, A)

            xs_block = build_output_xs(
                xs_choices, xs_rewards, params,
                block_idx, experiment_id, pool_participant_ids)

            ys_block = torch.tensor(ys_block, dtype=torch.float32).unsqueeze(2)  # (B, T, W=1, A)

            all_xs_blocks.append(xs_block)
            all_ys_blocks.append(ys_block)

        # Concatenate blocks along session dim: (B * n_blocks, T, W, F)
        all_xs = torch.cat(all_xs_blocks, dim=0)
        all_ys = torch.cat(all_ys_blocks, dim=0)

        # Split by (n_participants, iteration) and save
        parameter_cols = list(params.keys())
        mean_parameter_cols = ['mean_' + key for key in params]

        for start, end, n_p, iteration in participant_groups:
            dataset_name = base_name.replace('*', f'{n_p}p_{iteration}_{experiment_id}')

            # Gather all blocks for this participant group
            block_slices = []
            ys_slices = []
            for block_idx in range(n_blocks_per_participant):
                offset = block_idx * total_participants
                block_slices.append(all_xs[offset + start : offset + end])
                ys_slices.append(all_ys[offset + start : offset + end])

            xs_group = torch.cat(block_slices, dim=0)   # (n_p * n_blocks, T, W, F)
            ys_group = torch.cat(ys_slices, dim=0)       # (n_p * n_blocks, T, W, A)

            # Remap participant_ids to 0..n_p-1 within this group
            xs_group[..., -1] = xs_group[..., -1] - start

            dataset = SpiceDataset(xs=xs_group, ys=ys_group)
            dataset_to_csv(
                dataset=dataset, path=dataset_name,
                additional_inputs=parameter_cols + mean_parameter_cols)
            print(f'Data saved to {dataset_name}')


if __name__ == '__main__':
    np.random.seed(seed)
    torch.manual_seed(seed)
    generate_all()