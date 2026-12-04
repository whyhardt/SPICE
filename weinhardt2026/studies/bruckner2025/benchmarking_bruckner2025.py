import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import math
from typing import Union
from tqdm import tqdm

from spice import SpiceEstimator, SpiceDataset, BaseModel, split_data_along_blockdim, dataset_to_csv, csv_to_dataset

from weinhardt2026.utils.benchmarking_gru import GRUModel
from weinhardt2026.utils.mle import BoundedParameter
from weinhardt2026.studies.bruckner2025.spice_bruckner2025 import CONFIG, POSITION_SCALE, prepare_dataframe, prepare_dataset


# --- Constants ---

N_BLOCKS = 4
N_TRIALS_PER_BLOCK = 100

# Additional input column indices (relative to start of additional inputs block)
# Observable inputs first (indices 0–5), then unobservable (index 6)
_AI_Z_NEXT = 0      # next trial's initial bucket position z_{t+1} (normalized)
_AI_CATCH = 1        # binary: caught the coin
_AI_V_T = 2          # helicopter visible on current trial
_AI_SIGMA = 3        # outcome noise std (normalized)
_AI_R_T = 4          # coin value (0.25=stone, 1.0=gold, 4.0=jackpot)
_AI_MU_T = 5         # true helicopter position (normalized; NaN when v_t=0)
_AI_C_T = 6          # change point indicator (never observable)


# --- Data Loading ---

def get_dataset(
    path_data: str = None,
    test_blocks: tuple[int] = None,
) -> tuple[SpiceDataset, SpiceDataset]:
    """Load bruckner2025 data and build a SpiceDataset for continuous prediction.

    Feature layout of xs (n_features = 1 + 1 + 10 + 5 = 17):
        [0]  b_t / 300       — "action" (bucket position, normalized)
        [1]  x_t / 300       — "reward" (outcome position, normalized)
        --- observable additional inputs (indices 0–5) ---
        [2]  z_{t+1} / 300   — additional input 0: next trial's initial bucket position
        [3]  catch            — additional input 1: binary coin catch flag
        [4]  v_t              — additional input 2: helicopter visible on current trial
        [5]  sigma / 300      — additional input 3: outcome noise std (normalized)
        [6]  r_t              — additional input 4: coin value (0.25, 1.0, or 4.0)
        [7]  mu_t / 300       — additional input 5: true helicopter position (NaN when v_t=0)
        --- unobservable additional inputs (index 6) ---
        [8]  c_t              — additional input 6: change point indicator
        --- upcoming trial (indices 7-8; read by SPICE only) ---
        [9]  v_{t+1}          — additional input 7: helicopter visible on the next trial
        [10] mu_{t+1} / 300   — additional input 8: next trial's helicopter position (NaN unless visible)
        [11] push_condition   — additional input 9: 1 in the shifting-bucket condition, else 0
        [-5] time_trial      — always 0
        [-4] trial index     — 0-based
        [-3] block           — raw block id from CSV
        [-2] experiment      — 0-indexed condition id
        [-1] participant     — 0-indexed participant id

    Target ys: [b_{t+1}, b_t] / 300  (next and current bucket position, normalized; `prepare_dataset`)
    """
    if path_data is None:
        path_data = 'weinhardt2026/studies/bruckner2025/data/bruckner2025.csv'

    df = prepare_dataframe(pd.read_csv(path_data))

    dataset = csv_to_dataset(
        file=df,
        df_choice='b_t',
        df_feedback='x_t',
        additional_inputs=CONFIG.additional_inputs,
        continuous_action=True,
        timeshift_additional_inputs=(0,) * len(CONFIG.additional_inputs),
    )
    dataset = prepare_dataset(dataset)

    if test_blocks is not None:
        return split_data_along_blockdim(dataset, test_blocks)
    return dataset, None


# --- Benchmark Model: Reduced Bayesian ---

# Parameters of the reduced Bayesian model as fitted to the follow-up experiment (al_estimation.py, section 4;
# Estimation/AlEstVars.py): bounds, the fixed starting point and the range of random starting points. Positions in
# pixels. The reward bias q is fixed at 0 for this experiment.
PARAMETERS = {
    #             bounds          initial  random starts
    'omikron_0': ((0.1, 10.),     5.,      (1., 10.)),          # motor noise (pixels)
    'omikron_1': ((0.001, 1.),    0.001,   (0.001, 1.)),        # learning-rate noise (per pixel of |a_hat|)
    'b_0':       ((-30., 30.),    0.5,     (-30., 30.)),        # perseveration: logistic intercept (pixels)
    'b_1':       ((-1.5, 1.),     0.,      (-1.5, 1.)),         # perseveration: logistic slope
    'h':         ((0.001, 0.99),  0.1,     (0.001, 0.99)),      # hazard rate
    's':         ((0.001, 1.),    0.999,   (0.001, 0.99)),      # surprise sensitivity
    'u':         ((-2., 15.),     0.,      (1., 10.)),          # uncertainty underestimation (log scale)
    'sigma_H':   ((0., 32.),      10.,     (1., 32.)),          # s.d. of the helicopter cue on catch trials (pixels)
    'd':         ((-1., 1.),      0.,      (-1., 1.)),          # anchoring bias on the bucket push
}
U_PRIOR_SD = 5.             # weakly informative prior u ~ N(0, 5) (AlEstimation.llh)
SIGMA_0 = 100.              # initial estimation uncertainty (variance, pixels^2; AgentVars)
TAU_0 = 0.5                 # initial relative uncertainty (AgentVars)
PUSH_EXPERIMENT = 1         # experiment id of the shifting-bucket (push) condition; 0 = no push


class RationalResourceModel(nn.Module):
    """Reduced Bayesian model with perseveration and anchoring, as fitted by Bruckner et al. (2025) to the follow-up
    experiment (original code: AlAgentRbm.py, al_task_agent_int_rbm.py, Estimation/AlEstimation.py).

    Belief update (eqs. 4-14), on the participant's own prediction b_t (subjective prediction errors):
        omega_t = h U^s / (h U^s + (1 - h) N(delta_t; 0, sigma^2 + sigma_t^2)^s)     change-point probability
        alpha_t = omega_t + tau_t - tau_t omega_t                                     learning rate
        mu_t    = b_t + alpha_t delta_t;  on catch trials mixed with the helicopter (weight sigma_t^2 / (sigma_t^2 + sigma_H^2))
        sigma_{t+1}^2, tau_{t+1}: uncertainty update, divided by exp(u)
    Response (eqs. 16-20):
        a_hat_t    = mu_t - b_t + d y_t,   y_t = z_{t+1} - b_t (push; 0 without push and on a block's first trial)
        epsilon_t  = omikron_0 + omikron_1 |a_hat_t|
        lambda_t   = logistic(b_1 (|a_hat_t| - b_0)) without push, 0 with push

    9 free parameters per participant (PARAMETERS), prior u ~ N(0, 5). The outcome noise sigma comes from the data
    (17.5 pixels). The bucket start z_{t+1} is clipped to the screen, as in the authors' preprocessing.

    forward(xs, state) -> (prediction (B, T, 1, 3) = [b_t + a_hat_t, epsilon_t, lambda_t] (normalized by
    POSITION_SCALE), state); scored by `update_log_likelihood`.
    """

    def __init__(self, n_participants: int = 1):
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = 1
        self.parameters_ = nn.ModuleDict({
            name: BoundedParameter(n_participants, *bounds, initial=initial, start_range=start_range)
            for name, (bounds, initial, start_range) in PARAMETERS.items()
        })

    def parameter(self, name: str, participant_ids: torch.Tensor) -> torch.Tensor:
        return self.parameters_[name](participant_ids)

    def log_prior(self, participant_ids: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Normal(0., U_PRIOR_SD).log_prob(self.parameter('u', participant_ids))

    def count_parameters(self) -> int:
        return len(self.parameters_)

    def forward(self, xs: torch.Tensor, state: dict = None):
        """xs: (B, T, 1, F). state: None at the start of a block, else the state of the previous call (trial-by-trial
        generation). Works in pixels internally."""
        B, T, _, _ = xs.shape
        ai = 2  # start of the additional inputs: [b_t, x_t, *additional inputs, metadata]
        participant_ids = xs[:, 0, 0, -1].nan_to_num(0.).long()
        push_condition = xs[:, 0, 0, -2].nan_to_num(0.) == PUSH_EXPERIMENT

        # push y_t = z_{t+1} - b_t; no push at the end of a block (no z_{t+1}) and on a block's first trial
        z_next = xs[:, :, 0, ai + _AI_Z_NEXT].clamp(0., 1.)
        push = ((z_next - xs[:, :, 0, 0]) * POSITION_SCALE).nan_to_num(0.)
        if state is None:
            push[:, 0] = 0.

        # outcome noise; padded trials (end of a short block) keep the block's value, so that no 0 / 0 arises there
        # (unscored, but its NaN would still reach the gradients)
        sigma = xs[:, :, 0, ai + _AI_SIGMA]
        sigma = torch.where(torch.isnan(sigma), sigma[:, :1], sigma)
        sigma_sq = (sigma * POSITION_SCALE) ** 2

        xs = xs.nan_to_num(0.)
        b_t = xs[:, :, 0, 0] * POSITION_SCALE
        x_t = xs[:, :, 0, 1] * POSITION_SCALE
        mu_H = xs[:, :, 0, ai + _AI_MU_T] * POSITION_SCALE
        visible = xs[:, :, 0, ai + _AI_V_T] > 0.5

        p = {name: self.parameter(name, participant_ids) for name in self.parameters_}
        u_exp = torch.exp(p['u'])
        sigma_H_sq = p['sigma_H'] ** 2

        if state is None:
            sigma_est_sq = torch.full((B,), SIGMA_0, dtype=xs.dtype, device=xs.device)
            tau = torch.full((B,), TAU_0, dtype=xs.dtype, device=xs.device)
        else:
            sigma_est_sq, tau = state['sigma_est_sq'].to(xs.device), state['tau'].to(xs.device)

        predicted_updates = []
        for t in range(T):
            delta = x_t[:, t] - b_t[:, t]
            total_var = sigma_sq[:, t] + sigma_est_sq

            # change-point probability (eq. 8), in log space: U = 1 / POSITION_SCALE
            log_changepoint = torch.log(p['h']) - p['s'] * math.log(POSITION_SCALE)
            log_normal = -0.5 * delta ** 2 / total_var - 0.5 * torch.log(2 * math.pi * total_var)
            log_no_changepoint = torch.log1p(-p['h']) + p['s'] * log_normal
            omega = torch.sigmoid(log_changepoint - log_no_changepoint)

            alpha = omega + tau - tau * omega
            mu = b_t[:, t] + alpha * delta

            # catch trials (eqs. 11-14): the helicopter cue
            w = sigma_est_sq / (sigma_est_sq + sigma_H_sq)
            mu = torch.where(visible[:, t], (1 - w) * mu + w * mu_H[:, t], mu)
            C = 1. / (1. / sigma_est_sq + 1. / sigma_H_sq)
            tau = torch.where(visible[:, t], C / (C + sigma_sq[:, t]), tau)

            predicted_updates.append(mu - b_t[:, t] + p['d'] * push[:, t])

            # uncertainty update (eqs. 9-10)
            sigma_est_sq = (omega * sigma_sq[:, t] + (1 - omega) * tau * sigma_sq[:, t]
                            + omega * (1 - omega) * (delta * (1 - tau)) ** 2) / u_exp
            tau = sigma_est_sq / (sigma_est_sq + sigma_sq[:, t])

        predicted_update = torch.stack(predicted_updates, dim=1)                         # (B, T), pixels
        epsilon = p['omikron_0'][:, None] + p['omikron_1'][:, None] * predicted_update.abs()
        perseveration = torch.sigmoid(p['b_1'][:, None] * (predicted_update.abs() - p['b_0'][:, None]))
        perseveration = torch.where(push_condition[:, None], torch.zeros_like(perseveration), perseveration)

        prediction = torch.stack([
            (b_t + predicted_update) / POSITION_SCALE, epsilon / POSITION_SCALE, perseveration,
        ], dim=-1)[:, :, None]
        return prediction, {'sigma_est_sq': sigma_est_sq.detach(), 'tau': tau.detach()}


# --- GRU baseline ---

_AI_PUSH_CONDITION = 9      # 1 in the shifting-bucket (push) condition
GRU_ADDITIONAL_INPUTS = 6   # the observable inputs z_{t+1}, catch, v_t, sigma, r_t, mu_t
MIN_EPSILON = 0.1           # pixels: the benchmark's lower bound of the update s.d. (omikron_0)
EPSILON_SCALE = 10.         # pixels per unit of the GRU's s.d. output: starts at ~7 px (softplus(0) = 0.69)


def fit_benchmark(dataset_train: SpiceDataset, n_participants: int = None, seed: int = 0,
                  verbose: bool = False) -> RationalResourceModel:
    """The benchmark fitted as by the authors (Estimation/AlEstimation.py of the original code): maximum likelihood
    with the prior u ~ N(0, 5), 10 starting points per participant; all participants at once by L-BFGS
    (weinhardt2026/utils/mle.py). Fitted in double precision, returned in single."""
    from weinhardt2026.utils.mle import fit
    from weinhardt2026.studies.bruckner2025.spice_bruckner2025 import update_log_likelihood
    dataset = SpiceDataset(dataset_train.xs.double(), dataset_train.ys.double(),
                           n_reward_features=dataset_train.n_reward_features, continuous_action=True)
    model = RationalResourceModel(n_participants or dataset_train.n_participants).double()
    return fit(model, dataset, update_log_likelihood, n_starts=10, seed=seed, verbose=verbose).float()


class UpdateGRU(GRUModel):
    """GRU baseline with the benchmark's output structure: [b_t + a_hat_t, epsilon_t, lambda_t] per trial.

    The GRU's three outputs are the predicted update a_hat_t (normalized), the update s.d. epsilon_t
    (softplus, at least MIN_EPSILON pixels) and P(perseveration) lambda_t (sigmoid; 0 in the push condition, as in
    the benchmark and SPICE). Scored by `update_log_likelihood`.
    """

    def __init__(self, n_reward_features: int = 1, hidden_size: int = 32, dropout: float = 0., **kwargs):
        super().__init__(n_actions=1, additional_inputs=GRU_ADDITIONAL_INPUTS, n_reward_features=n_reward_features,
                         hidden_size=hidden_size, dropout=dropout, **kwargs)
        self.linear_out = nn.Linear(in_features=hidden_size, out_features=3)

    def forward(self, inputs: torch.Tensor, state: torch.Tensor = None):
        raw, state = super().forward(inputs, state)                                      # (B, T, 1, 3)
        bucket = inputs[..., :1].nan_to_num(0.)
        no_push = 1. - inputs[..., 2 + _AI_PUSH_CONDITION:3 + _AI_PUSH_CONDITION].nan_to_num(0.)
        epsilon = (MIN_EPSILON + EPSILON_SCALE * torch.nn.functional.softplus(raw[..., 1:2])) / POSITION_SCALE
        perseveration = torch.sigmoid(raw[..., 2:3]) * no_push
        return torch.cat([bucket + raw[..., 0:1], epsilon, perseveration], dim=-1), state


# --- Environment ---

class EnvironmentBruckner2025:
    """Replays outcome positions from the original dataset.

    No dynamic simulation — simply provides per-trial outcomes (x_t)
    and metadata from the original data.
    """

    def __init__(self, dataset: SpiceDataset):
        n_sessions, n_trials = dataset.xs.shape[0], dataset.xs.shape[1]

        n_actions = 1
        n_rewards = dataset.n_reward_features
        ai = n_actions + n_rewards  # start of additional inputs block

        self.outcomes = dataset.xs[:, :, 0, 1].clone()                  # x_t / 300
        self.z_next = dataset.xs[:, :, 0, ai + _AI_Z_NEXT].clone()     # z_{t+1} / 300
        self.catch = dataset.xs[:, :, 0, ai + _AI_CATCH].clone()       # catch flag
        self.v_t = dataset.xs[:, :, 0, ai + _AI_V_T].clone()           # helicopter visible on current trial
        self.mu_t = dataset.xs[:, :, 0, ai + _AI_MU_T].clone()         # mu_t / 300
        self.c_t = dataset.xs[:, :, 0, ai + _AI_C_T].clone()           # change point indicator
        self.r_t = dataset.xs[:, :, 0, ai + _AI_R_T].clone()           # coin value

        # Detect no-anchor-shift trials: z_{t+1} ≈ b_t in original data
        # (bucket stays where participant placed it → z_next should track model's b_t during generation)
        bucket_orig = dataset.xs[:, :, 0, 0]
        pixel_tol = 1.5 / POSITION_SCALE  # slightly above 1-pixel resolution
        self.is_no_anchor = (torch.abs(self.z_next - bucket_orig) < pixel_tol).clone()

        self.n_sessions = n_sessions
        self.n_trials = n_trials
        self.trial_counter = 0

    def reset(self):
        """Reset trial counter for a new generation run."""
        self.trial_counter = 0

    def step(self) -> dict:
        """Return outcome and metadata for the current trial.

        Returns dict with keys: outcome, z_next, is_no_anchor, catch, v_t, mu_t, c_t.
        All tensors have shape (n_sessions,).
        """
        t = self.trial_counter
        self.trial_counter += 1
        return {
            'outcome': self.outcomes[:, t],
            'z_next': self.z_next[:, t],
            'is_no_anchor': self.is_no_anchor[:, t],
            'catch': self.catch[:, t],
            'v_t': self.v_t[:, t],
            'mu_t': self.mu_t[:, t],
            'c_t': self.c_t[:, t],
            'r_t': self.r_t[:, t],
        }


# --- Behavior Generation ---

@torch.no_grad()
def generate_behavior(
    model: Union[SpiceEstimator, torch.nn.Module],
    dataset: SpiceDataset,
    save_dataset: str = None,
) -> SpiceDataset:
    """Generate synthetic behavioral data for the helicopter task.

    Replays the original outcome sequence (x_t) and lets the model generate
    bucket positions trial by trial. Predictions are rounded to pixel
    resolution (1 / POSITION_SCALE) to match the discrete screen positions
    available to human participants.

    Args:
        model: Fitted model (SpiceEstimator or nn.Module).
        dataset: Original dataset (for structure and environment data).
        save_dataset: Optional path to save generated dataset as CSV.

    Every model outputs [position, epsilon, P(perseveration)] and is sampled from its own update mixture
    (`update_log_likelihood`).

    Returns:
        SpiceDataset with model-generated behavior.
    """
    print("Generating behavior...")

    n_sessions, n_trials, _, n_features = dataset.xs.shape
    n_rewards = dataset.n_reward_features

    env = EnvironmentBruckner2025(dataset)

    # Unwrap SpiceEstimator if needed
    if isinstance(model, SpiceEstimator):
        inner_model = model.model   # eval mode and use_sindy are set by the caller (BaseModel.eval() would reset use_sindy)
    else:
        inner_model = model.eval()

    if hasattr(inner_model, 'device'):
        device = inner_model.device
    elif hasattr(inner_model, 'parameters'):
        device = next(inner_model.parameters()).device
    else:
        device = torch.device('cpu')

    xs_gen = dataset.xs.clone().to(device)
    ys_gen = torch.zeros_like(dataset.ys, device=device)
    valid_mask = ~torch.isnan(dataset.xs[:, :, 0, 0])

    # Initial bucket position: center of screen (normalized)
    bucket_position = torch.full((n_sessions,), 0.5, device=device)
    state = None

    env.reset()

    n_actions = 1
    ai = n_actions + n_rewards  # start of additional inputs block

    for t in tqdm(range(n_trials)):
        trial = env.step()
        trial = {k: v.to(device) for k, v in trial.items()}

        # For no-anchor-shift trials, z_{t+1} = model's current bucket position
        # (bucket stays where the model placed it, not where the human placed it)
        z_next = trial['z_next'].clone()
        z_next[trial['is_no_anchor']] = bucket_position[trial['is_no_anchor']]

        # Build observation
        xs_gen[:, t, 0, 0] = bucket_position                       # model-generated bucket position
        xs_gen[:, t, 0, 1] = trial['outcome']                      # replayed outcome
        xs_gen[:, t, 0, ai + _AI_Z_NEXT] = z_next                 # z_{t+1}: dynamic for no-anchor, replayed for anchor
        xs_gen[:, t, 0, ai + _AI_CATCH] = trial['catch']          # replayed catch
        xs_gen[:, t, 0, ai + _AI_V_T] = trial['v_t']              # replayed visibility
        xs_gen[:, t, 0, ai + _AI_MU_T] = trial['mu_t']            # replayed true mean
        xs_gen[:, t, 0, ai + _AI_C_T] = trial['c_t']              # replayed change point
        xs_gen[:, t, 0, ai + _AI_R_T] = trial['r_t']              # replayed coin value

        # Zero out inactive sessions
        inactive = ~valid_mask[:, t]
        xs_gen[inactive, t] = 0

        # Forward pass (single trial)
        obs = xs_gen[:, t:t + 1]   # (B, 1, 1, F)
        logits, state = inner_model(obs, state)

        # Extract the prediction of this trial per session
        if logits.dim() == 5:                          # BaseModel: (E, B, T, W, A)
            logits = logits.mean(dim=0)
        prediction = logits[:, -1, 0] if logits.dim() == 4 else logits[:, -1]   # (B, A)

        # update mixture (`update_log_likelihood`): stay at b_t with P(perseveration), else a normal draw
        # around the predicted position with s.d. epsilon
        moved = prediction[:, 0] + torch.randn_like(prediction[:, 0]) * prediction[:, 1]
        stay = torch.rand_like(prediction[:, 2]) < prediction[:, 2]
        predicted = torch.where(stay, bucket_position, moved)

        # Round to pixel resolution and clamp to valid range
        pixel_step = 1.0 / POSITION_SCALE
        next_position = (predicted / pixel_step).round() * pixel_step
        next_position = next_position.clamp(0, 1)

        ys_gen[:, t, 0] = torch.stack([next_position, bucket_position], dim=-1)   # [b_{t+1}, b_t] (`prepare_dataset`)
        bucket_position = next_position

    # Restore NaN padding for inactive trials
    for t in range(n_trials):
        inactive = ~valid_mask[:, t]
        xs_gen[inactive, t] = float('nan')
        ys_gen[inactive, t] = float('nan')

    xs_gen = xs_gen.cpu()
    ys_gen = ys_gen.cpu()

    dataset_gen = SpiceDataset(xs_gen, ys_gen, n_reward_features=n_rewards)

    if save_dataset is not None:
        _save_generated_csv(dataset_gen, save_dataset)

    print("Done generating behavior.")
    return dataset_gen


def _save_generated_csv(dataset: SpiceDataset, path: str) -> None:
    """Save generated dataset to CSV with readable column names."""
    xs = dataset.xs.numpy()
    ys = dataset.ys.numpy()
    n_sessions = xs.shape[0]

    n_actions = 1
    n_rewards = dataset.n_reward_features
    ai = n_actions + n_rewards  # start of additional inputs block

    rows = []
    for s in range(n_sessions):
        n_valid = int((~np.isnan(xs[s, :, 0, 0])).sum())
        for t in range(n_valid):
            rows.append({
                'participant': int(xs[s, t, 0, -1]),
                'experiment': int(xs[s, t, 0, -2]),
                'block': int(xs[s, t, 0, -3]),
                'trial': int(xs[s, t, 0, -4]),
                'b_t': xs[s, t, 0, 0] * POSITION_SCALE,
                'x_t': xs[s, t, 0, 1] * POSITION_SCALE,
                'z_next': xs[s, t, 0, ai + _AI_Z_NEXT] * POSITION_SCALE,
                'catch': xs[s, t, 0, ai + _AI_CATCH],
                'v_t': xs[s, t, 0, ai + _AI_V_T],
                'mu_t': xs[s, t, 0, ai + _AI_MU_T] * POSITION_SCALE,
                'c_t': xs[s, t, 0, ai + _AI_C_T],
                'r_t': xs[s, t, 0, ai + _AI_R_T],
            })

    pd.DataFrame(rows).to_csv(path, index=False)
