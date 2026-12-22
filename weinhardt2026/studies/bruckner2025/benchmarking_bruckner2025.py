import math
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from spice import SpiceDataset

from weinhardt2026.utils.benchmarking_gru import GRUModel
from weinhardt2026.utils.mle import BoundedParameter, fit
from weinhardt2026.studies.bruckner2025.config_bruckner2025 import update_log_likelihood
from weinhardt2026.studies.bruckner2025.data_bruckner2025 import POSITION_SCALE


# Columns of xs (layout: data_bruckner2025.py; positions divided by POSITION_SCALE)
BUCKET, OUTCOME = 0, 1      # b_t, x_t
Z_NEXT = 2                  # the next trial's initial bucket position z_{t+1}
HELICOPTER_VISIBLE = 4      # catch trial
SIGMA = 5                   # outcome noise s.d.
HELICOPTER = 7              # helicopter position; NaN when invisible
PUSH_CONDITION = 11         # 1 in the shifting-bucket (push) condition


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
        """Create the parameters (PARAMETERS), one value per participant.

        Args:
            n_participants (int): Number of participants P.
        """
        super().__init__()
        self.n_participants = n_participants
        self.n_actions = 1
        self.parameters_ = nn.ModuleDict({
            name: BoundedParameter(n_participants, *bounds, initial=initial, start_range=start_range)
            for name, (bounds, initial, start_range) in PARAMETERS.items()
        })

    def parameter(self, name: str, participant_ids: torch.Tensor) -> torch.Tensor:
        """Values of one parameter.

        Args:
            name (str): Name of the parameter.
            participant_ids (torch.Tensor, int, (B,)): Participants.

        Returns:
            value (torch.Tensor, float, (B,)): Their values.
        """
        return self.parameters_[name](participant_ids)

    def log_prior(self, participant_ids: torch.Tensor) -> torch.Tensor:
        """Log prior of the parameters: u ~ N(0, U_PRIOR_SD).

        Args:
            participant_ids (torch.Tensor, int, (B,)): Participants.

        Returns:
            log_prior (torch.Tensor, float, (B,)): Log density.
        """
        return torch.distributions.Normal(0., U_PRIOR_SD).log_prob(self.parameter('u', participant_ids))

    def count_parameters(self) -> int:
        """Count the free parameters per participant.

        Returns:
            n_parameters (int): Number of parameters.
        """
        return len(self.parameters_)

    def forward(self, xs: torch.Tensor, state: dict = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the next bucket position of every trial. Works in pixels internally.

        Args:
            xs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            state (dict[str, torch.Tensor] | None, (B,) per state): State of the previous call (trial-by-trial
                generation). None: start of a block, whose first trial has no push.

        Returns:
            prediction (torch.Tensor, float, (B, T, 1, 3)): [b_t + a_hat_t, epsilon_t, lambda_t]: next position and its
                s.d. (normalized), P(perseveration).
            state (dict[str, torch.Tensor], (B,) per state): Estimation uncertainty and relative uncertainty after the
                last trial.
        """
        B, T, _, _ = xs.shape
        participant_ids = xs[:, 0, 0, -1].nan_to_num(0.).long()
        push_condition = xs[:, 0, 0, -2].nan_to_num(0.) == PUSH_EXPERIMENT

        # push y_t = z_{t+1} - b_t; no push at the end of a block (no z_{t+1}) and on a block's first trial
        z_next = xs[:, :, 0, Z_NEXT].clamp(0., 1.)
        push = ((z_next - xs[:, :, 0, BUCKET]) * POSITION_SCALE).nan_to_num(0.)
        if state is None:
            push[:, 0] = 0.

        # outcome noise; padded trials (end of a short block) keep the block's value, so that no 0 / 0 arises there
        # (unscored, but its NaN would still reach the gradients)
        sigma = xs[:, :, 0, SIGMA]
        sigma = torch.where(torch.isnan(sigma), sigma[:, :1], sigma)
        sigma_sq = (sigma * POSITION_SCALE) ** 2

        xs = xs.nan_to_num(0.)
        b_t = xs[:, :, 0, BUCKET] * POSITION_SCALE
        x_t = xs[:, :, 0, OUTCOME] * POSITION_SCALE
        mu_H = xs[:, :, 0, HELICOPTER] * POSITION_SCALE
        visible = xs[:, :, 0, HELICOPTER_VISIBLE] > 0.5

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

GRU_ADDITIONAL_INPUTS = 6   # the observable inputs z_{t+1}, catch, v_t, sigma, r_t, mu_t
MIN_EPSILON = 0.1           # pixels: the benchmark's lower bound of the update s.d. (omikron_0)
EPSILON_SCALE = 10.         # pixels per unit of the GRU's s.d. output: starts at ~7 px (softplus(0) = 0.69)


def fit_benchmark(dataset_train: SpiceDataset, seed: int = 0) -> RationalResourceModel:
    """Fit the benchmark as the authors did (Estimation/AlEstimation.py of the original code): maximum likelihood with
    the prior u ~ N(0, 5), 10 starting points per participant; all participants at once by L-BFGS
    (weinhardt2026/utils/mle.py). Fitted in double precision, returned in single.

    Args:
        dataset_train (SpiceDataset, xs: (B, T, 1, F)): Training data.
        seed (int): Seed of the random starts.

    Returns:
        model (RationalResourceModel): The fitted model.
    """
    dataset = SpiceDataset(dataset_train.xs.double(), dataset_train.ys.double(),
                           n_reward_features=dataset_train.n_reward_features, continuous_action=True)
    model = RationalResourceModel(dataset_train.n_participants).double()
    return fit(model, dataset, update_log_likelihood, n_starts=10, seed=seed).float()


class UpdateGRU(GRUModel):
    """GRU baseline with the benchmark's output structure: [b_t + a_hat_t, epsilon_t, lambda_t] per trial.

    The GRU's three outputs are the predicted update a_hat_t (normalized), the update s.d. epsilon_t
    (softplus, at least MIN_EPSILON pixels) and P(perseveration) lambda_t (sigmoid; 0 in the push condition, as in
    the benchmark and SPICE). Scored by `update_log_likelihood`.
    """

    def __init__(self, hidden_size: int = 32, dropout: float = 0., **kwargs):
        """Create a GRU with the three outputs of the update likelihood.

        Args:
            hidden_size (int): Hidden units.
            dropout (float): Dropout rate.
            **kwargs (Any): Further arguments of ``GRUModel``.
        """
        super().__init__(n_actions=1, additional_inputs=GRU_ADDITIONAL_INPUTS, n_reward_features=1,
                         hidden_size=hidden_size, dropout=dropout, **kwargs)
        self.linear_out = nn.Linear(in_features=hidden_size, out_features=3)

    def forward(self, inputs: torch.Tensor, state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the parameters of the next update.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.
            state (torch.Tensor | None, (1, B, hidden_size)): Hidden state to start from. None: 0.

        Returns:
            prediction (torch.Tensor, float, (B, T, 1, 3)): As ``RationalResourceModel.forward``.
            state (torch.Tensor, float, (1, B, hidden_size)): Hidden state after the last trial.
        """
        raw, state = super().forward(inputs, state)                                      # (B, T, 1, 3)
        bucket = inputs[..., :1].nan_to_num(0.)
        no_push = 1. - inputs[..., PUSH_CONDITION:PUSH_CONDITION + 1].nan_to_num(0.)
        epsilon = (MIN_EPSILON + EPSILON_SCALE * torch.nn.functional.softplus(raw[..., 1:2])) / POSITION_SCALE
        perseveration = torch.sigmoid(raw[..., 2:3]) * no_push
        return torch.cat([bucket + raw[..., 0:1], epsilon, perseveration], dim=-1), state


# --- Behavior Generation ---

@torch.no_grad()
def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate one run of every session with the model's own bucket positions; the outcomes and all other inputs are
    replayed.

    Each model's prediction is sampled as in ``update_log_likelihood``: the bucket stays with P(perseveration), else a
    normal draw around the predicted position with s.d. epsilon, rounded to pixels and clipped to the screen.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    device = model.device if hasattr(model, 'device') else next(model.parameters()).device
    xs, ys = dataset.xs.clone().to(device), torch.zeros_like(dataset.ys, device=device)
    padded = torch.isnan(xs[:, :, 0, 0])

    pixel = 1. / POSITION_SCALE
    # the next trial starts where the bucket was placed, unless the experiment moved it (z_{t+1} != b_t)
    not_moved = torch.abs(xs[:, :, 0, Z_NEXT] - xs[:, :, 0, BUCKET]) < 1.5 * pixel
    bucket = torch.full((len(xs),), 0.5, device=device)     # centre of the screen
    state = None
    for t in tqdm(range(xs.shape[1])):
        xs[:, t, 0, BUCKET] = bucket
        xs[:, t, 0, Z_NEXT] = torch.where(not_moved[:, t], bucket, xs[:, t, 0, Z_NEXT])
        xs[padded[:, t], t] = 0     # finite inputs for the model; NaN again at the end

        prediction, state = model(xs[:, t:t + 1], state)
        if prediction.dim() == 5:   # SPICE: (members, B, T, W, 3)
            prediction = prediction.mean(dim=0)
        position, epsilon, perseveration = prediction[:, -1, 0].unbind(dim=-1)
        moved = position + torch.randn_like(position) * epsilon
        stay = torch.rand_like(perseveration) < perseveration
        next_bucket = ((torch.where(stay, bucket, moved) / pixel).round() * pixel).clamp(0, 1)

        ys[:, t, 0] = torch.stack([next_bucket, bucket], dim=-1)    # [b_{t+1}, b_t] (`prepare_dataset`)
        bucket = next_bucket

    xs[padded] = float('nan')
    ys[padded] = float('nan')
    return SpiceDataset(xs.cpu(), ys.cpu(), n_reward_features=dataset.n_reward_features)
