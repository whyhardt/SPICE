"""Hierarchical Bayesian fit of the bustamante2023 benchmark (EffortCostMVTModel), as in the original paper.

Bustamante et al. (2023) fit their MVT model with effort costs hierarchically in Stan
(hierarchal_bayesian_mvt_model/fit_mvt_stan_model_experiment_1.stan of their OSF repository): five parameters per
participant drawn from a multivariate normal population with an LKJ(1) prior on the correlations, a scale prior
tau = tau_raw * tau_prior with tau_raw ~ N+(1, 1), and group means ~ N(prior_loc, tau_prior); NUTS with 4 chains,
500 warmup and 1000 sampling iterations. This module fits the same hierarchy with NumPyro's NUTS. It differs in
two places, both because of the benchmark's parameterisation (EffortCostMVTModel):

- Thresholds instead of costs. Their threshold rho_c = (total_reward - c * n_trees) / total_harvest_periods uses
  the block totals (future information for trial-by-trial prediction); with these totals fixed per participant and
  condition, one free threshold per condition is an exact reparameterisation. Their cost structure (high effort =
  low effort cost + delta) is a linear map of the thresholds, which the multivariate normal population covers.
- log beta instead of beta (their beta is unbounded; the benchmark stores log_beta).

Priors are theirs translated to the normalized reward scale (1 apple = fresh_tree_value / 15 reward units):
their cost scale of 30-40 apples moves a threshold by ~4 apples (n_trees / total_harvest_periods ~ 0.1), and their
cost prior centred at 0 puts the thresholds at the block's mean reward rate (~6 apples per harvest period).

The fit runs on the training blocks only (test blocks 3, 6 as in the grid search). It writes
- params/benchmark_bustamante2023_hb_rs<seed>.pkl: EffortCostMVTModel state dict at the posterior mean (the
  point estimate the evaluation pipeline scores);
- results/benchmark_hierarchical/: posterior.nc (population parameters and participant parameters),
  population_summary.csv (means, HDIs, R-hat, ESS of the population parameters) and fit_<seed>.csv (diagnostics,
  training/test NLL per trial of the posterior-mean model and of the posterior predictive).

Usage (from the repository root):
    python -m weinhardt2026.studies.bustamante2023.hierarchical_bustamante2023 [--chains 4] [--warmup 500] [--samples 1000] [--seed 0]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

import numpyro

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
from spice import SpiceDataset
from weinhardt2026.studies.bustamante2023.benchmarking_bustamante2023 import (
    DATA_PATH, EFFORT_CONDITIONS, EffortCostMVTModel, get_dataset,
)


STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_BLOCKS = (3, 6)
PARAMETER_NAMES = ('log_beta',) + tuple(f'threshold[{condition}]' for condition in EFFORT_CONDITIONS)

# Population priors in normalized reward units (see module docstring): group mean ~ N(PRIOR_LOC, PRIOR_SCALE),
# population scale tau = tau_raw * PRIOR_SCALE with tau_raw ~ N+(1, 1), as in their Stan model.
APPLE = EffortCostMVTModel.FRESH_TREE_MEAN                    # replaced by the data's scale in prior_location_scale
PRIOR_LOG_BETA = (np.log(10.), 1.)                            # beta ~ 10 per reward unit (~0.5 per apple)
PRIOR_THRESHOLD_APPLES = (6., 4.)                             # mean reward rate per harvest period, cost shift


def prior_location_scale(apple: float) -> tuple[np.ndarray, np.ndarray]:
    """Group-mean prior location and scale of (log_beta, 4 thresholds); `apple` = 1 apple in reward units."""
    location = np.array([PRIOR_LOG_BETA[0]] + [PRIOR_THRESHOLD_APPLES[0] * apple] * len(EFFORT_CONDITIONS))
    scale = np.array([PRIOR_LOG_BETA[1]] + [PRIOR_THRESHOLD_APPLES[1] * apple] * len(EFFORT_CONDITIONS))
    return location, scale


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def trial_data(model: EffortCostMVTModel, dataset: SpiceDataset) -> dict[str, np.ndarray]:
    """One entry per valid decision: R_e, participant, effort condition and whether the participant harvested.

    Sorted by (participant, condition): the model gathers the parameters with sorted indices, whose gradient
    (a scatter-add) is ~50x faster on XLA's CPU backend than with unsorted ones."""
    expected, condition, participant, _ = model.decision_inputs(dataset.xs)        # (T, B), (B,), (B,)
    n_actions = model.n_actions
    valid = ~torch.isnan(dataset.xs[..., 0, :n_actions].sum(-1)) & ~torch.isnan(dataset.ys[..., 0, :n_actions].sum(-1))
    valid = valid.T                                                                 # (T, B)
    harvest = dataset.ys[..., 0, 0].T                                               # (T, B): next action is harvest
    sessions = valid.nonzero()[:, 1]
    data = {
        'value': expected[valid].numpy().astype(np.float32),
        'participant': participant[sessions].numpy(),
        'condition': condition[sessions].numpy(),
        'harvest': harvest[valid].numpy().astype(np.int32),
    }
    order = np.argsort(data['participant'] * len(EFFORT_CONDITIONS) + data['condition'], kind='stable')
    return {key: value[order] for key, value in data.items()}


# -------------------------------------------------------------------------------------------
# MODEL
# -------------------------------------------------------------------------------------------

def hierarchical_model(value, participant, condition, n_participants, prior_location, prior_scale, harvest=None):
    """Their Stan model in the benchmark's parameterisation: P(harvest) = sigmoid(beta * (R_e - threshold_c))."""
    import jax.numpy as jnp
    import numpyro.distributions as dist

    n_parameters = len(prior_location)
    mu = numpyro.sample('mu', dist.Normal(prior_location, prior_scale).to_event(1))
    tau_raw = numpyro.sample('tau_raw', dist.TruncatedNormal(jnp.ones(n_parameters), 1., low=0.).to_event(1))
    tau = numpyro.deterministic('tau', tau_raw * prior_scale)
    omega = numpyro.sample('omega', dist.LKJCholesky(n_parameters, concentration=1.))
    numpyro.deterministic('correlation', omega @ omega.T)

    # non-centred: participant parameters = mu + diag(tau) omega z
    with numpyro.plate('participants', n_participants):
        z = numpyro.sample('z', dist.Normal(0., 1.).expand([n_parameters]).to_event(1))
    parameters = numpyro.deterministic('parameters', mu + z @ (tau[:, None] * omega).T)   # (P, 5)

    # trials sorted by (participant, condition) (trial_data): sorted gathers keep the gradient fast
    beta = jnp.exp(parameters[:, 0]).at[participant].get(indices_are_sorted=True)
    threshold = parameters[:, 1:].reshape(-1).at[participant * (n_parameters - 1) + condition].get(indices_are_sorted=True)
    with numpyro.plate('trials', len(value)):
        numpyro.sample('harvest', dist.Bernoulli(logits=beta * (value - threshold)), obs=harvest)


def fit(data: dict, n_participants: int, prior_location: np.ndarray, prior_scale: np.ndarray, chains: int,
        warmup: int, samples: int, seed: int):
    import jax
    from numpyro.infer import MCMC, NUTS

    mcmc = MCMC(NUTS(hierarchical_model), num_warmup=warmup, num_samples=samples, num_chains=chains,
                chain_method='parallel', progress_bar=True)
    mcmc.run(jax.random.PRNGKey(seed), value=data['value'], participant=data['participant'],
             condition=data['condition'], n_participants=n_participants, prior_location=prior_location,
             prior_scale=prior_scale, harvest=data['harvest'], extra_fields=('diverging',))
    return mcmc


# -------------------------------------------------------------------------------------------
# OUTPUTS
# -------------------------------------------------------------------------------------------

def posterior_mean_state_dict(participant_draws: np.ndarray) -> dict[str, torch.Tensor]:
    """EffortCostMVTModel parameters at the posterior mean; participant_draws: (draws, P, 5)."""
    mean = torch.tensor(participant_draws.mean(axis=0), dtype=torch.float32)
    return {'log_beta': mean[:, 0].contiguous(), 'threshold': mean[:, 1:].contiguous()}


def nll_per_trial(data: dict, participant_draws: np.ndarray) -> float:
    """Mean negative log-likelihood per decision, averaging the choice probability over the given draws."""
    p_choice = np.zeros(len(data['value']))
    for draw in participant_draws:                                                  # (P, 5)
        beta = np.exp(draw[data['participant'], 0])
        threshold = draw[data['participant'], 1 + data['condition']]
        p_harvest = 1. / (1. + np.exp(-beta * (data['value'] - threshold)))
        p_choice += np.where(data['harvest'] == 1, p_harvest, 1. - p_harvest)
    p_choice /= len(participant_draws)
    return float(-np.log(np.clip(p_choice, 1e-12, None)).mean())


def diagnostics(mcmc, idata) -> dict:
    import arviz as az
    summary = az.summary(idata, var_names=['mu', 'tau', 'parameters'], kind='diagnostics')
    return {
        'divergences': int(np.asarray(mcmc.get_extra_fields()['diverging']).sum()),
        'r_hat_max': float(summary['r_hat'].max()),
        'ess_bulk_min': float(summary['ess_bulk'].min()),
        'ess_tail_min': float(summary['ess_tail'].min()),
    }


def population_summary(idata) -> pd.DataFrame:
    import arviz as az
    summary = az.summary(idata, var_names=['mu', 'tau', 'correlation'], hdi_prob=0.95)
    names = {f'mu[{i}]': f'mu[{name}]' for i, name in enumerate(PARAMETER_NAMES)}
    names |= {f'tau[{i}]': f'tau[{name}]' for i, name in enumerate(PARAMETER_NAMES)}
    names |= {f'correlation[{i}, {j}]': f'correlation[{a}, {b}]'
              for i, a in enumerate(PARAMETER_NAMES) for j, b in enumerate(PARAMETER_NAMES)}
    return summary.rename(index=names)


def main() -> None:
    args = parse_args()
    numpyro.set_host_device_count(args.chains)                                     # before any jax computation
    import arviz as az

    dataset_train, dataset_test, info = get_dataset(path_data=DATA_PATH, test_blocks=TEST_BLOCKS)
    n_participants = info['n_participants']
    model = EffortCostMVTModel(n_participants=n_participants, path_data=DATA_PATH)
    if args.n_participants is not None:                                             # smoke tests only
        n_participants = args.n_participants
    train, test = trial_data(model, dataset_train), trial_data(model, dataset_test)
    train, test = ({key: value[d['participant'] < n_participants] for key, value in d.items()} for d in (train, test))
    print(f'{n_participants} participants, {len(train["value"])} training / {len(test["value"])} test decisions')

    prior_location, prior_scale = prior_location_scale(apple=model.fresh_tree_value / APPLE)
    mcmc = fit(train, n_participants, prior_location, prior_scale, args.chains, args.warmup, args.samples, args.seed)
    idata = az.from_numpyro(mcmc)
    participant_draws = np.asarray(mcmc.get_samples()['parameters'])                # (draws, P, 5)

    state_dict = posterior_mean_state_dict(participant_draws)
    thinned = participant_draws[::max(1, len(participant_draws) // args.predictive_draws)]
    point = torch.cat([state_dict['log_beta'][:, None], state_dict['threshold']], 1).numpy()[None]   # (1, P, 5)
    metrics = {
        'seed': args.seed, 'chains': args.chains, 'warmup': args.warmup, 'samples': args.samples,
        'n_participants': n_participants,
        **diagnostics(mcmc, idata),
        'train_nll_posterior_mean': nll_per_trial(train, point),
        'test_nll_posterior_mean': nll_per_trial(test, point),
        'train_nll_posterior_predictive': nll_per_trial(train, thinned),
        'test_nll_posterior_predictive': nll_per_trial(test, thinned),
    }
    for key, value in metrics.items():
        print(f'{key}: {value}')

    tag = '' if args.n_participants is None else f'_smoke{n_participants}'
    results_dir = os.path.join(STUDY_DIR, 'results', 'benchmark_hierarchical')
    os.makedirs(results_dir, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(os.path.join(results_dir, f'fit{tag}_rs{args.seed}.csv'), index=False)
    population_summary(idata).to_csv(os.path.join(results_dir, f'population_summary{tag}_rs{args.seed}.csv'))
    idata.posterior[['mu', 'tau', 'correlation', 'parameters']].to_netcdf(
        os.path.join(results_dir, f'posterior{tag}_rs{args.seed}.nc'))
    if args.n_participants is None:
        path = os.path.join(STUDY_DIR, 'params', f'benchmark_bustamante2023_hb_rs{args.seed}.pkl')
        torch.save(state_dict, path)
        print(f'saved {path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Hierarchical Bayesian fit of the bustamante2023 benchmark (NUTS).')
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--predictive_draws', type=int, default=400, help='draws for the posterior-predictive NLL')
    parser.add_argument('--n_participants', type=int, default=None,
                        help='smoke test on the first n participants (writes no checkpoint)')
    return parser.parse_args()


if __name__ == '__main__':
    main()
