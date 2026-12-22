"""Our EffortCostMVTModel, fitted by maximum likelihood on all trials, against the authors' hierarchical Stan fit.

Bustamante et al. (2023) fitted their MVT effort-cost model (hierarchal_bayesian_mvt_model/
fit_mvt_stan_model_experiment_1.stan) on all non-missed trials of Experiment 1 except the ~2 per round whose
expectedReward is undefined (no previous reward yet); there is no held-out split. Four fits are compared on the
same decisions (the Stan trials that our sequence model predicts, i.e. not the first trial of a round):

    A  stan            authors' model + inputs, per-participant posterior means (hierarchical)
    B  benchmark_ml    our EffortCostMVTModel fitted by ML on all trials (fresh-tree R_e, one threshold per condition)
    C  benchmark_stan  our model form with the Stan estimates (threshold = Stan rho averaged over the condition's rounds)
    D  stan_ml         authors' model + inputs fitted by ML per participant (isolates the hierarchical prior from A)

Parameters are compared in apples (our model works on rewards normalized by the maximum reward).

Inputs: the authors' OSF repository unzipped (--osf_dir, containing hierarchal_bayesian_mvt_model/) and
data/bustamante2023.csv (data_bustamante2023.py). Outputs in results/stan_comparison/.

Usage:
    python weinhardt2026/studies/bustamante2023/compare_stan_fit.py --osf_dir <path>/effort_foraging_task_osf
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.append(str(Path(__file__).resolve().parents[3]))
from spice import SpiceDataset
from weinhardt2026.run_baselines import fit_by_gradient, random_start
from weinhardt2026.studies.bustamante2023.benchmarking_bustamante2023 import EFFORT_CONDITIONS, EffortCostMVTModel
from weinhardt2026.utils.models import set_seeds
from weinhardt2026.utils.studies import build_benchmark, load_dataset
from spice.utils.plotting import palette_colors
from weinhardt2026.utils.figures import MODEL_COLORS

STUDY_DIR = Path(__file__).resolve().parent
PATH_DATA = STUDY_DIR / 'data' / 'bustamante2023.csv'
OUT_DIR = STUDY_DIR / 'results' / 'stan_comparison'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Stan condition indicators -> our condition index (EFFORT_CONDITIONS: BP/low, BP/high, MSIT/low, MSIT/high)
STAN_CONDITION = {'is_small': 0, 'is_large': 1, 'is_Matching': 2, 'is_Mismatching': 3}
STAN_PARAMS = ['inv_temp', 'cost_small', 'cost_large', 'cost_matching', 'cost_mismatching']
FITS = ['stan', 'benchmark_ml', 'benchmark_stan', 'stan_ml']


# ---------------------------------------------------------------- data

def load_trials(osf_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the non-missed trials, with the Stan columns attached where the authors used the trial.

    Args:
        osf_dir (Path): The authors' OSF archive.

    Returns:
        trials (tuple[pd.DataFrame, pd.DataFrame], one row per non-missed trial): The data; 'in_stan': the authors used
            the trial.
        blocks (tuple[pd.DataFrame, pd.DataFrame], one row per block): Condition and totals of the blocks that Stan
            used.

    Raises:
        ValueError: If the Stan trials are not the non-missed trials with a defined expectedReward, or block totals vary
            within a block.
    """
    raw = pd.read_csv(PATH_DATA, low_memory=False)
    trials = raw[raw['decision'].notna()].reset_index(drop=True)
    trials['participant'] = trials['subject_id'].map({s: i for i, s in enumerate(trials['subject_id'].unique())})
    trials['position'] = trials.groupby(['subject_id', 'overall_round']).cumcount()

    stan = pd.read_csv(osf_dir / 'hierarchal_bayesian_mvt_model' / 'foraging_mvt_stan_data_experiment_1.csv')
    used = trials['expectedReward'].notna()
    if used.sum() != len(stan) or not (trials.loc[used, 'subject_id'].values == stan['subject_id'].values).all() \
            or not (1 - trials.loc[used, 'decision'].values == stan['choose_stay'].values).all() \
            or not np.allclose(trials.loc[used, 'expectedReward'].values, stan['expected_reward'].values):
        raise ValueError('Stan trials are not the non-missed trials with a defined expectedReward')
    trials['in_stan'] = used
    for column in ['total_reward', 'total_harvest_periods', 'number_trees', 'expected_reward', *STAN_CONDITION]:
        trials.loc[used, column] = stan[column].values
    trials['condition'] = 2 * (trials['travelTask'] == 'MSIT') + (trials['effort_level'] == 'high')

    blocks = trials[used].groupby(['participant', 'overall_round']).agg(
        condition=('condition', 'first'), total_reward=('total_reward', 'first'),
        total_harvest_periods=('total_harvest_periods', 'first'), number_trees=('number_trees', 'first')).reset_index()
    if trials[used].groupby(['participant', 'overall_round'])[['total_reward', 'number_trees']].nunique().max().max() > 1:
        raise ValueError('block totals vary within a block')
    return trials, blocks


def load_stan_estimates(osf_dir: Path, trials: pd.DataFrame) -> pd.DataFrame:
    """Load the authors' estimates.

    Args:
        osf_dir (Path): The authors' OSF archive.
        trials (pd.DataFrame, one row per trial): Trials of ``load_trials``; give the order of the participants.

    Returns:
        estimates (pd.DataFrame, (P, 5)): Posterior means of STAN_PARAMS.
    """
    estimates = pd.read_csv(osf_dir / 'hierarchal_bayesian_mvt_model' / 'cost_travel_participant_experiment_1.csv')
    estimates = estimates.pivot(index='subject_id', columns='param_name', values='mean')
    order = trials.drop_duplicates('participant').set_index('participant')['subject_id']
    return estimates.loc[order.values, STAN_PARAMS].reset_index(drop=True)


def condition_costs(estimates: pd.DataFrame) -> np.ndarray:
    """Travel costs per condition from the Stan parametrization (high = low + increment).

    Args:
        estimates (pd.DataFrame, (P, 5)): Estimates with the columns STAN_PARAMS.

    Returns:
        costs (np.ndarray, (P, 4)): Total cost per participant and condition.
    """
    return np.stack([estimates.cost_small, estimates.cost_small + estimates.cost_large,
                     estimates.cost_matching, estimates.cost_matching + estimates.cost_mismatching], axis=1)


def block_thresholds(costs: np.ndarray, blocks: pd.DataFrame) -> pd.Series:
    """Leaving threshold rho per block: (total reward - cost * trees) / harvest periods.

    Args:
        costs (np.ndarray, (P, 4)): Costs per participant and condition.
        blocks (pd.DataFrame, one row per block): Blocks of ``load_trials``.

    Returns:
        rho (pd.Series, one entry per block): Thresholds in apples.
    """
    cost = costs[blocks.participant, blocks.condition]
    return (blocks.total_reward - cost * blocks.number_trees) / blocks.total_harvest_periods


def condition_mean(values: pd.Series, blocks: pd.DataFrame, n_participants: int) -> np.ndarray:
    """Average a value per block over the blocks of a participant and condition.

    Args:
        values (pd.Series, one entry per block): Values.
        blocks (pd.DataFrame, one row per block): Blocks of ``load_trials``.
        n_participants (int): Number of participants P.

    Returns:
        means (np.ndarray, (P, 4)): Means; NaN where a participant has no such block.
    """
    table = values.groupby([blocks.participant, blocks.condition]).mean().unstack()
    return table.reindex(index=range(n_participants), columns=range(len(EFFORT_CONDITIONS))).values


# ---------------------------------------------------------------- authors' model

def stan_logit_stay(inv_temp: np.ndarray, costs: np.ndarray, trials: pd.DataFrame) -> np.ndarray:
    """The authors' linear predictor on the Stan trials.

    Args:
        inv_temp (np.ndarray, (P,)): Inverse temperatures.
        costs (np.ndarray, (P, 4)): Costs per participant and condition.
        trials (pd.DataFrame, one row per trial): Trials of ``load_trials``.

    Returns:
        logit (np.ndarray, (n_stan_trials,)): Logit of staying.
    """
    t = trials[trials.in_stan]
    p, c = t.participant.values, t.condition.values
    rho = (t.total_reward.values - costs[p, c] * t.number_trees.values) / t.total_harvest_periods.values
    return inv_temp[p] * (t.expected_reward.values - rho)


def fit_stan_ml(trials: pd.DataFrame, n_participants: int) -> pd.DataFrame:
    """ML fit of the authors' exact likelihood per participant (no prior; inv_temp unconstrained, as in Stan).

    With w = inv_temp * cost the predictor is linear, inv_temp * (R_e - total/T) + w_condition * trees/T, so the
    likelihood is a logistic regression (convex) and L-BFGS finds the global ML; cost = w / inv_temp.

    Args:
        trials (pd.DataFrame, one row per trial): Trials of ``load_trials``.
        n_participants (int): Number of participants P.

    Returns:
        estimates (pd.DataFrame, (P, 5)): Estimates with the columns STAN_PARAMS.
    """
    print(f"CUDA available: {torch.cuda.is_available()}; training on {DEVICE}")
    t = trials[trials.in_stan]
    tensor = lambda x, dtype=torch.float64: torch.tensor(np.asarray(x), dtype=dtype, device=DEVICE)
    p, c = tensor(t.participant.values, torch.long), tensor(t.condition.values, torch.long)
    value = tensor(t.expected_reward.values - t.total_reward.values / t.total_harvest_periods.values)
    trees = tensor(t.number_trees.values / t.total_harvest_periods.values)
    stay = tensor(t.decision.values == 0, torch.float64)

    inv_temp = torch.full((n_participants,), 0.25, dtype=torch.float64, device=DEVICE, requires_grad=True)
    weighted_cost = torch.zeros((n_participants, len(EFFORT_CONDITIONS)), dtype=torch.float64, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.LBFGS([inv_temp, weighted_cost], lr=1, max_iter=5000, tolerance_grad=1e-10,
                                  tolerance_change=1e-14, history_size=50, line_search_fn='strong_wolfe')

    def closure() -> torch.Tensor:
        """Compute the loss and the gradients at the current parameters, as L-BFGS asks for them.

        Returns:
            loss (torch.Tensor, float, scalar): Negative log likelihood per participant.
        """
        optimizer.zero_grad()
        logit = inv_temp[p] * value + weighted_cost[p, c] * trees
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, stay, reduction='sum') / n_participants
        loss.backward()
        return loss

    optimizer.step(closure)
    inv_temp = inv_temp.detach().cpu().numpy()
    costs = weighted_cost.detach().cpu().numpy() / inv_temp[:, None]
    return pd.DataFrame({'inv_temp': inv_temp,
                         'cost_small': costs[:, 0], 'cost_large': costs[:, 1] - costs[:, 0],
                         'cost_matching': costs[:, 2], 'cost_mismatching': costs[:, 3] - costs[:, 2]})


# ---------------------------------------------------------------- our model

def fit_benchmark(dataset: SpiceDataset, seeds: list[int], epochs: int) -> list[EffortCostMVTModel]:
    """Fit the benchmark as in run_baselines.py, but on all trials.

    Args:
        dataset (SpiceDataset, xs: (B, T, 1, F)): Data.
        seeds (list[int]): Seeds of the fits.
        epochs (int): Epochs.

    Returns:
        models (list[EffortCostMVTModel], one entry per seed): The fitted models.
    """
    models = []
    for seed in seeds:
        set_seeds(seed)
        model = random_start(build_benchmark('bustamante2023', dataset))
        models.append(fit_by_gradient('bustamante2023', model, (dataset, dataset), epochs=epochs)[0])
    return models


@torch.no_grad()
def benchmark_log_probs(model: EffortCostMVTModel, dataset: SpiceDataset, trials: pd.DataFrame) -> np.ndarray:
    """Log probabilities of the benchmark's decisions, aligned with the table of trials.

    Args:
        model (EffortCostMVTModel): Fitted model; set to evaluation.
        dataset (SpiceDataset, xs: (B, T, 1, F)): Data.
        trials (pd.DataFrame, one row per trial): Trials of ``load_trials``.

    Returns:
        log_probs (np.ndarray, (n_trials, 2)): [log P(stay), log P(exit)]; NaN for the first trial of a session.

    Raises:
        ValueError: If the targets of the dataset do not match the trials.
    """
    model.eval()
    xs = dataset.xs.to(DEVICE)
    log_probs = torch.log_softmax(model(xs)[0][:, :, 0], dim=-1).cpu().numpy()   # (S, T, 2), step t predicts t+1
    targets = dataset.ys[:, :, 0].numpy()
    meta = dataset.xs[:, 0, 0].numpy()
    session = {(int(m[-1]), int(m[-3])): s for s, m in enumerate(meta)}
    out = np.full((len(trials), 2), np.nan)
    for (participant, block), rows in trials.groupby(['participant', 'overall_round']).indices.items():
        s, positions = session[(participant, block)], trials.position.values[rows]
        predicted = positions > 0
        steps = positions[predicted] - 1
        if not (targets[s, steps, 1] == trials.decision.values[rows][predicted]).all():
            raise ValueError(f'targets do not match the trials of session {(participant, block)}')
        out[rows[predicted]] = log_probs[s, steps]
    return out


class SignedBetaMVTModel(EffortCostMVTModel):
    """Our model form with a given, possibly negative inverse temperature (Stan does not constrain its sign)."""

    def __init__(self, inv_temp: np.ndarray, thresholds: np.ndarray, reward_max: float, **kwargs):
        """Create the model with given estimates in apples.

        Args:
            inv_temp (np.ndarray, (P,)): Inverse temperatures.
            thresholds (np.ndarray, (P, 4)): Thresholds per condition.
            reward_max (float): Largest reward; converts to the normalized rewards of the data.
            **kwargs (Any): Arguments of ``EffortCostMVTModel``.
        """
        super().__init__(**kwargs)
        self.register_buffer('signed_beta', torch.as_tensor(inv_temp * reward_max, dtype=torch.float32))
        with torch.no_grad():
            self.threshold.copy_(torch.as_tensor(thresholds / reward_max))

    @property
    def beta(self) -> torch.Tensor:
        """Inverse temperature as given.

        Returns:
            value (torch.Tensor, float, (P,)): Values of any sign.
        """
        return self.signed_beta


# ---------------------------------------------------------------- evaluation

def log_likelihoods(log_probs: np.ndarray, exit: np.ndarray) -> np.ndarray:
    """Pick the log probability of the decision taken.

    Args:
        log_probs (np.ndarray, (n, 2)): [log P(stay), log P(exit)].
        exit (np.ndarray, int, (n,)): 1 = exit, 0 = stay.

    Returns:
        log_likelihood (np.ndarray, (n,)): Log likelihood per trial.
    """
    return np.where(exit == 1, log_probs[:, 1], log_probs[:, 0])


def metrics(log_lik: np.ndarray, p_exit: np.ndarray, exit: np.ndarray) -> dict:
    """Summarize the predictions of one model.

    Args:
        log_lik (np.ndarray, (n,)): Log likelihood per trial.
        p_exit (np.ndarray, (n,)): P(exit).
        exit (np.ndarray, int, (n,)): 1 = exit, 0 = stay.

    Returns:
        metrics (dict, {name: number}): Number of trials, NLL per trial, trial likelihood, accuracy, AUC of the exits
            and total NLL.
    """
    return {'n_trials': len(log_lik), 'nll_per_trial': -log_lik.mean(), 'trial_likelihood': np.exp(log_lik.mean()),
            'accuracy': ((p_exit > 0.5) == exit).mean(), 'exit_auc': roc_auc_score(exit, p_exit),
            'total_nll': -log_lik.sum()}


def plot_parameters(parameters: pd.DataFrame, correlations: pd.DataFrame, path: Path):
    """Plot the ML estimates against the Stan estimates and save the figure as PDF and PNG.

    Args:
        parameters (pd.DataFrame, (P, 1 + 9 per fit)): Columns '<parameter> | <fit>'.
        correlations (pd.DataFrame, one row per parameter and fit): 'parameter', 'fit' and 'pearson_r'.
        path (Path): Figure without extension.
    """
    names = ['inv_temp'] + [f'threshold {c}' for c in EFFORT_CONDITIONS] + [f'cost {c}' for c in EFFORT_CONDITIONS]
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    colors = {'benchmark_ml': MODEL_COLORS['Benchmark'], 'stan_ml': palette_colors(3)[2]}
    for ax, name in zip(axes.flat, names):
        for fit, color in colors.items():
            ax.scatter(parameters[f'{name} | stan'], parameters[f'{name} | {fit}'], s=6, alpha=0.5, color=color, label=fit)
        lo, hi = np.nanpercentile(parameters.filter(like=f'{name} |').values, [1, 99])
        ax.plot([lo, hi], [lo, hi], color='k', lw=0.8)
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        r = correlations.set_index(['parameter', 'fit']).loc[[(name, 'benchmark_ml'), (name, 'stan_ml')], 'pearson_r'].values
        ax.set_title(f'{name}\nr(benchmark_ml)={r[0]:.2f}  r(stan_ml)={r[1]:.2f}', fontsize=9)
        ax.set_xlabel('Stan posterior mean'), ax.set_ylabel('ML estimate')
    axes.flat[-1].axis('off')
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('bustamante2023: per-participant estimates (apples), ML on all trials vs. the authors\' hierarchical Stan fit')
    fig.tight_layout()
    for suffix in ('.pdf', '.png'):
        fig.savefig(path.with_suffix(suffix), dpi=200)
    plt.close(fig)


def main():
    """Compare the benchmark with the authors' Stan fit; writes the CSVs and the figure to OUT_DIR."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--osf_dir', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--epochs', type=int, default=1000)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    trials, blocks = load_trials(args.osf_dir)
    n_participants = trials.participant.nunique()
    reward_max = trials.reward.max()
    exit = trials.decision.values.astype(int)
    dataset = load_dataset('bustamante2023')
    print(f'{n_participants} participants, {len(trials)} non-missed trials, {trials.in_stan.sum()} in the Stan fit, '
          f'{int((~torch.isnan(dataset.xs[..., 0, 0])).sum())} predicted by the sequence model')

    # A: authors' estimates in their model
    stan = load_stan_estimates(args.osf_dir, trials)
    log_prob = {}
    logit_stay = stan_logit_stay(stan.inv_temp.values, condition_costs(stan), trials)
    log_prob['stan'] = np.full((len(trials), 2), np.nan)
    log_prob['stan'][trials.in_stan.values] = np.stack([-np.logaddexp(0, -logit_stay), -np.logaddexp(0, logit_stay)], axis=1)   # [log P(stay), log P(exit)]

    # D: authors' model by ML
    stan_ml = fit_stan_ml(trials, n_participants)
    logit_stay = stan_logit_stay(stan_ml.inv_temp.values, condition_costs(stan_ml), trials)
    log_prob['stan_ml'] = np.full((len(trials), 2), np.nan)
    log_prob['stan_ml'][trials.in_stan.values] = np.stack([-np.logaddexp(0, -logit_stay), -np.logaddexp(0, logit_stay)], axis=1)   # [log P(stay), log P(exit)]

    # B: our benchmark by ML, best seed by training loss
    models = fit_benchmark(dataset, args.seeds, args.epochs)
    seed_nll = []
    for seed, model in zip(args.seeds, models):
        lp = benchmark_log_probs(model, dataset, trials)
        valid = ~np.isnan(lp[:, 0])
        seed_nll.append({'seed': seed, 'nll_per_trial_all_predicted': -log_likelihoods(lp[valid], exit[valid]).mean()})
    seed_nll = pd.DataFrame(seed_nll)
    best = int(seed_nll.nll_per_trial_all_predicted.idxmin())
    benchmark = models[best]
    log_prob['benchmark_ml'] = benchmark_log_probs(benchmark, dataset, trials)

    # C: our model form with the Stan estimates
    stan_thresholds = condition_mean(block_thresholds(condition_costs(stan), blocks), blocks, n_participants)
    benchmark_stan = SignedBetaMVTModel(stan.inv_temp.values, stan_thresholds, reward_max,
                                        n_participants=n_participants, path_data=str(PATH_DATA)).to(DEVICE)
    log_prob['benchmark_stan'] = benchmark_log_probs(benchmark_stan, dataset, trials)

    # prediction on the common decisions (Stan trials predicted by the sequence model) and on each model's own set
    common = trials.in_stan.values & ~np.isnan(log_prob['benchmark_ml'][:, 0])
    rows = []
    for fit in FITS:
        own = ~np.isnan(log_prob[fit][:, 0])
        for subset, mask in [('common', common), ('own', own)]:
            ll = log_likelihoods(log_prob[fit][mask], exit[mask])
            rows.append({'fit': fit, 'trials': subset, **metrics(ll, np.exp(log_prob[fit][mask, 1]), exit[mask])})
    prediction = pd.DataFrame(rows)
    prediction.to_csv(OUT_DIR / 'prediction.csv', index=False)
    seed_nll.to_csv(OUT_DIR / 'benchmark_seeds.csv', index=False)

    # parameters in apples
    benchmark_thresholds = benchmark.threshold.detach().cpu().numpy() * reward_max
    benchmark_beta = benchmark.beta.detach().cpu().numpy() / reward_max
    rho_benchmark = pd.Series(benchmark_thresholds[blocks.participant, blocks.condition], index=blocks.index)
    benchmark_costs = condition_mean((blocks.total_reward - rho_benchmark * blocks.total_harvest_periods) / blocks.number_trees,
                                     blocks, n_participants)
    estimates = {
        'stan': (stan.inv_temp.values, stan_thresholds, condition_costs(stan)),
        'stan_ml': (stan_ml.inv_temp.values,
                    condition_mean(block_thresholds(condition_costs(stan_ml), blocks), blocks, n_participants),
                    condition_costs(stan_ml)),
        'benchmark_ml': (benchmark_beta, benchmark_thresholds, benchmark_costs),
    }
    parameters = pd.DataFrame({'subject_id': trials.drop_duplicates('participant').subject_id.values})
    for fit, (inv_temp, thresholds, costs) in estimates.items():
        parameters[f'inv_temp | {fit}'] = inv_temp
        for k, condition in enumerate(EFFORT_CONDITIONS):
            parameters[f'threshold {condition} | {fit}'] = thresholds[:, k]
            parameters[f'cost {condition} | {fit}'] = costs[:, k]
    parameters.to_csv(OUT_DIR / 'parameters.csv', index=False)

    correlations = []
    for column in [c for c in parameters if c.endswith('| stan')]:
        name = column.removesuffix(' | stan')
        for fit in ['benchmark_ml', 'stan_ml']:
            x, y = parameters[column], parameters[f'{name} | {fit}']
            correlations.append({'parameter': name, 'fit': fit, 'pearson_r': pearsonr(x, y)[0], 'spearman_r': spearmanr(x, y)[0],
                                 'median_stan': x.median(), 'median_fit': y.median()})
    correlations = pd.DataFrame(correlations)
    correlations.to_csv(OUT_DIR / 'parameter_correlations.csv', index=False)
    plot_parameters(parameters, correlations, OUT_DIR / 'parameters')

    pd.set_option('display.width', 200)
    print(seed_nll.to_string(index=False))
    print(prediction.round(4).to_string(index=False))
    print(correlations.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
