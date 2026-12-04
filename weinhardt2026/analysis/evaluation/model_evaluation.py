import os
import math
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

# standard methods and classes used for every model evaluation
from spice import SpiceEstimator, SpiceDataset


def categorical_log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-trial log likelihood of one-hot choices under softmax(logits), (...); NaN for masked trials."""
    return log_likelihood(data=targets, probs=get_choice_probs(logits)).sum(dim=-1)


def get_choice_probs(logits: torch.Tensor) -> torch.Tensor:
    # softmax normalization
    return torch.softmax(logits, dim=-1)


def log_likelihood(data: torch.tensor, probs: torch.tensor, **kwargs):
    # data: array of binary observations (0 or 1)
    # probs: array of predicted probabilities for outcome 1 
    
    # Sum over all data points
    # return torch.sum(torch.sum(data * torch.log(probs), axis=-1), axis=axis) / normalization
    # Ensure probabilities are within a valid range to prevent log(0)
    epsilon = 1e-9
    probs = torch.clip(probs, epsilon, 1 - epsilon)
    
    # Calculate log-likelihood for each observation
    log_likelihoods = data * torch.log(probs)
    
    # Sum log-likelihoods over all observations
    return log_likelihoods


def bayesian_information_criterion(data: torch.Tensor, probs: torch.Tensor, n_parameters: int, nll: torch.Tensor = None, **kwargs):
    # data: array of binary observations (0 or 1)
    # probs: array of predicted probabilities for outcome 1
    # n_parameters: integer number of trainable model parameters
    
    if nll is None:
        nll = log_likelihood(data=data, probs=probs)
    
    # n_samples = (data[:, 0] != -1).sum()
    n_samples = (~torch.isnan(data[..., 0])).sum()
    return 2 * nll + n_parameters * torch.log(n_samples)


def akaike_information_criterion(data: torch.Tensor, probs: torch.Tensor, n_parameters: int, nll: torch.Tensor = None, **kwargs):
    # data: array of binary observations (0 or 1)
    # probs: array of predicted probabilities for outcome 1
    # n_parameters: integer number of trainable model parameters
    
    if nll is None:
        nll = log_likelihood(data=data, probs=probs)
    
    return 2 * nll + 2 * n_parameters


def get_scores(probs: torch.Tensor, targets: torch.Tensor, n_parameters: int) -> tuple[tuple[float, float, float], torch.Tensor]:
    nll = -log_likelihood(data=targets, probs=probs)
    nll_sum = torch.nansum(nll)

    bic = bayesian_information_criterion(data=targets, probs=probs, n_parameters=n_parameters, nll=nll_sum)
    aic = akaike_information_criterion(data=targets, probs=probs, n_parameters=n_parameters, nll=nll_sum)


    return (nll_sum, aic, bic), nll


def get_participant_experiment_groups(dataset: SpiceDataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each session to a (participant, experiment) group.

    Sessions belonging to the same participant/experiment share the same
    fitted parameters (per-subject benchmark parameters, or SPICE's
    per-participant SINDy coefficients), so BIC/AIC must be computed per
    group and then averaged across groups (see ``grouped_information_criteria``).

    Returns:
        unique_pairs: (G, 2) tensor of unique (participant_id, experiment_id) pairs.
        group_index: (B,) tensor mapping each session to its row in unique_pairs.
    """
    participant_ids = dataset.xs[:, 0, 0, -1].long().cpu()
    experiment_ids = dataset.xs[:, 0, 0, -2].long().cpu()
    pair_ids = torch.stack([participant_ids, experiment_ids], dim=1)
    unique_pairs, group_index = torch.unique(pair_ids, dim=0, return_inverse=True)
    return unique_pairs, group_index


def grouped_information_criteria(
    nll_per_session: torch.Tensor,
    n_trials_per_session: torch.Tensor,
    group_index: torch.Tensor,
    n_groups: int,
    n_parameters_per_group: torch.Tensor,
    n_actions_baseline: int,
) -> dict:
    """Compute BIC/AIC/ΔBIC-per-trial per (participant, experiment) group, then
    summarize as mean ± std across groups.

    Pooling NLL across the whole dataset while scaling the parameter count
    with the number of subjects (as is correct for per-subject-fit models,
    e.g. individually-fit benchmark parameters or SPICE's per-participant
    SINDy coefficients) makes such models lose against a fixed-size
    shared-weight model purely as dataset size grows, independent of actual
    fit quality. Computing BIC per group with that group's own trial count
    and own parameter count -- then averaging across groups -- removes that
    scaling artifact.
    """
    # All grouping/reduction happens on CPU: inputs may come from a mix of
    # devices (e.g. coefficients read off a CUDA model vs. CPU-side NLLs).
    nll_per_session = nll_per_session.cpu()
    n_trials_per_session = n_trials_per_session.float().cpu()
    group_index = group_index.cpu()
    n_parameters_per_group = n_parameters_per_group.float().cpu()

    nll_group = torch.zeros(n_groups, dtype=nll_per_session.dtype).scatter_add_(0, group_index, nll_per_session)
    n_trials_group = torch.zeros(n_groups).scatter_add_(0, group_index, n_trials_per_session)

    valid = n_trials_group > 0
    nll_group = nll_group[valid]
    n_trials_group = n_trials_group[valid]
    k_group = n_parameters_per_group[valid]

    bic_group = 2 * nll_group + k_group * torch.log(n_trials_group)
    aic_group = 2 * nll_group + 2 * k_group

    nll_random_group = n_trials_group * math.log(n_actions_baseline)
    bic_random_group = 2 * nll_random_group
    delta_bic_per_trial_group = (bic_random_group - bic_group) / n_trials_group

    def _mean_std(x: torch.Tensor) -> tuple[float, float]:
        return x.mean().item(), (x.std().item() if x.numel() > 1 else 0.0)

    bic_mean, bic_std = _mean_std(bic_group)
    aic_mean, aic_std = _mean_std(aic_group)
    bic_per_trial_mean, bic_per_trial_std = _mean_std(bic_group / n_trials_group)
    aic_per_trial_mean, aic_per_trial_std = _mean_std(aic_group / n_trials_group)
    dbic_mean, dbic_std = _mean_std(delta_bic_per_trial_group)

    return {
        'nll_total': nll_group.sum().item(),
        'bic_mean': bic_mean, 'bic_std': bic_std,
        'aic_mean': aic_mean, 'aic_std': aic_std,
        'bic_per_trial_mean': bic_per_trial_mean, 'bic_per_trial_std': bic_per_trial_std,
        'aic_per_trial_mean': aic_per_trial_mean, 'aic_per_trial_std': aic_per_trial_std,
        'delta_bic_per_trial_mean': dbic_mean, 'delta_bic_per_trial_std': dbic_std,
    }


def joint_information_criteria(nll_total: float, n_trials: float, n_parameters_total: float) -> tuple[float, float]:
    """AIC and BIC of the whole dataset as one model.

    The NLL is summed over all trials of all participants and every participant's own parameters are part
    of the joint model (``n_parameters_total``: per-participant parameters summed over participants, shared
    parameters counted once):
        AIC = 2 NLL + 2 K,    BIC = 2 NLL + K log N.
    """
    aic = 2 * nll_total + 2 * n_parameters_total
    bic = 2 * nll_total + n_parameters_total * math.log(n_trials)
    return aic, bic


def get_participant_index(dataset: SpiceDataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each session to its participant (all sessions and experiments of a participant are pooled)."""
    participant_ids = dataset.xs[:, 0, 0, -1].long().cpu()
    return torch.unique(participant_ids, return_inverse=True)


def participant_win_counts(
    score_per_participant: dict[str, np.ndarray],
    reference: str = 'SPICE-EQ',
    compared: tuple[str, ...] = ('Benchmark',),
    higher_is_better: bool = True,
) -> dict[str, dict]:
    """Per-participant comparison of ``reference`` against the ``compared`` models.

    By default only the interpretable benchmark is compared: against black-box models (GRU, SPICE-RNN)
    the count says little about the recovered mechanism.

    Counts the participants for whom ``reference`` scores better, tests the count with a two-sided sign test
    (ties dropped) and reports the median per-participant difference, signed so that positive favours
    ``reference``. Participants without a score (NaN) are skipped.

    Args:
        score_per_participant: model name -> (P,) score per participant (e.g. trial likelihood or MSE).
        reference: model the others are compared against.
        higher_is_better: True for likelihoods, False for errors.

    Returns:
        model name -> {'wins', 'losses', 'n', 'p', 'median_delta'} for every compared model that was evaluated.
    """
    if reference not in score_per_participant:
        return {}
    results = {}
    for name, score in score_per_participant.items():
        if name == reference or name not in compared:
            continue
        delta = score_per_participant[reference] - score
        if not higher_is_better:
            delta = -delta
        delta = delta[~np.isnan(delta)]
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        results[name] = {
            'wins': wins,
            'losses': losses,
            'n': len(delta),
            'p': binomtest(wins, wins + losses, 0.5).pvalue if wins + losses > 0 else float('nan'),
            'median_delta': float(np.median(delta)) if len(delta) > 0 else float('nan'),
        }
    return results


def win_count_columns(comparison: Optional[dict], reference: str, delta_label: str, prefix: str = '') -> dict:
    """Table columns for one model's row from ``participant_win_counts`` (NaN for models not compared)."""
    if comparison is None:
        return {f'{prefix}{reference} better': float('nan'), f'{prefix}Participants': float('nan'),
                f'{prefix}Sign test p': float('nan'), f'{prefix}Median Δ {delta_label}': float('nan')}
    return {f'{prefix}{reference} better': comparison['wins'], f'{prefix}Participants': comparison['n'],
            f'{prefix}Sign test p': comparison['p'], f'{prefix}Median Δ {delta_label}': comparison['median_delta']}


def format_number(value: float) -> str:
    """Integers without decimals (e.g. parameter counts), every other number rounded to 3 decimals."""
    if not np.isfinite(value):
        return str(value)
    return f'{value:.0f}' if float(value).is_integer() else f'{value:.3f}'


def format_table(df: pd.DataFrame) -> str:
    """Evaluation table for the terminal, transposed (models as columns, metrics as rows) so every column fits; NaN as '-'."""
    return df.T.to_string(float_format=format_number, na_rep='-')


# Information criteria are only reported for the interpretable models
INFORMATION_CRITERIA_MODELS = ('Benchmark', 'SPICE-EQ')


def best_member_on_train(evaluations: dict, train_score: Callable[[dict], float]) -> dict:
    """Reduce SPICE's per-member evaluations to the member with the best SPICE-EQ training score.

    The same member supplies SPICE-EQ and SPICE-RNN, so both rows describe one fitted network.

    Args:
        evaluations: model name -> list of evaluations (SPICE: one per ensemble member; others: one).
        train_score: evaluation -> training score, higher is better.
    """
    if 'SPICE-EQ' not in evaluations:
        return evaluations
    best = int(np.argmax([train_score(evaluation) for evaluation in evaluations['SPICE-EQ']]))
    print(f"SPICE: best-on-train ensemble member {best} (by SPICE-EQ training score)")
    return {name: [model_evaluations[best]] if name in ('SPICE-EQ', 'SPICE-RNN') else model_evaluations
            for name, model_evaluations in evaluations.items()}


def _prepare_split(dataset: SpiceDataset, trial_filter: Optional[Callable[[torch.Tensor], torch.Tensor]]) -> dict:
    """Masked targets, considered trials and session groupings of one data split."""
    valid_mask = ~torch.isnan(dataset.xs[:, :, 0, 0])
    if trial_filter is not None:
        valid_mask = valid_mask & trial_filter(dataset.ys)
    valid_mask = valid_mask.cpu()

    # Masked targets: excluded trials set to NaN so nansum skips them
    targets = dataset.ys.clone().cpu()
    targets[~valid_mask] = float('nan')

    unique_pairs, group_index = get_participant_experiment_groups(dataset)
    participants, participant_index = get_participant_index(dataset)
    n_trials_per_session = valid_mask.sum(dim=1).float()

    return {
        'xs': dataset.xs,
        'targets': targets,
        'n_trials_per_session': n_trials_per_session,
        'unique_pairs': unique_pairs,
        'group_index': group_index,
        'participant_index': participant_index,
        'n_trials_per_participant': torch.zeros(len(participants)).scatter_add_(0, participant_index, n_trials_per_session),
    }


def _score_split(predictions: torch.Tensor, split: dict, log_likelihood_fn: Callable) -> tuple[dict, np.ndarray]:
    """Trial likelihood and NLL of one model on one split.

    Returns:
        scores: metric name -> value.
        trial_lik_per_participant: (P,) trial likelihood per participant (for ``participant_win_counts``).
    """
    nll = -log_likelihood_fn(predictions, split['targets'])                       # (B, T, W), NaN where masked
    nll_per_session = nll.nansum(dim=1)[..., 0]
    n_trials_per_session = split['n_trials_per_session']

    n_trials_per_participant = split['n_trials_per_participant']
    nll_per_participant = torch.zeros(len(n_trials_per_participant), dtype=nll_per_session.dtype).scatter_add_(0, split['participant_index'], nll_per_session)
    trial_lik_per_participant = torch.where(
        n_trials_per_participant > 0, torch.exp(-nll_per_participant / n_trials_per_participant.clamp(min=1)), float('nan')).numpy()

    trial_lik_per_session = np.exp(-nll_per_session.numpy() / n_trials_per_session.numpy())

    scores = {
        'Trial Lik.': torch.exp(-nll_per_session.sum() / n_trials_per_session.sum()).item(),
        'Trial Lik. (std)': np.nanstd(trial_lik_per_session),   # sessions without considered trials are NaN
        'NLL': nll_per_session.sum().item(),
        'LL/trial': (-nll_per_session.sum() / n_trials_per_session.sum()).item(),
    }
    return scores, trial_lik_per_participant


# Parameter counts of a model on a split: unique (participant, experiment) pairs (G, 2) ->
# (parameter count per pair (G,), parameters of the joint model over all pairs)
ParameterCount = Callable[[torch.Tensor], tuple[torch.Tensor, float]]


def _shared_parameters(n_parameters: float) -> ParameterCount:
    """A model whose parameters all participants share: counted once in the joint model."""
    return lambda unique_pairs: (torch.full((unique_pairs.shape[0],), float(n_parameters)), float(n_parameters))


def _per_participant_parameters(n_parameters: float) -> ParameterCount:
    """A model with its own ``n_parameters`` per participant: summed over the split's participants."""
    return lambda unique_pairs: (
        torch.full((unique_pairs.shape[0],), float(n_parameters)),
        float(n_parameters) * len(torch.unique(unique_pairs[:, 0])),
    )


def _sindy_parameters(spice_model: SpiceEstimator, counts: torch.Tensor) -> ParameterCount:
    """SPICE-EQ: active coefficients of each (participant, experiment), summed over the distinct coefficient sets.

    Dataset ids are mapped onto the model's parameters (a group model maps every participant to 0,
    so its coefficients are counted once).
    """
    def count(unique_pairs: torch.Tensor) -> tuple[torch.Tensor, float]:
        participants = spice_model.model.map_participant_ids(unique_pairs[:, 0])
        experiments = spice_model.model.map_experiment_ids(unique_pairs[:, 1])
        model_pairs = torch.unique(torch.stack([participants, experiments], dim=1), dim=0)
        return counts[participants, experiments], counts[model_pairs[:, 0], model_pairs[:, 1]].sum().item()
    return count


def _spice_candidates(spice_model: SpiceEstimator, splits: dict) -> dict:
    """SPICE-RNN and SPICE-EQ candidates, one per ensemble member (``best_member_on_train`` picks one).

    Returns:
        model name -> list over members of (split name -> model outputs, ParameterCount).
    """
    spice_rnn_parameters = 0
    for module in spice_model.get_modules():
        spice_rnn_parameters += sum(p.numel() for p in spice_model.model.submodules_rnn[module].parameters())
    spice_rnn_parameters += spice_model.model.embedding_size

    logits = {}   # model name -> split name -> (E, B, T, W, A)
    for name, use_sindy in (('SPICE-EQ', True), ('SPICE-RNN', False)):
        print(f"Computing the outputs of the {name} model...")
        spice_model.eval(use_sindy=use_sindy)
        logits[name] = {}
        for split_name, split in splits.items():
            spice_model.model.init_state(batch_size=split['xs'].shape[0])
            logits[name][split_name] = spice_model(split['xs'].to(spice_model.device))[0].detach().cpu()
    spice_model.set_use_sindy(True)

    coefficient_counts = spice_model.count_parameters(aggregate=False).float().cpu()   # (E, P, X)
    members = range(coefficient_counts.shape[0])
    n_parameters = {
        'SPICE-RNN': [_shared_parameters(spice_rnn_parameters) for _ in members],
        'SPICE-EQ': [_sindy_parameters(spice_model, coefficient_counts[member]) for member in members],
    }
    return {
        name: [
            ({split_name: split_logits[member] for split_name, split_logits in logits[name].items()}, n_parameters[name][member])
            for member in members
        ]
        for name in ('SPICE-RNN', 'SPICE-EQ')
    }


def _evaluate_candidate(predictions: dict, n_parameters: ParameterCount, splits: dict, log_likelihood_fn: Callable) -> dict:
    """Scores of one candidate model on every split, plus its parameter counts and AIC/BIC on the training split."""
    n_parameters_per_group, n_parameters_total = n_parameters(splits['train']['unique_pairs'])
    evaluation = {split_name: _score_split(predictions[split_name], split, log_likelihood_fn) for split_name, split in splits.items()}
    aic, bic = joint_information_criteria(
        nll_total=evaluation['train'][0]['NLL'],
        n_trials=splits['train']['n_trials_per_session'].sum().item(),
        n_parameters_total=n_parameters_total,
    )
    evaluation.update({
        'n_parameters': n_parameters_per_group.float().cpu(),
        'n_parameters_total': n_parameters_total,
        'AIC': aic,
        'BIC': bic,
    })
    return evaluation


@torch.no_grad()
def analysis_model_evaluation(
    dataset_train: SpiceDataset,
    dataset_test: SpiceDataset,
    spice_model: SpiceEstimator = None,
    benchmark_model: torch.nn.Module = None,
    gru_model: torch.nn.Module = None,
    verbose: bool = False,
    output_dir: Optional[str] = None,
    trial_filter: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    benchmark_group_model: bool = False,
    log_likelihood_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = categorical_log_likelihood,
    ):
    """Evaluate the models on the training and the test split in one table.

    Training split: trial likelihood, log likelihood per trial, NLL, AIC and BIC. Test split: the same without
    AIC and BIC.

    The models' outputs are scored by ``log_likelihood_fn(outputs (B, T, W, O), targets (B, T, W, F)) ->
    per-trial log likelihood (B, T, W)`` (NaN for masked trials). Default: softmax choice probabilities of the
    logits (discrete studies). Continuous studies pass their own likelihood (e.g. bruckner2025's
    ``update_log_likelihood``); their "Trial Lik." is then the geometric mean density per trial, and
    "LL/trial" the more readable number.
    ``n_parameters`` (± std) is the parameter count per (participant, experiment) group of the training
    split; ``n_parameters (total)`` is the parameter count of the joint model that enters AIC/BIC.

    SPICE is scored as one ensemble member: the member with the highest SPICE-EQ training likelihood
    (``best_member_on_train``) supplies both the SPICE-EQ and the SPICE-RNN row, on both splits. Across seeds,
    average these per-seed scores.

    Args:
        benchmark_group_model: Set True when the benchmark is a group model (one parameter set shared
            by all participants): its parameters are then counted once in the joint model instead of
            once per participant. SPICE's parameter sharing is read off the model (a SPICE group model,
            n_participants=1, counts its coefficients once).
        log_likelihood_fn: Per-trial log likelihood of the targets given the model outputs (see above).
        trial_filter: Optional function ``(ys: Tensor) -> BoolTensor (B, T)``
            that returns True for trials to **include** in the evaluation (applied to both splits).
            When None (default), all non-NaN trials are included.

    AIC/BIC treat the whole training split as one model (``joint_information_criteria``): the NLL is
    summed over all N trials of all participants, and K counts every participant's own parameters
    (per-participant parameters summed over participants, shared parameters once):
    AIC = 2 NLL + 2 K, BIC = 2 NLL + K log N. They are reported only for the interpretable models
    (Benchmark, SPICE-EQ).

    **Information criteria belong on training data only.** The ``k log n`` term
    exists to stand in for the generalization gap; held-out likelihood already
    *is* that gap, so scoring a test split with BIC charges for parsimony twice
    and systematically favours whichever model is sparsest. On dezfouli2019 this
    inverted a ranking: a 5.6-parameter model beat a 10.7-parameter one on
    held-out BIC while losing to it on both the in-sample criterion and raw
    held-out likelihood. Select on training BIC; report held-out NLL.

    When SPICE and the benchmark are evaluated, the benchmark's row also reports, per split, for how many
    participants SPICE-EQ reaches the higher trial likelihood (``SPICE-EQ better`` out of ``Participants``),
    a two-sided sign test on that count, and the median per-participant likelihood difference (SPICE-EQ minus
    the benchmark); see ``participant_win_counts``. To compare across seeds, average each participant's
    likelihood over seeds before counting, so that seed noise does not enter the count.
    """

    splits = {
        'train': _prepare_split(dataset_train, trial_filter),
        'test': _prepare_split(dataset_test, trial_filter),
    }

    # ------------------------------------------------------------
    # Compute model outputs + parameter counts
    # model name -> list of candidates (split name -> model outputs, ParameterCount)
    # ------------------------------------------------------------
    candidates = {}

    if benchmark_model is not None:
        print("Computing the outputs of the benchmark model...")
        benchmark_parameters = benchmark_model.count_parameters() if hasattr(benchmark_model, 'count_parameters') else len([p for p in benchmark_model.parameters()])
        outputs = {split_name: benchmark_model(split['xs'])[0].detach().cpu() for split_name, split in splits.items()}
        count = _shared_parameters if benchmark_group_model else _per_participant_parameters
        candidates['Benchmark'] = [(outputs, count(benchmark_parameters))]

    if gru_model is not None:
        print("Computing the outputs of the GRU model...")
        gru_model.eval()
        gru_parameters = sum(p.numel() for p in gru_model.parameters())
        outputs = {split_name: gru_model(split['xs'])[0].detach().cpu() for split_name, split in splits.items()}
        candidates['GRU'] = [(outputs, _shared_parameters(gru_parameters))]

    if spice_model is not None:
        candidates.update(_spice_candidates(spice_model, splits))

    # ------------------------------------------------------------
    # Evaluate each model; reduce SPICE's members to the best-on-train member
    # ------------------------------------------------------------
    evaluations = {
        name: [_evaluate_candidate(outputs, n_parameters, splits, log_likelihood_fn) for outputs, n_parameters in model_candidates]
        for name, model_candidates in candidates.items()
    }
    evaluations = best_member_on_train(evaluations, lambda evaluation: evaluation['train'][0]['Trial Lik.'])

    rows = {}
    trial_lik_per_participant = {split_name: {} for split_name in splits}
    for name, (evaluation,) in evaluations.items():
        n_parameters = evaluation['n_parameters']
        rows[name] = {
            'n_parameters': n_parameters.mean().item(),
            'n_parameters (std)': n_parameters.std().item() if n_parameters.numel() > 1 else 0.0,
            'n_parameters (total)': evaluation['n_parameters_total'],
        }
        for split_name, prefix in (('train', 'Train '), ('test', 'Test ')):
            scores = evaluation[split_name][0]
            rows[name].update({f'{prefix}{metric}': scores[metric] for metric in ('Trial Lik.', 'Trial Lik. (std)', 'LL/trial', 'NLL')})
            if split_name == 'train':
                for metric in ('AIC', 'BIC'):
                    rows[name][metric] = evaluation[metric] if name in INFORMATION_CRITERIA_MODELS else float('nan')
            trial_lik_per_participant[split_name][name] = evaluation[split_name][1]

    # ------------------------------------------------------------
    # Per-participant comparison against SPICE-EQ
    # ------------------------------------------------------------
    for split_name, prefix in (('train', 'Train '), ('test', 'Test ')):
        comparisons = participant_win_counts(trial_lik_per_participant[split_name], reference='SPICE-EQ', higher_is_better=True)
        if comparisons:
            for name in rows:
                rows[name].update(win_count_columns(comparisons.get(name), reference='SPICE-EQ', delta_label='lik', prefix=prefix))

    # ------------------------------------------------------------
    # Printing model performance table
    # ------------------------------------------------------------

    df = pd.DataFrame(rows).T.reindex(['Benchmark', 'GRU', 'SPICE-RNN', 'SPICE-EQ'])

    if verbose:
        print(format_table(df))

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, 'model_evaluation.csv'))

    return df
