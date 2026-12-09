"""
Predictive performance of single checkpoints of one study, printed as a table (nothing is saved).

Per checkpoint and model (Benchmark, GRU, SPICE-RNN, SPICE-EQ) the metrics of ``run_model_evaluation.py``:
  - discrete:   trial likelihood exp(-NLL / n_trials) over all trials, on the training and the test split
  - likelihood: continuous studies with their own likelihood (bruckner2025: the authors' update mixture;
                weber2024, foucault2026: the move/stay mixture): log likelihood per trial, both splits
  - AIC / BIC per trial and n_parameters on the training split, per (participant, experiment) group and averaged
    over groups, only for the interpretable models (Benchmark, SPICE-EQ).
With 'all', a model gets one row: mean ± SD across its checkpoints (seeds).

Data and models are loaded as in ``run_model_evaluation.py`` (the split the checkpoints were trained on; SPICE as
the ensemble member with the highest SPICE-EQ training likelihood, which supplies SPICE-EQ and SPICE-RNN).
kolff2025 is a group model: it is scored only where the ape acts next, and AIC/BIC are computed once on the pooled
training data; its benchmark is fit in closed form, so it has no checkpoint (use --benchmark all).

Per model kind, --spice / --gru / --benchmark take checkpoint file(s) or 'all' (every <kind>_<study>_*.pkl in
studies/<study>/params/); a kind that is not given is skipped.

Usage:
    python weinhardt2026/analysis/evaluation/run_study_evaluation.py --study eckstein2026 \
        --spice path/to/spice.pkl --gru path/to/gru.pkl --benchmark path/to/benchmark.pkl
    python weinhardt2026/analysis/evaluation/run_study_evaluation.py --study eckstein2026 --spice all --benchmark all
"""

import argparse
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import pandas as pd
import torch

from weinhardt2026.analysis.evaluation.model_evaluation import get_participant_experiment_groups
from weinhardt2026.utils.final_models import KINDS, final_checkpoints, load_gru
from weinhardt2026.utils.study_models import best_member
from weinhardt2026.utils.studies import (
    ALL_STUDIES, GROUP_STUDIES, STUDIES, load_spice, session_nll, load_study, n_benchmark_parameters, predict,
    study_log_likelihood,
)


# ── Study setup ─────────────────────────────────────────────────────
# A setup holds the data and, per kind, a loader: path -> [(model name, model, use_sindy, k_per_group or None)].
# k_per_group: (G, 2) (participant, experiment) pairs -> (G,) parameter counts; None = no AIC/BIC.

def constant_parameters(k):
    return lambda pairs: torch.full((pairs.shape[0],), float(k))


def registry_setup(study):
    spice_module, dataset_train, dataset_test = load_study(study)
    n_participants = len(dataset_train.xs[..., -1].unique())
    n_actions = dataset_train.n_actions
    config = STUDIES[study]

    def load_benchmark(path):
        benchmark = config['benchmark'](path, n_participants, n_actions)
        return [('Benchmark', benchmark, None, constant_parameters(n_benchmark_parameters(benchmark, n_participants)))]

    def load_gru_model(path):
        return [('GRU', config['gru'](path, n_participants, n_actions), None, None)]

    def load_spice_model(path):
        member = best_member(study, load_spice(path, spice_module, dataset_train), dataset_train)
        counts = member.count_parameters().cpu()
        # a model with one experiment slot (weber2024: conditions are module inputs) shares it across experiments
        shared_experiment = counts.shape[1] == 1
        k_spice = lambda pairs: counts[pairs[:, 0], 0 if shared_experiment else pairs[:, 1]].float()
        return [('SPICE-RNN', member, False, None), ('SPICE-EQ', member, True, k_spice)]

    return dict(
        train=dataset_train, test=dataset_test, kind=score_kind(study, dataset_train), pooled=False,
        loaders=dict(benchmark=load_benchmark, gru=load_gru_model, spice=load_spice_model),
    )


def group_study_setup(study):
    """kolff2025: evaluation data with NaN targets where the ape does not act next; closed-form benchmark."""
    from weinhardt2026.studies.kolff2025.simulation_kolff2025 import load_spice as load_group_spice
    from weinhardt2026.studies.kolff2025.benchmarking_kolff2025 import (
        LogisticRegressionModel, ModelInputGRU, evaluation_dataset, get_dataset,
    )
    raw_train, raw_test, _ = get_dataset(test_fold=0)
    dataset_train = evaluation_dataset(raw_train)

    def load_benchmark(path):
        if path is not None:
            raise ValueError(f'{study}: the benchmark is fit in closed form, there are no checkpoints')
        benchmark = LogisticRegressionModel().fit(raw_train)
        return [('Benchmark', benchmark, None, constant_parameters(benchmark.count_parameters()))]

    def load_spice_model(path):
        member = best_member(study, load_group_spice(path), dataset_train)
        k_spice = member.count_parameters().cpu()[0, 0].item()
        return [('SPICE-RNN', member, False, None), ('SPICE-EQ', member, True, constant_parameters(k_spice))]

    return dict(
        train=dataset_train, test=evaluation_dataset(raw_test), kind='discrete', pooled=True,
        loaders=dict(benchmark=load_benchmark, gru=lambda path: [('GRU', load_gru(path, ModelInputGRU), None, None)],
                     spice=load_spice_model),
    )


def study_setup(study):
    return group_study_setup(study) if study in GROUP_STUDIES else registry_setup(study)


def checkpoints(study, kind):
    """All checkpoints of a kind in studies/<study>/params/; [None] for kolff2025's closed-form benchmark."""
    if study in GROUP_STUDIES and kind == 'benchmark':
        return [None]
    return final_checkpoints(study, kind)


# ── Scores of one checkpoint (as in run_model_evaluation.py) ────────

def group_sums(values, dataset):
    """Per-session values summed per (participant, experiment) group."""
    pairs, group_index = get_participant_experiment_groups(dataset)
    return torch.zeros(pairs.shape[0], dtype=torch.float64).scatter_add_(0, group_index, values.double().cpu())


def score_kind(study, dataset):
    """'discrete' or 'likelihood' (scored by the study's own likelihood: the continuous studies and weber2024's frames)."""
    return 'likelihood' if dataset.continuous_action or study_log_likelihood(study) is not None else 'discrete'


def prediction_score(outputs, dataset, study, kind):
    """Trial likelihood exp(-NLL / n_trials) (discrete) or log likelihood per trial (likelihood)."""
    nll, n_trials = session_nll(outputs, dataset, study)
    loglik = -nll.sum().item() / n_trials.sum().item()
    return loglik if kind == 'likelihood' else math.exp(loglik)


def information_criteria(outputs, dataset, study, kind, pooled, k_per_group):
    """AIC / BIC per trial and parameter count of the training split, averaged over (participant, experiment)
    groups (pooled: one group, the parameters are shared by all participants)."""
    pairs, _ = get_participant_experiment_groups(dataset)
    k = k_per_group(pairs).double().cpu()
    loss, n_trials = session_nll(outputs, dataset, study)
    loss, n_trials = group_sums(loss, dataset), group_sums(n_trials, dataset)
    keep = n_trials > 0
    loss, n_trials, k = loss[keep], n_trials[keep], k[keep]
    if pooled:
        loss, n_trials, k = loss.sum(0, keepdim=True), n_trials.sum(0, keepdim=True), k[:1]
    two_nll = 2 * loss
    return dict(aic=((two_nll + 2 * k) / n_trials).mean().item(),
                bic=((two_nll + k * torch.log(n_trials)) / n_trials).mean().item(),
                n_parameters=k.mean().item())


def evaluate(setup, study, model, use_sindy, k_per_group):
    kind = setup['kind']
    scores = {split: prediction_score(predict(model, setup[split], use_sindy), setup[split], study, kind)
              for split in ('train', 'test')}
    if k_per_group is not None:
        scores.update(information_criteria(predict(model, setup['train'], use_sindy), setup['train'], study,
                                           kind, setup['pooled'], k_per_group))
    return scores


# ── Table ───────────────────────────────────────────────────────────

METRICS = ('train', 'test', 'aic', 'bic', 'n_parameters')


def format_value(values):
    """One value as is; several (checkpoints) as mean ± SD."""
    values = [value for value in values if value is not None]
    if not values:
        return ''
    if len(values) == 1:
        return f'{values[0]:.4g}'
    return f'{pd.Series(values).mean():.4g} ± {pd.Series(values).std():.2g}'


def table_row(name, checkpoint, scores, kind):
    """scores: one dict of metrics per checkpoint."""
    metric = {'likelihood': 'LL / trial', 'discrete': 'trial lik.'}[kind]
    columns = (f'train {metric}', f'test {metric}', 'AIC / trial', 'BIC / trial', 'n_parameters')
    row = {'model': name, 'checkpoint': checkpoint}
    row.update({column: format_value([score.get(key) for score in scores]) for column, key in zip(columns, METRICS)})
    return row


# ── Main ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', required=True, choices=ALL_STUDIES)
    for kind in KINDS:
        parser.add_argument(f'--{kind}', nargs='+', default=None, metavar='PATH',
                            help=f"{kind} checkpoint file(s), or 'all' for every {kind}_<study>_*.pkl in "
                                 f"studies/<study>/params/ (one row: mean ± SD across them); not given = skipped")
    args = parser.parse_args()
    if all(getattr(args, kind) is None for kind in KINDS):
        parser.error(f'give at least one of {", ".join("--" + kind for kind in KINDS)}')

    setup = study_setup(args.study)
    rows = []
    for kind in KINDS:
        paths = getattr(args, kind)
        if paths is None:
            continue
        aggregate = paths == ['all']
        scores = {}   # model name -> [(checkpoint name, metrics)]
        for path in (checkpoints(args.study, kind) if aggregate else paths):
            checkpoint = os.path.basename(path) if path is not None else 'closed-form fit'
            print(f'{kind}: {checkpoint}', flush=True)
            for name, model, use_sindy, k_per_group in setup['loaders'][kind](path):
                scores.setdefault(name, []).append((checkpoint, evaluate(setup, args.study, model, use_sindy, k_per_group)))
            del model
            torch.cuda.empty_cache()
        for name, checkpoint_scores in scores.items():
            if aggregate:
                label = f'all ({len(checkpoint_scores)})' if len(checkpoint_scores) > 1 else checkpoint_scores[0][0]
                rows.append(table_row(name, label, [score for _, score in checkpoint_scores], setup['kind']))
            else:
                rows += [table_row(name, checkpoint, [score], setup['kind']) for checkpoint, score in checkpoint_scores]

    print(f'\n{args.study}' + (' (AIC/BIC on the pooled training data)' if setup['pooled'] else '')
          + ': rows of several checkpoints show mean ± SD across them')
    print(pd.DataFrame(rows).to_string(index=False))
