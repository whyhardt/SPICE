"""Model confusion matrix of SPICE, the benchmark and the GRU, from the fits of fit_confusion_matrix.py.

Every fitted model is scored on the simulated dataset it was fitted to, as on the real data (utils/scoring.py):
    loglik  held-out log-likelihood per trial, per participant
    aic,    on the training blocks, per participant with the participant's own parameter count (group models: the pooled
    bic     data); only for the interpretable models, the benchmark and SPICE-EQ

Per study, generator, criterion and unit (participant, or the pooled data), the competing model with the best score (mean
over its seeds) wins: by held-out likelihood SPICE-EQ, the benchmark and the GRU (and again with SPICE-RNN in place of
SPICE-EQ), by AIC/BIC SPICE-EQ and the benchmark (COMPARISONS). The confusion matrix is P(fitted model wins | simulating
model), the inversion matrix P(simulating model | fitted model wins) (equal priors: every generator simulates the same
participants). The seed spread takes the k-th seed of every competing model.

Written to weinhardt2026/results/model_identification/:
    confusion_scores.csv   per (study, generator, model, seed, criterion, unit): n_trials, score
    confusion_matrix.csv   per (study, criterion, comparison, generator, fitted model): P(fitted model wins) (over
                           units; mean and SD over seed tuples), P(generator | fitted model wins)
    confusion_matrix_<criterion>.csv                  the confusion matrices
    figure_confusion_matrix_<criterion>[_clean]       one matrix per study and comparison (rows: simulating model,
                                                      columns: fitted models)

Usage (from the repository root):
    python weinhardt2026/analysis/validation/model_identification/run_model_identification.py
    python weinhardt2026/analysis/validation/model_identification/run_model_identification.py --cached   # from confusion_scores.csv
"""

import argparse
import os
import sys
from functools import partial
from glob import glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset
from spice.utils.plotting import rate_cmap, save_figure, text_color
from weinhardt2026.analysis.validation.model_identification.fit_confusion_matrix import RUNS_DIR
from weinhardt2026.analysis.validation.model_identification.generate_datasets import DATA_DIR, dataset_path
from weinhardt2026.utils.models import KINDS, Fit, checkpoint_seed, load_fits
from weinhardt2026.utils.scoring import information_criteria, session_scores
from weinhardt2026.utils.studies import STUDIES, analysis_settings, load_study, run_studies

OUTPUT_DIR = os.path.join(ROOT, 'weinhardt2026', 'results', 'model_identification')


# ── Scores ──────────────────────────────────────────────────────────

def score_fit(study: str, fit: Fit, dataset_train: SpiceDataset, dataset_test: SpiceDataset) -> pd.DataFrame:
    """Score one fit per participant: held-out log likelihood per trial and, for models with a parameter count, AIC and
    BIC of the training data (one value on the pooled data for a group model).

    Args:
        study (str): Name of the study.
        fit (Fit): Fitted model.
        dataset_train (SpiceDataset, xs: (B_train, T, W, F)): Training data.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F)): Held-out data.

    Returns:
        scores (pd.DataFrame, one row per criterion and unit): Columns unit, criterion, n_trials and score.
    """
    sessions = session_scores(study, fit.predict(dataset_test), dataset_test)
    heldout = sessions.groupby('participant')[['nll', 'n_trials']].sum()
    heldout = heldout[heldout['n_trials'] > 0]
    tables = [pd.DataFrame(dict(criterion='loglik', n_trials=heldout['n_trials'], score=-heldout['nll'] / heldout['n_trials']))]
    if fit.n_parameters is not None:
        sessions = session_scores(study, fit.predict(dataset_train), dataset_train)
        criteria = information_criteria(study, sessions, fit.n_parameters, by=('participant',))
        tables += [pd.DataFrame(dict(criterion=name, n_trials=criteria['n_trials'], score=criteria[name])) for name in ('aic', 'bic')]
    pooled = [STUDIES[study].group_model and name != 'loglik' for name in ('loglik', 'aic', 'bic')]
    for table, is_pooled in zip(tables, pooled):
        table.insert(0, 'unit', ['all' if is_pooled else f'participant {participant}' for participant in table.index])
    return pd.concat(tables, ignore_index=True)


def score_study(study: str, data_dir: str, runs_dir: str) -> pd.DataFrame:
    """Score every finished fit of a study; a fit is finished when its json file exists.

    Args:
        study (str): Name of the study.
        data_dir (str): Folder of the simulated data.
        runs_dir (str): Folder of the fits.

    Returns:
        scores (pd.DataFrame, one row per generator, model, seed, criterion and unit): Rows of ``score_fit``.

    Raises:
        FileNotFoundError: If there are no finished fits.
    """
    analysis_settings(study, 'SIMULATED_DATA')      # studies without it are skipped
    frames = []
    for generator in KINDS:
        path_data = dataset_path(data_dir, study, generator)
        # a fit is finished when its .json exists
        finished = {}
        for kind in KINDS:
            checkpoints = []
            for path in glob(os.path.join(runs_dir, study, f'{kind}_{study}_sim{generator}_rs*.json')):
                checkpoints.append(path.removesuffix('.json') + '.pkl')
            finished[kind] = sorted(checkpoints, key=checkpoint_seed)
        if not any(finished.values()):
            continue
        dataset_train, dataset_test = load_study(study, path_data)
        for kind, paths in finished.items():
            for path in paths:
                for fit in load_fits(study, kind, path, dataset_train, path_data):
                    frames.append(score_fit(study, fit, dataset_train, dataset_test).assign(
                        study=study, generator=generator, model=fit.name, seed=fit.seed))
                torch.cuda.empty_cache()
    if not frames:
        raise FileNotFoundError(f'no finished fits in {os.path.join(runs_dir, study)}: run fit_confusion_matrix.py first')
    return pd.concat(frames)[['study', 'generator', 'model', 'seed', 'criterion', 'unit', 'n_trials', 'score']]


# ── Confusion matrix ────────────────────────────────────────────────

# the fitted models competing per criterion: held-out likelihood for every model (SPICE as SPICE-EQ or SPICE-RNN),
# AIC/BIC only for the interpretable ones
COMPARISONS = {
    'loglik': {'SPICE-EQ, Benchmark, GRU': ('SPICE-EQ', 'Benchmark', 'GRU'),
               'SPICE-RNN, Benchmark, GRU': ('SPICE-RNN', 'Benchmark', 'GRU')},
    'aic': {'SPICE-EQ, Benchmark': ('SPICE-EQ', 'Benchmark')},
    'bic': {'SPICE-EQ, Benchmark': ('SPICE-EQ', 'Benchmark')},
}
HIGHER_IS_BETTER = {'loglik': True, 'aic': False, 'bic': False}
GENERATOR_LABELS = {'spice': 'SPICE-EQ', 'benchmark': 'Benchmark', 'gru': 'GRU'}
CRITERION_LABELS = {'loglik': 'held-out log-likelihood per trial', 'aic': 'AIC', 'bic': 'BIC'}


def winners(table: pd.DataFrame, criterion: str) -> pd.Series:
    """Best model per unit; units without a score of every model are left out.

    Args:
        table (pd.DataFrame, (n_units, n_models)): Scores.
        criterion (str): 'loglik', 'aic' or 'bic'.

    Returns:
        winners (pd.Series, (n_units,)): Name of the best model.
    """
    table = table.dropna()
    return table.idxmax(axis=1) if HIGHER_IS_BETTER[criterion] else table.idxmin(axis=1)


def confusion_matrix(scores: pd.DataFrame) -> pd.DataFrame:
    """How often each fitted model wins, given the model that simulated the data.

    Args:
        scores (pd.DataFrame, one row per study, generator, model, seed, criterion and unit): Tables of ``score_study``.

    Returns:
        matrix (pd.DataFrame, one row per study, criterion, comparison, generator and fitted model): P(fitted model wins
            | generator) over units with scores averaged over seeds, its mean and SD over seed tuples (the k-th seed of
            every model; the single fit of a closed-form benchmark with every k), and P(generator | fitted model wins)
            for equal priors.
    """
    rows = []
    for (study, criterion, generator), group in scores.groupby(['study', 'criterion', 'generator'], sort=False):
        for comparison, models in COMPARISONS[criterion].items():
            fits = group[group['model'].isin(models)]
            if set(fits['model']) != set(models):
                continue
            mean = fits.groupby(['unit', 'model'])['score'].mean().unstack()[list(models)]
            won = winners(mean, criterion)
            seeds = {model: sorted(fits.loc[fits['model'] == model, 'seed'].unique()) for model in models}
            n_tuples = max(len(s) for s in seeds.values())
            shares = []
            for k in range(n_tuples):
                tuple_table = pd.concat({model: fits[(fits['model'] == model) & (fits['seed'] == seeds[model][min(k, len(seeds[model]) - 1)])]
                                         .set_index('unit')['score'] for model in models}, axis=1)
                won_k = winners(tuple_table, criterion)
                shares.append({model: (won_k == model).mean() for model in models})
            for model in models:
                share = [entry[model] for entry in shares]
                rows.append(dict(study=study, criterion=criterion, comparison=comparison, generator=generator, fitted=model,
                                 n_units=len(won), n_seed_tuples=n_tuples, p_wins=(won == model).mean(),
                                 p_wins_seeds=np.mean(share), p_wins_seeds_sd=np.std(share)))
    matrix = pd.DataFrame(rows)
    counts = matrix['p_wins'] * matrix['n_units']
    matrix['p_generator_given_wins'] = counts / counts.groupby([matrix[key] for key in ('study', 'criterion', 'comparison', 'fitted')]).transform('sum')
    return matrix


def confusion_tables(matrix: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Arrange the confusion matrix for printing and plotting.

    Args:
        matrix (pd.DataFrame, as returned by ``confusion_matrix``): Confusion matrix.

    Returns:
        tables (dict[str, pd.DataFrame], {criterion: table}): Rows (study, simulating model), columns (comparison,
            fitted model, 'p' or 'sd'): P(fitted model wins) and its SD over seed tuples.
    """
    tables = {}
    for criterion, rows in matrix.groupby('criterion', sort=False):
        rows = rows.assign(simulated=rows['generator'].map(GENERATOR_LABELS))
        p = rows.pivot_table(index=['study', 'simulated'], columns=['comparison', 'fitted'], values='p_wins', sort=False)
        sd = rows.pivot_table(index=['study', 'simulated'], columns=['comparison', 'fitted'], values='p_wins_seeds_sd', sort=False)
        table = pd.concat({'p': p, 'sd': sd}, axis=1).reorder_levels([1, 2, 0], axis=1)
        table.columns.names = ['comparison', 'fitted', 'value']
        tables[criterion] = table.sort_index(axis=1, level=[0], sort_remaining=False)
    return tables


def print_tables(tables: dict[str, pd.DataFrame]) -> None:
    """Print the confusion tables.

    Args:
        tables (dict[str, pd.DataFrame]): Result of ``confusion_tables``.
    """
    for criterion, table in tables.items():
        cells = table.xs('p', axis=1, level='value').map('{:.2f}'.format) + ' ± ' \
            + table.xs('sd', axis=1, level='value').map('{:.2f}'.format)
        print(f'\n{CRITERION_LABELS[criterion]}: P(fitted model wins | simulating model), per participant '
              f'(group models, AIC/BIC: pooled data); ± SD over seed tuples')
        print(cells.to_string())


COMPARISON_MODELS = COMPARISONS['loglik'] | COMPARISONS['aic'] | COMPARISONS['bic']
CMAP = rate_cmap()
INK_MUTED = '#6b6b6b'


def plot_confusion(table: pd.DataFrame, criterion: str, path: str, clean: bool = False) -> None:
    """Draw one matrix per study and comparison: rows simulating model, columns fitted model (3 x 3 for the held-out
    likelihood, 3 x 2 for AIC/BIC); the diagonal is the correct identification.

    Args:
        table (pd.DataFrame, rows (study, simulating model)): Table of one criterion of ``confusion_tables``.
        criterion (str): 'loglik', 'aic' or 'bic'.
        path (str): Path of the figure without extension.
        clean (bool): Also save it without values, titles and labels (<path>_clean).
    """
    studies = list(dict.fromkeys(table.index.get_level_values('study')))
    comparisons = list(dict.fromkeys(table.columns.get_level_values('comparison')))
    for annotated in ((True, False) if clean else (True,)):
        fig, axes = plt.subplots(len(comparisons), len(studies), figsize=(2.3 * len(studies) + 1.0, 2.5 * len(comparisons) + 0.9),
                                 squeeze=False)

        for row, comparison in enumerate(comparisons):
            for col, study in enumerate(studies):
                ax = axes[row, col]
                cells = table.loc[study, comparison]
                simulated = [label for label in GENERATOR_LABELS.values() if label in cells.index]
                fitted = list(COMPARISON_MODELS[comparison])
                # simulating models x fitted models
                cells = cells.loc[simulated]
                p = cells.xs('p', axis=1, level='value')[fitted].to_numpy()
                sd = cells.xs('sd', axis=1, level='value')[fitted].to_numpy()
                image = ax.imshow(p, cmap=CMAP, vmin=0, vmax=1)
                for i in range(len(simulated) if annotated else 0):
                    for j in range(len(fitted)):
                        ax.text(j, i, f'{p[i, j]:.2f}\n±{sd[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                                color=text_color(CMAP, p[i, j]), linespacing=1.15)
                ax.set_xticks(range(len(fitted)), [label.replace('Benchmark', 'Bench.') for label in fitted], fontsize=7.5)
                ax.set_yticks(range(len(simulated)), [label.replace('Benchmark', 'Bench.') for label in simulated], fontsize=7.5)
                ax.tick_params(which='both', length=0)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_xticks(np.arange(len(fitted) - 1) + 0.5, minor=True)
                ax.set_yticks(np.arange(len(simulated) - 1) + 0.5, minor=True)
                ax.grid(which='minor', color='white', linewidth=2)
                if col > 0:
                    ax.set_yticklabels([])
                if not annotated:
                    continue
                if row == 0:
                    ax.set_title(STUDIES[study].label, fontsize=8.5)
                if col == 0:
                    ax.set_ylabel(f'{comparison}\nsimulated by', fontsize=8)
                if row == len(comparisons) - 1:
                    ax.set_xlabel('fitted model', fontsize=8, color=INK_MUTED)

        colorbar = fig.colorbar(image, ax=axes, fraction=0.02, pad=0.015)
        colorbar.ax.tick_params(labelsize=7, length=2)
        colorbar.outline.set_visible(False)
        if annotated:
            colorbar.set_label('P(fitted model wins)', fontsize=8)
            fig.suptitle(f'Model recovery by {CRITERION_LABELS[criterion]}: share of participants'
                         + (' (group models: pooled data, one decision per seed pair)' if criterion != 'loglik' else '')
                         + '; ± SD over seed tuples', fontsize=9, y=0.995)
        save_figure(fig, path if annotated else f'{path}_clean')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    parser.add_argument('--data_dir', default=DATA_DIR)
    parser.add_argument('--runs_dir', default=RUNS_DIR)
    parser.add_argument('--out_dir', default=OUTPUT_DIR)
    parser.add_argument('--cached', action='store_true', help='re-aggregate confusion_scores.csv instead of scoring')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    path_scores = os.path.join(args.out_dir, 'confusion_scores.csv')
    if args.cached:
        scores = pd.read_csv(path_scores)
        scores = scores[scores['study'].isin(args.studies or STUDIES)]
    else:
        new = run_studies(partial(score_study, data_dir=args.data_dir, runs_dir=args.runs_dir), args.studies)
        scores = pd.concat(new.values(), ignore_index=True)
        if os.path.exists(path_scores):     # keep the scores of the other studies
            existing = pd.read_csv(path_scores)
            scores = pd.concat([existing[~existing['study'].isin(new)], scores], ignore_index=True)
        scores.to_csv(path_scores, index=False)

    matrix = confusion_matrix(scores)
    matrix.to_csv(os.path.join(args.out_dir, 'confusion_matrix.csv'), index=False)
    tables = confusion_tables(matrix)
    for criterion, table in tables.items():
        table.to_csv(os.path.join(args.out_dir, f'confusion_matrix_{criterion}.csv'))
        plot_confusion(table, criterion, os.path.join(args.out_dir, f'figure_confusion_matrix_{criterion}'), clean=True)
    print_tables(tables)
