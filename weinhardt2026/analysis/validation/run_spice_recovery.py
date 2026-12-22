"""
SPICE -> SPICE parameter recovery: which terms of a known SPICE model are found again by refitting SPICE to its data.

Uses the fits of the model identification (analysis/validation/model_identification/):
    ground truth   the SPICE generator that simulated the dataset: the ensemble member of data/generators.csv
    recovered      the refits to that dataset (runs/<study>/spice_<study>_simspice_rs*.pkl, 10 seeds). Within a seed a
                   participant carries a term if the majority of the ensemble members do; across seeds if >= 6 seeds do.
Presence comes from the models' presence masks, without a coefficient cutoff (as in studies/synthetic/parameter_recovery.py).

Terms are signed: `term (+)` and `term (-)` are different terms, so a match needs the same sign.
    precision  share of the recovered participant x term cells that the generator has
    recall     share of the generator's participant x term cells that are recovered
Effect size of a term = |coefficient| x RMS of the term's library value along the model's own SPICE-EQ trajectories on the
simulated training data (valid trials, updated items only). Prevalence = share of participants carrying the term.
Precision is binned by the recovered model's effect size and prevalence (what a term of the fitted model is worth, the
only side a user sees), recall by the generator's. Effect-size bins are percentiles within a study; prevalence bins are fixed. Studies with one group model have no prevalence x effect analysis.

Per study, in weinhardt2026/studies/<study>/results/parameter_recovery/, and across studies, in
weinhardt2026/results/parameter_recovery/spice_recovery/ (figures also as _clean):
    recovery_overall.csv                  precision, recall per study
    recovery_by_effect_size.csv           figure_recovery_by_effect_size             10 percentile bins (y), studies (x)
    recovery_by_prevalence.csv            figure_recovery_by_prevalence              10% bins (x), studies (y)
    recovery_by_prevalence_effect.csv     figure_recovery_by_prevalence_effect       20% bins (x) x effect quintiles (y)
    prevalence_effect_regression.csv      odds ratios per SD of effect percentile and prevalence, SEs clustered by term
    prevalence_effect_correlation.csv     Spearman correlation of prevalence and effect size over terms
Across studies only (each study weighs equally; a study counts in a cell with >= 3 terms, a cell needs >= 3 studies):
    recovery_by_prevalence_effect_across_studies.csv
    figure_prevalence_effect_across_studies       colour: mean; text: mean +- SD; dots: individual studies
    figure_prevalence_effect_mean_sd              mean (first row) and SD (second row)
The models' coefficients and effect sizes are cached in the study folder (models.pkl).

Usage:
    python weinhardt2026/analysis/validation/run_spice_recovery.py
    python weinhardt2026/analysis/validation/run_spice_recovery.py dezfouli2019 --recompute
"""

import argparse
import os
import pickle
import sys
import warnings
from functools import partial
from glob import glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

from spice import SpiceDataset, SpiceEstimator
from spice.utils.analysis.equations import get_module_matrices
from spice.utils.plotting import EMPTY_COLOR, rate_cmap, save_figure, text_color
from weinhardt2026.analysis.validation.model_identification.fit_confusion_matrix import RUNS_DIR
from weinhardt2026.analysis.validation.model_identification.generate_datasets import DATA_DIR, dataset_path
from weinhardt2026.utils.library_values import term_library_rms
from weinhardt2026.utils.models import checkpoint_seed, load_model
from weinhardt2026.utils.scoring import score_kind
from weinhardt2026.utils.studies import STUDIES, load_study, results_path, run_studies

VOTES = 6
N_EFFECT_BINS = 10
N_PREVALENCE_BINS = 10
N_GRID_BINS = 5
MIN_TERMS_PER_CELL = 3
MIN_STUDIES_PER_CELL = 3
OUTPUT_ACROSS = os.path.join(ROOT, 'weinhardt2026', 'results', 'parameter_recovery', 'spice_recovery')
METRICS = ('precision', 'recall')
TITLES = {'precision': 'Precision', 'recall': 'Recall'}
GRID_EFFECT_LABELS = ['Q1\nsmallest', 'Q2', 'Q3', 'Q4', 'Q5\nlargest']


def ordered_studies() -> list[str]:
    """Studies in the order of the model evaluation figure: first the discrete ones, then the continuous ones.

    Returns:
        studies (list[str], n_studies entries): Names of the studies.
    """
    return sorted(STUDIES, key=lambda study: score_kind(study) != 'discrete')


def percent_labels(n_bins: int) -> list[str]:
    """Labels of equally wide bins of percentages.

    Args:
        n_bins (int): Number of bins.

    Returns:
        labels (list[str], n_bins entries): '<low>–<high>%'.
    """
    return [f'{round(100 * i / n_bins)}–{round(100 * (i + 1) / n_bins)}%' for i in range(n_bins)]


# ── Models ──────────────────────────────────────────────────────────

def term_effect_sizes(estimator: SpiceEstimator, dataset: SpiceDataset) -> dict[str, np.ndarray]:
    """Effect size of every term: |coefficient| x RMS of the term's library value (``term_library_rms``).

    Args:
        estimator (SpiceEstimator): Fitted estimator.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.

    Returns:
        effects (dict[str, np.ndarray], float, (E, P, n_terms) per module): Effect sizes; 0 for absent terms.
    """
    rms = term_library_rms(estimator.model, dataset.xs)
    effects = {}
    for module, coefficients in estimator.get_sindy_coefficients(aggregate=False).items():  # (E, P, X, terms), masked
        coefficients = coefficients[:, :, 0].cpu().numpy()
        effects[module] = np.abs(coefficients) * rms[module] if module in rms else np.zeros(coefficients.shape)
    return effects


def member_matrices(estimator: SpiceEstimator, member: int) -> dict[str, dict]:
    """Equations of one ensemble member, in the format of ``get_module_matrices``.

    Args:
        estimator (SpiceEstimator): Fitted estimator.
        member (int): Index of the member.

    Returns:
        matrices (dict[str, dict], (P, n_terms) per module): 'values', 'presence' and 'terms' of every module.
    """
    coefficients = estimator.get_sindy_coefficients(aggregate=False)
    terms = estimator.get_candidate_terms()
    return {module: dict(values=coefficients[module][member, :, 0].detach().cpu().numpy(),
                         presence=estimator.model.sindy_coefficients_presence[module][member, :, 0].float().cpu().numpy(),
                         terms=list(terms[module]))
            for module in estimator.get_modules()}


def ensemble_effects(effects: np.ndarray, matrices_presence: np.ndarray) -> np.ndarray:
    """Mean effect size over the ensemble members that hold the term.

    Args:
        effects (np.ndarray, float, (E, P, n_terms)): Effect sizes.
        matrices_presence (np.ndarray, 0/1, (E, P, n_terms)): Presence of the terms.

    Returns:
        effects (np.ndarray, float, (P, n_terms)): Mean effect size; 0 if no member holds the term.
    """
    carrying = matrices_presence.astype(float)
    return (effects * carrying).sum(axis=0) / np.maximum(carrying.sum(axis=0), 1)


def load_models(study: str, recompute: bool = False) -> dict:
    """The model that simulated the data and its refits: equations and effect sizes. Saved in models.pkl and read from
    there the next time.

    Args:
        study (str): Name of the study.
        recompute (bool): Compute again.

    Returns:
        models (dict, (P, n_terms) per module): 'truth' and its effect sizes, 'refits' and 'refit_effects' (one entry
            per seed).

    Raises:
        FileNotFoundError: If the simulated data or the refits are missing.
    """
    output_dir = results_path(study, 'parameter_recovery')
    os.makedirs(output_dir, exist_ok=True)
    cache = os.path.join(output_dir, 'models.pkl')
    if os.path.exists(cache) and not recompute:
        with open(cache, 'rb') as file:
            return pickle.load(file)

    path_data = dataset_path(DATA_DIR, study, 'spice')
    refit_paths = sorted((path.replace('.json', '.pkl') for path in glob(os.path.join(RUNS_DIR, study, f'spice_{study}_simspice_rs*.json'))),
                         key=checkpoint_seed)
    if not (os.path.exists(path_data) and refit_paths):
        raise FileNotFoundError('no simulated dataset or no refits: run model_identification/ first')
    generators = pd.read_csv(os.path.join(DATA_DIR, 'generators.csv'))
    generator = generators[(generators['study'] == study) & (generators['generator'] == 'spice')].iloc[0]
    train, _ = load_study(study, path_data)

    estimator = load_model(study, 'spice', os.path.join(ROOT, generator['checkpoint']), train)
    member = int(generator['member'])
    truth = member_matrices(estimator, member)
    truth_effects = {module: values[member] for module, values in term_effect_sizes(estimator, train).items()}

    refits, refit_effects = [], []
    for path in refit_paths:
        estimator = load_model(study, 'spice', path, train)
        effects = term_effect_sizes(estimator, train)
        presence = {module: estimator.model.sindy_coefficients_presence[module][:, :, 0].cpu().numpy() > 0 for module in effects}
        refits.append(get_module_matrices(estimator))
        refit_effects.append({module: ensemble_effects(effects[module], presence[module]) for module in effects})
        del estimator
        torch.cuda.empty_cache()
    models = dict(truth=truth, truth_effects=truth_effects, refits=refits, refit_effects=refit_effects)
    with open(cache, 'wb') as file:
        pickle.dump(models, file)
    return models


# ── Term cells ──────────────────────────────────────────────────────

def signed_presence(matrices: dict, sign: int) -> np.ndarray:
    """Which participants have a term with this sign?

    Args:
        matrices (dict, (P, n_terms) entries): Equations of one module.
        sign (int): +1 or -1.

    Returns:
        present (np.ndarray, bool, (P, n_terms)): Presence with this sign.
    """
    return (matrices['presence'] > 0) & (np.sign(matrices['values']) == sign)


def term_cells(study: str, models: dict) -> pd.DataFrame:
    """Compare true and recovered terms: one row per participant and signed term that the generator has or at least
    VOTES seeds recover.

    Args:
        study (str): Name of the study.
        models (dict): Result of ``load_models``.

    Returns:
        cells (pd.DataFrame, one row per participant and signed term): 'true' and 'found' (bool), coefficients, effect
            sizes and prevalence (share of participants with the term) of both sides.
    """
    rows = []
    for module, truth in models['truth'].items():
        for sign, label in ((1, '+'), (-1, '-')):
            true = signed_presence(truth, sign)
            present = np.stack([signed_presence(refit[module], sign) for refit in models['refits']])  # (S, P, T)
            n_seeds = present.sum(axis=0)
            found = n_seeds >= VOTES
            effects = np.stack([refit[module] for refit in models['refit_effects']])
            effect_found = (effects * present).sum(axis=0) / np.maximum(n_seeds, 1)
            coefficients = np.stack([refit[module]['values'] for refit in models['refits']])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)  # all-NaN slices: no seed has the term with this sign
                coefficient_found = np.nan_to_num(np.nanmedian(np.where(present, coefficients, np.nan), axis=0))
            participants, terms = np.nonzero(true | found)
            rows.append(pd.DataFrame(dict(
                study=study, module=module, term=[f"{truth['terms'][t]} ({label})" for t in terms], participant=participants,
                true=true[participants, terms], found=found[participants, terms],
                coefficient_true=truth['values'][participants, terms] * true[participants, terms],
                coefficient_found=coefficient_found[participants, terms] * found[participants, terms],
                effect_true=models['truth_effects'][module][participants, terms], effect_found=effect_found[participants, terms],
                prevalence_true=true.mean(axis=0)[terms], prevalence_found=found.mean(axis=0)[terms],
            )))
    cells = pd.concat(rows, ignore_index=True)
    cells['term_id'] = cells['module'] + '|' + cells['term']
    return cells


def metric_cells(cells: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Cells a metric is computed on, with the bin variables and the outcome of that metric.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.
        metric (str): 'precision' (over the recovered terms) or 'recall' (over the true terms).

    Returns:
        selected (pd.DataFrame, rows of `cells`): With 'effect', 'prevalence' (of the metric's side) and 'hit' (0/1).
    """
    select, outcome, source = ('found', 'true', 'found') if metric == 'precision' else ('true', 'found', 'true')
    selected = cells[cells[select]].copy()
    selected['effect'] = selected[f'effect_{source}']
    selected['prevalence'] = selected[f'prevalence_{source}']
    selected['hit'] = selected[outcome].astype(float)
    return selected


def percentile_bin(values: pd.Series, n_bins: int) -> pd.Series:
    """Sort values into bins with equally many values.

    Args:
        values (pd.Series, (n,)): Values.
        n_bins (int): Number of bins.

    Returns:
        bins (pd.Series, int, (n,)): Bin of every value.
    """
    return np.floor(n_bins * (values.rank(method='first') - 1) / len(values)).astype(int)


def prevalence_bin(values: pd.Series, n_bins: int) -> pd.Series:
    """Sort shares into equally wide bins.

    Args:
        values (pd.Series, (n,)): Shares in [0, 1].
        n_bins (int): Number of bins.

    Returns:
        bins (pd.Series, int, (n,)): Bin of every value; 1 belongs to the last bin.
    """
    return np.minimum(np.floor(values * n_bins + 1e-9).astype(int), n_bins - 1)


# ── Tables ──────────────────────────────────────────────────────────

def overall_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Precision and recall per study.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``, one or several studies.

    Returns:
        table (pd.DataFrame, one row per study): Numbers of true and recovered terms, precision and recall.
    """
    rows = []
    for study, group in cells.groupby('study', sort=False):
        hits = (group['true'] & group['found']).sum()
        rows.append(dict(study=study, n_true=int(group['true'].sum()), n_found=int(group['found'].sum()),
                         precision=hits / max(group['found'].sum(), 1), recall=hits / max(group['true'].sum(), 1)))
    return pd.DataFrame(rows)


def binned_table(cells: pd.DataFrame, by: str) -> pd.DataFrame:
    """Precision and recall per study and bin.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.
        by (str): Variable of the bins: 'effect' (percentiles within the study) or 'prevalence'.

    Returns:
        table (pd.DataFrame, one row per metric, study and bin): Value, numbers of cells and terms, range of the effect
            sizes.
    """
    tables = []
    for metric in METRICS:
        selected = metric_cells(cells, metric)
        if by == 'effect':
            selected['bin'] = selected.groupby('study')['effect'].transform(lambda values: percentile_bin(values, N_EFFECT_BINS))
        else:
            selected['bin'] = prevalence_bin(selected['prevalence'], N_PREVALENCE_BINS)
        table = selected.groupby(['study', 'bin'], sort=False).agg(
            value=('hit', 'mean'), n_cells=('hit', 'size'), n_terms=('term_id', 'nunique'),
            effect_min=('effect', 'min'), effect_median=('effect', 'median'), effect_max=('effect', 'max')).reset_index()
        tables.append(table.assign(metric=metric))
    return pd.concat(tables, ignore_index=True)


def grid_cells(cells: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Cells of a metric with their bins of effect size (within the study) and prevalence.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.
        metric (str): 'precision' or 'recall'.

    Returns:
        selected (pd.DataFrame, rows of `cells`): With 'effect_percentile', 'effect_bin' and 'prevalence_bin'.
    """
    selected = metric_cells(cells, metric)
    selected['effect_percentile'] = selected.groupby('study')['effect'].rank(method='first', pct=True)
    selected['effect_bin'] = selected.groupby('study')['effect'].transform(lambda values: percentile_bin(values, N_GRID_BINS))
    selected['prevalence_bin'] = prevalence_bin(selected['prevalence'], N_GRID_BINS)
    return selected


def grid_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Precision and recall per study, bin of prevalence and quintile of effect size.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.

    Returns:
        grid (pd.DataFrame, one row per metric, study, prevalence bin and effect bin): Value and numbers of cells and
            terms.
    """
    tables = [grid_cells(cells, metric).groupby(['study', 'prevalence_bin', 'effect_bin'], sort=False).agg(
        value=('hit', 'mean'), n_cells=('hit', 'size'), n_terms=('term_id', 'nunique')).reset_index().assign(metric=metric)
        for metric in METRICS]
    return pd.concat(tables, ignore_index=True)


def across_studies_table(grid: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD and range over studies per cell of the grid; studies with too few terms in a cell and cells with too few
    studies are left out.

    Args:
        grid (pd.DataFrame, one row per metric, study, prevalence bin and effect bin): Table of ``grid_table``.

    Returns:
        table (pd.DataFrame, one row per metric, prevalence bin and effect bin): Columns mean, sd, minimum, maximum and
            n_studies.
    """
    grid = grid[grid['n_terms'] >= MIN_TERMS_PER_CELL]
    table = grid.groupby(['metric', 'prevalence_bin', 'effect_bin'])['value'].agg(
        mean='mean', sd='std', minimum='min', maximum='max', n_studies='count').reset_index()
    return table[table['n_studies'] >= MIN_STUDIES_PER_CELL]


def standardized(values: pd.Series) -> pd.Series:
    """z-scores.

    Args:
        values (pd.Series, (n,)): Values.

    Returns:
        z (pd.Series, (n,)): z-scores; 0 without variance.
    """
    return (values - values.mean()) / values.std() if values.std() > 0 else values * 0


def regression_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Logistic regression of a hit on effect size (percentile) and prevalence, both z-scored, with standard errors
    clustered by term.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.

    Returns:
        table (pd.DataFrame, one row per metric and study): Odds ratios and p values; NaN if all outcomes or prevalences
            are equal.
    """
    rows = []
    for metric in METRICS:
        selected = grid_cells(cells, metric)
        for study, group in selected.groupby('study', sort=False):
            row = dict(study=study, metric=metric, n_cells=len(group), n_terms=group['term_id'].nunique(),
                       odds_ratio_effect=np.nan, p_effect=np.nan, odds_ratio_prevalence=np.nan, p_prevalence=np.nan)
            if group['hit'].nunique() == 2 and group['prevalence'].std() > 0:
                predictors = sm.add_constant(pd.DataFrame(dict(effect=standardized(group['effect_percentile']),
                                                               prevalence=standardized(group['prevalence']))))
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    fit = sm.GLM(group['hit'], predictors, family=sm.families.Binomial()).fit(
                        cov_type='cluster', cov_kwds=dict(groups=pd.factorize(group['term_id'])[0]))
                row.update(odds_ratio_effect=np.exp(fit.params['effect']), p_effect=fit.pvalues['effect'],
                           odds_ratio_prevalence=np.exp(fit.params['prevalence']), p_prevalence=fit.pvalues['prevalence'])
            rows.append(row)
    return pd.DataFrame(rows)


def correlation_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation over the generator's terms between their prevalence and the median effect size of their
    carriers.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.

    Returns:
        table (pd.DataFrame, one row per study): Number of terms, rho and p.
    """
    rows = []
    for study, group in cells[cells['true']].groupby('study', sort=False):
        terms = group.groupby('term_id').agg(prevalence=('prevalence_true', 'first'), effect=('effect_true', 'median'))
        rho, p_value = spearmanr(terms['prevalence'], terms['effect'])
        rows.append(dict(study=study, n_terms=len(terms), rho=rho, p=p_value))
    return pd.DataFrame(rows)


# ── Figures ─────────────────────────────────────────────────────────


def style_heatmap(ax: plt.Axes, n_rows: int, n_columns: int):
    """White lines between the cells of a heatmap, no ticks and spines.

    Args:
        ax (plt.Axes): Axes of the heatmap.
        n_rows (int): Number of rows.
        n_columns (int): Number of columns.
    """
    ax.set_xticks(np.arange(-0.5, n_columns), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def study_ticks(ax: plt.Axes, studies: list[str]):
    """Write the labels of the studies on the x-axis.

    Args:
        ax (plt.Axes): Axes.
        studies (list[str], n_studies entries): Names of the studies.
    """
    ax.set_xticks(range(len(studies)))
    ax.set_xticklabels([STUDIES[study].label for study in studies], rotation=45, ha='right', rotation_mode='anchor', fontsize=8)


def plot_binned(table: pd.DataFrame, studies: list[str], bin_labels: list[str], bin_titles: dict[str, str], title: str,
                path: str, show_terms: bool = False, bins_on_x: bool = False):
    """Draw precision and recall per study and bin; annotated and _clean.

    Args:
        table (pd.DataFrame, one row per metric, study and bin): Table of ``binned_table``.
        studies (list[str], n_studies entries): Order of the studies.
        bin_labels (list[str], n_bins entries): Labels of the bins.
        bin_titles (dict[str, str]): Title of the axis with the bins, per metric.
        title (str): Title of the figure.
        path (str): Path of the figure without extension.
        show_terms (bool): Also write the number of terms.
        bins_on_x (bool): Bins on the x-axis and studies on the y-axis instead of the reverse.
    """
    cmap = rate_cmap()
    n_bins = len(bin_labels)
    if bins_on_x:
        figsize, index, columns, origin = ((0.62 * n_bins + 2.4) * 2, 0.55 * len(studies) + 2.4), ('study', studies), ('bin', range(n_bins)), 'upper'
    else:
        figsize, index, columns, origin = (max(3.6, 0.78 * len(studies) + 1.5) * 2, 5.9), ('bin', range(n_bins)), ('study', studies), 'lower'
    for annotated in (True, False):
        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        for ax, metric in zip(axes, METRICS):
            subset = table[table['metric'] == metric]
            values, n_terms = (subset.pivot(index=index[0], columns=columns[0], values=column).reindex(index=index[1], columns=columns[1]).to_numpy(float)
                               for column in ('value', 'n_terms'))
            image = ax.imshow(np.ma.masked_invalid(values), origin=origin, aspect='auto', cmap=cmap, vmin=0, vmax=1)
            for (row, column), value in np.ndenumerate(values):
                if annotated and not np.isnan(value):
                    text = f'{value:.2f}' + (f'\n({int(n_terms[row, column])})' if show_terms else '')
                    ax.text(column, row, text, ha='center', va='center', fontsize=7.5, linespacing=0.95, color=text_color(cmap, value))
            if bins_on_x:
                ax.set_xticks(range(n_bins))
                ax.set_xticklabels(bin_labels, rotation=45, ha='right', rotation_mode='anchor', fontsize=8.5)
                ax.set_yticks(range(len(studies)))
                ax.set_yticklabels([STUDIES[study].label.replace('\n', ' ') for study in studies], fontsize=8.5)
                style_heatmap(ax, len(studies), n_bins)
            else:
                study_ticks(ax, studies)
                ax.set_yticks(range(n_bins))
                ax.set_yticklabels(bin_labels, fontsize=9)
                style_heatmap(ax, n_bins, len(studies))
            if annotated:
                (ax.set_xlabel if bins_on_x else ax.set_ylabel)(bin_titles[metric], fontsize=9.5)
                ax.set_title(TITLES[metric], fontsize=12, loc='left', fontweight='bold')
        colorbar = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.01)
        if annotated:
            colorbar.set_label('score')
            fig.suptitle(title, fontsize=11.5)
        save_figure(fig, path if annotated else f'{path}_clean')


def grid_matrix(table: pd.DataFrame, column: str) -> np.ndarray:
    """Arrange one column of the grid as a matrix.

    Args:
        table (pd.DataFrame, one row per effect bin and prevalence bin): Rows of one metric (and study).
        column (str): Column to arrange.

    Returns:
        matrix (np.ndarray, float, (N_GRID_BINS, N_GRID_BINS)): Effect bins as rows, prevalence bins as columns; NaN for
            missing cells.
    """
    return table.pivot(index='effect_bin', columns='prevalence_bin', values=column).reindex(
        index=range(N_GRID_BINS), columns=range(N_GRID_BINS)).to_numpy(float)


def style_grid_axis(ax: plt.Axes, annotated: bool, x_title: str, rotate: bool = False):
    """Write the labels of a grid's axes.

    Args:
        ax (plt.Axes): Axes.
        annotated (bool): Also write the titles of the axes.
        x_title (str): Title of the x-axis.
        rotate (bool): Rotate the labels of the x-axis.
    """
    ax.set_xticks(range(N_GRID_BINS))
    if rotate:
        ax.set_xticklabels(percent_labels(N_GRID_BINS), fontsize=7.5, rotation=45, ha='right', rotation_mode='anchor')
    else:
        ax.set_xticklabels(percent_labels(N_GRID_BINS), fontsize=8.5)
    ax.set_yticks(range(N_GRID_BINS))
    ax.set_yticklabels([label.replace('\n', ' ') for label in GRID_EFFECT_LABELS], fontsize=8)
    if annotated:
        ax.set_xlabel(x_title, fontsize=8.5)
        ax.set_ylabel('effect size within study (quintile)', fontsize=8.5)


GRID_X_TITLES = {'precision': "participants carrying the term\n(recovered model's prevalence and effect size)",
                 'recall': "participants carrying the term\n(generator's prevalence and effect size)"}


def plot_grid_per_study(grid: pd.DataFrame, studies: list[str], path: str):
    """Draw prevalence x effect size per study: precision (first row) and recall (second row); annotated and _clean.

    Args:
        grid (pd.DataFrame, one row per metric, study, prevalence bin and effect bin): Table of ``grid_table``.
        studies (list[str], n_studies entries): Order of the studies.
        path (str): Path of the figure without extension.
    """
    cmap = rate_cmap()
    for annotated in (True, False):
        fig, axes = plt.subplots(2, len(studies), figsize=(2.9 * len(studies) + 1.2, 7), constrained_layout=True, squeeze=False)
        for row, metric in enumerate(METRICS):
            for column, study in enumerate(studies):
                ax = axes[row, column]
                subset = grid[(grid['metric'] == metric) & (grid['study'] == study)]
                values, n_terms = grid_matrix(subset, 'value'), grid_matrix(subset, 'n_terms')
                image = ax.imshow(np.ma.masked_invalid(values), origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=1)
                for (y, x), value in np.ndenumerate(values):
                    if annotated and not np.isnan(value):
                        ax.text(x, y, f'{value:.2f}\n({int(n_terms[y, x])})', ha='center', va='center', fontsize=6.5,
                                linespacing=0.95, color=text_color(cmap, value))
                style_grid_axis(ax, annotated and column == 0, f'{TITLES[metric]}: {GRID_X_TITLES[metric]}', rotate=True)
                style_heatmap(ax, N_GRID_BINS, N_GRID_BINS)
                if annotated and row == 0:
                    ax.set_title(STUDIES[study].label, fontsize=8.5)
        colorbar = fig.colorbar(image, ax=axes, shrink=0.6, pad=0.01)
        if annotated:
            colorbar.set_label('score')
            fig.suptitle('Term recovery by prevalence and effect size (brackets: number of terms)', fontsize=11.5)
        save_figure(fig, path if annotated else f'{path}_clean')


def plot_across_studies(grid: pd.DataFrame, path: str):
    """Draw one panel per metric: colour = mean over studies, text = mean ± SD, dots = the single studies on a scale
    from 0 to 1; annotated and _clean.

    Args:
        grid (pd.DataFrame, one row per metric, study, prevalence bin and effect bin): Table of ``grid_table``.
        path (str): Path of the figure without extension.
    """
    cmap = rate_cmap()
    grid = grid[grid['n_terms'] >= MIN_TERMS_PER_CELL]
    for annotated in (True, False):
        fig, axes = plt.subplots(1, 2, figsize=(13.4, 7), constrained_layout=True)
        for ax, metric in zip(axes, METRICS):
            subset = grid[grid['metric'] == metric]
            for row in range(N_GRID_BINS):
                for column in range(N_GRID_BINS):
                    values = subset[(subset['effect_bin'] == row) & (subset['prevalence_bin'] == column)]['value'].to_numpy()
                    enough = len(values) >= MIN_STUDIES_PER_CELL
                    color = cmap(values.mean()) if enough else EMPTY_COLOR
                    ax.add_patch(Rectangle((column - 0.47, row - 0.47), 0.94, 0.94, facecolor=color, edgecolor='none'))
                    if not enough:
                        continue
                    ink = text_color(cmap, values.mean())
                    if annotated:
                        ax.text(column, row + 0.17, f'{values.mean():.2f} ± {values.std(ddof=1):.2f}', ha='center', va='center',
                                fontsize=10, fontweight='bold', color=ink)
                    left, right, y = column - 0.39, column + 0.39, row - 0.2
                    ax.plot([left, right], [y, y], color=ink, linewidth=0.8, alpha=0.75)
                    for edge in (left, right):
                        ax.plot([edge, edge], [y - 0.035, y + 0.035], color=ink, linewidth=0.8, alpha=0.75)
                    ax.scatter(left + values * (right - left), np.full(len(values), y), s=25, facecolor='white',
                               edgecolor='#1f1f1f', linewidth=0.7, alpha=0.92, zorder=3)
            ax.set_xlim(-0.5, N_GRID_BINS - 0.5)
            ax.set_ylim(-0.5, N_GRID_BINS - 0.5)
            ax.tick_params(length=0)
            style_grid_axis(ax, annotated, GRID_X_TITLES[metric])
            for side in ax.spines.values():
                side.set_visible(False)
            if annotated:
                ax.set_title(TITLES[metric], fontsize=12.5, loc='left', fontweight='bold')
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), ax=axes, shrink=0.7, pad=0.012)
        if annotated:
            colorbar.set_label('mean score across studies')
            fig.suptitle('Term recovery by prevalence and effect size. Dots: individual studies on a 0–1 scale', fontsize=12.5)
        save_figure(fig, path if annotated else f'{path}_clean')


def plot_mean_sd(across: pd.DataFrame, path: str):
    """Draw the mean over studies (first row) and the SD between studies (second row); annotated and _clean.

    Args:
        across (pd.DataFrame, one row per metric, prevalence bin and effect bin): Table of ``across_studies_table``.
        path (str): Path of the figure without extension.
    """
    rows = (('mean', 'mean across studies', rate_cmap(), 1), ('sd', 'SD across studies', rate_cmap(), 0.5))
    for annotated in (True, False):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.4), constrained_layout=True)
        for row, (column_name, title, cmap, vmax) in enumerate(rows):
            for column, metric in enumerate(METRICS):
                ax = axes[row, column]
                subset = across[across['metric'] == metric]
                values, n_studies = grid_matrix(subset, column_name), grid_matrix(subset, 'n_studies')
                image = ax.imshow(np.ma.masked_invalid(values), origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=vmax)
                for (y, x), value in np.ndenumerate(values):
                    if annotated and not np.isnan(value):
                        ax.text(x, y, f'{value:.2f}\n({int(n_studies[y, x])})', ha='center', va='center', fontsize=9,
                                linespacing=1, color=text_color(cmap, value, vmax=vmax))
                style_grid_axis(ax, annotated, GRID_X_TITLES[metric])
                style_heatmap(ax, N_GRID_BINS, N_GRID_BINS)
                if annotated:
                    ax.set_title(f'{TITLES[metric]}: {title}', fontsize=11.5, loc='left', fontweight='bold')
            colorbar = fig.colorbar(image, ax=axes[row, :], shrink=0.82, pad=0.012)
            if annotated:
                colorbar.set_label(title)
        if annotated:
            fig.suptitle('Term recovery by prevalence and effect size (brackets: studies contributing)', fontsize=12)
        save_figure(fig, path if annotated else f'{path}_clean')


# ── Pipeline ────────────────────────────────────────────────────────

EFFECT_Y_TITLES = {'precision': "recovered model's effect size (percentile bin; top = largest)",
                   'recall': "generator's effect size (percentile bin; top = largest)"}
PREVALENCE_TITLES = {'precision': 'participants given the term by the recovered model',
                       'recall': 'participants carrying the term in the generator'}


def write_results(cells: pd.DataFrame, studies: list[str], output_dir: str) -> pd.DataFrame | None:
    """Write every table and figure for the given studies; the analyses of individual differences leave out group
    models.

    Args:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``, one or several studies.
        studies (list[str], n_studies entries): Order of the studies.
        output_dir (str): Folder of the results.

    Returns:
        grid (pd.DataFrame | None, one row per metric, study, prevalence bin and effect bin): Table of ``grid_table``;
            None if there are only group models.
    """
    os.makedirs(output_dir, exist_ok=True)
    overall_table(cells).to_csv(os.path.join(output_dir, 'recovery_overall.csv'), index=False)

    by_effect = binned_table(cells, 'effect')
    by_effect.to_csv(os.path.join(output_dir, 'recovery_by_effect_size.csv'), index=False)
    plot_binned(by_effect, studies, percent_labels(N_EFFECT_BINS), EFFECT_Y_TITLES, 'Term recovery by effect size',
                os.path.join(output_dir, 'figure_recovery_by_effect_size'))

    by_prevalence = binned_table(cells, 'prevalence')
    by_prevalence.to_csv(os.path.join(output_dir, 'recovery_by_prevalence.csv'), index=False)
    plot_binned(by_prevalence, studies, percent_labels(N_PREVALENCE_BINS), PREVALENCE_TITLES,
                'Term recovery by share of participants carrying the term (brackets: number of terms)',
                os.path.join(output_dir, 'figure_recovery_by_prevalence'), show_terms=True, bins_on_x=True)

    individual = [study for study in studies if not STUDIES[study].group_model]
    if not individual:
        return None
    cells = cells[cells['study'].isin(individual)]
    grid = grid_table(cells)
    grid.to_csv(os.path.join(output_dir, 'recovery_by_prevalence_effect.csv'), index=False)
    plot_grid_per_study(grid, individual, os.path.join(output_dir, 'figure_recovery_by_prevalence_effect'))
    regression_table(cells).to_csv(os.path.join(output_dir, 'prevalence_effect_regression.csv'), index=False)
    correlation_table(cells).to_csv(os.path.join(output_dir, 'prevalence_effect_correlation.csv'), index=False)
    return grid


def run_study(study: str, recompute: bool = False) -> pd.DataFrame:
    """Recovery analysis of one study; writes its results.

    Args:
        study (str): Name of the study.
        recompute (bool): Load the models again instead of using models.pkl.

    Returns:
        cells (pd.DataFrame, one row per participant and signed term): Table of ``term_cells``.
    """
    cells = term_cells(study, load_models(study, recompute))
    write_results(cells, [study], results_path(study, 'parameter_recovery'))
    return cells


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all, with the across-study results)')
    parser.add_argument('--recompute', action='store_true', help='ignore the cached models')
    args = parser.parse_args()
    cells = run_studies(partial(run_study, recompute=args.recompute), args.studies or ordered_studies())

    if not args.studies:
        grid = write_results(pd.concat(cells.values(), ignore_index=True), list(cells), OUTPUT_ACROSS)
        across = across_studies_table(grid)
        across.to_csv(os.path.join(OUTPUT_ACROSS, 'recovery_by_prevalence_effect_across_studies.csv'), index=False)
        plot_across_studies(grid, os.path.join(OUTPUT_ACROSS, 'figure_prevalence_effect_across_studies'))
        plot_mean_sd(across, os.path.join(OUTPUT_ACROSS, 'figure_prevalence_effect_mean_sd'))
        print(f'Across studies: {OUTPUT_ACROSS}')
