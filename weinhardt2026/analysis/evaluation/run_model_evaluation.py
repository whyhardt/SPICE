"""
Model evaluation figure: one column per study, rows = held-out prediction, posterior predictive check, AIC, BIC.

Studies are scored by one of two kinds (column 'kind'):
  - discrete:   choices, scored by the categorical likelihood
  - likelihood: the study's own likelihood (`log_likelihood` of its config: continuous responses; weber2024's
                frames, summed over a beam)
Within a row, the columns of one kind share the y-axis span (so equal differences look equal). The posterior
predictive checks of the likelihood studies are scored like the discrete studies' (nRMSE of summary statistics) and
share their span.

Models: every seed of the final models in ``studies/<study>/params/`` (weinhardt2026/utils/models.py; bars = mean over
seeds, dots = single seeds): the study's Benchmark, the GRU, and SPICE-RNN / SPICE-EQ, both from the ensemble member
with the highest SPICE-EQ training likelihood of the seed.

Metrics:
  - Held-out prediction (test blocks):
      discrete   → average trial likelihood exp(-NLL / n_trials)
      likelihood → log likelihood per trial
  - Posterior predictive check (all blocks; computed and saved per study by
    ``weinhardt2026/analysis/evaluation/run_posterior_predictive.py``, read here per seed):
      nRMSE of the summary statistics across participants (mean over panels)
  - AIC / BIC per trial (training data; per (participant, experiment) group divided by the group's trials, then
    averaged over groups; kolff2025, a group model: once on the pooled data), only for the interpretable models
    (Benchmark, SPICE-EQ).

Written to weinhardt2026/results/model_evaluation/ (figure, model_evaluation_summary.csv: mean and SD over seeds);
per study, the per-seed evaluation is cached in studies/<study>/results/model_evaluation/model_evaluation.csv
(foucault2026: .../model_evaluation/<environment>/).

Usage:
    python weinhardt2026/analysis/evaluation/run_model_evaluation.py            # evaluate (cached) + plot
    python weinhardt2026/analysis/evaluation/run_model_evaluation.py --recompute
"""

import argparse
import math
import os
import sys
from functools import partial

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from spice import SpiceDataset
from spice.utils.plotting import save_figure
from weinhardt2026.analysis.evaluation.run_posterior_predictive import load_scores as load_ppc_scores
from weinhardt2026.utils.figures import MODEL_COLORS
from weinhardt2026.utils.models import Fit, final_fits
from weinhardt2026.utils.scoring import information_criteria, log_likelihood_per_trial, score_kind, session_scores
from weinhardt2026.utils.studies import STUDIES, load_study, results_path, run_studies

OUTPUT_DIR = os.path.join(ROOT, 'weinhardt2026', 'results', 'model_evaluation')


# ── Metrics ─────────────────────────────────────────────────────────

def evaluate_fit(study: str, fit: Fit, dataset_train: SpiceDataset, dataset_test: SpiceDataset) -> dict:
    """Score one fitted model: the prediction of both splits as trial likelihood exp(-NLL / n_trials) or log likelihood
    per trial (``score_kind``) and, for the interpretable models, AIC and BIC per trial and the number of parameters
    (mean over groups).

    Args:
        study (str): Name of the study.
        fit (Fit): Fitted model.
        dataset_train (SpiceDataset, xs: (B_train, T, W, F)): Training data.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F)): Held-out data.

    Returns:
        row (dict): Columns model, seed, train, heldout and, where computed, n_parameters, aic and bic.
    """
    train = session_scores(study, fit.predict(dataset_train), dataset_train)
    test = session_scores(study, fit.predict(dataset_test), dataset_test)
    scale = math.exp if score_kind(study) == 'discrete' else float
    row = dict(model=fit.name, seed=fit.seed, train=scale(log_likelihood_per_trial(train)),
               heldout=scale(log_likelihood_per_trial(test)))
    if fit.n_parameters is not None:
        groups = information_criteria(study, train, fit.n_parameters)
        row.update(n_parameters=groups['n_parameters'].mean(), aic=(groups['aic'] / groups['n_trials']).mean(),
                   bic=(groups['bic'] / groups['n_trials']).mean())
    return row


def evaluate_study(study: str, recompute: bool = False) -> pd.DataFrame:
    """Score every final model of a study; the table is saved in the study's results and read from there the next time.

    Args:
        study (str): Name of the study.
        recompute (bool): Compute the table again.

    Returns:
        results (pd.DataFrame, one row per model and seed): Rows of ``evaluate_fit`` with the study and the kind of
            score.
    """
    path = results_path(study, 'model_evaluation', 'model_evaluation.csv')
    if os.path.isfile(path) and not recompute:
        return pd.read_csv(path)
    print(f'Evaluating {study}...', flush=True)
    dataset_train, dataset_test = load_study(study)
    df = pd.DataFrame([evaluate_fit(study, fit, dataset_train, dataset_test) for fit in final_fits(study, dataset_train)])
    df.insert(0, 'study', study)
    df['kind'] = score_kind(study)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ── Plot ────────────────────────────────────────────────────────────

MODEL_ORDER = ['GRU', 'Benchmark', 'SPICE-EQ', 'SPICE-RNN']
ROWS = [
    ('heldout', None),  # ylabel depends on the kind
    ('ppc', None),      # ylabel depends on the kind
    ('aic', 'AIC / trial (train) ↓'),
    ('bic', 'BIC / trial (train) ↓'),
]
KINDS = ('discrete', 'likelihood')     # column order in the figure
HELDOUT_LABEL = {'discrete': 'Held-out trial likelihood ↑', 'likelihood': 'Held-out LL / trial ↑'}
PPC_LABEL = {'discrete': 'PPC nRMSE ↓'}
KIND_LABELS = {'heldout': HELDOUT_LABEL, 'ppc': PPC_LABEL}


def panel_kind(metric: str, kind: str) -> str:
    """The kind a panel shares its y-span and label with: the posterior predictive checks of likelihood studies are
    nRMSEs of summary statistics, like those of the discrete studies.

    Args:
        metric (str): Metric of the panel.
        kind (str): Kind of the study: 'discrete' or 'likelihood'.

    Returns:
        kind (str): 'discrete' or 'likelihood'.
    """
    return 'discrete' if metric == 'ppc' and kind == 'likelihood' else kind


def add_posterior_predictive(results: pd.DataFrame) -> pd.DataFrame:
    """Add the posterior predictive score of every model and seed as column 'ppc'.

    Args:
        results (pd.DataFrame, one row per study, model and seed): Table of ``evaluate_study``.

    Returns:
        results (pd.DataFrame, as given): The table with 'ppc'; NaN if not computed.
    """
    frames = []
    for study, study_results in results.groupby('study', sort=False):
        ppc = load_ppc_scores(study)
        frames.append(study_results.drop(columns='ppc', errors='ignore').merge(ppc, on=['model', 'seed'], how='left'))
    return pd.concat(frames, ignore_index=True)


def plot_model_evaluation(results: pd.DataFrame, output_path: str):
    """Draw the scores of all studies: bars = mean over seeds (± SD if there are several), white dots = single seeds.

    The y-axes are zoomed onto the differences between models, so bars rise from the bottom of each axis rather than
    from 0 (AIC/BIC of the continuous studies are negative). Panels of one row and kind (``panel_kind``) span the same
    y-range: the largest among them. Also saved without titles, axis labels and legend (<output_path>_clean).

    Args:
        results (pd.DataFrame, one row per study, model and seed): Table with the metrics of ROWS.
        output_path (str): Path of the figure without extension.
    """
    study_kind = results.groupby('study')['kind'].first()
    # columns: by kind, and within a kind in the registered order
    studies = []
    for kind in KINDS:
        for study in STUDIES:
            if study in study_kind and study_kind[study] == kind:
                studies.append(study)
    n_rows, n_cols = len(ROWS), len(studies)
    positions = {model: index for index, model in enumerate(MODEL_ORDER)}

    # values per (row, col) and the shared range per (metric, kind)
    panel_values, shared_range = {}, {}
    for col, study in enumerate(studies):
        study_results = results[results['study'] == study]
        for row, (metric, _) in enumerate(ROWS):
            model_values = {}
            for model in MODEL_ORDER:
                values = study_results.loc[study_results['model'] == model, metric].dropna().to_numpy()
                if values.size > 0:
                    model_values[model] = values
            panel_values[row, col] = model_values
            group = (metric, panel_kind(metric, study_kind[study]))
            if model_values:
                all_values = np.concatenate(list(model_values.values()))
                shared_range[group] = max(shared_range.get(group, 0.), np.ptp(all_values))

    for annotated in (True, False):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.9 * n_cols + 0.8, 2.2 * n_rows), squeeze=False)
        rng = np.random.default_rng(0)   # the same seed jitter in both versions
        for col, study in enumerate(studies):
            for row, (metric, ylabel) in enumerate(ROWS):
                kind = panel_kind(metric, study_kind[study])
                first_of_kind = col == 0 or kind != panel_kind(metric, study_kind[studies[col - 1]])
                ax = axes[row, col]
                model_values = panel_values[row, col]
                if not model_values:
                    ax.axis('off')
                    continue

                all_values = np.concatenate(list(model_values.values()))
                low = all_values.min()
                value_range = shared_range[metric, kind]
                margin = 0.15 * value_range if value_range > 0 else 0.05 * abs(low) + 1e-3
                floor = low - 2 * margin  # keeps the lowest bar visible
                ax.set_ylim(floor, low + value_range + margin)

                for model, values in model_values.items():
                    x, mean = positions[model], values.mean()
                    ax.bar(x, mean - floor, bottom=floor, width=0.75, color=MODEL_COLORS[model],
                           edgecolor='white', linewidth=0.5, label=model, zorder=2)
                    if values.size > 1:
                        ax.errorbar(x, mean, yerr=values.std(), color='#222222', capsize=2.5, linewidth=1, zorder=4)
                        jitter = rng.uniform(-0.18, 0.18, values.size)
                        ax.scatter(x + jitter, values, s=8, color='white', edgecolor='#222222', linewidth=0.5, zorder=3)

                ax.set_xlim(-0.6, len(MODEL_ORDER) - 0.4)
                ax.set_xticks([])
                ax.grid(axis='y', color='#dddddd', linewidth=0.5, zorder=0)
                ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
                ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
                ax.tick_params(axis='y', labelsize=8)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)

                if not annotated:
                    continue
                if row == 0:
                    ax.set_title(STUDIES[study].label, fontsize=9)
                if metric in KIND_LABELS:
                    if first_of_kind:
                        ax.set_ylabel(KIND_LABELS[metric][kind], fontsize=8.5)
                elif col == 0:
                    ax.set_ylabel(ylabel, fontsize=8.5)

        if annotated:
            handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODEL_ORDER]
            fig.legend(handles, MODEL_ORDER, loc='upper center', ncol=len(MODEL_ORDER), fontsize=9,
                       frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=[0, 0, 1, 0.95])

        path = output_path if annotated else f'{output_path}_clean'
        save_figure(fig, path)
        print(f'Saved {path}.pdf/.png')


# ── Main ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    parser.add_argument('--recompute', action='store_true', help='Ignore cached per-study CSVs')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    frames = run_studies(partial(evaluate_study, recompute=args.recompute), args.studies)

    results = add_posterior_predictive(pd.concat(frames.values(), ignore_index=True))
    summary = results.groupby(['study', 'model'], sort=False)[['heldout', 'ppc', 'aic', 'bic', 'n_parameters']].agg(['mean', 'std'])
    print(summary.to_string(float_format='{:.4f}'.format))
    summary.to_csv(os.path.join(OUTPUT_DIR, 'model_evaluation_summary.csv'))
    plot_model_evaluation(results, os.path.join(OUTPUT_DIR, 'figure_model_evaluation'))
