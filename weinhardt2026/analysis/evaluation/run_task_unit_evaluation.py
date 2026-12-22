"""
Held-out prediction in the task's own units (e.g. pixels, degrees), for the studies scored by their own likelihood: the
studies whose analysis_<study>.py defines TASK_UNITS = (metric(outputs, dataset), axis label).

Same models, seeds, best SPICE member and test blocks as run_model_evaluation.py. The per-seed values are written to
studies/<study>/results/model_evaluation/[<dataset>/]task_units.csv, with one figure (bars = mean over seeds, dots =
seeds; annotated and clean).

Usage:
    python weinhardt2026/analysis/evaluation/run_task_unit_evaluation.py [bruckner2025 ...]
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spice.utils.plotting import save_figure
from weinhardt2026.analysis.evaluation.run_model_evaluation import MODEL_ORDER
from weinhardt2026.utils.figures import MODEL_COLORS
from weinhardt2026.utils.models import final_fits
from weinhardt2026.utils.studies import analysis_settings, load_study, results_path, run_studies


def evaluate_study(study: str) -> pd.DataFrame:
    """Score every final model in the units of the study's task (TASK_UNITS of its analysis file) on the held-out data.

    Args:
        study (str): Name of the study.

    Returns:
        results (pd.DataFrame, one row per model and seed): Columns study, model, seed and value.
    """
    metric, _ = analysis_settings(study, 'TASK_UNITS')
    dataset_train, dataset_test = load_study(study)
    return pd.DataFrame([dict(study=study, model=fit.name, seed=fit.seed, value=metric(fit.predict(dataset_test), dataset_test))
                         for fit in final_fits(study, dataset_train)])


def plot(df: pd.DataFrame, study: str, output_path: str, clean: bool = False):
    """Draw the scores of one study: bars = mean over seeds, dots = seeds.

    Args:
        df (pd.DataFrame, one row per model and seed): Table of ``evaluate_study``.
        study (str): Name of the study.
        output_path (str): Path of the figure without extension.
        clean (bool): Leave out values and labels.
    """
    _, ylabel = analysis_settings(study, 'TASK_UNITS')
    models = [model for model in MODEL_ORDER if model in set(df['model'])]
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    for index, model in enumerate(models):
        values = df.loc[df['model'] == model, 'value'].to_numpy()
        ax.bar(index, values.mean(), color=MODEL_COLORS[model], width=.7)
        ax.scatter(np.full(len(values), index) + np.random.default_rng(0).uniform(-.15, .15, len(values)), values,
                   s=8, color='black', zorder=3, linewidths=0)
        if not clean:
            ax.text(index, values.mean(), f'{values.mean():.3g}', ha='center', va='bottom', fontsize=8)
    lo, hi = df['value'].min(), df['value'].max()
    ax.set_ylim(lo - .5 * (hi - lo), hi + .25 * (hi - lo))
    ax.set_xticks(range(len(models)), models if not clean else [''] * len(models), rotation=30, ha='right')
    ax.spines[['top', 'right']].set_visible(False)
    if not clean:
        ax.set_ylabel(ylabel)
        ax.set_title(study, fontsize=10)
    fig.tight_layout()
    save_figure(fig, output_path)


def run_study(study: str):
    """Evaluate one study in task units and save the table and both figures in its results.

    Args:
        study (str): Name of the study.
    """
    df = evaluate_study(study)
    output_dir = results_path(study, 'model_evaluation')
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, 'task_units.csv'), index=False)
    print(study, df.groupby('model')['value'].agg(['mean', 'std']).round(4).to_string(), sep='\n', flush=True)
    plot(df, study, os.path.join(output_dir, 'task_units'))
    plot(df, study, os.path.join(output_dir, 'task_units_clean'), clean=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    run_studies(run_study, parser.parse_args().studies)
