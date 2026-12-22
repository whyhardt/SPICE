"""The GRU grid search of every study: the test loss of each grid point over seeds, and the selected one.

Reads the fits of weinhardt2026/run_baselines.py --kind gru (slurm_jobs/gru_grid_search.sh) in runs/<study>/. A grid point
is every hyperparameter except the seed; the one with the lowest median test loss is selected. Its seeds, copied to the
study's params/, are the study's final GRUs.

Output, weinhardt2026/results/gru_grid_search/:
    grid_points.csv         one row per study and grid point (`selected`, `final`: the grid point of the final GRUs)
    grid_search[_clean]     per study: the median test loss (+- SD over seeds) of every grid point, the selected one marked

Usage (from the repository root):
    python weinhardt2026/analysis/grid_search/run_gru_grid_search.py
    python weinhardt2026/analysis/grid_search/run_gru_grid_search.py dezfouli2019
"""

import argparse
import json
import os
import sys
from glob import glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import pandas as pd

from spice.utils.plotting import save_figure
from weinhardt2026.run_baselines import RUNS_DIR, final_gru_config
from weinhardt2026.utils.figures import HIGHLIGHT_COLOR, MODEL_COLORS
from weinhardt2026.utils.models import GRU_TAGS
from weinhardt2026.utils.studies import run_studies

OUTPUT_DIR = os.path.join(ROOT, 'weinhardt2026', 'results', 'gru_grid_search')
HYPERPARAMETERS = list(GRU_TAGS.values())


def grid_points(study: str) -> pd.DataFrame:
    """Collect the finished GRU fits of a study per grid point.

    Args:
        study (str): Name of the study.

    Returns:
        table (pd.DataFrame, one row per grid point, best first): Hyperparameters, median and SD of the losses over
            seeds, number of seeds and parameters; 'selected' marks the best point, 'final' the one of the final models.

    Raises:
        FileNotFoundError: If there are no fits.
    """
    paths = glob(os.path.join(RUNS_DIR, study, f'gru_{study}_*.json'))
    if not paths:
        raise FileNotFoundError(f'no GRU fits in {os.path.join(RUNS_DIR, study)}')
    runs = []
    for path in paths:
        with open(path) as file:
            runs.append(json.load(file))
    table = pd.DataFrame(runs).groupby(HYPERPARAMETERS).agg(
        test_loss=('test_loss', 'median'), test_loss_sd=('test_loss', 'std'), train_loss=('train_loss', 'median'),
        n_seeds=('seed', 'nunique'), n_parameters=('n_parameters', 'first')).sort_values('test_loss').reset_index()
    table.insert(0, 'study', study)
    table['selected'] = table.index == 0
    final = final_gru_config(study)
    # the grid point of the final models: every hyperparameter matches
    table['final'] = True
    for name, value in final.items():
        table['final'] &= table[name] == value
    return table


def plot(table: pd.DataFrame, output_path: str, clean: bool = False):
    """Draw the held-out loss of every grid point, one panel per study.

    Args:
        table (pd.DataFrame, one row per study and grid point): Tables of ``grid_points``.
        output_path (str): Path of the figure without extension.
        clean (bool): Leave out titles and labels.
    """
    studies = list(table['study'].unique())
    fig, axes = plt.subplots(1, len(studies), figsize=(1.6 * len(studies) + .6, 2.6), squeeze=False)
    for ax, study in zip(axes[0], studies):
        points = table[table['study'] == study]
        for position, (_, point) in enumerate(points.iterrows()):
            ax.errorbar(position, point['test_loss'], yerr=point['test_loss_sd'], fmt='o', elinewidth=.6,
                        markersize=6 if point['selected'] else 3.5, color=MODEL_COLORS['GRU'],
                        markerfacecolor=HIGHLIGHT_COLOR if point['selected'] else MODEL_COLORS['GRU'],
                        zorder=3 if point['selected'] else 2)
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)
        if not clean:
            ax.set_title(study, fontsize=7.5)
            best = points.iloc[0]
            ax.set_xlabel(f'embedding {best["embedding_size"]:g}, hidden {best["hidden_size"]:g},\ndropout {best["dropout"]:g}', fontsize=7)
    if not clean:
        axes[0, 0].set_ylabel('test loss (median ± SD over seeds)', fontsize=8)
        fig.suptitle('GRU grid search: one point per grid point, yellow = selected (named below)', fontsize=9)
    fig.tight_layout()
    save_figure(fig, output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    table = pd.concat(run_studies(grid_points, parser.parse_args().studies).values(), ignore_index=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    table.to_csv(os.path.join(OUTPUT_DIR, 'grid_points.csv'), index=False)
    plot(table, os.path.join(OUTPUT_DIR, 'grid_search'))
    plot(table, os.path.join(OUTPUT_DIR, 'grid_search_clean'), clean=True)
    print(table[table['selected'] | table['final']].to_string(index=False, float_format='{:.4f}'.format))
    incomplete = table[table['n_seeds'] < table['n_seeds'].max()]
    if len(incomplete):
        print(f'{len(incomplete)} grid points have fewer than {table["n_seeds"].max()} seeds')
