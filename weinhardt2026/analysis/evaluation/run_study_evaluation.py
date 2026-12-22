"""
Predictive performance of single checkpoints of one study, printed as a table (nothing is saved).

The metrics of ``run_model_evaluation.py`` (`evaluate_fit`) per checkpoint and model: prediction on the training and the
held-out blocks, and AIC / BIC per trial with the parameter count for the interpretable models (Benchmark, SPICE-EQ).
--spice / --gru / --benchmark take checkpoint file(s), or 'all' for the study's final seeds (one row per model: mean ±
SD); a kind that is not given is skipped.

Usage:
    python weinhardt2026/analysis/evaluation/run_study_evaluation.py --study eckstein2026 \\
        --spice path/to/spice.pkl --gru path/to/gru.pkl --benchmark path/to/benchmark.pkl
    python weinhardt2026/analysis/evaluation/run_study_evaluation.py --study eckstein2026 --spice all --benchmark all
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import pandas as pd

from weinhardt2026.analysis.evaluation.run_model_evaluation import evaluate_fit
from weinhardt2026.utils.models import KINDS, final_checkpoints, load_fits
from weinhardt2026.utils.scoring import score_kind
from weinhardt2026.utils.studies import STUDIES, load_study


def summary(values: pd.Series) -> str:
    """Text for one or several values.

    Args:
        values (pd.Series, one per seed): Values; NaN is left out.

    Returns:
        text (str): One value as it is, several as mean ± SD, none as ''.
    """
    values = values.dropna()
    if values.empty:
        return ''
    return f'{values.iloc[0]:.4g}' if len(values) == 1 else f'{values.mean():.4g} ± {values.std():.2g}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', required=True, choices=list(STUDIES))
    for kind in KINDS:
        parser.add_argument(f'--{kind}', nargs='+', default=[], metavar='PATH', help="checkpoint file(s) or 'all'")
    args = parser.parse_args()
    if not any(getattr(args, kind) for kind in KINDS):
        parser.error(f'give at least one of {", ".join("--" + kind for kind in KINDS)}')

    dataset_train, dataset_test = load_study(args.study)
    rows = []
    for kind in KINDS:
        paths, final = getattr(args, kind), getattr(args, kind) == ['all']
        for path in final_checkpoints(args.study, kind) if final else paths:
            for fit in load_fits(args.study, kind, path, dataset_train):
                rows.append(dict(checkpoint='all' if final else os.path.basename(path),
                                 **evaluate_fit(args.study, fit, dataset_train, dataset_test)))

    metric = {'discrete': 'trial likelihood', 'likelihood': 'log likelihood per trial'}[score_kind(args.study)]
    table = pd.DataFrame(rows).reindex(columns=['model', 'checkpoint', 'train', 'heldout', 'aic', 'bic', 'n_parameters'])
    print(f'\n{args.study} (train, heldout: {metric}; aic, bic: per training trial)')
    print(table.groupby(['model', 'checkpoint'], sort=False).agg(summary).to_string())
