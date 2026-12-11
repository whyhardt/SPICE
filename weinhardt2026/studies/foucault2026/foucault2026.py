"""foucault2026: fit (or load) the benchmark models of one environment and print a quick evaluation.

Benchmarks (benchmarking_foucault2026.py): the paper's change-point and random-walk learners with the fitted
response model, scored on the joint location and width likelihood as in the paper's main comparison, and the
paper's Rescorla-Wagner control, scored on the location only (it predicts no width); and the two learners on the
location only (`_location`), the comparison of stage 1 of the SPICE model. The environment-matched learner
is the benchmark of the paper's model comparison.

GRU (location only): CaughtResponseGRU (SPICE's information: caught instead of the width), fitted by the GRU grid search
(weinhardt2026/analysis/grid_search/benchmark_grid_search.py, study foucault2026_<environment>); here the final checkpoint
of the seed in params/ (gru_foucault2026_<environment>_<grid point>_rs<seed>.pkl, utils/final_models.py) is loaded;
--train_gru refits it at that grid point as the grid search fits it (benchmark_grid_search.fit_final).

SPICE (stage 1, location only; spice_foucault2026.py): fitted by weinhardt2026/run.py (slurm_jobs/grid_search.sh,
STUDY=foucault2026_<environment>); here every checkpoint spice_foucault2026_<environment>_*_rs<seed>.pkl in params/
is loaded and scored as its best ensemble member (highest SPICE-EQ training likelihood), as SPICE-RNN and SPICE-EQ.

Usage (from the SPICE root):
    python weinhardt2026/studies/foucault2026/foucault2026.py --environment changepoint [--train_benchmark] [--train_gru] [--seed 0] [--analysis]

--analysis prints the evaluation table (default: only fit the models requested by --train_benchmark / --train_gru).
"""

import argparse
import os
import sys
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from weinhardt2026.analysis.grid_search.benchmark_grid_search import fit_final
from weinhardt2026.studies.foucault2026 import spice_foucault2026
from weinhardt2026.studies.foucault2026.benchmarking_foucault2026 import (
    PROFILE_GRIDS, TEST_BLOCKS, BayesianObserverModel, RescorlaWagnerModel, CaughtResponseGRU, get_dataset,
)
from weinhardt2026.studies.foucault2026.spice_foucault2026 import (
    location_log_likelihood, response_log_likelihood,
)
from weinhardt2026.utils.final_models import load_gru, seed_checkpoint
from weinhardt2026.utils.mle import fit, log_likelihood_per_trial
from weinhardt2026.utils.studies import load_spice


PARAMS_DIR = 'weinhardt2026/studies/foucault2026/params'

# name: (model, its likelihood)
BENCHMARKS = {
    'change_point': (lambda n_participants: BayesianObserverModel(n_participants, learner='change_point'),
                     response_log_likelihood),
    'random_walk': (lambda n_participants: BayesianObserverModel(n_participants, learner='random_walk'),
                    response_log_likelihood),
    'rescorla_wagner': (lambda n_participants: RescorlaWagnerModel(n_participants), location_log_likelihood),
    # location only (stage 1 of the SPICE model: the learning rule before the width)
    'change_point_location': (lambda n_participants: BayesianObserverModel(n_participants, 'change_point', width=False),
                              location_log_likelihood),
    'random_walk_location': (lambda n_participants: BayesianObserverModel(n_participants, 'random_walk', width=False),
                             location_log_likelihood),
}


@torch.no_grad()
def spice_log_likelihood(estimator, dataset, use_sindy: bool) -> np.ndarray:
    """Location log likelihood per trial of every ensemble member, (E,)."""
    estimator.model.eval(use_sindy=use_sindy)
    prediction, _ = estimator.model(dataset.xs.to(estimator.model.device))
    log_likelihood = location_log_likelihood(prediction.cpu(), dataset.ys.unsqueeze(0))     # (E, B, T, W)
    return np.array([member[~torch.isnan(member)].mean().item() for member in log_likelihood])


def main(environment: str, train_benchmark: bool, train_gru: bool, seed: int, analysis: bool, benchmarks: list = None):
    torch.manual_seed(seed)
    dataset_train, dataset_test = get_dataset(environment, test_blocks=TEST_BLOCKS)
    n_participants = int(dataset_train.xs[..., -1].nan_to_num(-1).max().item()) + 1

    print(f'foucault2026 ({environment}): {n_participants} participants; test blocks {TEST_BLOCKS}')
    if analysis:
        print(f'{"model":22s} {"params":>6s} {"LL/trial train":>15s} {"LL/trial test":>14s}')
    for name, (build, log_likelihood_fn) in BENCHMARKS.items():
        if (benchmarks is not None and name not in benchmarks) or not (train_benchmark or analysis):
            continue
        model = build(n_participants)
        path = os.path.join(PARAMS_DIR, f'benchmark_foucault2026_{environment}_{name}_rs{seed}.pkl')
        if train_benchmark:
            model = fit(model, dataset_train, log_likelihood_fn, profile_grids=PROFILE_GRIDS, seed=seed)
            torch.save(model.state_dict(), path)
        else:
            model.load_state_dict(torch.load(path, map_location='cpu'))
        if analysis:
            print(f'{name:22s} {model.count_parameters():6d} '
                  f'{log_likelihood_per_trial(model, dataset_train, log_likelihood_fn):15.4f} '
                  f'{log_likelihood_per_trial(model, dataset_test, log_likelihood_fn):14.4f}')

    # GRU (location only): the final checkpoint of this seed (selected grid point; refit on request)
    study = f'foucault2026_{environment}'
    path_gru = fit_final(study, 'gru', seed) if train_gru else seed_checkpoint(study, 'gru', seed)
    if analysis and path_gru is not None:
        gru = load_gru(path_gru, CaughtResponseGRU)
        gru.eval()
        with torch.no_grad():
            print(f'{"gru_location":22s} {"-":>6s} '
                  f'{log_likelihood_per_trial(gru, dataset_train, location_log_likelihood):15.4f} '
                  f'{log_likelihood_per_trial(gru, dataset_test, location_log_likelihood):14.4f}')

    # SPICE (stage 1, location only): best member of every checkpoint, parameters = SINDy terms + constants
    if not analysis:
        return
    for path in sorted(glob(os.path.join(PARAMS_DIR, f'spice_foucault2026_{environment}_*_rs{seed}.pkl'))):
        estimator = load_spice(path, spice_foucault2026, dataset_train)
        member = int(np.argmax(spice_log_likelihood(estimator, dataset_train, use_sindy=True)))
        n_parameters = estimator.count_parameters(aggregate=False)[member].float().mean().item()
        print(os.path.basename(path))
        for name, use_sindy in (('spice_rnn', False), ('spice_eq', True)):
            print(f'{name:22s} {f"{n_parameters:.1f}" if use_sindy else "-":>6s} '
                  f'{spice_log_likelihood(estimator, dataset_train, use_sindy)[member]:15.4f} '
                  f'{spice_log_likelihood(estimator, dataset_test, use_sindy)[member]:14.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--environment', choices=('changepoint', 'randomwalk'), required=True)
    parser.add_argument('--train_benchmark', action='store_true', help='fit the benchmarks (otherwise load them from params/)')
    parser.add_argument('--train_gru', action='store_true', help='refit the GRU (otherwise load it from params/)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--analysis', action='store_true', help='print the evaluation table')
    parser.add_argument('--benchmarks', nargs='+', choices=list(BENCHMARKS), default=None,
                        help='only these benchmarks (default: all)')
    args = parser.parse_args()
    main(args.environment, args.train_benchmark, args.train_gru, args.seed, args.analysis, args.benchmarks)
