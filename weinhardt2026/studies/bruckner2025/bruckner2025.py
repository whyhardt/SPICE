"""bruckner2025: load SPICE, fit (or load) the benchmark and the GRU, and evaluate them on the update likelihood.

Every model outputs [b_t + a_hat_t, epsilon_t, lambda_t] and is scored by the authors' update likelihood
(spice_bruckner2025.update_log_likelihood), in analysis_model_evaluation's table (log likelihood per trial, AIC/BIC,
per-participant sign tests). SPICE is fitted by weinhardt2026/run.py (slurm_jobs/grid_search.sh, STUDY=bruckner2025);
the first checkpoint spice_bruckner2025_*_rs<seed>.pkl in params/ is evaluated, and SPICE is skipped without one.
The GRU (UpdateGRU) is fitted by the GRU grid search (weinhardt2026/analysis/grid_search/benchmark_grid_search.py,
--study bruckner2025); the final checkpoint of the seed in params/ (gru_bruckner2025_<grid point>_rs<seed>.pkl,
utils/final_models.py) is loaded, and --train_gru refits it at that grid point as the grid search fits it
(benchmark_grid_search.fit_final).

Usage (from the SPICE root):
    python weinhardt2026/studies/bruckner2025/bruckner2025.py [--train_benchmark] [--train_gru] [--seed 0] [--analysis]

--analysis runs the model evaluation (default: only load / fit the models).
"""

import argparse
import os
import sys
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from spice import split_data_along_blockdim
from weinhardt2026.analysis.evaluation.model_evaluation import analysis_model_evaluation
from weinhardt2026.analysis.grid_search.benchmark_grid_search import fit_final
from weinhardt2026.studies.bruckner2025.benchmarking_bruckner2025 import fit_benchmark, get_dataset, RationalResourceModel, UpdateGRU
from weinhardt2026.studies.bruckner2025 import spice_bruckner2025
from weinhardt2026.studies.bruckner2025.spice_bruckner2025 import update_log_likelihood
from weinhardt2026.utils.final_models import load_gru, seed_checkpoint
from weinhardt2026.utils.studies import load_spice


PATH_DATA = 'weinhardt2026/studies/bruckner2025/data/bruckner2025.csv'
PARAMS_DIR = 'weinhardt2026/studies/bruckner2025/params'
TEST_BLOCKS = (2, 4)    # blocks 1-2 no-push, 3-4 push: hold out one block per condition


def main(train_benchmark: bool, train_gru: bool, seed: int, analysis: bool):
    torch.manual_seed(seed)
    dataset, _ = get_dataset(path_data=PATH_DATA)
    dataset_train, dataset_test = split_data_along_blockdim(dataset, TEST_BLOCKS)
    n_participants = int(dataset.xs[..., -1].nan_to_num(-1).max().item()) + 1

    # SPICE (run.py checkpoint of the seed)
    paths_spice = sorted(glob(f'{PARAMS_DIR}/spice_bruckner2025_*_rs{seed}.pkl'))
    estimator = load_spice(paths_spice[0], spice_bruckner2025, dataset_train) if paths_spice else None
    if estimator is None:
        print(f'No SPICE checkpoint spice_bruckner2025_*_rs{seed}.pkl in {PARAMS_DIR}: SPICE is not evaluated')
    else:
        print(f'SPICE: {os.path.basename(paths_spice[0])}')
        estimator.print_spice_model()

    # Benchmark: maximum likelihood as by the authors, on the training blocks (benchmarking_bruckner2025.fit_benchmark)
    path_benchmark = f'{PARAMS_DIR}/benchmark_bruckner2025_mle_rs{seed}.pkl'
    if train_benchmark:
        torch.save(fit_benchmark(dataset_train, n_participants, seed=seed, verbose=True).state_dict(), path_benchmark)
    benchmark = RationalResourceModel(n_participants)
    benchmark.load_state_dict(torch.load(path_benchmark, map_location='cpu'))

    # GRU: the final checkpoint of this seed (selected grid point; refit on request)
    path_gru = fit_final('bruckner2025', 'gru', seed) if train_gru else seed_checkpoint('bruckner2025', 'gru', seed)
    gru = load_gru(path_gru, UpdateGRU, n_reward_features=dataset_train.n_reward_features) if path_gru else None
    if gru is None:
        print(f'No GRU checkpoint of seed {seed} in params/: the GRU is not evaluated')
    else:
        print(f'GRU: {os.path.basename(path_gru)}')

    if analysis:
        analysis_model_evaluation(
            dataset_train=dataset_train,
            dataset_test=dataset_test,
            spice_model=estimator,
            benchmark_model=benchmark,
            gru_model=gru,
            log_likelihood_fn=update_log_likelihood,
            verbose=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train_benchmark', action='store_true', help='fit the benchmark (otherwise load it)')
    parser.add_argument('--train_gru', action='store_true', help='refit the GRU (otherwise load it)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--analysis', action='store_true', help='run the model evaluation')
    args = parser.parse_args()
    main(args.train_benchmark, args.train_gru, args.seed, args.analysis)
