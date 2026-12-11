"""kolff2025: load the final SPICE and GRU group models of one seed, fit the benchmark, and evaluate them where the ape
acts next.

Data: both perspectives of every interaction (benchmarking_kolff2025.build_dataframe); the test set is fold 0 of 5
folds of whole dyads, i.e. pairings the models were never fit on. All models are group models (one parameter set
for all apes).

Benchmark: LogisticRegressionModel (benchmarking_kolff2025.py), a lag-1 logistic regression on the current event,
fitted here in closed form on the training fold.
GRU: ModelInputGRU (SPICE's inputs), fitted by the benchmark grid search (weinhardt2026/analysis/grid_search/
benchmark_grid_search.py, --study kolff2025).
SPICE (spice_kolff2025.py): fitted by weinhardt2026/run.py (slurm_jobs/grid_search.sh, STUDY=kolff2025).

The final checkpoints of the seed in params/ (<kind>_kolff2025_<grid point>_rs<seed>.pkl, utils/final_models.py) are
scored in analysis_model_evaluation's table (trial likelihood, AIC/BIC) on the trials with a target
(benchmarking_kolff2025.has_target); SPICE as its best ensemble member (highest SPICE-EQ training likelihood). A model
without a checkpoint of the seed is not evaluated. --train_gru refits the seed's GRU at the final grid point (read
from the checkpoint names) as the grid search fits it, and saves it to params/ under the final name
(benchmark_grid_search.fit_final); the benchmark is always fitted here, so there is no --train_benchmark.

Usage (from the SPICE root):
    python weinhardt2026/studies/kolff2025/kolff2025.py [--train_gru] [--seed 0] [--analysis]

--analysis runs the model evaluation (default: only load / fit the models).
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from weinhardt2026.analysis.evaluation.model_evaluation import analysis_model_evaluation
from weinhardt2026.analysis.grid_search.benchmark_grid_search import fit_final
from weinhardt2026.studies.kolff2025.benchmarking_kolff2025 import (
    LogisticRegressionModel, ModelInputGRU, evaluation_dataset, get_dataset, has_target,
)
from weinhardt2026.studies.kolff2025.simulation_kolff2025 import load_spice
from weinhardt2026.utils.final_models import load_gru, seed_checkpoint


STUDY = 'kolff2025'


def main(train_gru: bool, seed: int, analysis: bool):
    torch.manual_seed(seed)
    dataset_train, dataset_test, _ = get_dataset(test_fold=0, verbose=True)

    # SPICE (run.py checkpoint of the seed)
    path_spice = seed_checkpoint(STUDY, 'spice', seed)
    estimator = load_spice(path_spice) if path_spice else None
    if estimator is None:
        print(f'No SPICE checkpoint of seed {seed} in params/: SPICE is not evaluated')
    else:
        print(f'SPICE: {os.path.basename(path_spice)}')
        estimator.print_spice_model(participant_id=0)

    # Benchmark: closed form on the training fold
    benchmark = LogisticRegressionModel().fit(dataset_train)

    # GRU (benchmark grid search checkpoint of the seed; refit at the final grid point on request)
    path_gru = fit_final(STUDY, 'gru', seed) if train_gru else seed_checkpoint(STUDY, 'gru', seed)
    gru = load_gru(path_gru, ModelInputGRU) if path_gru else None
    if gru is None:
        print(f'No GRU checkpoint of seed {seed} in params/: the GRU is not evaluated')
    else:
        print(f'GRU: {os.path.basename(path_gru)}')

    if analysis:
        analysis_model_evaluation(
            dataset_train=evaluation_dataset(dataset_train),
            dataset_test=evaluation_dataset(dataset_test),
            spice_model=estimator,
            benchmark_model=benchmark,
            gru_model=gru,
            trial_filter=has_target,
            benchmark_group_model=True,   # lag-1 logistic regression: one parameter set for all participants
            verbose=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train_gru', action='store_true', help='refit the GRU (otherwise load it)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--analysis', action='store_true', help='run the model evaluation')
    args = parser.parse_args()
    main(args.train_gru, args.seed, args.analysis)
