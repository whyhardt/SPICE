"""bustamante2023: load the final SPICE, benchmark and GRU models of one seed and evaluate them on the choice likelihood.

Benchmark: EffortCostMVTModel (benchmarking_bustamante2023.py), the marginal value theorem with effort
costs (Bustamante et al., 2023, Eqs. 2-5).
GRU: GRUModel with a participant embedding.

The benchmark is fitted with one fixed configuration (cross entropy, Adam, lr 0.01, no lr scheduler, 1000 epochs;
benchmark_grid_search.BENCHMARK_CONFIG), the GRU by the benchmark grid search (weinhardt2026/analysis/grid_search/
benchmark_grid_search.py, --study bustamante2023), SPICE by weinhardt2026/run.py (slurm_jobs/grid_search.sh, STUDY=bustamante2023).
Here the final checkpoints of the seed in params/ (<kind>_bustamante2023_<grid point>_rs<seed>.pkl, utils/final_models.py)
are loaded as the registry builds them (utils/studies.py) on the split SPICE was trained on, and scored in
analysis_model_evaluation's table (trial likelihood, AIC/BIC, per-participant sign tests); SPICE as its best ensemble
member (highest SPICE-EQ training likelihood). A model without a checkpoint of the seed is not evaluated.
--train_benchmark refits the seed's benchmark with that configuration, --train_gru the seed's GRU at the final grid
point (read from the checkpoint names); both are saved to params/ (benchmark_grid_search.fit_final).

Usage (from the SPICE root):
    python weinhardt2026/studies/bustamante2023/bustamante2023.py [--train_benchmark] [--train_gru] [--seed 0] [--analysis]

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
from weinhardt2026.utils.final_models import seed_checkpoint
from weinhardt2026.utils.studies import STUDIES, load_spice, load_study


STUDY = 'bustamante2023'


def main(train_benchmark: bool, train_gru: bool, seed: int, analysis: bool):
    torch.manual_seed(seed)
    spice_module, dataset_train, dataset_test = load_study(STUDY)

    # SPICE (run.py checkpoint of the seed)
    path_spice = seed_checkpoint(STUDY, 'spice', seed)
    estimator = load_spice(path_spice, spice_module, dataset_train) if path_spice else None
    if estimator is None:
        print(f'No SPICE checkpoint of seed {seed} in params/: SPICE is not evaluated')
    else:
        print(f'SPICE: {os.path.basename(path_spice)}')
        estimator.print_spice_model()

    # Benchmark and GRU (benchmark grid search checkpoints of the seed; refit at the final grid point on request)
    models = {}
    for kind, train in (('benchmark', train_benchmark), ('gru', train_gru)):
        path = fit_final(STUDY, kind, seed) if train else seed_checkpoint(STUDY, kind, seed)
        if path is None:
            print(f'No {kind} checkpoint of seed {seed} in params/: the {kind} is not evaluated')
            models[kind] = None
        else:
            print(f'{kind}: {os.path.basename(path)}')
            models[kind] = STUDIES[STUDY][kind](path, dataset_train.n_participants, dataset_train.n_actions)

    if analysis:
        analysis_model_evaluation(
            dataset_train=dataset_train,
            dataset_test=dataset_test,
            spice_model=estimator,
            benchmark_model=models['benchmark'],
            gru_model=models['gru'],
            verbose=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train_benchmark', action='store_true', help='refit the benchmark (otherwise load it)')
    parser.add_argument('--train_gru', action='store_true', help='refit the GRU (otherwise load it)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--analysis', action='store_true', help='run the model evaluation')
    args = parser.parse_args()
    main(args.train_benchmark, args.train_gru, args.seed, args.analysis)
