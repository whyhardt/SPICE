"""Fit SPICE, the benchmark and the GRU to the simulated datasets of generate_datasets.py.

The simulated CSVs are in the study's format, so every fit runs exactly as on the real data (run.py, run_baselines.py),
with the hyperparameters of the study's final models. The seeds (default 10-19) differ from those of the final models.
SPICE is fitted on the cluster (slurm_jobs/confusion_matrix.sh, one job per fit); the other two are fast enough for a
local run. A benchmark fitted in closed form (a single final checkpoint) is fitted with the first seed only.

Saved to <out_dir>/<study>/<fitter>_<study>_sim<generator>_rs<seed>.{pkl,json} (default out_dir: runs/ in this folder). The
json is written once the fit is complete; fits with a json are skipped, so an interrupted run can simply be repeated.

Usage (from the repository root):
    python weinhardt2026/analysis/validation/model_identification/fit_confusion_matrix.py --fitters benchmark gru
    python weinhardt2026/analysis/validation/model_identification/fit_confusion_matrix.py dezfouli2019 \\
        --generators benchmark --fitters spice --seeds 10
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)

from weinhardt2026.analysis.validation.model_identification.generate_datasets import DATA_DIR, dataset_path
from weinhardt2026.run import fit_study
from weinhardt2026.run_baselines import final_gru_config, fit_and_save, fit_benchmark, fit_gru
from weinhardt2026.utils.models import KINDS, SPICE_TAGS, final_checkpoints, read_tags
from weinhardt2026.utils.studies import analysis_settings, run_studies

RUNS_DIR = os.path.join(ROOT, 'weinhardt2026', 'analysis', 'validation', 'model_identification', 'runs')


def fit_spice(path: str, config: dict, study: str, seed: int, path_data: str) -> None:
    """Fit SPICE with the hyperparameters of the study's final models and save the fit as <path>.pkl and <path>.json.

    Args:
        path (str): Path without extension.
        config (dict): Entries to add to the json file.
        study (str): Name of the study.
        seed (int): Seed.
        path_data (str): Simulated data in the study's format.
    """
    hyperparameters = read_tags(final_checkpoints(study, 'spice')[0], SPICE_TAGS)
    start = time.time()
    fit_study(study, seed, f'{path}.pkl', path_data=path_data, **hyperparameters)
    with open(f'{path}.json', 'w') as file:
        json.dump(config | hyperparameters | dict(duration_sec=time.time() - start), file, indent=2)


def fit_run(study: str, generator: str, fitter: str, seed: int, data_dir: str = DATA_DIR, out_dir: str = RUNS_DIR) -> None:
    """Fit one model with one seed to the dataset simulated by one generator; skipped if its json file exists.

    Args:
        study (str): Name of the study.
        generator (str): Model that simulated the data: 'spice', 'gru' or 'benchmark'.
        fitter (str): Model to fit: 'spice', 'gru' or 'benchmark'.
        seed (int): Seed.
        data_dir (str): Folder of the simulated data.
        out_dir (str): Folder of the fits.

    Raises:
        FileNotFoundError: If the simulated data are missing.
    """
    path = os.path.join(out_dir, study, f'{fitter}_{study}_sim{generator}_rs{seed}')
    path_data = dataset_path(data_dir, study, generator)
    if os.path.exists(f'{path}.json'):
        print(f'{os.path.basename(path)} exists, skipped')
        return
    if not os.path.exists(path_data):
        raise FileNotFoundError(f'{path_data}: run generate_datasets.py first')
    config = dict(study=study, generator=generator, fitter=fitter, seed=seed)
    if fitter == 'spice':
        fit_spice(path, config, study, seed, path_data)
    elif fitter == 'gru':
        grid_point = final_gru_config(study)
        fit_and_save(path, config | grid_point, fit_gru, study=study, seed=seed, path_data=path_data, **grid_point)
    else:
        fit_and_save(path, config, fit_benchmark, study=study, seed=seed, path_data=path_data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    parser.add_argument('--generators', nargs='+', default=KINDS, choices=KINDS, help='models the data were simulated from')
    parser.add_argument('--fitters', nargs='+', required=True, choices=KINDS, help='models to fit')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10, 20)))
    parser.add_argument('--data_dir', default=DATA_DIR)
    parser.add_argument('--out_dir', default=RUNS_DIR)
    args = parser.parse_args()

    def fit_all(study: str) -> None:
        """Fit all requested models, generators and seeds of a study, one after the other. A closed-form benchmark is
        fitted with one seed only.

        Args:
            study (str): Name of the study.
        """
        analysis_settings(study, 'SIMULATED_DATA')      # studies without it are skipped
        for fitter in args.fitters:
            closed_form = fitter == 'benchmark' and len(final_checkpoints(study, 'benchmark')) == 1
            for generator in args.generators:
                for seed in args.seeds[:1] if closed_form else args.seeds:
                    fit_run(study, generator, fitter, seed, args.data_dir, args.out_dir)

    run_studies(fit_all, args.studies)
