"""Fit SPICE (both training stages) to a study, or to any CSV with a given SPICE module.

A study (config_<study>.py) brings its data, held-out blocks, SPICE module and fit settings; every option below
overrides them. Settings: SpiceEstimator defaults < FIT_DEFAULTS < the study's spice_kwargs < command line. The checkpoint
is named after its hyperparameters (utils/models.spice_checkpoint) and saved to the study's params/, whose spice_* files
are the study's final models; --params_dir redirects other fits.

Usage (from the repository root):
    python weinhardt2026/run.py --study dezfouli2019 --seed 0
    python weinhardt2026/run.py --study dezfouli2019 --seed 0 --gate_penalty 0.001 --params_dir <folder>
    python weinhardt2026/run.py --study weber2024 --seed 0 --resume          # stage 2 only, from <checkpoint>_stage1.pkl
    python weinhardt2026/run.py --module spice.precoded.choice --data <csv> --model <checkpoint>.pkl --seed 0
Scores of a fit: analysis/evaluation/run_study_evaluation.py --study <study> --spice <checkpoint>.
"""

import argparse
import importlib
import os
import sys
from types import ModuleType

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from spice import SpiceDataset, SpiceEstimator, csv_to_dataset
from weinhardt2026.utils.models import set_seeds, spice_checkpoint
from weinhardt2026.utils.studies import STUDIES, load_study, spice_estimator, spice_module, study_path, study_spice_kwargs

# how the paper's fits differ from the SpiceEstimator defaults
FIT_DEFAULTS = dict(epochs=1000, warmup_steps=500, bootstrap=False, gate_norm='log', dictionary_penalty=1e-2,
                    dictionary_bias=True, compiled_forward=True, verbose=True)

# SpiceEstimator arguments settable from the command line (documented there)
OPTIONS = dict(
    epochs=int, warmup_steps=int, learning_rate=float, ensemble_size=int, embedding_size=int, bootstrap=bool,
    subblock_trials=int, subblock_warmup=int, checkpoint_trials=bool, compiled_forward=bool,
    feature_penalty=float, gate_penalty=float, gate_norm=str, dictionary_penalty=float, dictionary_bias=bool, module_gate=bool,
    sindy_weight=float, sindy_alpha=float, sindy_library_polynomial_degree=int, sindy_pruning_frequency=int,
    sindy_threshold_pruning=float, sindy_ensemble_pruning=float, sindy_pruning_terms=int, sindy_refit=bool,
    sindy_shooting_steps=int, sindy_refit_epochs=int,
)


def fit(module: ModuleType, dataset_train: SpiceDataset, dataset_test: SpiceDataset, path: str, seed: int,
        resume: bool = False, **spice_kwargs) -> SpiceEstimator:
    """Fit the SPICE model of a module and save it.

    Args:
        module (ModuleType): Module with SpiceModel and CONFIG.
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F)): Held-out data, scored during the training.
        path (str): Path of the checkpoint (.pkl); its folder is created.
        seed (int): Seed.
        resume (bool): Start with Stage 2 from the Stage 1 checkpoint of an earlier run (<path>_stage1.pkl).
        **spice_kwargs (Any): Arguments of SpiceEstimator that replace FIT_DEFAULTS.

    Returns:
        estimator (SpiceEstimator): The fitted estimator.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    set_seeds(seed)
    if resume:
        spice_kwargs['epochs'] = 0
    estimator = spice_estimator(module, dataset_train, save_path_spice=path, **(FIT_DEFAULTS | spice_kwargs))
    if resume:
        estimator.load_spice(path.removesuffix('.pkl') + '_stage1.pkl')
    estimator.fit(dataset_train.xs, dataset_train.ys, dataset_test.xs, dataset_test.ys)
    return estimator


def fit_study(study: str, seed: int, path: str = None, params_dir: str = None, path_data: str = None,
              resume: bool = False, **spice_kwargs) -> SpiceEstimator:
    """Fit a study with its own settings (``fit``).

    Args:
        study (str): Name of the study.
        seed (int): Seed.
        path (str): Path of the checkpoint. None: named after the hyperparameters, in `params_dir`.
        params_dir (str): Folder of the checkpoint. None: params/ of the study.
        path_data (str): Another CSV in the study's format (simulated data). None: the study's data.
        resume (bool): Start with Stage 2 from the Stage 1 checkpoint of an earlier run.
        **spice_kwargs (Any): Arguments of SpiceEstimator that replace the study's.

    Returns:
        estimator (SpiceEstimator): The fitted estimator.
    """
    spice_kwargs = study_spice_kwargs(study) | spice_kwargs
    path = path or os.path.join(params_dir or study_path(study, 'params'),
                                spice_checkpoint(study, seed, FIT_DEFAULTS | spice_kwargs))
    return fit(spice_module(study), *load_study(study, path_data), path, seed, resume, **spice_kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--study', choices=list(STUDIES))
    source.add_argument('--module', help='module with SpiceModel and CONFIG; needs --data and --model, no held-out blocks')
    parser.add_argument('--data', help='CSV (with --study: another one in the format of the study)')
    parser.add_argument('--model', help='checkpoint to save (default: named after the hyperparameters)')
    parser.add_argument('--params_dir', help="folder of the named checkpoint (default: the study's params/)")
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--resume', action='store_true', help='stage 2 only, from the saved stage 1 checkpoint')
    for name, kind in OPTIONS.items():
        parser.add_argument(f'--{name}', default=argparse.SUPPRESS,
                            **(dict(action=argparse.BooleanOptionalAction) if kind is bool else dict(type=kind)))
    args = vars(parser.parse_args())
    study, module, data, model, params_dir, seed, resume = (
        args.pop(name) for name in ('study', 'module', 'data', 'model', 'params_dir', 'seed', 'resume'))

    if study:
        fit_study(study, seed, model, params_dir, data, resume, **args)
    else:
        if not (data and model):
            parser.error('--module needs --data and --model')
        dataset = csv_to_dataset(file=data)
        dataset.normalize_rewards()
        fit(importlib.import_module(module), dataset, dataset, model, seed, resume, **args)
