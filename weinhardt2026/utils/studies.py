"""The paper's studies: the folders listed in ``weinhardt2026/registered_studies.py``. This file holds no study names.

Everything specific to a study is in its folder, ``weinhardt2026/studies/<folder>/``:
    config_<folder>.py          STUDIES = {study: Study(...)} (utils/study.py): data, held-out blocks, loss, likelihood, models,
                                fit settings
    data_<folder>.py            raw files -> CSV (run as a script) -> the dataset the models see (used by the config);
                                left out if the CSV needs neither
    spice_<folder>.py           the SPICE model: SpiceModel, CONFIG and the model's constants
    data/<study>.csv            the data; params/<kind>_<study>_*.pkl the final checkpoints (utils/models.py)
    benchmarking_<folder>.py    the benchmark, the GRU if it is not the plain GRUModel, the simulation
                                (generate_behavior, utils/task.py) and, for a benchmark fitted by maximum likelihood,
                                fit_benchmark(dataset_train, seed, **benchmark_kwargs)
    analysis_<folder>.py        settings of the paper analyses, each optional (a study without one is left out of that
                                analysis): PREDICTIVE_CHECKS (utils/statistics.py), CRITERIA, DYNAMICS_LEVELS and
                                participant_data(df) (discovery/run_mechanism_tree.py), TASK_UNITS
                                (evaluation/run_task_unit_evaluation.py), SIMULATED_DATA (utils/study.py;
                                validation/model_identification/)
A folder can hold several datasets with the same models (foucault2026's two environments): one entry in STUDIES each,
named <folder>_<dataset>; their results go to ``results/<analysis>/<dataset>/``.
"""

import dataclasses
import importlib
import os
import traceback
from types import ModuleType
from typing import Any, Callable

import pandas as pd
import torch

from spice import SpiceDataset, SpiceEstimator, csv_to_dataset, split_data_along_blockdim
from weinhardt2026.registered_studies import REGISTERED_STUDIES
from weinhardt2026.utils.benchmarking_gru import GRUModel
from weinhardt2026.utils.study import Study

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
STUDIES_DIR = os.path.join(ROOT, 'weinhardt2026', 'studies')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── Registered studies ──────────────────────────────────────────────

def _module(directory: str, kind: str) -> ModuleType:
    """Import one file of a study folder.

    Args:
        directory (str): Folder in studies/.
        kind (str): First part of the file name: 'config', 'data', 'spice', 'benchmarking' or 'analysis'.

    Returns:
        module (ModuleType): weinhardt2026/studies/<directory>/<kind>_<directory>.py.
    """
    return importlib.import_module(f'weinhardt2026.studies.{directory}.{kind}_{directory}')


def _registered() -> dict[str, Study]:
    """Load the configs of all registered studies.

    Returns:
        studies (dict[str, Study], one entry per study): Config of every study, in the order of registered_studies.py. A
            folder whose config cannot be loaded is reported and left out, so that the other studies still run.
    """
    studies = {}
    for directory in REGISTERED_STUDIES:
        try:
            config = _module(directory, 'config').STUDIES
        except Exception as error:
            print(f'[skipped] {directory}: {type(error).__name__}: {error}', flush=True)
            continue
        studies |= {name: dataclasses.replace(study, directory=directory) for name, study in config.items()}
    return studies


STUDIES = _registered()


class NotDefined(Exception):
    """The study has no settings for an analysis."""


def analysis_settings(study: str, name: str, **default) -> Any:
    """Read a setting from the study's analysis_<folder>.py.

    Args:
        study (str): Name of the study.
        name (str): Name of the setting.
        **default (Any): `default=...`: returned if the setting is not defined.

    Returns:
        setting (Any): The setting, or the default.

    Raises:
        NotDefined: If the setting is not defined and no default is given; ``run_studies`` then skips the study.
    """
    directory = STUDIES[study].directory
    settings = _module(directory, 'analysis')
    if not hasattr(settings, name) and 'default' not in default:
        raise NotDefined(f'no {name} in analysis_{directory}.py')
    return getattr(settings, name, default.get('default'))


def run_studies(analysis: Callable, requested: list[str] = None) -> dict:
    """Run an analysis for several studies. A study that fails does not stop the others: its error is printed and it is
    left out of the result; a study without the needed settings is reported as skipped.

    Args:
        analysis (Callable): Function (study) -> result.
        requested (list[str]): Names of the studies. None or empty: all registered studies.

    Returns:
        results (dict, one entry per successful study): Result of every study.

    Raises:
        SystemExit: If a requested study is unknown, or studies failed and none succeeded.
    """
    unknown = set(requested or []) - set(STUDIES)
    if unknown:
        raise SystemExit(f'unknown studies {", ".join(sorted(unknown))}; known: {", ".join(STUDIES)}')
    results, log = {}, []
    for study in requested or STUDIES:
        try:
            results[study] = analysis(study)
        except NotDefined as reason:
            log.append(f'[skipped] {study}: {reason}')
        except Exception as error:
            traceback.print_exc()
            log.append(f'[failed]  {study}: {type(error).__name__}: {error}')
    for line in log:
        print(line, flush=True)
    if not results and any(line.startswith('[failed]') for line in log):
        raise SystemExit(1)
    return results


# ── Paths and modules ───────────────────────────────────────────────

def study_path(study: str, *parts: str) -> str:
    """Path in the folder of a study.

    Args:
        study (str): Name of the study.
        *parts (): Parts of the path below the folder.

    Returns:
        path (str): weinhardt2026/studies/<directory>/<parts>.
    """
    return os.path.join(STUDIES_DIR, STUDIES[study].directory, *parts)


def data_path(study: str) -> str:
    """Path of the study's data.

    Args:
        study (str): Name of the study.

    Returns:
        path (str): weinhardt2026/studies/<directory>/data/<study>.csv.
    """
    return study_path(study, 'data', f'{study}.csv')


def results_path(study: str, analysis: str, *parts: str) -> str:
    """Path in the results of a study.

    Args:
        study (str): Name of the study.
        analysis (str): Name of the analysis.
        *parts (): Parts of the path below the analysis.

    Returns:
        path (str): weinhardt2026/studies/<directory>/results/<analysis>/[<dataset>/]<parts>; <dataset> only if the
            folder holds several datasets.
    """
    dataset = study[len(STUDIES[study].directory) + 1:]       # '' unless the folder holds several datasets
    return study_path(study, 'results', analysis, *([dataset] if dataset else []), *parts)


def spice_module(study: str) -> ModuleType:
    """Import the SPICE model of a study.

    Args:
        study (str): Name of the study.

    Returns:
        module (ModuleType): spice_<directory>.py.
    """
    return _module(STUDIES[study].directory, 'spice')


def benchmark_module(study: str) -> ModuleType:
    """Import the benchmark of a study.

    Args:
        study (str): Name of the study.

    Returns:
        module (ModuleType): benchmarking_<directory>.py.
    """
    return _module(STUDIES[study].directory, 'benchmarking')


# ── Data ────────────────────────────────────────────────────────────

def load_dataset(study: str, path_data: str = None) -> SpiceDataset:
    """Load all blocks of a study, prepared as its config says. Slow datasets are read from their saved copy
    (`dataset_cache`) while it is newer than the CSV.

    Args:
        study (str): Name of the study.
        path_data (str): Another CSV in the study's format (simulated data). None: the study's data.

    Returns:
        dataset (SpiceDataset, xs: (B, T, W, F), ys: (B, T, W, A)): All sessions.
    """
    config, path = STUDIES[study], path_data or data_path(study)
    cache = f'{path[:-len(".csv")]}_{config.dataset_cache}.pt' if path_data is None and config.dataset_cache else None
    if cache is not None and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        xs, ys = torch.load(cache)
        return SpiceDataset(xs, ys, n_reward_features=0)

    data = pd.read_csv(path, low_memory=False)
    if config.prepare_dataframe is not None:
        data = config.prepare_dataframe(data)
    dataset = csv_to_dataset(file=data, **config.data_kwargs)
    if config.normalize_rewards:
        dataset.normalize_rewards()
    if config.prepare_dataset is not None:
        dataset = config.prepare_dataset(dataset)
    if cache is not None:
        torch.save((dataset.xs, dataset.ys), cache)
    return dataset


def study_test_blocks(study: str) -> list:
    """Held-out blocks of a study.

    Args:
        study (str): Name of the study.

    Returns:
        blocks (list[int]): Block ids.
    """
    blocks = STUDIES[study].test_blocks
    return list(blocks(pd.read_csv(data_path(study))) if callable(blocks) else blocks)


def load_study(study: str, path_data: str = None) -> tuple[SpiceDataset, SpiceDataset]:
    """Load a study split into its training and held-out blocks.

    Args:
        study (str): Name of the study.
        path_data (str): Another CSV in the study's format (simulated data). None: the study's data.

    Returns:
        dataset_train (SpiceDataset, xs: (B_train, T, W, F)): Training sessions.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F)): Held-out sessions.
    """
    return split_data_along_blockdim(load_dataset(study, path_data), study_test_blocks(study))


# ── Building models ─────────────────────────────────────────────────

def n_parameter_sets(study: str, dataset: SpiceDataset) -> int:
    """Number of participants with their own parameters.

    Args:
        study (str): Name of the study.
        dataset (SpiceDataset): Data of the study.

    Returns:
        n_parameter_sets (int): 1 for a group model, else the number of participants.
    """
    return 1 if STUDIES[study].group_model else dataset.n_participants


def build_benchmark(study: str, dataset: SpiceDataset, path_data: str = None) -> torch.nn.Module:
    """Create the study's benchmark model with its initial parameters.

    Args:
        study (str): Name of the study.
        dataset (SpiceDataset): Data of the study; gives the number of participants.
        path_data (str): CSV for benchmarks that read the data themselves. None: the study's data.

    Returns:
        model (torch.nn.Module): The benchmark model.
    """
    config = STUDIES[study]
    kwargs = dict(config.benchmark_kwargs)
    if config.benchmark_reads_data:
        kwargs['path_data'] = path_data or data_path(study)
    return getattr(benchmark_module(study), config.benchmark)(n_participants=n_parameter_sets(study, dataset), **kwargs)


def build_gru(study: str, dataset: SpiceDataset, hidden_size: int, embedding_size: int, dropout: float = 0.) -> torch.nn.Module:
    """Create a GRU for the study: its own class, or GRUModel.

    Args:
        study (str): Name of the study.
        dataset (SpiceDataset): Data of the study; gives the number of participants.
        hidden_size (int): Hidden units.
        embedding_size (int): Size of the participant embedding.
        dropout (float): Dropout rate.

    Returns:
        model (torch.nn.Module): The untrained GRU.
    """
    config = STUDIES[study]
    gru_class = GRUModel if config.gru is None else getattr(benchmark_module(study), config.gru)
    return gru_class(n_participants=n_parameter_sets(study, dataset), hidden_size=hidden_size,
                     embedding_size=embedding_size, dropout=dropout, **config.gru_kwargs)


def spice_estimator(spice_module: ModuleType, dataset_train: SpiceDataset, **overrides) -> SpiceEstimator:
    """Create the SpiceEstimator of a SPICE module for a dataset.

    Args:
        spice_module (ModuleType): Module with SpiceModel and CONFIG.
        dataset_train (SpiceDataset): Training data; gives the numbers of actions, participants, experiments and
            rewards.
        **overrides (Any): Arguments of SpiceEstimator that replace or add to these.

    Returns:
        estimator (SpiceEstimator): The untrained estimator.
    """
    n_actions = dataset_train.ys.shape[-1]
    kwargs = dict(
        spice_class=spice_module.SpiceModel,
        spice_config=spice_module.CONFIG,
        n_actions=n_actions,
        n_items=n_actions,
        n_participants=len(dataset_train.xs[..., -1].unique()),
        n_experiments=len(dataset_train.xs[..., -2].unique()),
        n_reward_features=dataset_train.n_reward_features,
        compiled_forward=False,
        device=DEVICE,
    )
    return SpiceEstimator(**(kwargs | overrides))


def study_spice_kwargs(study: str) -> dict:
    """Arguments of SpiceEstimator that the study sets.

    Args:
        study (str): Name of the study.

    Returns:
        spice_kwargs (dict): Loss, number of participants of a group model and the config's `spice_kwargs`.
    """
    config = STUDIES[study]
    return dict(loss_fn=config.loss_fn) | (dict(n_participants=1) if config.group_model else {}) | config.spice_kwargs


def build_spice(study: str, dataset_train: SpiceDataset, **overrides) -> SpiceEstimator:
    """Create the study's SpiceEstimator with the study's arguments.

    Args:
        study (str): Name of the study.
        dataset_train (SpiceDataset): Training data.
        **overrides (Any): Arguments of SpiceEstimator that replace the study's.

    Returns:
        estimator (SpiceEstimator): The untrained estimator.
    """
    return spice_estimator(spice_module(study), dataset_train, **(study_spice_kwargs(study) | overrides))
