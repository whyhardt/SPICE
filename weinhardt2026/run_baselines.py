"""Fit a study's benchmark or GRU: the grid search of the GRUs, and the final models of both.

A benchmark whose module has `fit_benchmark` is fitted by it (maximum likelihood, as by the study's authors). The others,
and every GRU, are fitted by gradient descent on the study's loss (Adam, full batch, EPOCHS epochs; utils/benchmarking_gru
.training). The gradient-fitted benchmarks have one fixed configuration, no grid; their default parameters are
deterministic, so every seed starts from its own random offset N(0, INIT_STD) on each (unconstrained) parameter.

    --kind gru with a grid point    -> <out_dir>/<study>/gru_<study>_<tags>_rs<seed>.pkl + .json (config, train/test loss);
                                       selection: analysis/grid_search/run_gru_grid_search.py
    --final                         -> the study's params/: the benchmark, or the GRU at the grid point of its final models
Existing fits are skipped, so an interrupted job can simply be submitted again.

Usage (from the repository root):
    python weinhardt2026/run_baselines.py --study dezfouli2019 --kind gru \\
        --embedding_size 8 --hidden_size 8 --dropout 0.1 --seeds 0 1 2
    python weinhardt2026/run_baselines.py --study dezfouli2019 --kind benchmark --final --seeds 0 1 2
"""

import argparse
import json
import os
import sys
import time
from typing import Callable

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

import torch

from spice import SpiceDataset
from weinhardt2026.utils.benchmarking_gru import training
from weinhardt2026.utils.models import GRU_TAGS, checkpoint_seed, final_checkpoints, read_tags, set_seeds, tagged_name
from weinhardt2026.utils.studies import (
    DEVICE, STUDIES, benchmark_module, build_benchmark, build_gru, load_study, study_path,
)

RUNS_DIR = os.path.join(ROOT, 'weinhardt2026', 'analysis', 'grid_search', 'runs')
EPOCHS = 1000
LEARNING_RATE = 0.01
INIT_STD = 0.5


# ── Fitting ─────────────────────────────────────────────────────────

def training_data(study: str, path_data: str = None) -> tuple[SpiceDataset, SpiceDataset]:
    """The study's training and held-out data; for `trim_long_blocks` without the trials beyond mean + 2 SD of the
    length of the training blocks.

    Args:
        study (str): Name of the study.
        path_data (str): Another CSV in the study's format (simulated data). None: the study's data.

    Returns:
        dataset_train (SpiceDataset, xs: (B_train, T, W, F)): Training data.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F)): Held-out data.
    """
    datasets = load_study(study, path_data)
    if not STUDIES[study].trim_long_blocks:
        return datasets
    n_trials = (~datasets[0].xs[:, :, 0, 0].isnan()).sum(dim=1).float()
    cutoff = int(n_trials.mean() + 2 * n_trials.std(unbiased=False))
    return tuple(SpiceDataset(dataset.xs[:, :cutoff], dataset.ys[:, :cutoff], n_reward_features=dataset.n_reward_features,
                              continuous_action=dataset.continuous_action) for dataset in datasets)


@torch.no_grad()
def mean_loss(model: torch.nn.Module, dataset: SpiceDataset, loss_fn: Callable) -> float:
    """Loss of a model over all valid steps of a dataset.

    Args:
        model (torch.nn.Module): Model.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data.
        loss_fn (Callable): (prediction, target) -> scalar.

    Returns:
        loss (float): Loss.
    """
    model.eval()
    outputs, _ = model(dataset.xs.to(DEVICE))
    valid = ~torch.isnan(dataset.xs[..., :model.n_actions].sum(dim=-1))
    return float(loss_fn(outputs[valid], dataset.ys[valid].to(DEVICE)))


def fit_by_gradient(study: str, model: torch.nn.Module, datasets: tuple, lr: float = LEARNING_RATE, scheduler: bool = False,
                    epochs: int = EPOCHS) -> tuple[torch.nn.Module, dict]:
    """Fit a model by gradient descent on the study's loss.

    Args:
        study (str): Name of the study.
        model (torch.nn.Module): Model to fit.
        datasets (tuple, xs: (B, T, W, F)): Training and held-out data.
        lr (float): Learning rate.
        scheduler (bool): Halve the learning rate when the held-out loss stops falling.
        epochs (int): Epochs.

    Returns:
        model (torch.nn.Module): The fitted model.
        losses (dict[str, float]): 'train_loss' and 'test_loss'.
    """
    loss_fn = STUDIES[study].loss_fn
    dataset_train, dataset_test = datasets
    model = training(model, torch.optim.Adam(model.parameters(), lr=lr), dataset_train, dataset_test, epochs=epochs,
                     loss_fn=loss_fn, scheduler=scheduler, device=DEVICE)
    return model, dict(train_loss=mean_loss(model, dataset_train, loss_fn), test_loss=mean_loss(model, dataset_test, loss_fn))


def fit_gru(study: str, seed: int, embedding_size: int, hidden_size: int, dropout: float, lr: float = LEARNING_RATE,
            scheduler: bool = False, epochs: int = EPOCHS, path_data: str = None) -> tuple[torch.nn.Module, dict]:
    """Fit a GRU to a study.

    Args:
        study (str): Name of the study.
        seed (int): Seed.
        embedding_size (int): Size of the participant embedding.
        hidden_size (int): Hidden units.
        dropout (float): Dropout rate.
        lr (float): Learning rate.
        scheduler (bool): Halve the learning rate when the held-out loss stops falling.
        epochs (int): Epochs.
        path_data (str): Another CSV in the study's format (simulated data). None: the study's data.

    Returns:
        model (torch.nn.Module): The fitted GRU.
        losses (dict[str, float]): 'train_loss' and 'test_loss'.
    """
    datasets = training_data(study, path_data)
    set_seeds(seed)
    model = build_gru(study, datasets[0], hidden_size, embedding_size, dropout)
    return fit_by_gradient(study, model, datasets, lr, bool(scheduler), epochs)


@torch.no_grad()
def random_start(model: torch.nn.Module) -> torch.nn.Module:
    """Move every parameter of a model by a normal draw with standard deviation INIT_STD, in place.

    Args:
        model (torch.nn.Module): Model.

    Returns:
        model (torch.nn.Module): The same model.
    """
    for parameter in model.parameters():
        parameter.add_(torch.randn_like(parameter) * INIT_STD)
    return model


def fit_benchmark(study: str, seed: int, path_data: str = None) -> tuple[torch.nn.Module, dict]:
    """Fit the study's benchmark: with its own function `fit_benchmark` if it has one, else by gradient descent from a
    random start.

    Args:
        study (str): Name of the study.
        seed (int): Seed.
        path_data (str): Another CSV in the study's format (simulated data). None: the study's data.

    Returns:
        model (torch.nn.Module): The fitted benchmark.
        losses (dict[str, float]): 'train_loss' and 'test_loss'; empty for the study's own function.
    """
    datasets = training_data(study, path_data)
    set_seeds(seed)
    module = benchmark_module(study)
    if hasattr(module, 'fit_benchmark'):
        return module.fit_benchmark(datasets[0], seed=seed, **STUDIES[study].benchmark_kwargs), {}
    return fit_by_gradient(study, random_start(build_benchmark(study, datasets[0], path_data)), datasets)


def final_gru_config(study: str) -> dict:
    """The selected grid point, read from the names of the final GRUs.

    Args:
        study (str): Name of the study.

    Returns:
        config (dict): {hyperparameter: value}.
    """
    return read_tags(final_checkpoints(study, 'gru')[0], GRU_TAGS)


# ── Saving ──────────────────────────────────────────────────────────

def fit_and_save(path: str, config: dict, fit: Callable, **kwargs) -> dict:
    """Fit a model and save it as <path>.pkl and its config, losses, number of parameters and duration as <path>.json.

    Args:
        path (str): Path without extension; its folder is created.
        config (dict): Entries to add to the json file.
        fit (Callable): Function that returns (model, losses).
        **kwargs (Any): Arguments of `fit`.

    Returns:
        result (dict): Content of the json file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    start = time.time()
    model, losses = fit(**kwargs)
    n_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    result = config | losses | dict(n_parameters=n_parameters, duration_sec=time.time() - start)
    torch.save(model.cpu().state_dict(), f'{path}.pkl')
    with open(f'{path}.json', 'w') as file:
        json.dump(result, file, indent=2)
    print(f'{os.path.basename(path)}: ' + ', '.join(f'{name} {value:.5g}' for name, value in result.items() if isinstance(value, float)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', required=True, choices=list(STUDIES))
    parser.add_argument('--kind', required=True, choices=('gru', 'benchmark'))
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--final', action='store_true', help="the final configuration, saved to the study's params/")
    parser.add_argument('--embedding_size', type=int)
    parser.add_argument('--hidden_size', type=int)
    parser.add_argument('--dropout', type=float)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--scheduler', type=int, choices=(0, 1), default=0, help='halve the lr on test loss plateaus')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--out_dir', default=RUNS_DIR)
    args = parser.parse_args()

    grid_point = {name: getattr(args, name) for name in GRU_TAGS.values()} | dict(epochs=args.epochs)
    if args.kind == 'benchmark' and not args.final:
        parser.error('the benchmarks have no grid: --kind benchmark needs --final')
    if args.kind == 'gru' and args.final:
        grid_point = final_gru_config(args.study)
    if args.kind == 'gru' and None in grid_point.values():
        parser.error('--kind gru needs --embedding_size, --hidden_size and --dropout, or --final')

    out_dir = study_path(args.study, 'params') if args.final else os.path.join(args.out_dir, args.study)
    existing = {checkpoint_seed(path) for path in final_checkpoints(args.study, args.kind, missing_ok=True)} if args.final else set()
    for seed in args.seeds:
        if args.kind == 'gru':
            name = tagged_name(f'gru_{args.study}', GRU_TAGS, grid_point, seed)
        else:
            name = f'benchmark_{args.study}_fit_rs{seed}.pkl'
        path = os.path.join(out_dir, name.removesuffix('.pkl'))
        if seed in existing or os.path.exists(f'{path}.json'):
            print(f'{name}: seed {seed} exists, skipped')
            continue
        config = dict(study=args.study, kind=args.kind, seed=seed, **(grid_point if args.kind == 'gru' else {}))
        if args.kind == 'gru':
            fit_and_save(path, config, fit_gru, study=args.study, seed=seed, **grid_point)
        else:
            fit_and_save(path, config, fit_benchmark, study=args.study, seed=seed)
