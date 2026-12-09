"""Loading a study's data and final models for simulation, and per-member likelihoods of SPICE ensembles.

Every study has ``weinhardt2026/studies/<study>/simulation_<study>.py`` (a study sharing a directory: the
directory's, e.g. simulation_foucault2026.py, whose functions take the study's name) with
    load_dataset()             full dataset (all blocks), built as the models were trained on it
    load_models(dataset)       {'GRU': [...], 'Benchmark': [...], 'SPICE': [EnsembleMember, ...]}: one model per
                               final seed (utils/final_models.py; no benchmark: an empty list); for SPICE the
                               ensemble member with the
                               highest training likelihood (select_spice_members)
    generate(model, dataset)   one simulated run of `dataset` -> SpiceDataset
used by analysis/evaluation/run_posterior_predictive.py and analysis/validation/model_identification/generate_datasets.py.
"""

import importlib
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'weinhardt2026'))  # study modules import 'studies.<study>...' (as in run.py)

import numpy as np
import torch

from spice import SpiceDataset


def load_study_module(study: str):
    """The study's simulation module (studies/<directory>/simulation_<directory>.py), bound to the study: a shared
    directory's module takes the study's name as first argument."""
    from functools import partial
    from types import SimpleNamespace
    from weinhardt2026.utils.studies import study_directory
    directory = study_directory(study)
    module = importlib.import_module(f'weinhardt2026.studies.{directory}.simulation_{directory}')
    if directory == study:
        return module
    return SimpleNamespace(**{name: partial(getattr(module, name), study) for name in ('load_dataset', 'load_models', 'generate')})


def load_registered_dataset(study: str) -> SpiceDataset:
    """Full dataset as analysis/evaluation/run_model_evaluation.py (and run.py) builds it."""
    from weinhardt2026.utils.studies import load_dataset
    return load_dataset(study)[1]


def load_registered_models(study: str, dataset: SpiceDataset) -> dict:
    """Every final seed of GRU, benchmark and SPICE (best member per seed), built as analysis/evaluation/run_model_evaluation.py registers them."""
    from weinhardt2026.utils.studies import STUDIES as REGISTRY, load_study, load_spice
    from weinhardt2026.utils.final_models import final_checkpoints
    config = REGISTRY[study]
    n_participants, n_actions = dataset.n_participants, dataset.n_actions
    spice_module, dataset_train, _ = load_study(study)
    return {
        'GRU': [config['gru'](path, n_participants, n_actions) for path in final_checkpoints(study, 'gru')],
        'Benchmark': [] if config['benchmark'] is None else
                     [config['benchmark'](path, n_participants, n_actions) for path in final_checkpoints(study, 'benchmark')],
        'SPICE': select_spice_members(
            study, final_checkpoints(study, 'spice'), lambda path: load_spice(path, spice_module, dataset_train), dataset_train,
        ),
    }


# -------------------------------------------------------------------------------------------
# SPICE MODEL SELECTION: PER SEED, THE ENSEMBLE MEMBER WITH THE HIGHEST TRAINING LIKELIHOOD
# -------------------------------------------------------------------------------------------

class EnsembleMember:
    """One ensemble member of a SpiceEstimator, called like the estimator (outputs keep a member axis of 1)."""

    def __init__(self, estimator, member: int):
        self.estimator = estimator
        self.member = member

    @property
    def device(self):
        return self.estimator.device

    @property
    def model(self):
        return self.estimator.model

    def count_sindy_coefficients(self) -> torch.Tensor:
        """Active coefficients of this member, (n_participants, n_experiments)."""
        return self.estimator.count_sindy_coefficients(aggregate=False)[self.member]

    def count_parameters(self) -> torch.Tensor:
        """Active coefficients plus constants of this member, (n_participants, n_experiments)."""
        return self.estimator.count_parameters(aggregate=False)[self.member]

    def eval(self, use_sindy: bool = None) -> 'EnsembleMember':
        """Without `use_sindy` the current mode is kept (generation wrappers call eval() on their model)."""
        if use_sindy is not None:
            self.estimator.eval(use_sindy=use_sindy)
        return self

    def __call__(self, xs: torch.Tensor, state=None):
        outputs, state = self.estimator(xs, state)
        return outputs[self.member:self.member + 1], state


def trial_loglik(study: str, outputs: torch.Tensor, dataset: SpiceDataset) -> float:
    """Log-likelihood per trial of one model's outputs (B, T, W, A) on `dataset`.

    Discrete: mean log-probability of the chosen actions. Continuous studies: their own likelihood
    (`LOG_LIKELIHOOD_FN` of the study's SPICE module).
    """
    from weinhardt2026.utils.studies import session_nll
    nll, n_trials = session_nll(outputs, dataset, study)
    return -nll.sum().item() / n_trials.sum().item()


@torch.no_grad()
def member_train_loglik(study: str, estimator, dataset_train: SpiceDataset) -> np.ndarray:
    """Training log-likelihood per trial of every ensemble member's SPICE-EQ."""
    from weinhardt2026.utils.studies import SESSIONS_PER_PASS
    estimator.eval(use_sindy=True)
    outputs = []
    for xs in dataset_train.xs.split(SESSIONS_PER_PASS):      # sessions are independent
        estimator.model.init_state(batch_size=xs.shape[0])
        outputs.append(estimator(xs.to(estimator.device))[0].detach().cpu())
    outputs = torch.cat(outputs, dim=1)   # (E, B, T, W, A)
    return np.array([trial_loglik(study, outputs_member, dataset_train) for outputs_member in outputs])


def model_train_loglik(study: str, model: torch.nn.Module, dataset_train: SpiceDataset) -> float:
    """Training log-likelihood per trial of a benchmark or GRU."""
    from weinhardt2026.utils.studies import predict
    return trial_loglik(study, predict(model, dataset_train), dataset_train)


def best_member(study: str, estimator, dataset_train: SpiceDataset, name: str = '') -> EnsembleMember:
    """The ensemble member with the highest SPICE-EQ training likelihood; its SPICE-EQ and SPICE-RNN represent the fit."""
    loglik = member_train_loglik(study, estimator, dataset_train)
    best = int(np.argmax(loglik))
    print(f'SPICE: {name}member {best} (training log-lik. / trial {loglik[best]:.4f})')
    return EnsembleMember(estimator, best)


def select_spice_members(study: str, checkpoints: list[str], load, dataset_train: SpiceDataset) -> list[EnsembleMember]:
    """Per checkpoint (seed), the ensemble member with the highest training likelihood (load: path -> SpiceEstimator)."""
    if not checkpoints:
        raise FileNotFoundError(f'{study}: no SPICE checkpoints found')
    return [best_member(study, load(path), dataset_train, name=f'{os.path.basename(path)}, ') for path in checkpoints]


# -------------------------------------------------------------------------------------------
# DATA HELPERS (arrays are (n_sessions, n_trials), NaN = padded)
# -------------------------------------------------------------------------------------------

def valid_trials(dataset: SpiceDataset) -> np.ndarray:
    return ~torch.isnan(dataset.xs[:, :, 0, 0]).numpy()


def choices_and_rewards(dataset: SpiceDataset) -> tuple[np.ndarray, np.ndarray]:
    """Chosen action index and the scalar reward (sum over the reward columns), NaN where padded."""
    xs = dataset.xs[:, :, 0]
    n_actions = dataset.n_actions
    valid = valid_trials(dataset)
    choices = xs[..., :n_actions].argmax(dim=-1).float().numpy()
    rewards = xs[..., n_actions:n_actions + dataset.n_reward_features].nan_to_num(0.).sum(dim=-1).numpy()
    choices[~valid] = np.nan
    rewards[~valid] = np.nan
    return choices, rewards
