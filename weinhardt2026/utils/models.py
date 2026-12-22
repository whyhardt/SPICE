"""The fitted models of every study: checkpoints, loading, and SPICE's best ensemble member.

``weinhardt2026/studies/<study>/params/`` holds, per kind, every seed of the study's final configuration (one seed for a
benchmark fitted in closed form):
    spice_<study>_<TAGS>_rs<seed>.pkl            weinhardt2026/run.py
    benchmark_<study>_<fit>_rs<seed>.pkl         } weinhardt2026/run_baselines.py
    gru_<study>_<GRU_TAGS>_rs<seed>.pkl          }
Performance analyses use every seed. A SPICE seed is represented by one ensemble member, the one with the highest
SPICE-EQ training likelihood, which supplies both SPICE-EQ and SPICE-RNN; the members are never averaged.
"""

import inspect
import os
import pickle
import random
import re
from dataclasses import dataclass
from glob import glob
from typing import Iterator

import numpy as np
import torch

from spice import SpiceDataset, SpiceEstimator
from spice.utils.analysis.equations import get_module_matrices
from weinhardt2026.utils.scoring import log_likelihood_per_trial, predict, predict_members, session_scores
from weinhardt2026.utils.studies import build_benchmark, build_gru, build_spice, load_study, results_path, study_path

KINDS = ('benchmark', 'gru', 'spice')
MODELS = {'benchmark': ('Benchmark',), 'gru': ('GRU',), 'spice': ('SPICE-RNN', 'SPICE-EQ')}     # model names per kind


def set_seeds(seed: int):
    """Seed the random generators of Python, numpy and torch.

    Args:
        seed (int): Seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── Checkpoints ─────────────────────────────────────────────────────

def checkpoint_seed(path: str) -> int:
    """Seed in the name of a checkpoint.

    Args:
        path (str): Path that ends in _rs<seed>.pkl.

    Returns:
        seed (int): Seed.

    Raises:
        AttributeError: If the name does not end in _rs<seed>.pkl.
    """
    return int(re.search(r'_rs(\d+)\.pkl$', os.path.basename(path)).group(1))


# hyperparameters in the checkpoint names: {tag: argument} of SpiceEstimator and of run_baselines.fit_gru
SPICE_TAGS = dict(th='sindy_threshold_pruning', sw='sindy_weight', al='sindy_alpha', er='sindy_ensemble_pruning',
                  gp='gate_penalty', fp='feature_penalty', gn='gate_norm', dp='dictionary_penalty')
GRU_TAGS = dict(lr='lr', sc='scheduler', es='embedding_size', hs='hidden_size', do='dropout')


def tagged_name(prefix: str, tags: dict, hyperparameters: dict, seed: int) -> str:
    """File name with the values of the hyperparameters: <prefix>_<tag><value>_..._rs<seed>.pkl.

    Args:
        prefix (str): Start of the name.
        tags (dict): {tag: name of the hyperparameter}.
        hyperparameters (dict): {name of the hyperparameter: value}.
        seed (int): Seed.

    Returns:
        name (str): File name.
    """
    values = {tag: hyperparameters[name] for tag, name in tags.items()}
    return '_'.join([prefix, *(f'{tag}{value if isinstance(value, str) else format(value, "g")}' for tag, value in values.items()),
                     f'rs{seed}.pkl'])


def spice_checkpoint(study: str, seed: int, spice_kwargs: dict) -> str:
    """File name of a SPICE fit.

    Args:
        study (str): Name of the study.
        seed (int): Seed.
        spice_kwargs (dict): Arguments of SpiceEstimator that differ from its defaults.

    Returns:
        name (str): File name with the values of SPICE_TAGS.
    """
    defaults = {name: parameter.default for name, parameter in inspect.signature(SpiceEstimator).parameters.items()}
    return tagged_name(f'spice_{study}', SPICE_TAGS, defaults | spice_kwargs, seed)


def read_tags(path: str, tags: dict) -> dict:
    """Read the hyperparameters from the name of a checkpoint.

    Args:
        path (str): Path of the checkpoint.
        tags (dict): {tag: name of the hyperparameter}.

    Returns:
        hyperparameters (dict): {name of the hyperparameter: value as int, float or text}.
    """
    found = re.findall(rf'_({"|".join(tags)})([^_]+)(?=_)', os.path.basename(path))
    return {tags[tag]: value if value.isalpha() or value == 'l1' else float(value) if re.search(r'[.e]', value) else int(value)
            for tag, value in found}


def final_checkpoints(study: str, kind: str, missing_ok: bool = False) -> list[str]:
    """All seeds of a study's final model of one kind.

    Args:
        study (str): Name of the study.
        kind (str): 'spice', 'gru' or 'benchmark'.
        missing_ok (bool): Return an empty list if there are none.

    Returns:
        paths (list[str], n_seeds entries): Paths in params/, ordered by seed.

    Raises:
        FileNotFoundError: If there are none and `missing_ok` is False.
    """
    paths = [path for path in glob(study_path(study, 'params', f'{kind}_{study}_*.pkl')) if not path.endswith('_stage1.pkl')]
    if not paths and not missing_ok:
        raise FileNotFoundError(f'{study}: no final {kind} checkpoints in params/')
    return sorted(paths, key=checkpoint_seed)


def load_model(study: str, kind: str, path: str, dataset_train: SpiceDataset,
               path_data: str = None) -> SpiceEstimator | torch.nn.Module:
    """Load a checkpoint as the model it was fitted as. The sizes of the GRU and of SPICE's embedding are read from the
    checkpoint.

    Args:
        study (str): Name of the study.
        kind (str): 'spice', 'gru' or 'benchmark'.
        path (str): Path of the checkpoint.
        dataset_train (SpiceDataset): Training data; gives the sizes of the model.
        path_data (str): The data the model was fitted to, if not the study's.

    Returns:
        model (SpiceEstimator | torch.nn.Module): For SPICE the SpiceEstimator with every ensemble member, else the
            model in evaluation mode.
    """
    state = torch.load(path, map_location='cpu')
    if kind == 'spice':
        embedding = state['model'].get('participant_embedding.weight')
        estimator = build_spice(study, dataset_train, **({} if embedding is None else dict(embedding_size=embedding.shape[-1])))
        estimator.load_spice(path)
        return estimator
    if kind == 'gru':
        model = build_gru(study, dataset_train, hidden_size=state['gru.weight_hh_l0'].shape[1],
                          embedding_size=state['participant_embedding.weight'].shape[1])
    else:
        model = build_benchmark(study, dataset_train, path_data)
    model.load_state_dict(state)
    return model.eval()


# ── SPICE: the best ensemble member ─────────────────────────────────

class EnsembleMember:
    """One ensemble member of a SpiceEstimator, called like the estimator (outputs keep a member axis of 1)."""

    def __init__(self, estimator: SpiceEstimator, member: int):
        """Present one ensemble member of a SpiceEstimator as a model.

        Args:
            estimator (SpiceEstimator): Fitted estimator.
            member (int): Index of the member.
        """
        self.estimator = estimator
        self.member = member

    @property
    def device(self) -> torch.device:
        """Device of the estimator.

        Returns:
            device (torch.device): Device.
        """
        return self.estimator.device

    def count_parameters(self) -> torch.Tensor:
        """Active coefficients plus constants of this member.

        Returns:
            counts (torch.Tensor, float, (P, X)): Parameters per participant and experiment.
        """
        return self.estimator.count_parameters(aggregate=False)[self.member]

    def eval(self, use_sindy: bool = None) -> 'EnsembleMember':
        """Set the estimator to evaluation.

        Args:
            use_sindy (bool): Run forward passes through the equations (True) or the RNN (False). None: keep the current
                mode (the simulations call eval() on their model).

        Returns:
            self ('EnsembleMember'): This object.
        """
        if use_sindy is not None:
            self.estimator.eval(use_sindy=use_sindy)
        return self

    def __call__(self, xs: torch.Tensor,
                 state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the estimator and keep this member's outputs.

        Args:
            xs (torch.Tensor, float, (B, T, W, F)): Input features.
            state (dict[str, torch.Tensor] | None, (W, E, B, I) per state): Memory states of all members to start from.
                None: initial states.

        Returns:
            outputs (torch.Tensor, float, (1, B, T, W, A)): Outputs of this member.
            state (dict[str, torch.Tensor], float, (W, E, B, I) per state): Memory states of all members after the last
                trial.
        """
        outputs, state = self.estimator(xs, state)
        return outputs[self.member:self.member + 1], state


def member_train_loglik(study: str, estimator: SpiceEstimator, dataset_train: SpiceDataset) -> np.ndarray:
    """Training log likelihood of every member's equations.

    Args:
        study (str): Name of the study.
        estimator (SpiceEstimator): Fitted estimator.
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data.

    Returns:
        loglik (np.ndarray, float, (E,)): Log likelihood per trial.
    """
    return np.array([log_likelihood_per_trial(session_scores(study, outputs, dataset_train))
                     for outputs in predict_members(estimator, dataset_train)])


def best_member(study: str, estimator: SpiceEstimator, dataset_train: SpiceDataset) -> EnsembleMember:
    """Select the ensemble member whose equations fit the training data best.

    Args:
        study (str): Name of the study.
        estimator (SpiceEstimator): Fitted estimator.
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data.

    Returns:
        member (EnsembleMember): The selected member.
    """
    return EnsembleMember(estimator, int(np.argmax(member_train_loglik(study, estimator, dataset_train))))


# ── Fits: what the analyses score and simulate ──────────────────────

@dataclass
class Fit:
    """One model as reported: `Benchmark`, `GRU`, `SPICE-RNN` or `SPICE-EQ` of one checkpoint."""
    name: str
    seed: int
    path: str
    model: object                   # torch.nn.Module or EnsembleMember
    use_sindy: bool = None          # SPICE only
    n_parameters: np.ndarray = None # (n_participants or 1, n_experiments or 1); None: not interpretable, no AIC/BIC

    def set_mode(self):
        """Set the model to evaluation, SPICE as SPICE-RNN or SPICE-EQ (both share one estimator)."""
        self.model.eval(use_sindy=self.use_sindy) if self.use_sindy is not None else self.model.eval()

    def predict(self, dataset: SpiceDataset) -> torch.Tensor:
        """Outputs of the model for a dataset.

        Args:
            dataset (SpiceDataset, xs: (B, T, W, F)): Data.

        Returns:
            outputs (torch.Tensor, float, (B, T, W, A)): Outputs on the CPU.
        """
        return predict(self.model, dataset, self.use_sindy)


def load_fits(study: str, kind: str, path: str, dataset_train: SpiceDataset, path_data: str = None) -> list[Fit]:
    """Load the reported models of one checkpoint.

    Args:
        study (str): Name of the study.
        kind (str): 'spice', 'gru' or 'benchmark'.
        path (str): Path of the checkpoint.
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data; also selects the ensemble member of SPICE.
        path_data (str): The data the model was fitted to, if not the study's.

    Returns:
        fits (list[Fit], 1 or 2 entries): One fit; for SPICE two: SPICE-RNN and SPICE-EQ of the best member.
    """
    model = load_model(study, kind, path, dataset_train, path_data)
    common = dict(seed=checkpoint_seed(path), path=path)
    if kind == 'gru':
        return [Fit('GRU', model=model, **common)]
    if kind == 'benchmark':
        return [Fit('Benchmark', model=model, n_parameters=np.array([[float(model.count_parameters())]]), **common)]
    member = best_member(study, model, dataset_train)
    print(f'{os.path.basename(path)}: member {member.member}', flush=True)
    return [Fit('SPICE-RNN', model=member, use_sindy=False, **common),
            Fit('SPICE-EQ', model=member, use_sindy=True, n_parameters=member.count_parameters().cpu().double().numpy(), **common)]


def final_fits(study: str, dataset_train: SpiceDataset) -> Iterator[Fit]:
    """Load every seed of every final model of the study, one checkpoint after the other.

    Args:
        study (str): Name of the study.
        dataset_train (SpiceDataset, xs: (B, T, W, F)): Training data.

    Yields:
        fit (Fit): Next fit.
    """
    for kind in KINDS:
        for path in final_checkpoints(study, kind):
            yield from load_fits(study, kind, path, dataset_train)
            torch.cuda.empty_cache()


# ── Equations of the final SPICE seeds ──────────────────────────────

def seed_matrices(study: str) -> dict:
    """Equations of every final SPICE seed (``spice.utils.analysis.equations``), saved in results/seed_matrices/ and
    read from there while params/ holds the same files.

    Args:
        study (str): Name of the study.

    Returns:
        matrices (dict, {checkpoint name: {module: matrices with (P, T) entries}}): Terms, presence and coefficients of
            every module.
    """
    cache = results_path(study, 'seed_matrices', 'matrices.pkl')
    checkpoints = final_checkpoints(study, 'spice')
    if os.path.exists(cache):
        with open(cache, 'rb') as file:
            matrices = pickle.load(file)
        if list(matrices) == list(map(os.path.basename, checkpoints)):
            return matrices
    dataset_train, _ = load_study(study)
    matrices = {os.path.basename(path): get_module_matrices(load_model(study, 'spice', path, dataset_train)) for path in checkpoints}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, 'wb') as file:
        pickle.dump(matrices, file)
    return matrices
