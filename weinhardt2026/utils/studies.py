"""The paper's studies: registry, data and model loading, and per-session scores.

``STUDIES`` holds per study its label, test blocks, ``csv_to_dataset`` arguments and the
loaders of its benchmark and GRU checkpoints (path, n_participants, n_actions -> model; benchmark None: the study has
no benchmark, weber2024 at frame resolution);
``GROUP_STUDIES`` the studies fitted with one group model (kolff2025).

A study is usually its own directory ``weinhardt2026/studies/<study>/`` with ``data/<study>.csv``, the modules
``spice_<study>.py`` / ``simulation_<study>.py`` and the checkpoints ``params/<kind>_<study>_*.pkl``. A study can
instead be one dataset of a shared directory (``directory``: foucault2026's two environments, ``foucault2026_<environment>``):
its data and checkpoints keep the study's name, the modules are the directory's, and its results go to
``results/<analysis>/<environment>/``. ``checkpoints`` narrows a kind's checkpoints to one pattern where params/
holds several models of that kind (``study_path``, ``results_path``, ``spice_module_name``, ``checkpoint_pattern``). Data and SPICE
estimators are rebuilt exactly as ``slurm_jobs/grid_search.sh`` -> ``weinhardt2026/run.py``
built them, so every analysis scores the models on the split they were trained on.
"""

import importlib
import os
import sys

import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'weinhardt2026'))  # study modules are imported as 'studies.<study>...' (as in run.py)

from spice import SpiceEstimator, csv_to_dataset, split_data_along_blockdim
from spice.resources.spice_training import cross_entropy_loss
from weinhardt2026.utils.final_models import load_gru

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPS = 1e-9


# ── Study configuration ─────────────────────────────────────────────
# data_kwargs / test_blocks mirror slurm_jobs/grid_search.sh; the benchmark / GRU kwargs mirror
# analysis/grid_search/benchmark_grid_search.py. benchmark / gru: (path, n_participants, n_actions) -> model

def _benchmark(module_name, class_name, **kwargs):
    def build(path, n_participants, n_actions):
        module = importlib.import_module(module_name)
        model = getattr(module, class_name)(n_participants=n_participants, **kwargs)
        model.load_state_dict(torch.load(path, map_location='cpu'))
        return model
    return build


def _gru(module_name=None, class_name=None, **kwargs):
    """GRUModel, or a study's own GRU class (`module_name.class_name`, e.g. with the benchmark's output structure);
    hidden size and participant embedding are read from the checkpoint (final_models.load_gru)."""
    def build(path, n_participants, n_actions):
        if module_name is not None:
            kwargs['gru_class'] = getattr(importlib.import_module(module_name), class_name)
        return load_gru(path, **kwargs)
    return build


def study_directory(study):
    """The study's directory under weinhardt2026/studies/ (its own name unless it shares one)."""
    return STUDIES.get(study, {}).get('directory', study)


def study_variant(study):
    """The dataset within a shared directory (foucault2026_changepoint -> 'changepoint'), else None."""
    directory = study_directory(study)
    return None if directory == study else study[len(directory) + 1:]


def study_path(study, *parts):
    """weinhardt2026/studies/<directory>/<parts>."""
    return os.path.join(ROOT, 'weinhardt2026', 'studies', study_directory(study), *parts)


def results_path(study, analysis, *parts):
    """weinhardt2026/studies/<directory>/results/<analysis>/[<environment>/]<parts>."""
    variant = study_variant(study)
    return study_path(study, 'results', analysis, *([variant] if variant else []), *parts)


def spice_module_name(study, package='studies'):
    """The SPICE module of the study ('studies.<directory>.spice_<directory>', as run.py imports it)."""
    directory = study_directory(study)
    return f'{package}.{directory}.spice_{directory}'


def checkpoint_pattern(study, kind):
    """Glob of the study's final `kind` checkpoints: params/<kind>_<study>_<pattern>.pkl (pattern '*' by default)."""
    pattern = STUDIES.get(study, {}).get('checkpoints', {}).get(kind, '*')
    return study_path(study, 'params', f'{kind}_{study}_{pattern}.pkl')



def _foucault2026(environment, learner, label):
    """One environment of foucault2026 (location only: the learning rule). The benchmark is the environment-matched
    learner scored on the location (`*_location` checkpoints of foucault2026.py)."""
    return dict(
        label=label,
        directory='foucault2026',
        test_blocks=(3, 6, 9, 12),
        data_kwargs={"df_participant_id": "participant", "df_experiment_id": "experiment",
                     "df_choice": ["paddle_sin", "paddle_cos"], "df_feedback": ["beam_sin", "beam_cos"],
                     "df_block": "block",
                     "additional_inputs": ["wide", "wide_next", "ideal_wide_change_point", "ideal_wide_random_walk",
                                           "hmean", "hsd", "ideal_loc_change_point", "ideal_loc_random_walk"],
                     "continuous_action": True},
        # outputs [sin, cos (target), P(move), kappa_move] (spice_foucault2026.location_log_likelihood)
        benchmark=_benchmark('weinhardt2026.studies.foucault2026.benchmarking_foucault2026', 'BayesianObserverModel',
                             learner=learner, width=False),
        gru=_gru('weinhardt2026.studies.foucault2026.benchmarking_foucault2026', 'CaughtResponseGRU'),
        checkpoints={'benchmark': f'{learner}_location_rs*'},
    )

STUDIES = {
    'dezfouli2019': dict(
        label='Two-Armed Bandit\n(Dezfouli 2019)',
        test_blocks=(3, 6, 9),
        data_kwargs={},
        benchmark=_benchmark('weinhardt2026.studies.dezfouli2019.benchmarking_dezfouli2019', 'GQLModel', batch_first=True),
        gru=_gru(n_actions=2, additional_inputs=2),
    ),
    'ganesh2024a': dict(
        label='Perceptual Bandit\n(Ganesh 2024)',
        test_blocks=(3, 6, 9),
        data_kwargs={"df_participant_id": "subjID", "df_choice": "choice", "df_feedback": "reward",
                     "df_block": "blocks", "additional_inputs": ["contrast_difference"]},
        benchmark=_benchmark('weinhardt2026.studies.ganesh2024a.benchmarking_ganesh2024a', 'BayesianModel', batch_first=True),
        gru=_gru(n_actions=2, additional_inputs=2),
    ),
    'eckstein2026': dict(
        label='Four-Armed Bandit\n(Eckstein 2026)',
        test_blocks=(2,),
        data_kwargs={},
        benchmark=_benchmark('weinhardt2026.studies.eckstein2026.benchmarking_eckstein2026', 'BestRLModel',
                             n_actions=4, batch_first=True),
        gru=_gru(n_actions=4, additional_inputs=2),
    ),
    'bustamante2023': dict(
        label='Patch Foraging\n(Bustamante 2023)',
        test_blocks=(3, 6),
        data_kwargs={"df_participant_id": "subject_id", "df_choice": "decision", "df_feedback": "reward",
                     "df_block": "overall_round", "additional_inputs": ["harvest_duration", "travel_duration", "is_msit", "is_high"]},
        benchmark=_benchmark('weinhardt2026.studies.bustamante2023.benchmarking_bustamante2023',
                             'EffortCostMVTModel', batch_first=True),
        gru=_gru(n_actions=2, additional_inputs=4, additional_inputs_scale=(10., 10., 1., 1.)),   # harvest_duration, travel_duration (constant, scaled to [0, 1]), is_msit, is_high
    ),
    'braun2018': dict(
        label='Task Switching\n(Braun 2018)',
        test_blocks=(3, 6, 9),
        data_kwargs={"df_participant_id": "subject", "df_choice": "transcode", "df_feedback": None,
                     "df_block": "block", "additional_inputs": ["difference", "current", "other"],
                     "timeshift_additional_inputs": [-1, -1, -1]},
        benchmark=_benchmark('weinhardt2026.studies.braun2018.benchmarking_braun2018', 'ExpectedValueControl'),
        gru=_gru(n_actions=2, additional_inputs=4, n_reward_features=0),
    ),
    'bruckner2025': dict(
        label='Predictive Inference\n(Bruckner 2025)',
        test_blocks=(2, 4),
        data_kwargs={"df_choice": "b_t", "df_feedback": "x_t",
                     "additional_inputs": ["z_next", "catch", "v_t", "sigma", "r_t", "mu_t", "c_t", "v_next", "mu_next", "push_condition"],
                     "continuous_action": True, "timeshift_additional_inputs": [0] * 10},
        # outputs [b_t + a_hat_t, epsilon_t, lambda_t] (spice_bruckner2025.update_log_likelihood)
        benchmark=_benchmark('weinhardt2026.studies.bruckner2025.benchmarking_bruckner2025', 'RationalResourceModel'),
        gru=_gru('weinhardt2026.studies.bruckner2025.benchmarking_bruckner2025', 'UpdateGRU', n_reward_features=1),
    ),
    'weber2024': dict(
        label='Circular Predictive\nInference (Weber 2024)',
        test_blocks=(3, 5, 9, 12),
        # frame resolution: one trial per beam, its frames (cut at 60, spice_weber2024.prepare_dataset) within it
        data_kwargs={"df_participant_id": "participant", "df_experiment_id": "experiment", "df_block": "block",
                     "df_choice": "move", "df_feedback": None, "df_trial": "step", "df_time": "frame",
                     "additional_inputs": ["shield", "laser", "frame", "laser_caught", "volatility", "stochasticity",
                                           "trueMean", "ideal_location"]},
        # logits of the next move [-1, stay, +1] per frame (spice_weber2024.log_likelihood); no frame-level benchmark yet
        benchmark=None,
        gru=_gru('weinhardt2026.studies.weber2024.benchmarking_weber2024', 'FrameGRU'),
    ),
    'foucault2026_changepoint': _foucault2026('changepoint', 'change_point', 'Circular Predictive Inference,\nchange point (Foucault 2026)'),
    'foucault2026_randomwalk': _foucault2026('randomwalk', 'random_walk', 'Circular Predictive Inference,\nrandom walk (Foucault 2026)'),
}


# kolff2025: one group model for all apes, evaluated by evaluate_group_study (not by the registry above)
GROUP_STUDIES = {'kolff2025': dict(label='Chimpanzee Grooming\n(Kolff 2025)')}
ALL_STUDIES = list(STUDIES) + list(GROUP_STUDIES)
LABELS = {study: config['label'] for study, config in {**STUDIES, **GROUP_STUDIES}.items()}
# task domains (families of tasks), in plotting order
DOMAINS = {
    'Reinforcement learning': ['dezfouli2019', 'ganesh2024a', 'eckstein2026'],
    'Switching behavior': ['braun2018', 'bustamante2023'],
    'Predictive inference': ['bruckner2025', 'weber2024', 'foucault2026_changepoint', 'foucault2026_randomwalk'],
    'Communication': ['kolff2025'],
}
STUDY_DOMAINS = {study: domain for domain, studies in DOMAINS.items() for study in studies}


# ── Data + model loading ────────────────────────────────────────────

def load_dataset(study):
    """Rebuild the full (unsplit) data as run.py does, and the study's SPICE module."""
    spice_module = importlib.import_module(spice_module_name(study))

    data = study_path(study, 'data', f'{study}.csv')
    if hasattr(spice_module, 'prepare_dataframe'):
        data = spice_module.prepare_dataframe(pd.read_csv(data))
    dataset = csv_to_dataset(file=data, **STUDIES[study]['data_kwargs'])
    if getattr(spice_module, 'NORMALIZE_REWARDS', True):
        dataset.normalize_rewards()
    if hasattr(spice_module, 'prepare_dataset'):
        dataset = spice_module.prepare_dataset(dataset)
    return spice_module, dataset


def load_study(study):
    """Rebuild train/test data as run.py does, and the study's SPICE module."""
    spice_module, dataset = load_dataset(study)
    dataset_train, dataset_test = split_data_along_blockdim(dataset, list(STUDIES[study]['test_blocks']))
    return spice_module, dataset_train, dataset_test


def spice_estimator(spice_module, dataset_train, **overrides):
    """The study's SpiceEstimator as run.py builds it; overrides replace single arguments (e.g. n_participants)."""
    n_actions = dataset_train.ys.shape[-1]
    kwargs = dict(
        spice_class=spice_module.SpiceModel,
        spice_config=spice_module.CONFIG,
        n_actions=n_actions,
        n_items=n_actions,
        n_participants=len(dataset_train.xs[..., -1].unique()),
        n_experiments=len(dataset_train.xs[..., -2].unique()),
        n_reward_features=dataset_train.n_reward_features,
        loss_fn=getattr(spice_module, 'LOSS_FN', cross_entropy_loss),
        embedding_size=8,
        compiled_forward=False,
        device=DEVICE,
    )
    kwargs.update(getattr(spice_module, 'ESTIMATOR_KWARGS', {}))
    kwargs.update(overrides)
    return SpiceEstimator(**kwargs)


def load_spice(path, spice_module, dataset_train):
    """The study's SPICE checkpoint; the embedding size is read from the checkpoint (checkpoints may differ from the default)."""
    embedding = torch.load(path, map_location='cpu')['model'].get('participant_embedding.weight')
    overrides = {} if embedding is None else dict(embedding_size=embedding.shape[-1])
    estimator = spice_estimator(spice_module, dataset_train, **overrides)
    estimator.load_spice(path)
    return estimator


def n_benchmark_parameters(model, n_participants):
    if hasattr(model, 'count_parameters'):
        return float(model.count_parameters())
    # per-participant nn.Parameters of shape (n_participants, ...)
    return sum(p.numel() for p in model.parameters()) / n_participants


# ── Predictions ─────────────────────────────────────────────────────

SESSIONS_PER_PASS = 32     # sessions per forward pass (sessions are independent; bounds the memory of large data)


@torch.no_grad()
def predict(model, dataset, use_sindy=None):
    """Raw model outputs (B, T, W, A) on CPU. ``use_sindy`` only for SPICE, which is scored as one ensemble member
    (``utils.study_models.best_member``), never as an ensemble average."""
    if use_sindy is None:
        model.eval()
        model = model.to('cpu')
    else:
        model.eval(use_sindy=use_sindy)

    def forward(xs):
        if use_sindy is None:
            outputs, _ = model(xs)
        else:
            model.model.init_state(batch_size=xs.shape[0])
            outputs, _ = model(xs.to(model.device))
            if outputs.shape[0] != 1:
                raise ValueError('SPICE is scored as one ensemble member: pass utils.study_models.best_member(...)')
            outputs = outputs[0]
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        return outputs.detach().cpu()

    return torch.cat([forward(xs) for xs in dataset.xs.split(SESSIONS_PER_PASS)])


def valid_trials(dataset):
    """(B, T): the trial holds data and a target at its first within-trial step."""
    return ~torch.isnan(dataset.xs[:, :, 0, 0]) & ~torch.isnan(dataset.ys[:, :, 0, 0])


# ── Per-session statistics ──────────────────────────────────────────

def study_log_likelihood(study):
    """The study's per-trial log likelihood (outputs, targets) -> (B, T, W), if its SPICE module defines one
    (`LOG_LIKELIHOOD_FN`: the continuous studies), else None (softmax for discrete studies)."""
    return getattr(importlib.import_module(spice_module_name(study)), 'LOG_LIKELIHOOD_FN', None)


def session_nll(outputs, dataset, study):
    """Per-session NLL and trial count: the study's own likelihood if it has one, else the softmax of the logits."""
    log_likelihood_fn = study_log_likelihood(study)
    if log_likelihood_fn is None:
        return discrete_session_nll(outputs, dataset)
    valid = valid_trials(dataset)
    targets = dataset.ys.clone()
    targets[~valid] = float('nan')
    nll = -log_likelihood_fn(outputs, targets)                   # (B, T, W), NaN where masked
    # a trial's NLL is the sum over its within-trial steps (weber2024: the frames of a beam; W = 1 elsewhere)
    return nll.nansum(dim=(1, 2)), valid.sum(dim=1).float()


def discrete_session_nll(logits, dataset):
    """Per-session NLL and trial count."""
    valid = valid_trials(dataset)
    targets = dataset.ys.clone()
    targets[~valid] = float('nan')
    probs = torch.softmax(logits, dim=-1).clamp(EPS, 1 - EPS)
    nll = -(targets * torch.log(probs))
    return nll.sum(dim=-1).nansum(dim=1)[..., 0], valid.sum(dim=1).float()


