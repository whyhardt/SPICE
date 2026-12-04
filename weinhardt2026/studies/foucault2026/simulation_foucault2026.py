"""
Simulation of foucault2026 (circular predictive inference) for the posterior predictive checks
(analysis/evaluation/run_posterior_predictive.py) and the confusion matrix
(analysis/validation/model_identification/generate_datasets.py); interface: weinhardt2026/utils/study_models.py.

The two environments are separate studies of the registry (foucault2026_changepoint, foucault2026_randomwalk), so every
function takes the study's name first (utils/study_models.load_study_module binds it).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from spice import SpiceDataset
from weinhardt2026.utils.study_models import load_registered_dataset, load_registered_models
from weinhardt2026.studies.foucault2026.benchmarking_foucault2026 import generate_behavior


def load_dataset(study: str) -> SpiceDataset:
    return load_registered_dataset(study)


def load_models(study: str, dataset: SpiceDataset) -> dict:
    return load_registered_models(study, dataset)


def generate(study: str, model, dataset: SpiceDataset) -> SpiceDataset:
    """Every model samples its own response likelihood (P(move), von Mises around its target)."""
    return generate_behavior(model=model, dataset=dataset)
