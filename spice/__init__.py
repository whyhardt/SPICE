"""
SPICE: Sparse and Interpretable Cognitive Equations
"""

from .resources.estimator import SpiceEstimator
from .resources.model import BaseModel
from .resources.spice_utils import SpiceConfig, SpiceDataset, SpiceSignals
from .resources.spice_training import cross_entropy_loss
from .utils.convert_dataset import csv_to_dataset, dataset_to_csv, split_data_along_blockdim, split_data_along_timedim

__all__ = [
    "SpiceEstimator",
    "SpiceConfig",
    "BaseModel",
    "SpiceDataset",
    "SpiceSignals",
    "csv_to_dataset",
    "dataset_to_csv",
    "split_data_along_blockdim",
    "split_data_along_timedim",
    "cross_entropy_loss",
]
