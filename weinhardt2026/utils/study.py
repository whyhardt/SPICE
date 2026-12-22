"""The settings a study declares: `Study` in its config_<folder>.py, `SimulatedData` in its analysis_<folder>.py."""

from dataclasses import dataclass, field
from typing import Callable

from spice import cross_entropy_loss


@dataclass(frozen=True)
class Study:
    label: str                                              # in figures
    domain: str                                             # family of tasks, colours in figures
    benchmark: str                                          # class in benchmarking_<directory>.py
    data_kwargs: dict = field(default_factory=dict)         # csv_to_dataset arguments
    prepare_dataframe: Callable = None                      # (df) -> df: the CSV before csv_to_dataset
    prepare_dataset: Callable = None                        # (dataset) -> dataset: after csv_to_dataset
    normalize_rewards: bool = True                          # rewards to [0, 1]
    dataset_cache: str = None                               # tag of the saved dataset, data/<study>_<tag>.pt (slow data)
    test_blocks: tuple | Callable = ()                      # held-out blocks, or (df) -> held-out blocks
    scored_targets: Callable = None                         # (ys) -> targets, NaN where the models are not scored
    loss_fn: Callable = cross_entropy_loss                  # (outputs, targets, **kwargs) -> scalar: SPICE and GRU fits
    log_likelihood: Callable = None                         # (outputs, targets) -> per trial; None: softmax of the choice
    benchmark_kwargs: dict = field(default_factory=dict)
    benchmark_reads_data: bool = False                      # the benchmark takes the study's CSV as path_data
    gru: str = None                                         # class in benchmarking_<directory>.py; None: GRUModel
    gru_kwargs: dict = field(default_factory=dict)
    group_model: bool = False                               # one parameter set for all participants, in every model
    spice_kwargs: dict = field(default_factory=dict)        # SpiceEstimator arguments that differ from run.py's defaults
    trim_long_blocks: bool = False                          # gradient fits: cut the trials beyond mean + 2 SD block length
    directory: str = None                                   # folder in studies/ (set by utils/studies.py)


@dataclass(frozen=True)
class SimulatedData:
    """How simulated behavior is written back to the study's CSV format (validation/model_identification/)."""
    inputs: tuple = ()                  # additional inputs that follow from the simulated choices (all others are replayed)
    action_column: str = None           # column of the choice, if not data_kwargs['df_choice']
    columns: Callable = None            # (actions, features) -> {column: (n_sessions, n_trials)}, for continuous responses
