---
layout: default
title: API Reference
nav_order: 4
---

# API Reference

An overview. All arguments and their defaults:
[training.md](https://github.com/whyhardt/SPICE/blob/main/docs/training.md) and the docstrings.

```python
from spice import (
    SpiceEstimator, SpiceConfig, BaseModel, SpiceDataset, SpiceSignals,
    csv_to_dataset, dataset_to_csv, split_data_along_blockdim, split_data_along_timedim, cross_entropy_loss,
)
```

## Data

| Function | What it does |
|---|---|
| `csv_to_dataset(file, ...)` | CSV or DataFrame, one row per trial → `SpiceDataset`. Name your columns with `df_participant_id`, `df_block`, `df_experiment_id`, `df_choice`, `df_feedback` (`None` without rewards) and `additional_inputs` |
| `dataset_to_csv(dataset, ...)` | the way back |
| `split_data_along_blockdim(dataset, test_blocks=[...])` | holds out whole blocks → `(train, test)` |
| `split_data_along_timedim(dataset, split_ratio)` | holds out the last part of every session → `(train, test)` |

`SpiceDataset` holds `xs` (what happened on a trial) and `ys` (the next choice, one-hot), both
`(sessions, trials, within-trial steps, features)`.

## SpiceEstimator

A scikit-learn estimator. Needs `spice_class` and `spice_config` (the model), `n_actions` and `n_participants`.

| Method | What it does |
|---|---|
| `fit(data, targets, data_test=None, target_test=None)` | trains the RNN, then finds the equations |
| `eval(use_sindy=True)` | predict with the equations; `use_sindy=False`: with the RNN |
| `predict(conditions)` | logits of the next choice, `(sessions, trials, within-trial steps, actions)` |
| `print_spice_model(participant_id=0, experiment_id=0)` | the equations of a participant |
| `get_sindy_coefficients()` | `{module: (members, participants, experiments, terms)}` |
| `get_candidate_terms()` | `{module: names of the terms}` |
| `count_parameters()` | active terms and constants per participant, e.g. for AIC or BIC |
| `save_spice(path)`, `load_spice(path)` | write and read a checkpoint; for loading, build the estimator with the same model and data sizes first |

## Writing a model

`SpiceConfig` declares the parts, a subclass of `BaseModel` puts them together:

- `discovered_modules`: `{module: its input signals}`; an equation is found for each
- `fixed_modules`: `{module: (function, input signals)}` that you write by hand
- `constants`: `{constant: activation}`, one value per participant
- `memory_state`: `{state: initial value}`

In `__init__`, register the modules (`setup_module`) and the participant embedding (`setup_embedding`). In `forward`, go through
the trials, update the states with `call_module` and write the logits. The pattern is shown in
[training.md](https://github.com/whyhardt/SPICE/blob/main/docs/training.md#precoded-model-pattern); the models in `spice/precoded/`
are complete examples (`from spice.precoded.rescorlawagner import SpiceModel, CONFIG`).

## Analysing fitted models

`spice.utils.analysis` compares the equations of participants across several fits (seeds) of the same model:

```python
from spice.utils.analysis.equations import get_module_matrices
from spice.utils.analysis.mechanisms import analyse_mechanisms

matrices = [get_module_matrices(estimator) for estimator in fitted_seeds]
analyse_mechanisms(matrices, 'results')
```

It writes the equation most participants share, the changes to it that groups of participants have in common (the mechanism
tree) and, with `criteria={name: value per participant}`, how these groups differ in the criteria.
