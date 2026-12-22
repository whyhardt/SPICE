# Computational Discovery of Sparse and Interpretable Cognitive Equations (SPICE)

![SPICE Logo](https://github.com/whyhardt/SPICE/blob/main/figures/spice_logo.png?raw=true)

SPICE is a framework for automating scientific practice in cognitive science and is based on a two cornerstones:

1. A task-specific RNN is trained to predict human behavior and thus learn implicitly latent cognitive mechanisms.

2. Sparse Identification of nonlinear Dynamics (SINDy; an equation discovery algorithm) is used to obtain mathematically interpretable equations for the learned cognitive mechanisms.

📚 **Documentation**: [https://whyhardt.github.io/SPICE/](https://whyhardt.github.io/SPICE/)

The resulting model with the neural-network architecture but with equations instead of RNN modules is called SPICE model. An overview is given in Figure 1.

![Figure 1 - SPICE Overview](https://github.com/whyhardt/SPICE/blob/main/figures/spice_overview.jpg?raw=true "Figure 1: SPICE overview")

## Installation

You can install SPICE using pip:

```bash
pip install autospice
```

or, you can clone this repository and install it locally from the root folder:

```bash
pip install -e .
```

## Quick start

```python
from spice import SpiceEstimator, csv_to_dataset, split_data_along_blockdim
from spice.precoded.rescorlawagner import SpiceModel, CONFIG

dataset = csv_to_dataset('bandit.csv', df_participant_id='participant', df_block='block',
                         df_choice='choice', df_feedback='reward')
train, test = split_data_along_blockdim(dataset, test_blocks=[2])

estimator = SpiceEstimator(
    spice_class=SpiceModel,
    spice_config=CONFIG,
    n_actions=train.n_actions,
    n_participants=train.n_participants,
    epochs=100,
    ensemble_size=5,
    sindy_refit_epochs=100,
    compiled_forward=False,
    save_path_spice='bandit.pkl',
    verbose=True,
)
estimator.fit(train.xs, train.ys, test.xs, test.ys)

estimator.print_spice_model(participant_id=0)            # the equations of one participant
coefficients = estimator.get_sindy_coefficients()        # {module: coefficients of all participants}

estimator.eval(use_sindy=True)                           # equations; use_sindy=False: the RNN
logits = estimator.predict(test.xs)                      # for the choice after every trial
```

`bandit.csv` has one row per trial with the columns `participant`, `block`, `choice` and `reward`. A script that simulates such a
file, and what the result looks like, is in the [quick start](docs/quickstart.md).

## What is in this repository

| Folder | Content |
|---|---|
| `spice/` | the package: models, training, data loading, analysis of the fitted equations |
| `docs/` | [quick start](docs/quickstart.md), [API](docs/api.md), [training and all settings](docs/training.md), [how to design a model](docs/guidelines_polynomial_amenable_architectures.md) |
| `tutorials/` | notebooks |
| `weinhardt2026/` | the paper: [studies](weinhardt2026/docs/studies.md), [analyses](weinhardt2026/docs/analyses.md), [model equations](weinhardt2026/docs/model_descriptions.md) |

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this package in your research, please cite:

```bibtex
@software{spice2025,
  title = {SPICE: Sparse and Interpretable Cognitive Equations},
  year = {2025},
  author = {Weinhardt, Daniel},
  url = {https://github.com/whyhardt/SPICE}
}
```
