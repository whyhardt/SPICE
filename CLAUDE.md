# SPICE - Sparse and Interpretable Cognitive Equations

## Project Overview

SPICE is a framework for discovering symbolic cognitive mechanisms from behavioral data. It combines Recurrent Neural Networks (RNNs) with Sparse Identification of Nonlinear Dynamics (SINDy) to extract interpretable mathematical equations that describe latent cognitive processes.

## Abstract

Discovering computational models that explain human cognition and behavior remains a central goal of cognitive science, yet the reliance on hand-crafted equations limits the range of cognitive mechanisms that can be uncovered. We introduce SPICE (Sparse and Interpretable Cognitive Equations), a framework that automates the discovery of mechanistically interpretable cognitive models directly from behavioral data. SPICE fits recurrent neural networks to capture latent cognitive dynamics and then applies sparse equation discovery to extract concise mathematical expressions describing those dynamics. Theory-guided priors make the approach data- and compute-efficient, while a hierarchical design reveals individual differences in the algorithmic structure of cognitive dynamics rather than in parameters alone. In simulations, SPICE accurately recovered the structure and parameters of known reinforcement learning models. Applied to human behavior in a two-armed bandit task, it uncovered new equations that outperformed existing models and revealed structural alterations in reinforcement learning mechanisms in clinical groups (*placeholder: the specific group and mechanism are still to be determined from the stability runs*). This approach provides systematic insights into structural individual differences in cognitive mechanisms and establishes a foundation for automated discovery of interpretable behavioral models.

### Core Methodology

1. **RNN Training**: A task-specific RNN learns to predict human behavior, implicitly capturing latent cognitive mechanisms in disentangled submodules
2. **SINDy Regularization**: During training, SINDy equations act as regularizers, pushing submodule dynamics toward spaces amenable to SINDy candidate terms
3. **Equation Discovery**: SINDy approximates the fitted dynamics in each disentangled submodule, yielding interpretable symbolic equations, then a final refit stage recovers coefficients on the frozen RNN's dynamics

### What SPICE Models

Any trial-by-trial behavioral task where a participant (human or animal) makes repeated choices and the researcher wants to recover *interpretable* latent cognitive dynamics — not just predict the next action. Studies in `weinhardt2026/studies/` cover: reward-learning bandits with working memory, directed exploration, confidence-weighted learning under perceptual uncertainty, patch foraging, task-switching/cognitive-control effort, changepoint/volatility belief updating (linear and circular state spaces), collaborative visuospatial foraging, and primate social behavior. See [weinhardt2026/docs/studies.md](weinhardt2026/docs/studies.md) for what each study models and its population.

## Repository Structure

```
SPICE/
├── spice/                          # The pip package. Never mentions weinhardt2026 or a study (tests/test_structure.py)
│   ├── resources/                  #   estimator.py (SpiceEstimator), model.py (BaseModel), spice_utils.py (SpiceConfig, SpiceDataset),
│   │                               #   spice_training.py (two-stage training), sindy_differentiable.py (candidate library)
│   ├── precoded/                   #   ready-made models of common mechanisms
│   └── utils/                      #   convert_dataset.py (CSV <-> SpiceDataset), plotting.py (colours),
│       └── analysis/               #   interpreting fitted models: mechanism forest, beta effects, dynamics (start: mechanisms.py)
│
├── weinhardt2026/                  # The paper
│   ├── registered_studies.py       #   the studies of the paper; only these are analysed
│   ├── run.py, run_baselines.py    #   fit SPICE; fit the benchmarks and GRUs
│   ├── studies/<study>/            #   everything specific to a study (files below)
│   ├── analysis/                   #   the runners: discovery/, evaluation/, validation/, grid_search/ (GRU)
│   ├── utils/                      #   what the runners share; names no study
│   ├── results/                    #   results across studies (README.md = index of all results)
│   └── docs/                       #   analyses.md, studies.md, model_descriptions.md
│
├── docs/                           # Package docs (hosted): quickstart.md, api.md, training.md, architecture guidelines
├── tutorials/                      # Notebooks
├── tests/                          # pytest
├── slurm_jobs/, archive/           # Not tracked by git: job scripts; everything no longer used (archive/README.md)
└── pyproject.toml                  # Package config and dependencies
```

**Files of a study:** `spice_<study>.py` (only the SPICE model, hardcoded parameters at the top), `data_<study>.py` (raw files -> CSV -> dataset),
`config_<study>.py` (data, held-out blocks, loss, models, fit settings), `benchmarking_<study>.py` (benchmark, simulation of the task),
`analysis_<study>.py` (settings of the analyses), `data/`, `params/` (final models, 10 seeds), `results/`. Details: top of `weinhardt2026/utils/studies.py`.

## Tech Stack

- **Language**: Python 3.11+
- **ML Framework**: PyTorch (2.7+)
- **API Style**: Scikit-learn estimator interface
- **Package Name**: `autospice` (pip installable)

## Commands

```bash
pip install autospice                    # Install from PyPI
pip install -e .                         # Install locally in editable mode
pytest                                   # Run the tests
python weinhardt2026/run.py --study dezfouli2019 --seed 0             # Fit SPICE to a study
python weinhardt2026/analysis/evaluation/run_model_evaluation.py      # Run an analysis over all studies (or name some)
```

---

## API at a Glance

Full details, current constructor signatures, and internals: **[docs/training.md](docs/training.md)**.

- **`SpiceConfig`** (`spice/resources/spice_utils.py`) — declares a model's architecture: which submodules exist (`discovered_modules`), the latent memory states they update (`memory_state`).
- **`BaseModel`** (`spice/resources/model.py`) — the RNN + SINDy architecture task-specific models subclass. Register submodules with `setup_module()`, run them each trial with `call_module()`.
- **`SpiceDataset`** (`spice/resources/spice_utils.py`) — the training data container; build one from a behavioral CSV via `csv_to_dataset()` (`spice/utils/convert_dataset.py`).
- **`SpiceEstimator`** (`spice/resources/estimator.py`) — the sklearn-style entry point: `.fit(data, targets)`, `.predict(conditions)`, `.print_spice_model()`, `.get_sindy_coefficients()`, `.save_spice()`/`.load_spice()`.

**Precoded models** (`spice/precoded/`): Rescorla-Wagner, Choice Perseveration, Forgetting, Learning Rate, Interaction, Embedding, DDM, Working Memory (+ variants) — ready-made `BaseModel` subclasses for common cognitive mechanisms.

**Interpreting fitted models** (`spice/utils/analysis/`): `analyse_mechanisms(matrices, output_dir, criteria)` on several fits of one model — the equations groups of participants share (cores: core 1 of everyone, later cores among the rest, defined also by the earlier-core terms they lack), the tree of changes to each core, their tests against chance, their beta effects on criteria, and the dynamics of core 1.

**Paper analyses** (`weinhardt2026/analysis/`; see **[weinhardt2026/docs/analyses.md](weinhardt2026/docs/analyses.md)**): mechanism forest and beta effects, model evaluation, posterior predictive checks, equation stability, model identification, parameter recovery, GRU grid search. Every runner covers all registered studies, or those named on the command line; a study that fails or lacks the settings is reported and the others still run.

---

## Coding Style

### Philosophy
- **Highly modular** over compact — prefer small, composable pieces
- **Slim over backward-compatible** — delete dead code rather than shimming it; no `_deprecated_*` wrappers or re-exports
- **Studies in their folders** — nothing study-specific outside `weinhardt2026/studies/<study>/`; runners and `weinhardt2026/utils/` name no study
- **General backend, specific frontends** — `BaseModel` and training infrastructure stay task-agnostic; all task-specific logic lives in `class MyModel(BaseModel)` subclasses
- **Keep docs in sync with the code, but not line-by-line** — don't rewrite documentation after every small edit. When a task, feature, or package is considered finished (a function/module is done, a parameter is removed, a pipeline stage changes behavior), ask the user whether `CLAUDE.md` / `docs/training.md` / `weinhardt2026/docs/` should be updated to match, rather than silently leaving them stale or silently rewriting them unprompted.

### Conventions
- snake_case for functions/variables, PascalCase for classes
- Descriptive variable names (e.g., `n_participants` over `n`)
- Follow existing PyTorch conventions (`.forward()`, `torch.nn.Module`, device handling)
- Maintain sklearn estimator API compatibility for `SpiceEstimator`
- Type hints where present in existing code
- `@torch.compile` for performance-critical forward loops

### Figures
- Every analysis (generic in `spice/utils/analysis/` or paper runner in `weinhardt2026/analysis/`) writes a CSV and one **annotated** figure (`<name>.pdf/.png`: cell values, significance marks, titles). A **clean** version (`<name>_clean.pdf/.png`: marks, axes, tick labels and colourbars only) is written when asked for (`clean=True` / `--clean`); the paper runners ask for it. Not needed for brainstorming or scratchpad figures.
- Colours come from `spice/utils/plotting.py`, never ad hoc: `correlation_cmap()` (−1..1) / `rate_cmap()` (0..1, the upper half of the same scale), `EMPTY_COLOR` for missing cells, `palette_colors(n)` for categories; and from `weinhardt2026/utils/figures.py`: `HIGHLIGHT_COLOR` for a selected element, `MODEL_COLORS` for Benchmark / GRU (purples) and SPICE-EQ / SPICE-RNN (blue-greens). See [weinhardt2026/docs/analyses.md](weinhardt2026/docs/analyses.md).
- Figures and CSVs are written only to results folders: `weinhardt2026/results/<analysis>/` (across studies) or `weinhardt2026/studies/<study>/results/<analysis>/` (one study) — never into code folders.

### File Organization
- Core framework code → `spice/`
- Research/paper code → `weinhardt2026/`
- New utility functions → `spice/utils/`
- Interpreting any fitted SPICE model → `spice/utils/analysis/`; paper runners → `weinhardt2026/analysis/<category>/`; shared paper code → `weinhardt2026/utils/`
- Files no longer used → `archive/` (untracked files) or deleted (tracked files)
- New model architectures → `spice/precoded/`

### Designing Polynomial-Amenable Architectures

When designing `BaseModel` subclasses, the architecture determines how well SINDy polynomials can approximate the learned RNN dynamics. Full guidelines (externalizing gating via action masks with an anchor per split pair, keeping the candidate library small, inputs in [-1, 1], additive logits, etc.): **[docs/training.md](docs/training.md#designing-polynomial-amenable-architectures)** and [docs/guidelines_polynomial_amenable_architectures.md](docs/guidelines_polynomial_amenable_architectures.md).

## Common Pitfalls

A living list of gotchas (tensor device reassignment, action-mask overlap, `SpiceEstimator.predict()`'s return shape, `sindy_refit=False` behavior, etc.) lives in **[docs/training.md](docs/training.md#common-pitfalls)** — check there before debugging shape or gradient issues.

## Documentation

- **[docs/training.md](docs/training.md)** — `BaseModel`, `SpiceConfig`, `SpiceDataset`, `SpiceEstimator` internals; the two-stage training pipeline; dimension conventions; the precoded-model pattern; architecture design guidelines; common pitfalls.
- **[weinhardt2026/docs/analyses.md](weinhardt2026/docs/analyses.md)** — the results layout, generative benchmarking and every paper analysis (mechanism forest, beta effects, model evaluation, posterior predictive checks, equation stability, model identification, parameter recovery, GRU grid search), and how to add a study.
- **[weinhardt2026/docs/studies.md](weinhardt2026/docs/studies.md)** — task, population, models and held-out blocks of each study; full equations in [model_descriptions.md](weinhardt2026/docs/model_descriptions.md).
- Full hosted documentation: https://whyhardt.github.io/SPICE/
