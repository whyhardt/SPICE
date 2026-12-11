# Grid searches

Two grid searches pick the training hyperparameters of the paper's models. Both read checkpoints by
file name, so fits must follow the conventions below. SPICE is trained with
`weinhardt2026/run.py` (`slurm_jobs/grid_search.sh`), the benchmarks and GRUs with `benchmark_grid_search.py`; the
study runner `weinhardt2026/studies/<study>/<study>.py` only loads and evaluates the final models of one seed.

## SPICE — `run_spice_grid_search.py`

Fits: `slurm_jobs/grid_search.sh` → `weinhardt2026/run.py`, one checkpoint per grid point and seed, in
`weinhardt2026/studies/<study>/params/params_grid_search/`:

    spice_<study>_th<pruning_threshold>_sw<sindy_weight>_al<sindy_alpha>_er<ensemble_ratio>_gp<gate_penalty>_fp<feature_penalty>_rs<seed>.pkl

Every `<tag><value>` segment becomes a column (`HP_TAGS`); checkpoints with fewer tags than the
others (older grids) and `stage1` checkpoints are skipped. Each checkpoint is scored by
`evaluate_checkpoint` (in-sample AIC/BIC and trial likelihood, held-out trial likelihood, RNN-only
reference). Output: `weinhardt2026/studies/<study>/results/grid_search/`.

## Benchmark and GRU — `benchmark_grid_search.py`, `run_benchmark_grid_search.py`

Fits: `slurm_jobs/benchmark_grid_search.sh` → `benchmark_grid_search.py` (one grid point, all seeds),
saved with their config and losses in `runs/<study>/`:

    benchmark_<study>_lr<lr>_sc<scheduler 0/1>_rs<seed>.pkl / .json
    gru_<study>_lr<lr>_sc<scheduler 0/1>_es<embedding_size>_hs<hidden_size>_do<dropout>_rs<seed>.pkl / .json

The two foucault2026 environments are separate studies (`foucault2026_changepoint`,
`foucault2026_randomwalk`). Every GRU has a participant embedding (`--embedding_size`, a grid dimension; current
grid: embedding {4, 8, 16} x hidden {8, 16, 32} x dropout {0.1, 0.5}, lr 0.01, constant lr, all studies). The
benchmarks of bruckner2025 and foucault2026 are fitted by maximum likelihood in the study runner, not here; weber2024 (frame resolution) has no benchmark yet.

Training (`training` in `weinhardt2026/utils/benchmarking_gru.py`, shared by GRU and benchmarks):
Adam (PyTorch defaults besides lr) on the full training batch for 1000 epochs; lr ∈ {0.01, 0.001};
scheduler `sc1` = `ReduceLROnPlateau(mode='min', factor=0.5, patience=50, min_lr=1e-5)` stepped every
epoch on the test loss, `sc0` = constant lr. Benchmark seeds start from the default parameters
jittered by N(0, 0.5) (`--init_std`).

`run_benchmark_grid_search.py` aggregates the test loss over seeds (median) per grid point and selects
the grid point with the lowest median per study and model kind. Output:
`weinhardt2026/results/benchmark_grid_search/` (`grid_search_configs.csv`, `grid_search_best.csv`,
`figure_benchmark_grid_search`).

## Final models

The selected checkpoints of all seeds are copied to `weinhardt2026/studies/<study>/params/` under the
same names (`spice_…`, `benchmark_…`, `gru_…`); `weinhardt2026/utils/final_models.py` reads them from
there for every other analysis. The foucault2026 checkpoints of both environments go to
`weinhardt2026/studies/foucault2026/params/` (`spice_foucault2026_<environment>_…`, `gru_foucault2026_<environment>_…`).
