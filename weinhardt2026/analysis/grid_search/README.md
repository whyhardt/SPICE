# GRU grid search

Picks embedding size, hidden size and dropout of the GRU, per study.

1. **Fits:** `slurm_jobs/gru_grid_search.sh` runs `weinhardt2026/run_baselines.py --kind gru` once per grid point and seed.
   Each fit is saved with its settings and losses in `runs/<study>/`:

       gru_<study>_lr<lr>_sc<scheduler 0/1>_es<embedding_size>_hs<hidden_size>_do<dropout>_rs<seed>.pkl / .json

   Grid: embedding 4, 8, 16 × hidden 8, 16, 32 × dropout 0.1, 0.5; learning rate 0.01, constant; 10 seeds.
2. **Selection:** `python weinhardt2026/analysis/grid_search/run_gru_grid_search.py` takes the grid point with the lowest
   median test loss over seeds. Output: `weinhardt2026/results/gru_grid_search/`.
3. **Final GRUs:** copy the ten seeds of the selected grid point to `weinhardt2026/studies/<study>/params/` under the same
   names. Every other analysis reads them from there (`weinhardt2026/utils/models.py`); the table's column `final` shows
   the grid point that is currently there.

The benchmarks have no grid: one fixed configuration, fitted with `run_baselines.py --kind benchmark --final`.
