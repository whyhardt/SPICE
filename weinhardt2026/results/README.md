# Paper results

Every number and figure of the paper, from the final models (`studies/<study>/params/`, ten seeds per kind of model). The
commands run from the repository root; without arguments they cover all studies. Every figure exists annotated
(`<name>.pdf/.png`) and clean (`<name>_clean.pdf/.png`), next to the CSV with its numbers. How each analysis works:
[docs/analyses.md](../docs/analyses.md).

## Across studies: `weinhardt2026/results/`

| Folder | Content | Command: `python weinhardt2026/...` |
|---|---|---|
| `model_evaluation/` | held-out prediction, predictive checks, AIC, BIC | `analysis/evaluation/run_model_evaluation.py` |
| `model_identification/` | confusion matrices: which model wins on data simulated by which model | `analysis/validation/model_identification/run_model_identification.py` |
| `parameter_recovery/` | recovery of known Q-learning agents | `studies/synthetic/parameter_recovery.py` |
| `parameter_recovery/spice_recovery/` | recovery of known SPICE models | `analysis/validation/run_spice_recovery.py` |
| `parameter_recovery/recovery_*` | both recoveries by trials, participants with the term and effect size | `analysis/validation/run_recovery_by_target.py --recoveries {qlearning,spice} --split` |
| `gru_grid_search/` | test loss of every grid point, the selected one marked | `analysis/grid_search/run_gru_grid_search.py` |
| `module_biases/` | which modules keep a constant, and why (notes, 2026-12-15) | not produced by a script |

## Per study: `weinhardt2026/studies/<study>/results/`

| Folder | Content | Command: `python weinhardt2026/analysis/...` |
|---|---|---|
| `mechanism_tree/` | the equation most participants share, the changes to it, their beta effects and dynamics | `discovery/run_mechanism_tree.py` |
| `model_evaluation/` | the scores per model and seed; `task_units.csv`: the error in the task's units | `evaluation/run_model_evaluation.py`, `evaluation/run_task_unit_evaluation.py` |
| `posterior_predictive/` | simulated against real behaviour, scores, saved simulations | `evaluation/run_posterior_predictive.py` |
| `equation_stability/` | agreement between seeds per term, trade-offs between terms | `validation/run_equation_stability.py` |
| `parameter_recovery/` | recovery of the study's SPICE model | `validation/run_spice_recovery.py` |
| `stan_comparison/` (bustamante2023) | our benchmark fits against the authors' | `studies/bustamante2023/compare_stan_fit.py` (in `weinhardt2026/`) |
| `seed_matrices/` | the coefficients of every seed, a cache that several analyses share | written when needed |
| `setup_checks/` (kolff2025) | checks of rank, embeddings, turn-taking and dyad target; nothing adopted (2026-12-10) | not produced by a script |
