# Refactoring log

Started 2026-12-21 from commit `22be21c` (everything before it is pushed). **Nothing after it is committed.**
Last update: 2026-12-21, session 2. What is left is under [Pending](#pending).

- [x] done and checked
- [ ] pending

## Goal and rules

As modular and as slim as possible; no clutter, no repetitions, no backwards compatibility; anything unused goes.

- `spice/` is the package and never mentions `weinhardt2026` or a study. It holds the SPICE code, the training, the data
  loader and, for interpreting models, only the mechanism tree and the beta effects. The precoded models stay for now.
- Everything specific to a study lives in `weinhardt2026/studies/<study>/`. The runners in `weinhardt2026/analysis/` go
  through the list in `weinhardt2026/registered_studies.py` (without `nassar2019` and `naveilhan2026`). A study that lacks
  the settings of an analysis is skipped, one that fails is reported; the others still run.
- Evaluation and validation stay. Of the grid searches only the GRU one stays.
- Untracked files are moved to `archive/`, never deleted. Tracked code may be deleted (it is in git). Result caches stay.
- No model is refitted for the refactoring. `nassar2019` and `naveilhan2026` are not edited.
- Study fits run one after the other, never in parallel. Commits only on request.

### Files of a study

| File | Content |
|---|---|
| `spice_<study>.py` | only the SPICE model; hardcoded parameters at the top with short comments; small helpers allowed |
| `data_<study>.py` | raw files → CSV (run as a script) → the dataset the models see; left out if not needed |
| `config_<study>.py` | `STUDIES = {name: Study(...)}`: data, held-out blocks, loss, likelihood, models, fit settings |
| `benchmarking_<study>.py` | the benchmark model and the simulation of the task |
| `analysis_<study>.py` | predictive checks, criteria for the betas, levels of the dynamics figure, task units |

The fields of `Study` are in `weinhardt2026/utils/study.py`, the loading in `weinhardt2026/utils/studies.py`.

## What there is now (all paths in `weinhardt2026/`)

| Script | Purpose |
|---|---|
| `run.py` | fit SPICE |
| `run_baselines.py` | fit benchmarks and GRUs (was `benchmark_grid_search.py`) |
| `analysis/discovery/run_mechanism_tree.py` | tree, beta effects, dynamics figure |
| `analysis/evaluation/` | model evaluation, predictive checks, one study, task units |
| `analysis/validation/` | equation stability, SPICE recovery, recovery by target, model identification |
| `analysis/grid_search/run_gru_grid_search.py` | selection of the GRU |
| `studies/synthetic/parameter_recovery.py` | recovery on the simulated Q-learning data |

Everything imports. **Not run yet: the rewritten model identification** (see Pending).

## Done

### Tree discovery (complete, ready for review)

- [x] `spice/utils/analysis/mechanism_tree.py`, `mechanism_tree_figure.py`, `embedding_map.py`, the betas and the dynamics
      figure; runner `analysis/discovery/run_mechanism_tree.py`
- [x] Trees, betas and dynamics figures redrawn for eight studies; weber2024 is skipped with a message (NaN seeds)
- [x] Old equation discovery, dendrogram, coefficient betas and mechanism dynamics removed
- [x] New section in `docs/analyses.md`

### Study folders

- [x] Split into the files above, for all nine paper folders
- [x] The nine copies of `preprocess_coefficients` replaced by `BaseModel.mask_redundant_terms`
- [x] Old preprocessing scripts removed (`data_raw/data_processing.py` of four studies, `preprocessing_bustamante2023.py`)

### Shared code and runners

- [x] `weinhardt2026/utils/`: study registry, scoring, checkpoints, simulation, statistics, figures
- [x] `run.py` rewritten: `--study`, option names as in `SpiceEstimator`
- [x] Evaluation, predictive checks and task-unit evaluation use the registry

### Archive

- [x] `archive/` sorted by topic, with `README.md`; `moves.csv` lists every move; ignored by git
- [x] Morphing, SPICE grid search and the runs of the benchmark grid search archived
- [x] `weinhardt2026/overview/` deleted (copies of the docs)

### Baselines, validation, job scripts

- [x] GRU grid search and baseline fits split into two scripts; model identification rewritten on top of them
- [x] Validation runners use the registered studies; parameter recovery moved to `studies/synthetic/`
- [x] `slurm_jobs/` rewritten for the new scripts (`environment.sh` is shared); originals in `archive/slurm_jobs/`

### Package

- [x] Dead code in `spice/` removed. Two unused parameters stay because every checkpoint contains them
      (`weight_out_scale`, `sindy_damping_raw`)
- [x] Precoded `rescorlawagner`, `forgetting` and `interaction` repaired (they were broken in the pushed code too)
- [x] `pyproject.toml` is the only packaging file; the extras are `paper` and `dev`
- [x] `tests/test_structure.py`: fails if `spice/` mentions the paper or a study, or if shared paper code names a study

### Readability (asked for during the review)

- [x] `spice/utils/analysis/`: no inline `for` loops; every function describes its arguments with array shapes
- [x] Rest of `spice/` and `weinhardt2026/`: no nested inline loops; functions inside functions have a description
- [x] Every function of `spice/`, `weinhardt2026/` and `tests/` has a standard description (Google style): what it does, its
      arguments and outputs with type and array shape, the errors it raises; types also in the signatures. Not converted:
      the thesis studies (nassar2019, naveilhan2026), notebooks, `slurm_jobs/`, `archive/`
- [x] Results unchanged: old and new versions of the functions compared, short SPICE fits, data and models, trees
      (betas within 2e-7)

### Beta effects of the tree (2026-12-22)

- [x] `row_betas` compares the carriers of a row's changes (its whole path, wherever they sit in the tree) with everyone
      else, instead of the participants of the row and the rows below it. Order of the rows no longer matters; `betas.csv`
      has the number of carriers. Significant betas over all studies: 235 before, 414 now
- [x] All trees rebuilt (weber2024 fails: NaN seeds; kolff2025: no criteria). Trees, participant assignment and shuffle
      tests unchanged; betas equal to the comparison computed beforehand

### Tree by tiling, counts only (2026-12-22)

- [x] Core and rows chosen by one rule: the largest tile (terms x participants who have all of them, at least 5), exact
      search over closed sets (`closed_sets`, `largest_tiles`, `best_tile`). Replaces the 75 % core, the average-linkage
      clustering with `group_score` and the fallback to single changes. Merging and nesting of rows unchanged
- [x] Shuffle test removed (`coverage`, `shuffle_test`, `shuffle_test.csv`): rows are counts, no claim that changes belong
      together; the test kept the frequencies fixed and so could not credit combinations of frequent changes
- [x] Checked: trees equal the scratch tile run on 7 datasets; eckstein2026 builds (83 rows, 0.4 s); pytest passes.
      Cores differ from the 75 % core on bruckner2025 (10 terms x 52 instead of 7 x 70), foucault2026_changepoint
      (9 x 28 instead of 10 x 23) and eckstein2026 (12 x 541 instead of 9 x 693)
- [x] Chance per row (`split_test`, `independence_test`, `chance_table`): carriers of the core and every row against
      their parts shuffled independently (core and rows below it: single terms; deeper rows: path above | own changes),
      q over core and rows; in tree.csv and the tree figure (columns carriers, chance, `*`). Checked on 8 datasets
      (eckstein2026 3 s); core above chance in 6 of 8 (not foucault2026_changepoint, randomwalk q = .065)
- [x] Trees rebuilt 2026-12-22 (8 datasets; weber2024 fails: NaN seeds; kolff2025: no criteria). Above chance
      (core + rows): dezfouli2019 5/9, eckstein2026 52/82, ganesh2024a 4/12, braun2018 2/4, bustamante2023 23/38,
      bruckner2025 5/12, foucault2026 changepoint 2/6, randomwalk 4/7
- [x] Single changes directly below the core tested too: core (without the term the change drops or flips) | change;
      additions, drops and flips alike. Figure: column q instead of the chance level (chance stays in tree.csv)
- [x] Trees rebuilt again 2026-12-22 (above chance, core + rows: dezfouli2019 6/11, eckstein2026 54/84, ganesh2024a 5/13,
      braun2018 3/7, bustamante2023 24/40, bruckner2025 5/13, foucault2026 changepoint 2/6, randomwalk 4/7)
- [ ] Old `shuffle_test.csv` files still in the results folders; the mechanism-tree artifact still shows the old trees

### Mechanism forest (2026-12-22) — final, the analysis stands (user)

- [x] Several cores (`mechanism_forest`): core 1 the largest tile of everyone, core k the largest among those without
      cores 1..k-1; one tree per core over its members only, so every row member carries the full path (no counts in
      tiles, no drops or flips of core terms). `Tree` holds number, pool, members, ends_at_core
- [x] Chance: core = its single terms independently among its pool; row = parent (core + rows above, one block) and each
      own change independently over all participants (the parent's co-occurrence kept, no inherited significance)
- [x] Betas (`forest_betas`) against all participants: core members, and row = core members with the row's full path
- [x] Figure (`plot_forest`): all cores in one figure, people and q stars at the start of each row, cores dark grey, no
      "all participants" row, dark module lines up into the term names. Dynamics: core 1 and its top-level rows
- [x] Docs (analyses.md steps 2-6, reading the figure); old single-tree files backed up in the session scratchpad only
- [x] Absences in later cores: core k is searched over +, - and absent, where absent counts only for terms present
      in cores 1..k-1 (`largest_cores(absent_terms=...)`); core 1 and the rows stay presence-only. Shown as circles,
      tested as parts of their own. Absences everywhere / in rows were tried in scratch and dropped (rows: the
      dezfouli2019 diagnosis betas vanish because 11 mostly-control participants leave core 1)
- [x] Cores with nothing above chance (neither the core nor any of its rows) dropped with their trees
      (`drop_chance_cores`); their members have no core; kept cores renumbered. Applies to core 1 too
- [x] Docs updated to the final version: analyses.md (steps 1-9, interpretation, output, reading the figure), CLAUDE.md,
      module docstrings. Trees of all studies rebuilt (weber2024: NaN seeds; kolff2025: no criteria)

### Docs

- [x] Package docs in `docs/`, paper docs in `weinhardt2026/docs/`; outdated parts rewritten, dead links fixed
- [x] The quick start was run as written
- [x] `studies/dezfouli2019/data_dezfouli2019.py` recreates the reward probabilities; output identical to the stored CSV

## Pending

### Model identification

- [x] Test run of `analysis/validation/model_identification/` (2026-12-23). `--cached` (re-aggregation of
      `confusion_scores.csv`): AIC/BIC matrices equal the stored ones of 2026-12-02 value by value (only the column labels
      and their order differ). No loglik matrix: its comparisons include the GRU (86df02c, before the refactoring) and the
      scores have no GRU fits yet, so they are skipped without a message
- [ ] Scoring from the fits: the local confusion fits (eckstein2026 2026-10-16, weber2024 2026-11-19) are older than the
      current SPICE models and no longer load (`load_spice`: library size 5 vs 6). Needs new confusion fits (and GRU fits
      for the loglik matrix)
- [x] `run_model_identification.py`, `score_study`: failed on its first call because of a mistake of the refactoring (it sorted
      `.json` paths with a function for `.pkl` paths). Fixed; tested only with dummy files

### Noticed while writing the descriptions, not changed

- [x] `docs/training.md` said that stage 2.2 fits to ensemble-averaged ("consensus") targets; the code fits every member to
      its own RNN. Corrected (2026-12-23)
- [ ] `spice/precoded/ddm.py`: `simulate_ddm(save_path=...)` names 9 columns for 8 features and would fail; its `__main__`
      part uses names that no longer exist. Left as it is (user, 2026-12-23): precoded models are reworked separately
- [x] `utils/benchmarking_gru.py`, `training`: gradients were reset once per epoch, so they would add up over several batches
      (no effect: all fits use one full batch). Now reset per batch (2026-12-23)
- [x] `studies/synthetic/benchmarking_qlearning.py`: `counterfactual_learning` was stored but not used by the equations.
      Removed with its commented-out terms (2026-12-23)

### Result tables older than the current SPICE fits (not caused by the refactoring)

The runners reuse a stored table and do not notice newer fits.

- [x] eckstein2026 (fits of 2026-12-16/17): model evaluation redone 2026-12-21. Held-out SPICE-EQ 0.5695, SPICE-RNN 0.5932,
      GRU 0.6185, benchmark 0.5288; the predictive checks are up to date too (see below)
- [x] Summary and figure over all studies: the run for eckstein2026 alone overwrote them with this one study. Already redone
      (2026-12-21): the summary holds all ten datasets
- [x] eckstein2026: equation stability redone 2026-12-23 on the current fits: mean agreement 0.896 over 23 terms ever
      selected (2026-12-09: 0.902 over 27); trade-offs over 253 pairs, observed vs predicted r = 0.44 (old tables in
      `archive/results/equation_stability/eckstein_equation_stability_2026-12-09/`)
- [ ] weber2024 (fits of 2026-12-20): all SPICE tables are from 2026-12-16; redo them after the refit of the 8 NaN seeds
      (user, later). Until then the mechanism forest stays on seeds 1 and 7 (2 of 2 votes, core kept;
      `weinhardt2026/docs/analyses.md`)

### Checks this computer cannot do

- [ ] `weber2024`: short GRU fit (needs about 18 GB of GPU memory); SPICE evaluation (8 of 10 fits are NaN; the tree is on
      seeds 1 and 7 for now)

### Cluster

- [x] kisski (2026-12-23): repo fast-forwarded to 4dca7cd over ssh, `slurm_jobs/` copied. None of the new job scripts has run
      there yet
- [ ] Push 4dca7cd to GitHub (no credentials in the agent's shell); kisski's main is one ahead of origin/main until then
- [ ] hpc3: only reachable through the eduVPN; its scripts copy a fixed commit with `git archive` when submitted

### eckstein2026 predictive checks on hpc3 (independent of the rest)

The saved SPICE simulations are older than the current SPICE fits, so they must be simulated again; GRU and benchmark are
valid. The cluster is only reachable through the eduVPN. Submitted 2026-12-21: jobs 16279655–16279664
(one per seed) and 16279665 (scoring, starts after them).

- [x] `bash slurm_jobs/ppc_eckstein2026_hpc3.sh submit` (CPU nodes, workq; uses the pushed code)
- [x] Fetched and scored locally with the new code (2026-12-21): SPICE scores equal the cluster's (pushed code) within 1e-7.
      Overall nRMSE, old fits -> current fits: SPICE-EQ 0.706 -> 0.747, SPICE-RNN 0.517 -> 0.506 (GRU 0.540, benchmark 1.679)

### Parameter recovery refits on hpc3 (independent of the rest)

Submitted 2026-12-21 with the pushed code (`~/repos/SPICE_recovery`): jobs 16279738 (32-128p) and 16279818 (256-512p), 400
fits = 40 datasets x 10 seeds, model `spice_synthetic_unbiased.py`, log settings of dezfouli2019 (`..._gnlog_dp0.01_rs<seed>.pkl`).

- [x] `bash slurm_jobs/parameter_recovery_hpc3.sh setup`, `... submit`
- [x] `... status`, then `... fetch` (all 400 finished and copied 2026-12-21)
- [x] `studies/synthetic/parameter_recovery.py` reads the new fits; recovery and Q-learning by-target tables redone, old ones in `archive/results/parameter_recovery/2026-12-21_l1_with_constants/`
- [ ] `recovery_by_target.csv` (both recoveries) still has the old Q-learning fits: the SPICE -> SPICE side needs
      `model_identification/data/<study>_simspice.csv` and its refits, which exist only for eckstein2026 (checked 2026-12-23;
      weber2024's are of the old model: KeyError 'move'). Needs new simulations and refits

## Check results (new code against the pushed code)

| Check | Result |
|---|---|
| Data, candidate terms, initial weights, predictions, loss | identical, all ten studies |
| Settings and data that `run.py` passes on, against the old job script | same, all ten studies (one intended difference, below) |
| Short seeded SPICE fits, three settings | identical to the last bit |
| Short GRU fits | identical to the last bit, all studies except weber2024 (not run) |
| Short benchmark fits (the five fitted by gradient) | identical to the last bit |
| Mechanism trees and betas | identical, eight studies (weber2024: NaN seeds; kolff2025 defines no criteria and is skipped) |
| Evaluation of seed 0 against the stored tables | below 1e-6, all studies; exceptions: SPICE of eckstein2026 (the table is older than the fits, see Pending) and of weber2024 (not compared) |
| Predictive check statistics | identical for the seven studies repeated |
| Equation stability | identical for braun2018, dezfouli2019, bruckner2025; kolff2025 within 7e-6; others not repeated |
| SPICE recovery | identical for dezfouli2019, ganesh2024a, kolff2025; others not repeated |
| Q-learning recovery, GRU grid table | identical |
| Seeded simulations | identical for bruckner2025, ganesh2024a, braun2018 |

- **dezfouli2019:** `run.py` now uses `dictionary_bias=False`, because its final fits were made that way; the old job script
  passed `True`.
- **A mistake of the refactoring, found by the short fits and fixed:** the learning rate was no longer raised after pruning in
  stage 2. No study was fitted with it.
- The SPICE simulations differ from the hashes stored earlier that day, but so does a rerun of the pushed code, which gives
  exactly the new code's result. The stored SPICE hashes are therefore no reference; the reason was not found (perhaps the
  number of threads). For dezfouli2019, foucault2026_changepoint and eckstein2026, only GRU, benchmark and data are
  confirmed; kolff2025 matches the stored hashes completely.
- The settings passed to the custom losses now include `label_smoothing`; these losses ignore it.

The check scripts and references are in `~/tmp/spice_refactoring_2026-12-21/`. Run them from the repo root:
`checks/model_ref.py <output folder> <studies>` (compare with `reference/model_ref/`), `checks/evchk.py <studies>`,
`checks/ppc_chk.py <studies>`, `checks/sim2.py <study> <output file>` (pushed code: `sim.py`), `checks/base.py <old|new> <study> <csv>`,
`checks/fit_new.py <reg|log|cont> <output>`, `checks/tree_check.py <studies>`.

## To know when reviewing

- **braun2018:** the old code left `task_switch^2` out of the library by accident (it searched for `switch^`, which is also
  part of `task_switch^2`). The reported fits were made without this term, so it stays out, now explicitly
  (`EXCLUDED_TERMS` in `spice_braun2018.py`). Deleting that entry would make it a candidate in future fits.
- weber2024: 8 of 10 SPICE fits have NaN coefficients; no tree until it is refitted.
- foucault2026_changepoint: three cores are tied.
- kolff2025: its new benchmark checkpoint name makes the saved simulations look outdated; use `--keep_simulations`.
- The simulated "model readout" plots of the web page are not in the dynamics figure for the SI.
- The thesis studies import, but their old `run.py --module` commands and nassar2019's checkpoint loading only work at
  commit `22be21c`.
- The older tutorials (0–5 and ASDMB) were already broken before the refactoring.
- `precoded/workingmemory_multiitem.py` was not tested: it needs its own inputs, and it has the same indexing that was wrong
  in the three repaired models.
- The predictive-check column of the evaluation summary changed for ganesh2024a, weber2024 and foucault2026_changepoint. The
  old summary was apparently older than the scores; this is not proven.
- The Rescorla-Wagner control and the joint likelihood of foucault2026 are only in commit `22be21c`.
