# Paper analyses

Every number and figure of the paper comes from the **final models** (`studies/<study>/params/`, ten seeds per model kind)
through the runners in `weinhardt2026/analysis/`. Paths in this file are relative to `weinhardt2026/`; all commands run from
the repository root. What a runner computes in detail, its output files and its options are in the text at the top of each script.

| Paper item | Runner (`analysis/`) | Output |
|---|---|---|
| Mechanism forest (cores and trees), beta effects, dynamics | `discovery/run_mechanism_tree.py` | per study `results/mechanism_tree/` |
| Model evaluation | `evaluation/run_model_evaluation.py` | `results/model_evaluation/` and per study |
| Held-out error in task units | `evaluation/run_task_unit_evaluation.py` | per study `results/model_evaluation/` |
| Posterior predictive checks | `evaluation/run_posterior_predictive.py` | per study `results/posterior_predictive/` |
| Equation stability | `validation/run_equation_stability.py` | per study `results/equation_stability/` |
| Model identification | `validation/model_identification/` | `results/model_identification/` |
| SPICE → SPICE recovery | `validation/run_spice_recovery.py` | `results/parameter_recovery/spice_recovery/` and per study |
| Q-learning recovery | `studies/synthetic/parameter_recovery.py` | `results/parameter_recovery/` |
| Both recoveries by target | `validation/run_recovery_by_target.py` | `results/parameter_recovery/` |
| GRU grid search | `grid_search/run_gru_grid_search.py` | `results/gru_grid_search/` |

`evaluation/run_study_evaluation.py` prints the scores of single checkpoints and saves nothing.

## How the code is organised

- **`registered_studies.py`** lists the study folders of the paper, in figure order. Only these are analysed.
- **`studies/<study>/`** holds everything specific to a study: the files are listed at the top of `utils/studies.py`, the
  settings of `config_<study>.py` in `utils/study.py`.
- **`analysis/`** holds the runners. Without arguments they run over every registered study, otherwise over the named ones
  (`run_mechanism_tree.py dezfouli2019 braun2018`). A study without settings for an analysis is reported as `[skipped]`, one
  that fails as `[failed]`; the others still run.
- **`utils/`** holds what the runners share: `studies.py` (data, building models), `models.py` (checkpoints, SPICE's best
  member), `scoring.py` (likelihoods, AIC/BIC), `task.py` (simulation), `statistics.py` (predictive checks), `figures.py`.
- **`spice/utils/analysis/`** (part of the pip package) holds the mechanism tree and the beta effects. It works on any SPICE
  model that was fitted several times to the same data and knows no study.

**Fitting.** `python weinhardt2026/run.py --study <study> --seed <seed>` fits SPICE with the settings of the paper,
`python weinhardt2026/run_baselines.py --study <study> --kind {benchmark,gru} --final --seeds 0 1 2` the other models. The job
scripts in `slurm_jobs/` call the same two scripts.

**Which SPICE model is scored.** Each seed is represented by one ensemble member, the one with the highest SPICE-EQ training
likelihood. It supplies both SPICE-EQ (the equations) and SPICE-RNN (the network). Members are never averaged; results are
means over seeds. AIC and BIC are computed per participant (and experiment) and averaged, for the benchmark and SPICE-EQ only.

**Figures.** Every analysis writes a CSV, an annotated figure and a clean one (`<name>_clean`: marks, axes, tick labels and
colour bars only).

**Colours.** Every figure takes its colours from `spice/utils/plotting.py`, so a value or a model has the same colour everywhere. One diverging scale, `VALUE_CMAP`, runs purple (−1) → pink (−0.5) → white (0) → blue-green (+0.5) → yellow (+1). Correlations use all of it (`correlation_cmap()`, vmin −1, vmax 1). Rates and shares (0 to 1) use its upper half (`rate_cmap()`: white → blue-green → yellow), so a positive value has the same colour as a correlation; the lower half stays reserved for negative values. Missing cells are `EMPTY_COLOR` (light grey, darker than a near-white 0), and cell text switches between dark and white with `text_color()`. Categorical colours (groups, modules, seeds, hyperparameters, task domains) come from `palette_colors(n)` (along the scale, skipping its pale centre), and a selected element is marked in `HIGHLIGHT_COLOR` (the yellow end). Models: `MODEL_COLORS` — Benchmark purple, GRU light purple, SPICE-EQ blue-green, SPICE-RNN light blue-green.

---

## Mechanism forest and beta effects — `discovery/run_mechanism_tree.py`

```bash
python weinhardt2026/analysis/discovery/run_mechanism_tree.py               # every study
python weinhardt2026/analysis/discovery/run_mechanism_tree.py dezfouli2019  # some studies
```

Which equations do groups of participants of a study share (cores), which changes to them do smaller groups have in common, and how do these groups differ in behaviour? The analysis reads fitted equations only: no model is refitted and no discovery model is trained. The code is generic (`spice/utils/analysis/`, part of the pip package) and works on any SPICE model that was fitted several times to the same data; the runner adds the study's settings.

| Step | What happens | Where |
|---|---|---|
| 1. Consensus | In a seed, a term is present when more than half of the ensemble members have it. A participant has a *signed* term when at least 60 % of the seeds give it with the same sign. | `mechanism_tree.py`: `stack_seeds`, `consensus_signs` |
| 2. Cores | Core 1: the largest *tile* of signed terms of everyone, i.e. the set with the most terms × participants who have all of them (exact search over closed sets; ties are reported). Core k: the largest tile among the participants without cores 1..k-1, where lacking a term that is present in one of cores 1..k-1 counts as a state of its own (besides + and −); absences of other terms never count. A later core is thus often an earlier core without some of its terms, and says so. It goes on until fewer than 5 participants are left or they share nothing. Each core's *members* are its carriers among the participants it was chosen from; every participant is in at most one core. | `largest_cores`, `mechanism_forest` |
| 3. Changes | Per member everything beyond the core: a term outside the core, with its sign. Members carry the whole core, so no core term is missing or flipped. | `find_changes` |
| 4. Trees | One tree per core, over its members only. The largest tile of changes among the members not yet in a row (changes × members, at least 5) opens the next row and takes its members; then the next one. Every row is split further in the same way. A row that contains all changes of a sibling moves below it. Every member of a row carries its whole path (core and changes above). Rows are counts: they say which participants share an equation; step 5 says whether its changes go with it more often than chance. | `grow_tree`, `mechanism_tree` |
| 5. Chance | A core: do its terms (and, in a later core, the absences of earlier-core terms) occur together more often than if each occurred with its own frequency? Its terms shuffled independently among the participants it was chosen from. A row: are its changes tied to its parent (core and changes of the rows above), or to each other, more often than chance? The parent as one block and each own change shuffled independently over all participants; the parent's own co-occurrence stays, so a row does not inherit the significance of its core. Exact (hypergeometric) for two parts, else 10,000 shuffles. q (Benjamini-Hochberg) over all cores and rows; nominal, since cores and rows were chosen on the same data. | `chance_table` |
| 6. Dropping | A core is dropped with its tree when nothing in it is above chance, neither the core itself nor any of its rows; its members then have no core. The kept cores are numbered 1, 2, … again; q stays corrected over everything tested. `drop_cores=False` keeps every core. | `drop_chance_cores` |
| 7. Beta effects | Per core or row and criterion one Firth-penalized logistic regression, P(carrier) ~ criterion, against all other participants of the study. Carriers of a core: its members; of a row: the members of its core with the row's full path, wherever they sit in the tree (their number is in `betas.csv`). A row's beta holds the effect of its core and its changes together: compare it with the core's. q values (Benjamini-Hochberg) over all cores and rows of a criterion. | `betas.py` |
| 8. Embedding | Principal components of the participant embeddings, and distances between the means of the carriers of all cores and rows in the full embedding. | `embedding_map.py` |
| 9. Dynamics | What every module does under core 1 and under the changes of each of its top-level rows: return maps h(t) → h(t+1) with fixed points, or the output against an input. | `mechanism_dynamics.py` |

`mechanisms.analyse_mechanisms` runs all steps in this order; start reading there.

**Interpretation.** Two kinds of mechanisms. *General* mechanisms are the cores and rows of frequent changes; their evidence is the number of participants who carry them, and the chance test does not judge them (terms that nearly everyone has cannot occur together more often than chance). *Individual* mechanisms are cores and rows above chance: terms, or changes to a parent equation, that occur together more often than if each occurred with its own frequency. A row that is not above chance is an independent variation, counted but not claimed as a unit. All tests are one-sided: changes that avoid each other are not detected. Beta effects compare carriers with everyone else and say which carriers differ in a criterion, not that a change causes it.

**Settings of a study** (`studies/<study>/analysis_<study>.py`): `CRITERIA` (what the cores and rows are compared on: a statistic of the predictive checks, the mean of a data column, or two groups of participants), `participant_data` (derived columns, optional) and `DYNAMICS_LEVELS` (the inputs at which the dynamics are drawn). A study without `CRITERIA` is skipped; one whose seeds have NaN coefficients fails with a message.

**kolff2025 (group model).** One equation for all apes (`n_participants=1`, global gates), so there is nothing to split
into cores and rows, no embedding and no criteria. The runner skips it (no `CRITERIA`); its `results/mechanism_tree/` holds
the one equation (terms that 6 of 10 seeds give with the same sign) and its dynamics, from `analyse_mechanisms` with
`min_people=1, drop_cores=False` and neither criteria nor checkpoints. Its chance test is meaningless with one unit.

**weber2024 (until its remaining seeds are fitted).** 8 of its 10 final seeds have NaN coefficients, so the runner fails on it
and leaves its results alone. Its `results/mechanism_tree/` comes from the two seeds without NaN (1 and 7): a term counts when
both seeds give it with the same sign (`votes_share=1.0`), and the core is kept although nothing is above chance
(`drop_cores=False`): one core of 11 terms × 26 participants, 4 rows, 4 of 30 participants without the core, 0 of 5 tests
above chance. It is a placeholder; redo it with the runner once all 10 seeds are fitted. Made with:

```python
from weinhardt2026.analysis.discovery.run_mechanism_tree import load_criteria
from spice.utils.analysis.mechanisms import analyse_mechanisms
from weinhardt2026.utils.models import final_checkpoints, seed_matrices
from weinhardt2026.utils.studies import analysis_settings, results_path

study, seeds = 'weber2024', ('rs1.pkl', 'rs7.pkl')
matrices = [m for name, m in seed_matrices(study).items() if name.endswith(seeds)]
checkpoints = [path for path in final_checkpoints(study, 'spice') if path.endswith(seeds)]
analyse_mechanisms(matrices, results_path(study, 'mechanism_tree'), criteria=load_criteria(study), checkpoints=checkpoints,
                   levels=analysis_settings(study, 'DYNAMICS_LEVELS', default=None), title='weber2024 seeds 1, 7',
                   clean=True, votes_share=1.0, drop_cores=False)
```

**Output** in `studies/<study>/results/mechanism_tree/`: `tree.csv` (one line per core and row: new terms, people, where they end, carriers, chance level, p, q), `participants.csv` (core and last row of every participant), `betas.csv`, `distances.csv`, `dynamics.csv`, `figure_mechanism_tree[_clean]` and `figure_mechanism_dynamics[_clean]`.

**Reading the figure** (`figure_mechanism_tree`). All kept cores in one figure (the title says how many participants have none), each (dark grey band) followed by the rows of its tree (lighter with every level). *people*: members of the core or the row. *q*: stars of its test against chance (`*` q < .05, `**` q < .01, `***` q < .001; carriers, chance level and q are in `tree.csv`). Tile colour: mean coefficient of the row's participants, relative to the largest row mean of that column over all cores. Black frame: new in this row (every term of a core). Circle: a term of an earlier core that all members of this later core lack. No tile: the members differ on that term, or nobody has it. Beta tiles: carriers of the core or the row's full path against everyone else (more participants than the row's count when others carry the path elsewhere in the tree); pale and hatched: q > .05; empty: fewer than 5 participants on one side; `!`: too strong to estimate.

---

## Model evaluation — `evaluation/run_model_evaluation.py`

One column per study, one bar per model (mean over seeds ± SD, dots = seeds). Rows:

1. **Held-out prediction** on the test blocks. Studies with choices: average trial likelihood. Studies scored by their own
   likelihood (`log_likelihood` in the config: bruckner2025, weber2024, foucault2026): log likelihood per trial. The latter is
   a density, so only differences between models can be interpreted, not its level.
2. **Posterior predictive check:** the overall nRMSE, read from the results of `run_posterior_predictive.py`.
3. **AIC** and 4. **BIC** per trial on the training blocks. A group model (kolff2025) is scored once, on the pooled data.

The scores of a study are cached; `--recompute` scores again, which is needed after a refit. Bars start at the bottom of the
zoomed axis, not at 0, and columns of the same kind of score share the length of the axis.

---

## Posterior predictive checks — `evaluation/run_posterior_predictive.py`

Every final model runs the experiment 100 times (run r with random seed r), and the simulated behaviour is compared with the
participants' on summary statistics. The statistics of a study are `PREDICTIVE_CHECKS` in its `analysis_<study>.py`, built
from `utils/statistics.py`.

Score: **nRMSE** per statistic and instance = RMSE across participants between the real value and the instance's value pooled over runs, divided by SD(real) (≥ 10 participants). It is paired, so it penalizes both a shifted population and scrambled individuals; even the true model stays above 0 (real values are finite-trial estimates), and a model without individual differences lands near 1. A grid's score is the mean over its cells, the instance's overall score the mean over panels (`panel = all`); reported as mean and SD over instances.

| Study | Panels |
|---|---|
| braun2018 | P(Switch) \| point difference (rows) × repeats of the current task (columns); P(Switch) \| value change (current constant/decrease × other constant/increase; rows) × repeats (columns). The inputs of trial t condition the decision at t + 1. |
| bustamante2023 | P(Exit) \| last reward, all conditions pooled (quantile bins); mean exit reward; reward rate (reward / time, harvest and travel durations) |
| dezfouli2019, ganesh2024a, eckstein2026 | P(Best Arm); P(Switch \| Lose); P(Stay \| Win); reward rate (reward / trial); P(Best Arm) \| block progress (5 bins; not eckstein2026, whose payouts drift). Best arm: dezfouli2019 the session's higher reward probability, eckstein2026 the highest payout on the trial, ganesh2024a the side the block's contingency favors. Win = reward > 0.5. |
| dezfouli2019, eckstein2026 | + P(Switch at t + 1) \| reward history: the rewards at t, t − 1, t − 2 as + / − (above / below the real data's mean reward before a switch; patterns +++, ++−, +−−, −−−, −−+, −++); P(Switch at t + 1) \| reward change r_t − r_{t−1} (rows; dezfouli2019 its values −1/0/+1, eckstein2026 quantile bins) × repeats of the current choice (columns) |
| eckstein2026 | + cyclic sequences per block (4 consecutive choices visiting all arms in one rotational direction); the participant with the most is left out of the figure (not the score) |
| ganesh2024a | + summary statistics (the four single statistics as columns, drawn right below them) \| \|contrast difference\| (rows; 0.01-wide bins up to 0.1, one bin above; P(Switch \| Lose) and P(Stay \| Win) by the contrast of the feedback trial); the same \| contingency (rows: 70/30, 100/0) |
| bruckner2025 | rows: age group (children, younger adults, older adults), columns: \|prediction error\| (5 quantile bins): P(Move) without push (1 − perseveration; a move is an update ≥ 0.5 px); learning rate without push; learning rate with push; anchoring (slope of the update on the push) |
| weber2024 | P(Move) \| condition (volatility × stochasticity) × \|prediction error\|; learning rate of moves (update / prediction error) in the same cells; response time (first non-stay frame, 20 frames/s) \| condition × beam duration. A move is a displacement > 3° (a stay is von Mises with ≈1° s.d.). |
| foucault2026_<environment> | P(Move) and the learning rate of moves \| beam s.d. (10° / 30°) × \|prediction error\| |
| kolff2025 | P(Groom) overall and after partner solicitation / preparation / grooming and own grooming; own acts before the first groom (group model) |


**Saved simulations.** The runs are saved per model and re-used until its checkpoint changes, so a new statistic or figure needs
no simulation (`--resimulate` forces one, `--keep_simulations` keeps old ones after a refit). `--recount` counts again after the
definition of a statistic changed. All studies together take about 20 GB; simulating takes 30–60 minutes per study on a CPU
(eckstein2026: about 6 hours, therefore `slurm_jobs/ppc_eckstein2026_hpc3.sh`).

**Rollout figure** (studies with `PREDICTIVE_CHECKS.rollout`; so far weber2024). One seed per model simulates the task
once more (torch seed 0), and the study draws its own figure of the simulated trajectories (`ppc_rollout.png/.pdf`, `_clean`,
`ppc_rollout.csv`, `ppc_rollout_histograms.csv`). The seed per model is the one with the median held-out score in
`results/model_evaluation/model_evaluation.csv` (the first seed if the model is not scored there). The rollout is drawn after
every run; `--rollout` draws only the rollout, without the 100-run simulations. `--rollout_spice_seeds 1 7` draws one figure
per given SPICE seed instead (`ppc_rollout_seed<k>*`); the other models keep their median seed.

- **weber2024** (`analysis_weber2024.rollout`): every model plays the first 100 beams of every session from the real first
  shield. One row per model (GRU, Benchmark, SPICE-EQ, SPICE-RNN): session 0, beams 1–30, frames on the x-axis. Each row shows
  the real shield (black), the model's shield, its belief (dashed: SPICE's μ_t+1, read from the model's state along its own
  trajectory; the Benchmark's normative ideal location; the GRU has none) and the beams (thick dots). Angles are unwrapped
  around the real shield. Below: histograms of the response time (onset to the first non-stay step; a key still held from the
  previous beam counts as 0.1 s) and of the move duration (one key press: consecutive steps in one direction) over these
  beams, real vs every model. Settings at the top of the section: `ROLLOUT_SESSION`, `ROLLOUT_BEAMS`, `HISTOGRAM_BEAMS`.
  About 1.5 minutes per figure.

### The simulated tasks

`utils/task.simulate` calls the study's `generate_behavior(model, dataset)` in `benchmarking_<study>.py`. The model sees its own
responses, trial by trial; the first response is random.

- **Outcomes replayed from the data**, where the CSV stores them for every option: ganesh2024a, eckstein2026, bruckner2025,
  weber2024, foucault2026.
- **Reward process simulated:** dezfouli2019 (with the reward probabilities of each block, see
  [studies.md](studies.md)), braun2018, bustamante2023.
- **kolff2025** replays the partner's acts and the timing of the focal ape's acts; only the decision to groom is simulated.

---

## Equation stability — `validation/run_equation_stability.py`

How reproducibly the seeds find the same equations: per term the agreement between seeds and the coefficients per seed, and per
pair of terms whether the seeds trade one off against the other and whether the data could tell them apart at all
(`coefficient_identifiability.py`).

---

## Model identification — `validation/model_identification/`

Does each model win on data that it simulated itself? SPICE, the benchmark and the GRU each simulate one dataset per study, all
are refitted to all datasets, and the best score per participant gives a confusion matrix.

1. `generate_datasets.py` simulates from the median seed of each model. The study says which columns are simulated
   (`SIMULATED_DATA` in `analysis_<study>.py`).
2. `fit_confusion_matrix.py` refits with seeds 10–19: SPICE on the cluster (`slurm_jobs/confusion_matrix.sh`), the benchmark and
   the GRU locally (`--fitters benchmark gru`).
3. `run_model_identification.py` scores the fits and draws the matrices (`--cached`: from the saved scores).

---

## Parameter recovery

Two ground truths:

- **Q-learning** (`studies/synthetic/`): agents with every combination of reward learning, asymmetric learning, forgetting and
  choice perseveration, 32 to 512 participants, 8 datasets per size, 10 seeds each (`slurm_jobs/parameter_recovery.sh`).
- **SPICE** (`validation/run_spice_recovery.py`): the refits of the model identification to the data that SPICE simulated.

In both, a participant has a term if more than half of the seeds give it, and `term (+)` and `term (-)` count as different
terms. Precision is grouped by properties of the *recovered* model, since that is all a user sees; recall by the ground truth.
`validation/run_recovery_by_target.py` puts both on one scale: trials, participants with the term, effect size
(`--recoveries {qlearning,spice} --split` for one recovery per dataset size or study).

---

## GRU grid search

See [`analysis/grid_search/README.md`](../analysis/grid_search/README.md). SPICE and the benchmarks have one fixed configuration.

---

## Adding a study

1. Write its folder in `studies/` (files: top of `utils/studies.py`) and add it to `registered_studies.py`.
2. Fit SPICE and the benchmark; run the GRU grid search and copy the selected GRUs to `params/`.
3. Run the predictive checks, then the model evaluation, which reads their score.
4. Run the mechanism tree and the equation stability.
5. Run the model identification, then the SPICE → SPICE recovery, which uses its fits.
