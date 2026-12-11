# SPICE Analyses

Everything the paper reports is produced from the **final models** (`weinhardt2026/studies/<study>/params/`, ten seeds per model kind; `weinhardt2026/utils/final_models.py`) by the paper runners in `weinhardt2026/analysis/`, and written only to results folders:

- `weinhardt2026/results/<item>/` — results across studies, and
- `weinhardt2026/studies/<study>/results/<item>/` — results per study.

[`weinhardt2026/results/README.md`](../weinhardt2026/results/README.md) is the index of what lives where.

**Two layers.** `spice/utils/analysis/` (part of the pip package) holds the generic analyses: they work on any directory of SPICE fits of one model to one dataset and need no study names — currently equation discovery (with its clustering and beta-effect libraries). `weinhardt2026/analysis/` holds the paper runners, which call the generic analyses for every study or run the paper-specific ones; there are no separate figure scripts. Every analysis writes a CSV and one **annotated** figure (`<name>.pdf/.png`); with `clean=True` / `--clean` also a **clean** one (`<name>_clean.pdf/.png`: marks, axes, tick labels and colour bars only). The paper runners always ask for the clean version.

**Colours.** Every figure takes its colours from `spice/utils/plotting.py`, so a value or a model has the same colour everywhere. One diverging scale, `VALUE_CMAP`, runs purple (−1) → pink (−0.5) → white (0) → blue-green (+0.5) → yellow (+1). Correlations use all of it (`correlation_cmap()`, vmin −1, vmax 1). Rates and shares (0 to 1) use its upper half (`rate_cmap()`: white → blue-green → yellow), so a positive value has the same colour as a correlation; the lower half stays reserved for negative values. Missing cells are `EMPTY_COLOR` (light grey, darker than a near-white 0), and cell text switches between dark and white with `text_color()`. Categorical colours (groups, modules, seeds, hyperparameters, task domains) come from `palette_colors(n)` (along the scale, skipping its pale centre), ordinal levels (e.g. significance tiers) from `shade_colors(n)` (blue-green, light → dark), and a selected element is marked in `HIGHLIGHT_COLOR` (the yellow end). Models: `MODEL_COLORS` — Benchmark purple, GRU light purple, SPICE-EQ blue-green, SPICE-RNN light blue-green.

| Paper item | Runner (`weinhardt2026/analysis/`) | Output |
|---|---|---|
| Equation discovery: mechanisms, their correlations, beta effects | `discovery/run_equation_discovery.py [<study> ...]` | per study `results/equation_discovery/` |
| Model evaluation | `evaluation/run_model_evaluation.py` | `results/model_evaluation/`; per study `results/model_evaluation/` |
| Posterior predictive checks | `evaluation/run_posterior_predictive.py all` | per study `results/posterior_predictive/` |
| Parameter recovery (Q-learning ground truth) | `validation/run_parameter_recovery.py` | `results/parameter_recovery/` |
| SPICE → SPICE recovery | `validation/run_spice_recovery.py` | `results/parameter_recovery/spice_recovery/`; per study `results/parameter_recovery/` |
| Recovery by target (share × effect-size grids) | `validation/run_recovery_by_target.py --recoveries {qlearning,spice} --split` | `results/parameter_recovery/` |
| Equation stability | `validation/run_equation_stability.py all` | per study `results/equation_stability/` |
| Model identification | `validation/model_identification/` pipeline | `results/model_identification/` |
| SPICE grid search | `grid_search/run_spice_grid_search.py` | dezfouli2019 `results/grid_search/` |
| Benchmark / GRU grid search | `grid_search/run_benchmark_grid_search.py` | `results/benchmark_grid_search/` |
| Morphing (dezfouli2019) | `explorative/run_morphing.py` | dezfouli2019 `results/morphing/` |

Paths are relative to `weinhardt2026/`; scripts run from the repository root. The study run scripts (`studies/<study>/<study>.py --seed <seed>`) load the final models of one seed (`utils/final_models.seed_checkpoint`) and, with `--analysis`, print a quick model evaluation; they write no results and fit nothing except the maximum-likelihood benchmarks of bruckner2025 and foucault2026.

See [training.md](training.md) for the model/training internals these analyses consume, and [studies.md](studies.md) for the studies.

---

---

## Generative Benchmarking (`weinhardt2026/utils/task.py`)

Generative benchmarking simulates new behavioral data by running a fitted model through the original task environment. This produces synthetic datasets that can be compared against the original human data — the basis for the posterior predictive checks and the model-identification datasets below.

### Architecture

```
task.py                          # Shared infrastructure
├── Env (base class)             # Abstract task environment
└── generate_behavior()          # Batched trial-by-trial generation loop

studies/<study>/benchmarking_<study>.py  # Per-study file
├── get_dataset()                # Load & split data
├── BenchmarkModel (nn.Module)   # Hand-coded cognitive model (e.g. GQLModel)
├── Environment<Study>(Env)      # Study-specific reward mechanics
└── generate_behavior()          # Thin wrapper → calls shared _generate_behavior
```

### Env Base Class

All task environments subclass `Env` and implement batched `reset()` + `step()`:

```python
class Env:
    def __init__(self, n_actions: int, n_participants: int, n_blocks: int):
        ...

    @property
    def n_sessions(self) -> int:
        return self.n_participants * self.n_blocks

    def reset(self, block_ids: torch.Tensor, participant_ids: torch.Tensor = None) -> None:
        """Set up per-session environment state from dataset metadata."""
        ...

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One trial for all sessions in parallel.
        Args:    action: (n_sessions,) integer action indices.
        Returns: (reward, terminated) — both (n_sessions,) tensors.
        """
        ...
```

### Shared `generate_behavior()` Flow

1. Extract `block_ids` and `participant_ids` from dataset metadata (`xs[:, 0, 0, -3]` and `xs[:, 0, 0, -1]`)
2. Call `environment.reset(block_ids, participant_ids)`
3. Resolve the model's device (`model.device` for a `SpiceEstimator`, else its parameters); the model is called as `model(obs, state)`
4. Draw the first action uniformly at random (the model has seen no trial yet)
5. For each trial `t` in `range(n_trials)`:
   - `reward, _ = environment.step(action_idx)` — environment gives reward for current action
   - Build observation: one-hot action + partial-feedback reward (NaN for unchosen) + metadata from original dataset
   - Forward pass: `rnn(obs, state)` for `BaseModel`, `rnn(obs, state)` otherwise
   - Normalize logits: 5D `(E,B,T,W,A)` → mean over ensemble → 4D → extract `(B, A)`
   - Sample next action: `multinomial(softmax(logits))`
6. Restore NaN padding for variable-length sessions (matching original dataset structure)

`use_sindy` (SPICE-EQ vs SPICE-RNN) is set by the caller. Wrappers that unwrap a `SpiceEstimator` (bruckner2025, weber2024) must not call `BaseModel.eval()` on it: its default `use_sindy=True` would silently turn every SPICE-RNN run into SPICE-EQ.

**Replay what the data record.** Where the CSV stores the outcome of every option on every trial, the environment replays it instead of simulating a reward process, so a model is tested on the trials the participant actually faced: ganesh2024a (`reward_left`/`reward_right`; the contrast–reward contingency changes per block and is not stored), eckstein2026 (`payout_1..4`, scaled like `normalize_rewards`), bruckner2025 (outcomes, change points) and weber2024 (laser trajectories). dezfouli2019, braun2018 and bustamante2023 simulate the task's reward process (dezfouli2019: Bernoulli rewards with each session's own probabilities, `p_reward_0`/`p_reward_1` from the block condition of the authors' raw data, see [studies.md](studies.md#dezfouli2019--two-armed-bandit-in-depression--bipolar-disorder); the block number does not determine them). kolff2025 replays the partner's acts and the timing of the focal ape's acts and is closed-loop only on the modelled decision (groom or not; the non-grooming act is the real one or, where the real act was grooming, drawn from the observed non-grooming acts).

**Result**: a synthetic `SpiceDataset` with the same shape/metadata as the input, but actions (and derived rewards) drawn from the fitted model instead of the human participant. The posterior predictive checks and the confusion matrix reach it through each study's `simulation_<study>.py` (see [Posterior Predictive Checks](#posterior-predictive-checks--evaluationrun_posterior_predictivepy)).

### Study-Specific Environment Pattern

```python
class EnvironmentMyStudy(Env):
    REWARD_PROBS = torch.tensor([...])  # Task-specific reward structure

    def __init__(self, n_actions, n_participants, n_blocks):
        super().__init__(n_actions, n_participants, n_blocks)

    def reset(self, block_ids, participant_ids=None):
        # Map block IDs to per-session reward parameters
        self.session_reward_probs = self.REWARD_PROBS[block_ids]

    def step(self, action):
        # Sample rewards based on task mechanics
        probs = self.session_reward_probs[torch.arange(len(action)), action]
        reward = torch.bernoulli(probs)
        return reward, torch.zeros(len(action), dtype=torch.bool)
```

### Study-Specific `generate_behavior` Wrapper

```python
def generate_behavior(model, path_data=None, dataset=None, save_dataset=None):
    if dataset is None:
        dataset, _, _ = get_dataset(path_data=path_data)
    environment = EnvironmentMyStudy(
        n_actions=dataset.n_actions,
        n_participants=dataset.n_participants,
        n_blocks=N_BLOCKS,
    )
    return _generate_behavior(dataset=dataset, model=model, environment=environment, save_dataset=save_dataset)
```

---

## Paper Analyses (`weinhardt2026/analysis/`)

```
analysis/
├── discovery/run_equation_discovery.py      # equation discovery for every study (calls spice.utils.analysis)
├── evaluation/
│   ├── model_evaluation.py                  # scoring library (likelihoods, AIC/BIC, parameter counts)
│   ├── run_model_evaluation.py              # model comparison figure
│   └── run_posterior_predictive.py          # posterior predictive checks
├── validation/
│   ├── run_parameter_recovery.py            # Q-learning ground truth (synthetic datasets)
│   ├── run_spice_recovery.py                # SPICE ground truth (the model-identification refits)
│   ├── run_recovery_by_target.py            # both recoveries by carriers / share / effect size
│   ├── run_equation_stability.py
│   └── model_identification/                # confusion matrix SPICE vs benchmark (scripts, data/, runs/)
├── grid_search/                             # SPICE and benchmark/GRU grid searches (README.md: checkpoint names)
└── explorative/run_morphing.py              # dezfouli2019 only
```

Shared loading:
- `utils/studies.py` — the study registry `STUDIES` (label, test blocks, `csv_to_dataset` arguments, benchmark and GRU loaders) and `GROUP_STUDIES` (kolff2025); `load_dataset(study)`, `load_study(study)`, `spice_estimator(spice_module, dataset_train, **overrides)` (a study's `SpiceEstimator` as `run.py` builds it), `load_spice`, `predict`, and the per-session scores (`discrete_session_nll`, `continuous_session_sse`, `response_session_sse`). Data and SPICE estimators are rebuilt exactly as `slurm_jobs/grid_search.sh` → `run.py` built them, so every model is scored on the split it was trained on.
- `utils/final_models.py` — `final_checkpoints(study, kind)`, `best_checkpoint(study, kind)` (highest training likelihood; SPICE: of its best member), `load_best`, `model_setup(study, kind)` (path → model loader and training data, kolff2025 included) and `seed_matrices(study)` (per final SPICE seed and module: coefficients, presence = ensemble majority, terms; cached in `results/equation_stability/matrices.pkl`).
- `utils/study_models.py` — simulation modules (`load_study_module`), `EnsembleMember`, per-member training likelihoods (`member_train_loglik`, `select_spice_members`).
- `utils/participant_metrics.py` — per-participant criteria (`study_data`: the study's data with derived criterion columns; `REWARD_COLUMNS`, `reward_rate`).
- `spice/utils/analysis/loading.py` — `load_estimator(model_path, spice_class, spice_config, n_actions, n_participants, n_experiments, polynomial_degree, model_kwargs, eval_mode, **estimator_kwargs)` loads one checkpoint without the training data.

### Equation Discovery (library) — `spice/utils/analysis/equation_discovery.py`

Which mechanisms recur across the seeds of one SPICE fit, how they co-occur across participants and how they relate to behaviour. Generic: it takes a directory of fits (seeds) of one SPICE model to one dataset and the model's module, and needs no study name.

```bash
python -m spice.utils.analysis.equation_discovery \
    --models-dir fits/ --module my_study.spice_model --data my_study.csv \
    --criterion reward --output-dir results/equation_discovery [--clean]
```

`--module` is a dotted module path exposing `SpiceModel` and `CONFIG` (optionally `ESTIMATOR_KWARGS`, `prepare_dataframe`, `prepare_dataset`). Every file of `--models-dir` is loaded with `SpiceEstimator.load_spice` for that architecture (`model_loader`: n_actions, n_items, n_reward_features and n_experiments from the dataset, plus `ESTIMATOR_KWARGS`); a file that does not load (another model, another architecture) is skipped and logged (`seed_matrices`). The data columns go to `csv_to_dataset` (`--df-participant-id`, `--df-block`, `--df-experiment-id`, `--df-choice`, `--df-feedback`, `--additional-inputs`, `--timeshift-additional-inputs`, `--continuous-action`; `load_dataset` applies the module's `prepare_dataframe` before and `prepare_dataset` after it). In Python: `equation_discovery(matrices_per_seed, output_dir, votes=6, criteria=(), data=None, participant_col='participant', min_count=5, alpha=0.05, clean=False, **clustering)`.

1. **Groups per seed** (`cluster_seed`): the presence dendrogram of the sign-split terms ([Coefficient Clustering](#coefficient-clustering-library--spiceutilsanalysiscoefficient_dendrogrampy): distance 1 − φ, per-module permutation test with FWER control, `n_permutations = 10000`, `grouping_alpha = .05`; only terms carried by at least `min_carriers = 5` participants are clustered). Within a seed a participant carries a term if the majority of the ensemble members do.
2. **Mechanisms across seeds** (`core_mechanisms`) by **joint support** — the number of seeds with one significant group containing *all* of a term set's terms (pairwise support, two terms grouped together in a seed, is not enough: it chains distinct mechanisms). `joint_tree` merges the terms agglomeratively, always the pair of clusters whose union has the highest joint support (ties: the smaller union first, then term order), at height 1 − support / n_seeds, so the tree is monotone and its x-axis is joint support. Its clusters cut at `votes = 6` seeds (a majority of 10) are the mechanisms: the maximal term sets grouped all together in ≥ 6 seeds. Only terms that some other term is grouped with in ≥ `votes` seeds enter the tree. Mechanisms are numbered M1, M2, … in the model's module order, within a module by carriers (participants carrying all its terms in ≥ `votes` seeds; joint support breaks ties).
3. **Consensus presence**: a participant carries a term (and a mechanism, if all its terms) when at least `votes` seeds give it to them; used by the correlations and the beta effects.
4. **Minimum full carriers** (`recurring_mechanisms`): a mechanism is reported only when at least `min_carriers = 5` participants carry *all* of its terms by consensus — the clustering's own minimum, applied to the whole mechanism instead of the single term. A term set can recur across seeds (step 2) while hardly anyone carries it in full, because different participants complete it in different seeds; e.g. dezfouli2019's reward-not-chosen {1⁻, h²⁻} recurs in ≥ 6 seeds but has 2 full carriers, the only mechanism the rule removes across the paper's studies.
   - **Backing.** With discrete data some hypotheses can never become significant, however the data fall: a set carried by k participants cannot co-occur more tightly than in those k, and for small k even perfect co-occurrence stays within chance (Tarone 1990, *Biometrics* 46:429–434: untestable hypotheses may be left out of the multiple-testing family, which is valid and raises the power for the rest). The same argument fixes the minimum support of significant combinations in combinatorial association mining (LAMP; Terada et al. 2013, *PNAS* 110:12996–13001). In the paper's studies this bound lies at k ≤ 4 (see the activity filter in [Coefficient Clustering](#coefficient-clustering-library--spiceutilsanalysiscoefficient_dendrogrampy)), so 5 is the smallest count above it; it is the same threshold as the beta effects' `min_count = 5`, so every reported mechanism can enter the beta analysis on the carrier side.
   - **Why a count, not a test.** A co-occurrence test (joint carriers vs independent per-term shuffles) would also remove the 2-carrier set, but it only detects co-occurrence that varies between participants: a near-universal mechanism (bustamante2023 reward-chosen {1⁻, r⁺}, 248/250) has exactly the joint carriers its terms' prevalences force and can never pass, although a mechanism shared by (almost) everyone is a finding. Bootstrap clade support over participants does not replace the rule either: a pair carried perfectly by k participants reappears in every resample that draws one of them, so its support is ≈ 1 − e^(−k) (0.86 for k = 2), i.e. bootstrapping rewards exactly the small, clean groups the rule removes.
   - **Why a count, not a share.** As with the term filter, a count keeps one rule for 30 and for 862 participants; testability depends on the number of carriers, not on their share.

Figures (each also `_clean` with `--clean`):
- **Reduced equation matrix** (`figure_equation_matrix`): one row per mechanism, grouped by module. Modules whose terms are of the same kind share one term axis (e.g. the chosen and not-chosen versions of a module; `_chosen`/`_not_chosen`/`_repeat`/`_switch` are stripped, `module_family`), other modules get their own. Term labels use symbols: the module's own state as an indexed v (v_wm, v_r, v_c, v_b for the bandit modules, x for others; `generic_term`, `STATE_SYMBOLS`), inputs as r, c, … (`INPUT_SYMBOLS`; other inputs by name); † marks a stateless module (its value is the sum of its terms). A filled cell is a signed term of the mechanism: its value is the term's median coefficient in the participants carrying the whole mechanism (pooled over the seeds carrying it; the median, as coefficients are bounded at zero per sign and skewed), its colour the φ at which the term joins the mechanism (1 − join distance, mean over those seeds). Hatched grey cells: the term is not in that module's library. Since a group needs a significant merge (above the permutation null's tightest chance φ), this φ is always clearly positive.
- **Mechanism correlations** (`figure_mechanism_correlations`, `.csv`): φ between the mechanisms' consensus presence across participants, as one lower-triangular matrix (rows M2..Mn, columns M1..Mn−1). Thin lines: module boundaries; dashed box: both mechanisms in one module; * = Fisher exact test, BH-corrected (`scipy.stats.false_discovery_control`), q < .05. The CSV holds per pair the carriers, co-occurrence, φ and q. Pairwise counts bound but do not determine how often three or more mechanisms co-occur. Both matrices share one colour scale (`PHI_CMAP`, the shared `correlation_cmap()` on φ ∈ [−1, 1]), so a within-mechanism φ and a between-mechanism φ read the same.
- **Joint-support dendrogram** (`figure_mechanism_dendrogram`, `mechanisms.csv`): one panel per module, the joint-support tree with the mechanisms coloured and labelled with their joint support, dashed line at the `votes` cut. The CSV holds per mechanism its joint support, merge distances in the seeds carrying it and the mean per-seed critical distance.
- **Mechanism dynamics** (`figure_mechanism_dynamics`, `mechanism_dynamics.csv`; `spice/utils/analysis/mechanism_dynamics.py`): one row per mechanism (M1, M2, …), its carriers' equations as functions. A carrier's equation is its module's consensus equation (terms carried in ≥ `votes` seeds, median coefficient over the seeds with that sign); the typical equation takes the median over all carriers (0 where a carrier lacks the term). Modules whose library contains their own state update as h_{t+1} = h_t + Σ terms: one return-map panel (h_t → h_{t+1}) per input level, with carriers thin, the typical map bold, a cobweb from h_0 = 0 and the fixed points (g(h*) = 0; stable when \|f′(h*)\| < 1, half-life ln 0.5 / ln \|f′\|; filled = stable). Stateless modules get one panel of h over one input (curves, optionally one per value of a second input) or over discrete conditions. The input levels come from `dynamics_levels` / `dynamics_fixed` (default: all inputs 0; h over the module's first input in [0, 1]); the paper runner reads them from `weinhardt2026/analysis/discovery/mechanism_dynamics_levels.py`. The CSV holds per mechanism and level the typical equation, fixed points, slope, stability, half-life and the carriers' stability counts (stateless: h at the range's ends and middle). Skipped when there are no mechanisms.
- **Beta effects** (`figure_mechanism_betas_<criterion>[_<group>_vs_<reference>]`, `betas_structural_mechanisms_<...>.csv`; only with a criterion): the structural beta effect and 95% profile interval of every mechanism on the criterion (`analysis_mechanism_betas`, [Structural Beta Effects](#structural-beta-effects-library--spiceutilsanalysiscoefficient_betaspy)), rows M1, M2, …, black = significant (q < .05), white = n.s., n.t. = not tested (fewer than `min_count = 5` carriers or non-carriers, or not estimable). The CSV lists every node, including the terms outside the mechanisms. Skipped when there are no mechanisms.

Criterion flags (`--criterion`, `--criterion-type continuous|discrete`, `--criterion-aggregate`, `--block-col`, `--criterion-map VALUE=LABEL ...`, `--comparison GROUP:REFERENCE ...`, `--reference`, `--min-count`, `--alpha`) are passed on to `analysis_mechanism_betas`.

Caches in the output directory: `equation_matrices.pkl` (per seed: coefficients, presence, terms; reused while the directory holds the same files) and `seed_clusters.pkl` (groups per seed; reused while the clustering settings and seed count are unchanged).

### Equation Discovery (paper runner) — `discovery/run_equation_discovery.py`

```bash
python weinhardt2026/analysis/discovery/run_equation_discovery.py                 # every study
python weinhardt2026/analysis/discovery/run_equation_discovery.py dezfouli2019    # some studies
```

Per study: the data with its derived criterion columns (`utils/participant_metrics.study_data`), loaded through the study's `csv_to_dataset` arguments (`STUDIES[study]['data_kwargs']`) and module (`studies/<study>/spice_<study>.py`); the seeds are the files of `studies/<study>/params/` (the benchmark and GRU checkpoints there do not load as SPICE models and are skipped); `equation_discovery` with `VOTES = 6`, the study's `CRITERIA` and `clean=True`. Not for kolff2025 (one group model: no individual differences to discover). Outputs in `studies/<study>/results/equation_discovery/`.

| Study | Criteria (`CRITERIA`) |
|---|---|
| dezfouli2019 | reward rate; diagnosis (Depression vs Control, Bipolar vs Control, Bipolar vs Depression); Patients (Depression + Bipolar) vs Control |
| ganesh2024a, eckstein2026 | reward rate (`reward`) |
| bustamante2023 | reward per second: every round is a fixed 240 s window, so round total / 240 s, averaged over rounds (`block_col='overall_round'`; travel time and missed responses lower it) |
| braun2018 | RT switch cost: mean RT on switch minus repeat trials (RTs 200–3000 ms); a participant who never switches has none and is left out |
| weber2024 | reward rate = catch rate (`laser_caught`). The trial-count check flags it (r = 0.38 with log trials), but before cropping every participant has 8590 beams: cropping each block to the first catch removes 0.9–1.8%, fewer for good catchers, so any performance criterion correlates with trial count without a meaningful difference in data amount |
| bruckner2025 | reward rate (`trial_reward` = coin value `r_t` if caught); age group, every pair of children (code 1, 7–11 y), younger adults (3, 20–28 y) and older adults (4, 61–76 y); adults (younger + older) vs children |

The merged contrasts (Patients, adults) map several codes onto one group (`criterion_map`). The study-specific criteria are defined in `utils/participant_metrics.py`.

**braun2018 reward rate** (morphing default; switch rate was set aside as a criterion as circular — terms that drive switching are necessarily more common in participants who switch more). The points are not in the CSV, but a block ends when they reach 500 (reconstructed from the task values — both start at 5 per block, `current`/`other` flag the ±1 changes caused by the previous choice, `difference` is the display before the choice — the gap-free blocks total 495–508 points; participants are assumed correct on every trial). So the block's points are the target, and the rate is 500 / the block's summed response times (all trials; excluded trials, ~11% of the rows, at the block's mean RT), averaged over the participant's blocks. Summing RTs instead of using the block duration leaves out the response-stimulus interval (200 or 1100 ms, 6 blocks each).

### Model Comparison Figure — `evaluation/run_model_evaluation.py`

The paper's model comparison: one column per study (discrete studies first, kolff2025 included, then the continuous studies bruckner2025, weber2024 and foucault2026's two environments), one bar per model (GRU, Benchmark, SPICE-EQ, SPICE-RNN; bar = mean over the final seeds of `weinhardt2026/utils/final_models.py`, ± SD, white dots = seeds). Each SPICE seed is scored as its ensemble member with the highest SPICE-EQ training likelihood (`utils/study_models.best_member`), which supplies both SPICE-EQ and SPICE-RNN; `utils/studies.predict` refuses a whole ensemble. Data and SPICE estimators come from the `utils/studies.py` registry, so every model is scored on the split the SPICE checkpoints were trained on.

```bash
python weinhardt2026/analysis/evaluation/run_model_evaluation.py              # cached evaluation + plot
python weinhardt2026/analysis/evaluation/run_model_evaluation.py --recompute  # re-evaluate (new checkpoints)
```

Rows:
1. **Held-out prediction** (test blocks), by score kind (`run_model_evaluation.score_kind`): discrete → average trial likelihood exp(−NLL / n_trials); likelihood (continuous studies, scored by their own likelihood, `LOG_LIKELIHOOD_FN` of the SPICE module: bruckner2025's update mixture, weber2024's and foucault2026's move/stay mixture) → log likelihood per trial (a density: only differences between models are comparable, not its level against the discrete studies).
2. **Posterior predictive check**: read per (model, seed) from the study's `results/posterior_predictive/ppc_scores_instances.csv` (see [Posterior Predictive Checks](#posterior-predictive-checks--evaluationrun_posterior_predictivepy)); nRMSE for every study. Read at plot time, so re-running the checks only needs a re-plot, not `--recompute`.
3. **AIC / trial** and 4. **BIC / trial** (training blocks, Benchmark and SPICE-EQ only): per (participant, experiment) group, divided by the group's trials, averaged over groups (`grouped_information_criteria`: `aic_per_trial_mean`, `bic_per_trial_mean`). SPICE-EQ counts each group's active coefficients; a SPICE model with one experiment slot (weber2024, `n_experiments=1`) shares it across experiments.

The figure orders its columns by kind (discrete, likelihood). The posterior predictive checks of the likelihood studies are nRMSEs of summary statistics, as the discrete studies', and share their span and label (`panel_kind`). Within a row, the columns of one kind share the y-axis span (the largest range among them), so equal differences look equal. Bars rise from the bottom of the zoomed axis, not from 0.

**kolff2025** is not in the `STUDIES` registry (`GROUP_STUDIES`, `evaluate_group_study`): its models are group models (one parameter set for all apes), scored only where the ape acts next on the held-out dyads of fold 0; AIC/BIC per trial on the pooled training data, since the parameters are shared. The benchmark (logistic regression) is fit in closed form, so it is one fit (seed 0).

**Outputs**: `weinhardt2026/results/model_evaluation/` — `figure_model_evaluation[_clean].png/.pdf`, `model_evaluation_summary.csv` (mean and SD over seeds, including `ppc`); per study `studies/<study>/results/model_evaluation/model_evaluation.csv` (per model and seed; the cache, re-used unless `--recompute`).

### Posterior Predictive Checks — `evaluation/run_posterior_predictive.py`

One script for the whole check: simulates every final model in the study's task, summarizes the simulated and the real behavior with study-specific statistics (`STUDY_SPECS`), scores each model, and saves figures and numbers per study. The model comparison figure reads its overall scores (second row).

```bash
python weinhardt2026/analysis/evaluation/run_posterior_predictive.py all
python weinhardt2026/analysis/evaluation/run_posterior_predictive.py braun2018 dezfouli2019 [--n_runs 100]
python weinhardt2026/analysis/evaluation/run_posterior_predictive.py all --recount      # changed statistic definitions
python weinhardt2026/analysis/evaluation/run_posterior_predictive.py all --resimulate   # simulate again
```

Simulation and loading come from the study's `studies/<study>/simulation_<study>.py` (`load_dataset`, `load_models`, `generate`; interface and shared helpers in `weinhardt2026/utils/study_models.py`); all blocks are simulated. Models: every final seed of GRU, Benchmark and SPICE (per seed the ensemble member with the highest training likelihood, simulated as SPICE-EQ and SPICE-RNN); a single fit without seeds (kolff2025's logistic-regression benchmark) is one instance.

**All studies** (discrete: dezfouli2019, ganesh2024a, eckstein2026, bustamante2023, braun2018, kolff2025; continuous: bruckner2025, weber2024, foucault2026_<environment>, whose models sample their responses from their likelihood) — every instance runs the experiment `N_RUNS = 100` times, run r with `torch.manual_seed(r)` (the same seeds for every model). Every statistic is a ratio of sums over a participant's sessions (e.g. switches / decisions in a cell); a conditional probability needs `MIN_COUNT = 5` decisions of the participant. Statistics are grouped into panels, each of a category (`Panel.category`: summary statistics, learning, e.g. learning rates and reward history, choosing, e.g. P(Move), P(Switch) by repeats) that orders the figure, titled `statistic | rows × columns`, with repeats / run length and \|prediction error\| always on the x-axis (columns), and worded alike within a task family (bandits; predictive inference: bruckner2025, foucault2026, weber2024; switching: braun2018, bustamante2023): a single statistic, or a grid of cells (bins from the real data, capturing `COVERAGE = 95%` of the decisions; integer counts binned one per value up to 4, log-spaced above; saved to `ppc_bins.json`).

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
| kolff2025 | P(Groom) overall and after partner solicitation / preparation / grooming and own grooming; own acts before the first groom (group models, see `studies/kolff2025/simulation_kolff2025.py`) |

Score: **nRMSE** per statistic and instance = RMSE across participants between the real value and the instance's value pooled over runs, divided by SD(real) (≥ 10 participants). It is paired, so it penalizes both a shifted population and scrambled individuals; even the true model stays above 0 (real values are finite-trial estimates), and a model without individual differences lands near 1. A grid's score is the mean over its cells, the instance's overall score the mean over panels (`panel = all`); reported as mean and SD over instances.


**Outputs** in `studies/<study>/results/posterior_predictive/` (foucault2026: `.../<environment>/`):
- `ppc[_clean].png/.pdf`: one figure with every panel, one section per category — first the single statistics, then one section per grid (one small panel per cell), ordered summary statistics, learning, choosing; `sections/ppc_<section>[_clean].png/.pdf` the same per section (`summary`: the single statistics). Violins in the order GRU, Benchmark, Real, SPICE-EQ, SPICE-RNN over participants × runs × instances (Real: participants); participants as dots (models: pooled over instances and runs), each model joined to Real, SPICE-RNN to SPICE-EQ, the lines behind the transparent, black-outlined violins; per cell only the participants with a real value there. nRMSE per model above every violin, the mean over cells in each section title and the mean over categories (the reported score) in the figure title.
- `ppc_scores_instances.csv` (per model, instance, seed, panel, statistic), `ppc_scores.csv` (mean and SD over instances), `ppc_participants.csv` (per model, participant and statistic), `ppc_bins.json` (recomputed from the real data on every run).
- `simulations_runs<N>/<model>_<instance>.npz`: the simulated runs — the input columns the simulation changes and the targets, lossless (int8 where integer, else float32) and compressed; the other columns are the real data's. Stamped with the checkpoint file and its modification time: re-used while the checkpoint is unchanged, simulated again after a refit or with `--resimulate`. A new statistic or figure therefore needs no simulation. About 20 GB over all studies (eckstein2026, bustamante2023 and foucault2026 the largest). `--keep_simulations` re-uses them after a refit too (small changes).
- `cache_runs<N>_bins<hash>/` (counts of the saved runs per model and instance for these bins): re-used if newer than the simulation and holding every statistic of the panels; `--recount` counts again (needed when a statistic's definition changes under the same name).

Runtime of a simulation: 0.2–1 s per run on the CPU, i.e. 30–60 min per study with 100 runs × 10 seeds × 4 models (eckstein2026 ~6 h); from the saved simulations, minutes.

### Parameter Recovery — `validation/run_parameter_recovery.py`

Synthetic-data check: Q-learning ground-truth models (`studies/synthetic/`, `benchmarking_qlearning.QLearning`) with every combination of the mechanisms Reward, Asymmetry, Forgetting and Choice simulate datasets of 32–512 participants (8 datasets per size, `utils/generate_synthetic_datasets.py`); SPICE is fit to each with 10 seeds (`slurm_jobs/parameter_recovery.sh`). A term counts as recovered if it is active in more than half of the seeds; binary signals are collapsed (`signal^1 == signal^2`). Writes to `weinhardt2026/results/parameter_recovery/`: `*_metrics_by_mechanism.csv` (per dataset size × ground-truth model: n_fits, TP/TN/FP/FN rates, accuracy, **precision, recall, F1**, F2), `*_metrics.npz` (also the metrics binned by number of parameters, and true vs. fitted coefficients), figures of the classification metrics (overall and by ground-truth model), confusion rates, per-term recovery and true vs. fitted coefficients per dataset size (each also as `_clean`), and `*_cells.csv` — one row per participant × signed term (`term (+)` and `term (-)` are different terms) that the ground truth has or the seeds recover, with presence, coefficient and effect size on both sides; `run_recovery_by_target.py` reads it.

### SPICE → SPICE Recovery — `validation/run_spice_recovery.py`

```bash
python weinhardt2026/analysis/validation/run_spice_recovery.py [--studies <study> ...] [--recompute]
```

The same question with a ground truth from SPICE's own model class: the generator is the SPICE model that simulated the model-identification dataset (`model_identification/data/generators.csv`), the recovered models are the ten SPICE refits to it (`runs/<study>/spice_<study>_simspice_rs*.pkl`). Within a seed a participant carries a term if the majority of the ensemble members do; across seeds if ≥ 6 seeds do (presence masks, no coefficient cutoff). Terms are signed. Effect size of a term = |coefficient| × RMS of its library value along the model's own SPICE-EQ trajectories; prevalence = share of participants carrying the term. **Precision is binned by the recovered model's prevalence and effect size** (what a term of a fitted model is worth — the only side a user sees, spurious terms included), **recall by the generator's**. Group models (kolff2025) have no prevalence × effect analysis.

**Outputs** per study in `studies/<study>/results/parameter_recovery/` and across studies in `results/parameter_recovery/spice_recovery/` (figures also `_clean`): `recovery_overall.csv`; `recovery_by_effect_size` (10 percentile bins × studies), `recovery_by_prevalence` (10% bins × studies) and `recovery_by_prevalence_effect` (20% bins × effect quintiles), each as CSV and figure; `prevalence_effect_regression.csv` (logistic odds ratios per SD of effect percentile and prevalence, SEs clustered by term) and `prevalence_effect_correlation.csv`. Across studies only (each study weighs equally; a study counts in a cell with ≥ 3 terms, a cell needs ≥ 3 studies): `recovery_by_prevalence_effect_across_studies.csv`, `figure_prevalence_effect_across_studies` (mean, ± SD, studies as dots) and `figure_prevalence_effect_mean_sd`. Coefficients and effect sizes are cached per study (`models.pkl`).

### Recovery by Target — `validation/run_recovery_by_target.py`

```bash
python weinhardt2026/analysis/validation/run_recovery_by_target.py                                # CSVs of both recoveries
python weinhardt2026/analysis/validation/run_recovery_by_target.py --recoveries qlearning --split  # per dataset size + grids
python weinhardt2026/analysis/validation/run_recovery_by_target.py --recoveries spice --split      # per study + grids
```

Both recoveries (Q-learning: the `*_cells.csv` of `run_parameter_recovery.py`; SPICE → SPICE: the cells of `run_spice_recovery.py`) on one definition. Cells are participant × signed term. Metrics: **precision** (share of recovered cells the ground truth has), **recall** (share of ground-truth cells recovered), and on the true positives per term the **coefficient slope** (OLS of recovered on true coefficients, target 1) and **coefficient SD** (residual SD / SD of the true coefficients, target 0), median over the terms of a bin. Targets: trials per dataset, trials per participant, carriers per term (1–2, 3–4, …, 257–512), share of participants carrying the term (20% bins), effect size per term (quintiles within a dataset). As in the SPICE → SPICE recovery, precision is binned by the recovered model's carriers / share / effect size and recall by the ground truth's. Each dataset weighs equally (Q-learning: 40 datasets; SPICE → SPICE: one per study): a metric is computed per dataset and bin (precision / recall need ≥ 3 cells) and averaged over datasets.

**Outputs** in `results/parameter_recovery/`: `recovery_by_target[_<recovery>].csv` (every metric × target × bin; slope and SD live only here) and `recovery_spurious_share[_<recovery>].csv` (share of the recovered cells on terms the ground truth gives no participant: Q-learning ≈ 20–26 %, SPICE → SPICE ≈ 1 %). With `--split` (one recovery) the same per dataset size / study (`*_by_size` / `*_by_study`), plus the share × effect-size matrices of precision and recall — one panel per dataset size / study and the mean over all datasets: `recovery_grid_<recovery>_by_<size|study>.csv`, `figure_recovery_grid_<recovery>_by_<size|study>[_clean]`. In the Q-learning ground truth every term has a fixed share (≈ 22, 43, 55 or 88 %), so the share axis there is a handful of term groups, and a recovered share of 60–80 % comes only from SPICE giving mid-share terms to more participants than carry them.

### Equation Stability — `validation/run_equation_stability.py`

```bash
python weinhardt2026/analysis/validation/run_equation_stability.py all
```

How reproducibly the final seeds identify the same equations (all eight studies; seeds from `final_models.seed_matrices`). Per module and term: **agreement** = mean over participants of max(f, 1 − f), f = share of seeds in which the participant carries the term (1 = all seeds agree, 0.5 = maximal disagreement); next to it, per seed, the mean ± SD across participants of the term's coefficient (0 where absent). Terms no seed ever selects are omitted from the figure. **Outputs** in `studies/<study>/results/equation_stability/`: `equation_stability[_clean].png/.pdf`, `equation_stability.csv` (agreement, presence rate, coefficient mean and SD over seeds), the cache `matrices.pkl`.

### Model Identification (Confusion Matrix) — `validation/model_identification/`

Checks that SPICE and the benchmark each identify data simulated by themselves: both simulate one dataset per study, both are refit to both datasets with new seeds (10–19; the final models use 0–9), and the winner per participant gives a 2×2 confusion matrix per study. Scripts, `data/` and `runs/<study>/` live in `analysis/validation/model_identification/`; all eight studies, kolff2025 included.

1. **Simulate** — `python weinhardt2026/analysis/validation/model_identification/generate_datasets.py [--studies ...]`. Per study and generator, the lower-median seed by training likelihood (SPICE: each seed's best ensemble member; simulated as SPICE-EQ) generates one dataset with the study's `simulation_<study>.generate`. kolff2025's benchmark is its single closed-form fit. Continuous studies (bruckner2025, weber2024, foucault2026) sample the responses from the likelihood their models are scored with; their benchmarks are refit by maximum likelihood (`benchmark_fit = 'mle'`). Each dataset is the study's CSV with the simulated columns overwritten in raw units (`SIMULATED_COLUMNS`), so both models are fit exactly as on the real data; a round trip through the study's loading pipeline must reproduce the simulation. Writes `data/<study>_sim<generator>.csv`, `data/generators.csv` (generator and refit configuration per dataset) and `data/selection.csv`.
2. **Fit SPICE on the cluster** — `sbatch slurm_jobs/confusion_matrix.sh` (one array task per study × generator × seed, `run.py` with the study's final grid-search hyperparameters; `DATA_DIR` / `OUT_DIR` redirect a rerun to other folders).
3. **Fit the benchmarks locally** — `python weinhardt2026/analysis/validation/model_identification/fit_benchmarks.py` (`fit_confusion_matrix.fit_run` for every study × generator × seed through the setups of `benchmark_grid_search.py`, which take the simulated CSV as `path_data`; kolff2025: one closed-form fit). Fits land in `runs/<study>/<fitter>_<study>_sim<generator>_rs<seed>.{pkl,json}`; existing ones are skipped.
4. **Confusion matrices** — `python weinhardt2026/analysis/validation/model_identification/run_model_identification.py [--cached]`. Every fit is scored on its dataset (SPICE: per seed the member with the highest SPICE-EQ training likelihood) by held-out log-likelihood per trial on the test blocks (also for SPICE-RNN), and AIC and BIC on the training blocks for the benchmark and SPICE-EQ (parameters per participant; kolff2025's group models on the pooled data). Per participant, the model with the better score averaged over seeds wins; the spread pairs the k-th SPICE with the k-th benchmark seed.

**Outputs** in `weinhardt2026/results/model_identification/`: `confusion_matrix_{loglik,aic,bic}.csv` (rows study × simulating model, columns fitted model: P(wins) and its SD over seed pairs), `figure_confusion_matrix_{loglik,aic,bic}[_clean].png/.pdf` (one 2×2 matrix per study, diagonal = correct identification), `confusion_matrix.csv` (long format, with score differences and the inversion matrix P(generator | winner)) and `confusion_scores.csv` (per fit and participant; `--cached` re-aggregates it).

Simulating a stateful model trial by trial must give the same predictions as one pass over the session — the bruckner2025 benchmark ignored its state until 2026-10-17, and both its generative comparison and its confusion dataset had to be redone.


### Grid Searches — `grid_search/`

Both grid searches read checkpoints by file name; the naming conventions are in [`weinhardt2026/analysis/grid_search/README.md`](../weinhardt2026/analysis/grid_search/README.md).

- **SPICE** (`run_spice_grid_search.py`, fits: `slurm_jobs/grid_search.sh`, dezfouli2019): scores every checkpoint of `studies/<study>/params/params_grid_search/` with `evaluate_checkpoint` (in-sample AIC/BIC and trial likelihood, held-out trial likelihood, RNN-only reference; each checkpoint scored as its member with the highest SPICE-EQ training likelihood, column `member`; `prepare_split` builds the split) and dissects the cell table (variance decomposition per hyperparameter, sparsity mediation, pairwise substitution). Outputs in `studies/dezfouli2019/results/grid_search/` (`grid_search_*.csv`, `fig_*.png`).
- **Benchmark and GRU** (`benchmark_grid_search.py` fits one grid point of one study for all seeds, `slurm_jobs/benchmark_grid_search.sh`; fits in `grid_search/runs/<study>/`): `run_benchmark_grid_search.py` aggregates the test loss over seeds (median) and selects the grid point with the lowest median per study and model kind. Outputs in `weinhardt2026/results/benchmark_grid_search/`: `grid_search_configs.csv`, `grid_search_best.csv`, `figure_benchmark_grid_search[_clean]` (per study every grid point's median test loss ± SD over seeds, filled in the model's colour; the selected one filled yellow).

### Model Morphing — `explorative/run_morphing.py`

```bash
python weinhardt2026/analysis/explorative/run_morphing.py                    # reward rate
python weinhardt2026/analysis/explorative/run_morphing.py --metric <column>  # another data column
sbatch [--export=ALL,METRIC=<column>] slurm_jobs/morphing.sh
```

dezfouli2019 only. Traces how the equations change along a continuous behavioral axis. From the best final seed: per ensemble member (each has its own embedding space), the direction in embedding space that best predicts the metric (linear regression; metric: the participant's reward rate by default, `utils/participant_metrics.reward_rate`, or `--metric` — any data column averaged per participant); every participant's embedding moved to `N_STEPS = 20` positions along it (projection mean ± 1 SD), giving P × 20 virtual participants that keep their real training data — all members in one estimator, the RNN frozen. The equations of the virtual participants are then refit with **Stage 2 of training** (`spice_training._run_sindy_training`: sparsity discovery and coefficient estimation with multi-step shooting, which optimizes the equations for autonomous rollouts) and the module cleanup, with the final models' hyperparameters (pruning threshold, ensemble ratio and alpha from the checkpoint name, `run.py` defaults otherwise). Per step and member the mean coefficient and inclusion probability over participants; aggregated over members (mean ± SE). The morphed SPICE-EQ is then simulated in the task (`simulation_dezfouli2019.generate`; `VirtualParticipants` lets the environment keep the real participant IDs) and the mean reward per step reported. The refit costs about a training run's Stage 2 on P × 20 participants: run it on the cluster (`--n_steps`, `--epochs` shrink it for a test). **Outputs** in `studies/dezfouli2019/results/morphing/`: `morphing_<metric>.csv`, `morphing_<metric>[_clean].png/.pdf`, `morphing_<metric>_validation.csv` (`<metric>` = `reward_rate` by default).

---

## Generic Analysis Libraries (`spice/utils/analysis/`)

The building blocks of equation discovery, usable on a single fitted model as well.

### Model Evaluation (library) — `evaluation/model_evaluation.py`

Quantifies how well a fitted SPICE model (RNN and SINDy-equation form) fits the training data and predicts held-out behavior, and compares against a hand-coded benchmark model and/or a plain GRU baseline. Both splits are evaluated in one call and reported in one table. Used by the model evaluation figure, the study run scripts and `run.py --results` (SPICE only).

```python
analysis_model_evaluation(
    dataset_train, dataset_test, spice_model=None, benchmark_model=None, gru_model=None,
    verbose=False, output_dir=None, trial_filter=None,
    benchmark_group_model=False,
)
```

- **Training split**: per-trial likelihood, NLL, **AIC** and **BIC**. **Test split**: per-trial likelihood and NLL only — held-out likelihood already measures generalization, so an information criterion on it would charge for parsimony twice.
- **Number of parameters** per model: `n_parameters` (mean ± std over the training split's (participant, experiment) groups; SPICE-EQ counts the active coefficients) and `n_parameters (total)`, the parameter count of the joint model.
- AIC/BIC treat the **whole training split as one model** (`joint_information_criteria`): the NLL is summed over all N trials of all participants, and K = `n_parameters (total)` counts every participant's own parameters — per-participant parameters summed over participants (SPICE-EQ: over its distinct (participant, experiment) coefficient sets; benchmark: `count_parameters()` × participants), shared parameters once (GRU, SPICE-RNN, a SPICE group model with `n_participants=1`, or the benchmark with `benchmark_group_model=True`). AIC = 2 NLL + 2K, BIC = 2 NLL + K log N.
- AIC/BIC are reported only for the interpretable models (Benchmark, SPICE-EQ); GRU and SPICE-RNN get NaN (printed as `-`).
- **SPICE is scored as one ensemble member** (`best_member_on_train`): every member is scored on its own, and the member with the highest **SPICE-EQ** training likelihood supplies both the SPICE-EQ and the SPICE-RNN row, on train **and** test (its own logits and coefficient count). Ensemble-averaged logits are never scored. Across seeds, average these per-seed scores.
- When SPICE and the benchmark are both evaluated, the benchmark's row reports a per-participant sign test against SPICE-EQ for each split (`Train …` / `Test …` columns, `participant_win_counts`).
- `trial_filter` lets you restrict evaluation to a subset of trials (applied to both splits, e.g. excluding "wait" responses in a DDM-style task).
- The printed table is transposed (models as columns), numbers rounded to 3 decimals (integers without decimals), NaN as `-`; the returned DataFrame and the CSV keep full precision.
- **Result**: a DataFrame (saved as `model_evaluation.csv` in `output_dir`) with one row per model (Benchmark, GRU, SPICE-RNN, SPICE-EQ) and columns `n_parameters`, `n_parameters (total)`, `Train Trial Lik.`, `Train NLL`, `AIC`, `BIC`, `Test Trial Lik.`, `Test NLL` (plus stds) — the standard model-comparison table used to argue SPICE fits at least as well as hand-crafted models.

### Coefficient Clustering (library) — `spice/utils/analysis/coefficient_dendrogram.py`

Groups the candidate terms *within each submodule* and draws one dendrogram per module, so a fitted model can be read as a handful of co-occurring groups rather than as dozens of separate terms.

```python
analysis_coefficient_dendrogram(
    output_dir, spice_model=None, model_path=None, spice_class=None, spice_config=None,
    mode="coefficients",          # or "presence"
    metric="abs",                 # coefficients mode: 1-|r| or "signed" (1-r)
    linkage_method="average", distance_threshold=0.5,
    min_carriers=5, min_overlap=30, pairwise_complete=True,
    n_permutations=0, grouping_alpha=0.05, permutation_seed=0,
    split_signs=True,             # presence mode: split every term by sign
    n_bootstrap=0, bootstrap_seed=0, prefix=None,
)
```

Two modes, one per axis:

- **structural** (`mode="presence"`) — do the terms switch on and off together across participants? Distance is **1 − phi**, where phi is the correlation between two terms' 0/1 presence columns. Phi measures co-occurrence *beyond what the terms' frequencies imply* and counts shared absence as much as shared presence. (Jaccard is deliberately not used: two terms that are each present in most participants overlap heavily even when entirely independent, so Jaccard merges common terms rather than co-occurring ones.) Terms that exclude each other have phi < 0 and are pushed apart. This is the mode the beta analysis builds on.

  **Signs are part of the structure.** With `split_signs=True` (default), every term is first replaced by two pseudo-terms, `term (+)` and `term (-)` (`split_by_sign`): a pseudo-term is present in a participant who has the term *with that sign*. A term that points one way in some participants and the other way in others describes two different mechanisms — e.g. a choice bias that makes a participant repeat vs one that makes them switch — so a group like `{1 (-), choice[t-3] (+)}` says which terms switch on together *and in which direction*. The two signs of one term are never present together, so their phi is negative and they never group. A sign nobody carries is dropped; a rare one falls to the activity filter: a term enters the clustering only when at least `min_carriers = 5` participants carry it. A count, not a share, so the rule is the same for 30 or 862 participants; it lies above the fewest carriers whose perfect co-occurrence could still survive the per-module correction (Tarone 1990: 1/C(n, k) < α / number of term pairs gives k ≤ 4 in every module of the paper's studies). The trade-off: splitting reveals effects that cancel out when both signs are pooled, but costs power for terms whose direction does not matter to the question, and makes rare terms rarer.
- **parametric** (`mode="coefficients"`) — given both terms are present, do their magnitudes move together? A pruned term is stored as an exact zero, so correlating full columns would mix this with the structural question. `pairwise_complete=True` (default) correlates each pair **only over participants in which both terms are present**; pairs with fewer than `min_overlap` such participants are set to `r = 0` and counted as untestable.

**Significance-based grouping** (`n_permutations > 0`). Instead of a fixed `distance_threshold`, every merge gets a permutation p-value (`merge_significance`):

1. Shuffle each term's column across participants independently. This keeps how common every term is but destroys any link between terms.
2. Rebuild the tree from the shuffled data and record its tightest merge — the strongest chance pair anywhere in the module.
3. Repeat `n_permutations` times (10,000 resolves p-values down to 1e-4 in ~13 s per model).

A real merge's p-value is the share of shuffled trees whose tightest merge was at least as tight, `p = (1 + #{null ≤ h}) / (N + 1)`. Because every merge is compared against the strongest chance pair in the whole module, this controls the **family-wise error rate per module** — no further correction is needed within a module; it is conservative for looser merges higher up the tree. Merge heights only increase up the tree, so "p < α" is exactly "height below a critical distance": the cut for α is the k-th smallest null tightest merge, `k = ⌈α(N+1) − 1⌉` (the 500th / 100th / 10th of 10,000 for α = .05 / .01 / .001). The **groups are the significant merges**: the tree is cut just below the `grouping_alpha` critical distance. Cuts differ per module, since more terms (more pairs for luck to work with) and rarer terms both produce tighter chance merges.

In the figure, each merge — the bracket joining its two children — is coloured by significance tier (dark = p < .001, mid = p < .01, light = p < .05, grey = n.s.), and the three critical distances are drawn as dashed lines in the matching tier colours. Tiers are defined once (`STAR_TIERS`) and shared by stars, colours and cut lines.

Significant co-occurrence means the terms switch on together *more than chance* — not that participants usually have all of them. Read the per-merge **all** (share with every term present) next to **any** (share with at least one): a large gap marks a loose group.

With `n_bootstrap > 0`, participants are resampled with replacement and reclustered at the module's cut, giving per-cluster **Hennig clusterwise Jaccard** (mean best-match overlap of cluster memberships across draws; ≥0.75 conventionally "stable") plus the weakest member pair's co-assignment probability. These are *reproducibility* measures, not p-values.

- **Outputs**: `dendrogram_*.png` (one panel per module), `dendrogram_heatmaps_*.png` (similarity, in leaf order), `dendrogram_clusters_*.csv` (term → group, with group all/any activity), with permutations `dendrogram_merges_*.csv` (one row per merge — every grouping level — with distance, p, stars, all, any), and with bootstrapping `dendrogram_stability_*.csv` + `dendrogram_coassignment_*.png`.

### Structural Beta Effects (library) — `spice/utils/analysis/coefficient_betas.py`

Does the **presence** of a term — or of a group of terms that switch on together — relate to a per-participant behavioral metric? SPICE's claim is about structural individual differences, so this tests presence only, never coefficient magnitude.

```python
analysis_coefficient_betas(
    data_path, output_dir, spice_model=None, model_path=None, ...,
    criterion_col="reward",
    criterion_type="continuous",  # or "discrete" (e.g. a diagnosis column)
    reference=None,               # discrete: compare every group against this one
    comparisons=None,             # discrete: explicit [(group, reference), ...] pairs
    participant_col="participant", criterion_aggregate="mean",
    min_carriers=5, n_permutations=10000, grouping_alpha=0.05,
    split_signs=True, min_count=5, alpha=0.05, prefix=None,
)
```

1. **Groups** come from the presence dendrogram with significance-based grouping and sign splitting (above). A group counts as present in a participant only when *all* of its terms are, with their signs. The grouping never looks at the criterion, so it is computed once on all participants and shared by every contrast.
2. **Every node inside every group** — the group, its subgroups, down to its single terms — plus every ungrouped term is tested: Firth-penalized logistic regression of presence on the criterion (`presence_beta`), with the p-value from the penalized likelihood-ratio test and the 95% interval from the profile penalized likelihood (Heinze & Schemper 2002). A node is tested only when at least `min_count = 5` of the contrast's participants carry it and at least 5 do not (Vittinghoff & McCulloch 2007: 5–9 cases per predictor suffice, and Firth's penalty removes most of the small-sample bias); otherwise it is marked "too few". A count, not a share, so the rule is the same for samples of any size (a 5% rule demanded 5 participants on the smaller side in dezfouli2019 but 43 in eckstein2026). The minimum is about reliability, not attainability: with continuous predictors, 2 participants on one side can already reach p < .05. Firth's penalty keeps beta finite under (quasi-)separation — e.g. a group in which nobody, or everybody, carries the node — so the clearest group differences are tested rather than dropped; plain maximum likelihood has no finite estimate there, and the Wald statistics are invalid. For a 0/1 group predictor the Firth estimate equals the log odds ratio with 0.5 added to every 2x2 cell. The penalized likelihood need not be concave in the slope (a high-leverage criterion value adds a second mode near zero), so `firth_fit` never optimizes intercept and slope jointly with a local optimizer. It maximizes the intercept-profiled likelihood ℓₚ(β₁) = max over β₀ of ℓ_Firth(β₀, β₁) (`firth_profile`: bounded scalar search for β₀ in [−40, 40], which is unimodal there) over the slope: a coarse scan of ℓₚ on a slope grid (−15 to 15 in steps of 0.25) locates the global mode, then a bounded scalar search refines the slope between the best grid point's two neighbours, re-profiling the intercept at every evaluated slope. The maximum of the profile is the joint maximum. A best grid point on the grid edge counts as a failed fit. The likelihood-ratio statistic 2·(ℓₚ(β̂₁) − ℓₚ(0)) and the interval bounds (root search on ℓₚ) use the same profile. A profile bound that does not close within 50 log-odds units is infinite and drawn as an arrow in the forest plot. Only a fit that still fails numerically is marked not estimable.
3. **Benjamini-Hochberg** runs once over all tested nodes. The family is fixed up front: counting only the nodes the rule below visits would make the family shrink exactly when a group looks significant, so groups that look good would face a milder correction.
4. **Break-up rule** (`select_reported`): each branch starts at its largest significant group. If that group's effect is significant it is reported and its subgroups are not; if it is n.s., too few or not estimable, it is broken into its two children, down to single terms. The reported nodes partition the terms. The rule only decides what is *reported*, never how strict the correction is.

**Continuous vs discrete criteria.** A continuous criterion (e.g. reward rate) is one contrast over all participants, predictor = z(criterion); beta is the log-odds of presence per SD. A discrete criterion (e.g. diagnosis) is compared pair by pair — every group against `reference`, or the pairs in `comparisons` — each contrast over the participants of its two groups only, predictor = 1 for the group and 0 for the reference; beta is the log odds ratio of presence in the group vs the reference. **Each contrast is its own analysis**, with its own FDR family and its own break-up, so a group can hold in one contrast and break up in another; there is no correction across contrasts. A discrete criterion is read as each participant's first value, whatever `criterion_aggregate` says.

Larger groups tend to break up for two reasons: members whose relation to the metric differs cancel out once all of them are required, and requiring every term shrinks the group toward its rarest member.

Every model here is cross-sectional across participants: a term whose presence predicts performance does not establish that adding it would change performance.

**Mechanism betas** (`analysis_mechanism_betas`, used by `equation_discovery`): the leaves are the mechanisms recurring across the seeds plus every other signed term; a participant carries a node if at least `votes` seeds give it to them. `criterion_map` relabels the criterion before the contrasts (names groups, or merges them by mapping several codes onto one label); `block_col` sums the criterion per block before averaging over blocks (`get_criterion`, data as CSV path or DataFrame). A continuous criterion that is undefined (NaN) for a participant leaves that participant out of the contrast. Per contrast it writes the full table and the mechanism figure (`plot_mechanism_betas`, see [Equation Discovery](#equation-discovery-library--spiceutilsanalysisequation_discoverypy)); no forest plot.

- **Outputs** (`analysis_coefficient_betas`): per contrast, `betas_structural_<prefix>_<criterion>.{csv,png}` for a continuous criterion and `betas_structural_<prefix>_<criterion>_<group>_vs_<reference>.{csv,png}` for each discrete contrast, so separate runs never overwrite each other. The CSV lists every node (contrast, group, parent, children, depth, all/any, beta, OR, p, q, status, `reported`, `broken_up`); the forest plot shows the reported, tested leaves (filled markers = significant after FDR).

### Retired analyses

Kept only in the git history. Removed on 2026-10-21: coefficient distributions, individual-differences regression on single checkpoints, behavioral clustering, reward-history kernel, the lowest-BIC deep dive, the stage-2.2 behavioral refit, the earlier generative comparison, coefficient compression/concepts/ties, the prototype figure scripts (figures 2–5) and the rare-event prediction (replaced by the posterior predictive checks). Removed on 2026-10-29: the mechanism × term matrix and the cross-study comparison (replaced by the reduced equation matrix), mechanism recovery across grid-search cells, value trajectories, the sparsity scan (its checkpoint scoring moved into the SPICE grid search), the one-step-ahead diagnosis (`run.py` now prints the standard model evaluation) and the equation tables.

---

## Typical Analysis Sequence for a New Study

1. Fit the final models (SPICE: `slurm_jobs/grid_search.sh`; benchmark and GRU: `analysis/grid_search/`, see its README) into `studies/<study>/params/`; add the study to the `STUDIES` registry of `utils/studies.py` and write `studies/<study>/simulation_<study>.py`.
2. Model evaluation: `analysis/evaluation/run_model_evaluation.py --studies <study>`.
3. Posterior predictive checks: add the study's statistics to `STUDY_SPECS` in `analysis/evaluation/run_posterior_predictive.py`, run it, re-plot the model evaluation figure.
4. Equation discovery: add the study's criteria to `CRITERIA` in `analysis/discovery/run_equation_discovery.py` and run it with the study's name.
5. Equation stability: `analysis/validation/run_equation_stability.py <study>`.
6. Model identification: the pipeline in `analysis/validation/model_identification/`.
7. SPICE → SPICE recovery (uses the model-identification refits): `analysis/validation/run_spice_recovery.py --studies <study>`, then `analysis/validation/run_recovery_by_target.py --recoveries spice --split`.
