# SPICE Studies

`weinhardt2026/studies/` holds self-contained per-study directories: a SPICE model config (`spice_<study>.py`), the data loading, hand-coded benchmark model and task environment (`benchmarking_<study>.py`), the simulation interface for the posterior predictive checks and the confusion matrix (`simulation_<study>.py`: `load_dataset`, `load_models`, `generate`), and a slim `<study>.py` run script (`--seed`) that loads the final SPICE, benchmark and GRU checkpoints of one seed from `params/` and, with `--analysis`, prints a quick model evaluation (`--train_benchmark` / `--train_gru` refit a seed; bruckner2025 and foucault2026 also fit their maximum-likelihood benchmarks there; SPICE is fitted by `run.py`, the other benchmarks and the GRUs by the benchmark grid search). Every study directory has `data/`, `params/` (the final models, 10 seeds per kind) and `results/<item>/` (see [analyses.md](analyses.md)).

Conventions and infrastructure shared across studies are described in [training.md](training.md) (model/config/estimator internals) and [analyses.md](analyses.md) (the paper analyses and the results layout). This file covers what's specific to each study: the task paradigm, population, and benchmark model.

---

## Active Studies

The task battery of the paper. Full architectures, benchmark equations and dataset details: [weinhardt2026/model_descriptions.md](../weinhardt2026/model_descriptions.md). The study-to-model mapping used for the paper runs is in `slurm_jobs/grid_search.sh`.

**Shared RL architecture.** The bandit-style studies (`synthetic`, `dezfouli2019`, `eckstein2026`, `ganesh2024a`, `bustamante2023`) share one architecture of up to three value states, summed into the logits:
- a working-memory reward value (stateless chosen update, decaying unchosen update);
- an incremental reward value (chosen / not-chosen modules);
- a single merged choice-perseveration module that receives the choice indicator.

Each study only adds its task-specific deviations.

### `braun2018` — Cognitive-control / task-switching effort
Reward-based voluntary task switching. On each trial, participants choose which of two tasks to perform, and each task carries a point value (0–10). The selected task's value tends to fall and the other task's value tends to rise, so switching earns more points but costs cognitive control. A block ends when the points reach 500 (the CSV holds no points; the reconstructed totals of the gap-free blocks are 495–508), so block lengths vary in trials and time; the response-stimulus interval (200 or 1100 ms) alternates by block, 6 blocks each. Choices are modeled as repeat vs. switch (`df_choice='transcode'`). Only the switch item carries values; the repeat item stays at 0 as the anchor, since under a softmax only the difference switch − repeat is identifiable (as in the benchmark, EVC(switch) − EVC(repeat)). The model has three states with one switch module each:
- a stateless reward module on the value difference other − current task;
- a stateful control-cost module driven by whether the last trial was a switch;
- a stateless fatigue module driven by the normalized block number (control becomes more costly the longer it is exerted).

Benchmarked against an `ExpectedValueControl` model.

### `bruckner2025` — Helicopter / predictive-inference task
Participants place a bucket to catch bags dropped from a hidden helicopter whose position changes at change points. On some trials the helicopter is visible. Coins in the bags are of high or low value, and in the *push* condition the bucket is displaced between trials (anchoring). Participants are children, younger adults and older adults (`age_group` codes 1, 3 and 4: 7–11, 20–28 and 61–76 years; code 2, adolescents, does not occur — see `data_raw/participants.tsv`). Benchmarked against the Reduced Bayesian Model (class `RationalResourceModel`, Bruckner et al., 2025), fitted by maximum likelihood as by the authors (`bruckner2025.py --train_benchmark`; 9 parameters per participant).

**Likelihood.** The authors' update likelihood (`spice_bruckner2025.update_log_likelihood`): the bucket stays put with probability $\lambda_t$ (perseveration, no-push condition only), otherwise the update $a_t = b_{t+1} - b_t$ is normal around the predicted update $\hat a_t$ with s.d. $\epsilon_t = o_0 + o_1|\hat a_t|$. Every model (benchmark, SPICE, GRU) outputs $[b_t + \hat a_t, \epsilon_t, \lambda_t]$ and is trained on this mixture NLL (`update_mixture_nll`). The log likelihood is a density of positions, so its level (≈ −3 per trial) is not comparable to the discrete studies' cross-entropy; only differences between models are.

**SPICE model** (`spice_bruckner2025.py`; the benchmark's components, as similar to the benchmark as possible):
- a stateful learning-rate module on the surprise |PE|, the catch and the helicopter's visibility, $\alpha_t = \sigma(\cdot)$, followed by the hard-coded delta rule $\text{belief}_t = b_t + \alpha_t(x_t - b_t)$;
- one stateless anchoring module (reset every trial) on the push $z_{t+1} - b_t$ and the helicopter when it is visible (its distance to the outcome and to the bucket); its output is scaled by `ANCHOR_SCALE` and added to the update, $\hat a_t = \text{belief}_t - b_t + 0.3\,\text{anchor}_t$;
- a stateless perseveration module on $|\hat a_t|$ (no-push condition only), $\lambda_t = \sigma(\cdot)$;
- the response s.d. parameters $o_0, o_1$ as per-participant constants.

The push condition enters only through the anchoring module's push input, so SPICE is fitted with one experiment slot (`n_experiments=1`). Degree-2 library, default hyperparameters. GRU baseline (`UpdateGRU`): participant embedding 8, hidden size 32, dropout 0.1, 1000 epochs; without the embedding it loses to the benchmark.

Seed 0 (test LL/trial, 90 participants): SPICE-RNN −3.157, SPICE-EQ −3.160, GRU −3.196, benchmark −3.209. SPICE-EQ uses 16.5 parameters per participant (SINDy terms + constants) against the benchmark's 9 and has the higher AIC/BIC (6.49/6.92 vs 6.32/6.56 per trial; about 200 training trials per participant make parameters expensive).

### `bustamante2023` — Patch-foraging task
Participants harvest a depleting tree or exit to travel to a new one (the Marginal Value Theorem setting). This is the full shared RL architecture (working memory, whose chosen module here keeps its state, incremental reward value and choice perseveration), plus a stateless leave-threshold module driven by the block's effort condition (travel task: button pressing or MSIT x effort level: low or high; inputs `is_msit`, `is_high`). Its terms mirror the paper's per-condition leave thresholds, so the `is_high` coefficient is a per-participant effort cost of travel. Only the harvest item carries values, the exit item is a fixed 0 reference, and harvest/exit take the roles of chosen/not chosen. Benchmarked against the Marginal Value Theorem model with effort costs of the original paper (`EffortCostMVTModel`, Bustamante et al. 2023, Eqs. 2-5): a fixed leave threshold per effort condition (travel task x effort level), β plus four thresholds per participant.

### `dezfouli2019` — Two-armed bandit in depression / bipolar disorder
A two-armed bandit with sparse, block-wise fixed Bernoulli rewards. The participants are healthy controls and patients with depression or bipolar disorder (`diag`). The model is the full shared RL architecture without deviations (`spice_dezfouli2019.py`). Benchmarked against a `GQLModel` (generalized Q-learning).
- **Reward probabilities per block.** In each of a participant's 12 blocks one response pays with probability 0.25, 0.125 or 0.08 (four blocks each) and the other with 0.05. The published data (`data/dezfouli2019_original.csv`, the authors' `for_plos.csv`) does not record which block had which probabilities (the authors' `data_for_plos.R` deletes the block `condition`), and the block number is only the presentation order: each participant has every condition twice, in varying positions. The authors' own simulation code (`sims.py`) assumed a fixed pair per block number, which does not hold in their data.
  - **Raw data:** `data_raw/choices_diagno.csv`, the authors' raw trial data, unpacked unchanged from `data/BD/choices_diagno.csv.zip` of github.com/adezfouli/rnn_beh (Dezfouli et al., 2019, PLoS Comput Biol 15(6): e1006903; Apache License 2.0). SHA-256 of the csv: `80d8d04f59694019a983cf67b649a5f4a35e2d4120465f84a401d906bcc26379`. Columns used: `ID` (subject, not anonymized), `trial` (= block), `key` (R1 = right = action 0, R2 = left = action 1), `choice` (R1 = better response, `best_action` in the published data), `reward`, `condition`; symptom scores (`Mania`, `Depression`) and response times are not used.
  - **Mapping:** condition 1–2 → better response 0.25, 3–4 → 0.125, 5–6 → 0.08; the other response 0.05 (empirical reward rates 0.247 / 0.122 / 0.082 and 0.055).
  - **Processing:** `add_reward_probabilities()` (`benchmarking_dezfouli2019.py`) matches the anonymized participants to the raw ids by their complete trial sequences (block, key, reward, better response; unique for all 101) and writes `condition`, `p_reward_0`, `p_reward_1` into `data/dezfouli2019.csv` (reproducible from `data/dezfouli2019_original.csv` and the raw csv). Simulations (`EnvironmentDezfouli2019`) look the probabilities up per (participant, block); fitting and one-step evaluation use the observed rewards.
  - **To be stated in the SI** (data section of dezfouli2019), see [model_descriptions.md](../weinhardt2026/model_descriptions.md#35-dezfouli-2019-two-armed-bandit-clinical).

### `eckstein2026` — Restless four-armed bandit
A large-scale (862 participants) four-armed bandit with drifting, mean-reverting payouts and the options arranged in a circle. The model is the full shared RL architecture plus a spatial attention-bias module (`is_adjacent`/`is_opposite` relative to the chosen option). Benchmarked against `BestRLModel`, the winning Q-learning model of Eckstein et al. (2026) with update bias, forgetting toward Q_init and perseveration. An older, larger architecture is kept in `spice_eckstein2026_original.py`.

### `ganesh2024a` — Confidence-weighted reward learning
Perceptual decision-making combined with reward learning. Participants choose between two Gabor patches, and the reward contingency is tied to the low- vs. high-contrast stimulus, so the reward-relevant item must first be perceived. This is the shared RL architecture without working memory (incremental reward value + choice perseveration) in item space (low/high contrast) rather than action space (left/right), which demonstrates the items-vs-actions decoupling (see [training.md](training.md#dimension-conventions)).
- **Perception module.** A stateless `perception_certainty` module maps |contrast difference| to a sigmoid certainty.
- **Uncertainty inputs.** The current trial's uncertainty (1 − certainty) is an extra input to both reward modules. The choice module also gets the next trial's uncertainty. Certainty itself has a median of 0.999, so as an input it acted as a second constant (2026-12-15).
- **Item-to-action mapping.** At decision time, the summed item-space logits are mixed with their flipped counterpart, weighted by the next trial's certainty (range 0.5–1). They are then mapped to left/right by the sign of the next trial's contrast difference.
- **Data preparation.** `prepare_dataset` adds the next trial's contrast difference as an extra input and drops the last trial of each session.

Benchmarked against a normative `BayesianModel` (Ganesh et al., 2024).

### `kolff2025` — Chimpanzee grooming negotiation
Video-coded dyadic grooming interactions of wild chimpanzees (41 apes, two communities). The raw behaviors are recoded into Groom + five Negotiation categories (see `kolff2025/data/PREPROCESSING.md`). Every interaction is read twice, from the approached ape's and from the approacher's perspective (`benchmarking_kolff2025.build_dataframe`), so apes are participants and interactions are blocks. The target is whether the focal ape's next act is grooming, scored only on events where it acts next (target mask packed into `ys` by `spice_kolff2025.prepare_dataset`, masked loss `LOSS_FN`).

The paper model (`spice_kolff2025.py`) has four modules with their own states, split by who acts and what is done: negotiation received / given and grooming received / given. Inputs are the act categories only (no rank or role). GRU checks on held-out dyads showed that dominance rank (own, partner, difference, centred or not) and ape embeddings add no predictive information beyond the act sequence, and that a dyad-level target (who acts next × grooming or not) and a turn-taking target do not change this (`kolff2025/results/setup_checks/README.md`). The modules have no constants; one shared `groom_bias` constant (`SpiceConfig.constants`) on the groom logit replaces them (2026-12-15). The SINDy library is linear (degree 1), and it is fitted as one **group model** (`n_participants=1`): with about 110 targets per ape, individual models overfit. The test set holds out whole dyads (fold 0 of `dyad_folds`, 5 folds balanced by targets). Benchmarked against a lag-1 logistic regression on the current event's acts (`LogisticRegressionModel`, group model) and a GRU with the same inputs (`ModelInputGRU`). Generative benchmarking is closed-loop only on that decision: the partner's acts and the timing of the ape's acts are replayed (`benchmarking_kolff2025.generate_behavior`), and the metrics are conditional grooming probabilities (after partner solicitation / preparation / grooming, after own grooming) and the number of own acts before the first grooming. Earlier variants (TOBETO, ID2-only, mirrored with context inputs) are in the git history (removed 2026-10-21).

### `weber2024` — Belief updating under volatility (angular state space)
A laser-shield tracking task on a circle, the continuous-time counterpart of `foucault2026`. Laser beams scatter around a hidden mean that jumps at change points, under crossed volatility (change-point rate 1/30 or 1/11 per beam) × stochasticity (beam s.d. 10° or 20°, fixed per block) conditions. The shield moves at most 1°/frame (20 frames/s), and 1–90 frames pass between beams. One step per beam; the target is the shield position at the next beam. Every block is cropped to start at the participant's first catch (the approach from the start position is not belief updating). Positions enter as sin/cos; the conditions are module inputs, so SPICE is fitted with `n_experiments=1`.

**Likelihood.** All models are scored by Foucault et al.'s (2026) move/stay mixture (`weinhardt2026/utils/circular_response.py`, shared with `foucault2026`) with the shield's speed limit (`spice_weber2024.log_likelihood`): every model outputs an aim, $P(\text{move})$ and $\kappa_{\text{move}}$; a move reaches the aim only as far as 1°/frame × the frames until the next beam allow (von Mises around that point), a stay is von Mises around the current shield (≈1° s.d.).

**SPICE model.** The benchmark's components, as in `foucault2026`: a learned learning rate (inputs: |prediction error|, catch, volatility, stochasticity, beam duration) on a belief updated by a fixed delta rule on the circle, the belief as the aim, a learned move probability (inputs: |observed error|, |belief − shield|, beam duration) and a constant $\kappa_{\text{move}}$.

**Benchmark** (`benchmarking_weber2024.ChangePointObserver`): the paper's normative change-point learner (true hazard per volatility, noise level inferred among the task's two, no free parameters; ideal location precomputed as the `ideal_location` column) with the paper's response model (lapse, $\sigma_{\text{resp}}$, $\kappa_{\text{move}}$ per participant; the lapse bounded by 1 instead of the paper's 0.59, which bound every participant), plus a response time constant $\tau_{\text{resp}}$: $P(\text{move})$ is scaled by $1 - e^{-\tau_t/\tau_{\text{resp}}}$ (AIC −238 per participant against the 3-parameter version). Fitted by maximum likelihood (`weber2024.py --train`). Details and results: [model_descriptions.md](../weinhardt2026/model_descriptions.md#39-weber-2024-laser-tracking-shield-movement).

### `foucault2026` — Predictive inference on a circle, change-point vs random-walk environment
Foucault, Weber & Hunt (2026, *eLife*), data and code from the authors' repository `infer-pred`. On every trial the participant places a paddle (location and width) on a circle, then a beam lands around a hidden mean. Two environments with **different participants** (30 each, 15 blocks × 100 trials): `changepoint` (Experiment 1, the mean jumps with hazard 1/16) and `randomwalk` (Experiment 2, the mean drifts). In both, the beam s.d. switches between 10° and 30°. Each environment is its own dataset (`foucault2026_<environment>.csv`, built by `data_raw/data_processing.py` from the raw JSON with the authors' code). Positions enter as sin/cos; one step per beam; the target is the next paddle location and width.

**Likelihood.** The paper's response model (`spice_foucault2026.response_log_likelihood`, the authors' `observation_model.py`): the paddle moves with $P(\text{move}) = (1-\lambda)\,[\Phi(d/\sigma_{\text{resp}}) - \tfrac12] / [\Phi(180/\sigma_{\text{resp}}) - \tfrac12]$, with $d$ the observed prediction error $|\text{beam}_t - \text{paddle}_t|$; if it moves, the next paddle is von Mises around the model's target ($\kappa_{\text{move}}$ free) and the width is the learner's ideal width with probability $1-\epsilon_w$; otherwise the paddle is von Mises around the current paddle (≈1° s.d.) and keeps its width with probability $1-\epsilon_w$. The ideal width is normative (the expected reward of a narrow vs a wide paddle), not fitted. The joint location × width likelihood is the score of the paper's main model comparison. Its location part alone (`location_log_likelihood`: outputs $[\sin, \cos(\text{target}), P(\text{move}), \kappa_{\text{move}}]$) scores the Rescorla-Wagner control and stage 1 of the SPICE model.

**Benchmarks** (`benchmarking_foucault2026.py`): the paper's normative change-point and random-walk learners (ideal paddle precomputed with the authors' code; 4 free response parameters per participant on the joint likelihood: lapse, $\sigma_{\text{resp}}$, $\kappa_{\text{move}}$, $\epsilon_w$; 3 on the location only, `_location`) and the paper's Rescorla-Wagner control (delta rule with constant $\alpha$, fitted on the paper's 37-point profile grid; 4 parameters). The environment-matched learner is the main benchmark. Fitted by full-batch L-BFGS with multiple starts on the training blocks (`foucault2026.py --train_benchmark`). Our fits reach the authors' published train likelihood for every participant (details: [model_descriptions.md](../weinhardt2026/model_descriptions.md#310-foucault-2026-predictive-inference-on-a-circle)).

**SPICE model, stage 1: location only** (`spice_foucault2026.py`), to find the learning rule before modelling the width. The benchmark's components, with the same architecture in both environments:
- a stateful learning-rate module on |PE| of the belief and the catch, $\alpha_t = \sigma(\cdot)$, followed by the hard-coded delta rule on the circle $\mu_{t+1} = \mu_t + \alpha_t\,\text{wrap}(x_t - \mu_t)$; the target of a move is the belief;
- a stateless move-probability module (reset every trial) on the observed error $d_t$ and the distance between belief and paddle $|\text{wrap}(\mu_{t+1} - s_t)|$, $P(\text{move}) = \sigma(\cdot)$;
- $\kappa_{\text{move}}$ as a per-participant constant.

No response bias (the benchmark has none). Trained on the location likelihood (`location_mixture_nll`), default hyperparameters. Stage 2 (a width module, scored on the joint likelihood) is still to come. GRU baseline (`CaughtResponseGRU`, location outputs; SPICE's information: the catch instead of the width), selected per environment by the GRU grid search (median test loss over 10 seeds; lr 0.01, no scheduler, 1000 epochs): change point participant embedding 8, hidden size 16, dropout 0.1; random walk embedding 16, hidden size 16, dropout 0.1 (2026-12-10). Both environments are separate datasets and checkpoints (`*_foucault2026_<environment>_*.pkl`), registered in `weinhardt2026/utils/studies.py` as `foucault2026_changepoint` and `foucault2026_randomwalk` (one shared directory), so the paper runners cover both; `foucault2026.py` prints a quick evaluation of one seed.

Seed 0, location only (test LL/trial; change-point / random-walk): SPICE-RNN −2.661 / −3.426, SPICE-EQ −2.667 / −3.436, GRU −2.573 / −3.340, matched learner −2.735 / −3.490, Rescorla-Wagner −2.754 / −3.475. SPICE-EQ (15.1 / 14.1 parameters per participant) has the lowest AIC and BIC per trial in both environments (≈1100 training trials per participant make parameters cheap). The learning rule has the same shape in both environments: a strongly positive |PE|² term and a negative |PE|·caught term.

---

## Train/Test Splits and Hyperparameters

**Block split.** Each study holds out whole blocks (`split_data_along_blockdim`), aiming for 25% of the data in the test set (allowed range 20–30%, depending on the number of blocks). Test blocks come from the middle of the session so that early learning effects and late fatigue effects stay in the training data. Taking one of the two middle blocks as the start, further test blocks are spread evenly toward the beginning and the end. Where the two directions cannot be balanced exactly, the split leaves more room at the end, so fewer early blocks are held out (learning is the bigger concern than fatigue in these simple tasks).

**One test set.** Only one test set is used per study. The benchmark and GRU hyperparameters are selected on it: the configuration with the highest median test likelihood across seeds is kept. This overfits their hyperparameters to the test set and gives them an advantage over SPICE, so the comparison is conservative.

| Study | Blocks | Test blocks | Test share | Notes |
|---|---|---|---|---|
| `dezfouli2019` | 1–12 | 3, 6, 9 | 26% | |
| `braun2018` | 1–12 | 3, 6, 9 | 25% | |
| `ganesh2024a` | 1–12 | 3, 6, 9 | 25% | |
| `bustamante2023` | 1–8 | 3, 6 | 25% | |
| `eckstein2026` | 1–5 | 2 | 21% | 76 of 862 participants have only blocks 1–3. Block 2 is used because the simple task leaves little task learning to exclude. |
| `weber2024` | 0–15 (0-indexed) | 3, 5, 9, 12 | 25% | Stochasticity is fixed per block and volatility is counterbalanced per participant. These blocks hold out every volatility × stochasticity cell once per participant. |
| `bruckner2025` | 1–4 | 2, 4 | 50% | Exception: blocks 1–2 are no-push and 3–4 push (same order for everyone). One block per condition is held out so both conditions are tested, skipping the first block of each for learning and calibration. With 4 short blocks, fatigue is not a concern. |
| `kolff2025` | interactions | fold 0 of `dyad_folds` | 20% of interactions (18% of targets) | Exception: interactions have no fixed order or timing, so there are no learning or fatigue effects to avoid. Whole dyads are held out instead, testing whether the mechanism carries over to new pairings. |
| `foucault2026` | 1–15 | 3, 6, 9, 12 | 27% | Same split in both environments. |

The test blocks are set in `slurm_jobs/grid_search.sh` (`TEST_BLOCKS`) and in each study's driver script.

**SPICE hyperparameters.** All studies use one configuration (the defaults in `slurm_jobs/grid_search.sh`), with these deviations:
- **`bruckner2025`, `weber2024`, `foucault2026`:** default penalties. They are trained on likelihoods (NLL ≈ 3 per trial), and the penalties compete with the loss's gradients, not with its level.
- **`kolff2025`:** a group model (`--n_participants 1`) with a linear SINDy library (`--polynomial_degree 1`); the penalties are the defaults. In a group model the gates are global, so the gate penalty switches a module off for all apes at once: the `negotiation_given` module is kept in 8 of the 10 final seeds. Held-out prediction is the same as with gate and feature penalties at 0 and `sindy_weight=0.01` (the earlier configuration, archived in `params/archive_2026-12-01_sw0.01_gp0_fp0/`).

**Module constants** (2026-12-15; rules and evidence: [results/module_biases/README.md](../weinhardt2026/results/module_biases/README.md)). A module's constant (RNN feature bias + SINDy `'1'`) is dropped with `setup_module(..., include_bias=False)` in the study's spice file:
- **No constant on the value modules** (`value_reward_chosen`, `value_reward_not_chosen`, `value_choice`) of `dezfouli2019`, `eckstein2026`, `ganesh2024a` and `bustamante2023`, and on eckstein2026's `bias_attention`. Their constants are only identified together with the choice module's.
- **Constants kept:** the working-memory modules of dezfouli2019 and eckstein2026 (in dezfouli2019, removing the WM-unchosen constant cost 0.05 held-out likelihood), `perception_certainty`, `leave_threshold`, and braun2018's `task_switch`, and every module of `bruckner2025`, `foucault2026` and `weber2024` (base rates).
- **`kolff2025`:** no module constants, one shared `groom_bias` instead.
- **`braun2018`:** the stateless `reward_switch` and `fatigue_switch` have no constant; one shared `switch_bias` replaces them. The stateful `task_switch` keeps its constant.

---

## `synthetic` — Parameter Recovery Testbed

Not a real-data study. Contains `benchmarking_qlearning.py` (ground-truth `QLearning` agents implemented as a `BaseModel` with fixed SINDy coefficients) and datasets generated by `weinhardt2026/utils/generate_synthetic_datasets.py` at 32/64/128/256/512 participants. The current `synthetic_balanced_<Np>_<iteration>_<idx>.csv` datasets sample each participant's model type (combination of reward, asymmetry, forgetting and choice mechanisms) uniformly before sampling parameters. Fitted with `spice.precoded.choice`, the shared RL architecture without working memory. Used to validate that SPICE recovers known ground-truth cognitive mechanisms. See `weinhardt2026/analysis/validation/run_parameter_recovery.py` in [analyses.md](analyses.md#parameter-recovery--validationrun_parameter_recoverypy) and `slurm_jobs/parameter_recovery.sh`.

---

## Inactive Studies — branch `more-studies`

`augustat2025`, `eckstein2022`, `groman2018`, `huang2026`, `rtify2024`, `rtify2024_W`, `sugawara2021` and `ting2023` are earlier, superseded or no longer pursued studies, not part of the paper's task battery and not maintained against the current SPICE API. Their code lives in `weinhardt2026/studies/archive/` on the branch `more-studies`; their data and fitted parameters (untracked) were moved to `~/spice_more_studies_data/` (same layout below `weinhardt2026/studies/`).

---

## Adding a New Study

1. Create `weinhardt2026/studies/<study>/` with `data/`, `params/`, `results/`.
2. Write a data-loading module (`get_dataset()`) using `csv_to_dataset()` (see [training.md](training.md#data-pipeline)).
3. Define `spice_<study>.py`: a `BaseModel` subclass + `SpiceConfig` following the [precoded model pattern](training.md#precoded-model-pattern), applying the [polynomial-amenable architecture guidelines](training.md#designing-polynomial-amenable-architectures).
4. Write a hand-coded benchmark model (for the model evaluation) and an `Environment<Study>(Env)` + `generate_behavior()` wrapper (for generative benchmarking — see [analyses.md](analyses.md#generative-benchmarking-weinhardt2026utilstaskpy)), and `simulation_<study>.py` (`load_dataset`, `load_models`, `generate`; see `weinhardt2026/utils/study_models.py`).
5. Choose test blocks following the [split strategy](#traintest-splits-and-hyperparameters) and add the study to `slurm_jobs/grid_search.sh`.
6. Fit with `SpiceEstimator`, then run the [typical analysis sequence](analyses.md#typical-analysis-sequence-for-a-new-study).
