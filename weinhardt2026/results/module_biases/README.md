# Module constants (biases): which SPICE modules keep one

Decided 2026-12-15 from seed-0 ablations. A module's constant means its RNN feature bias and its SINDy `'1'` term
together; both are dropped or kept as one (`setup_module(..., include_bias=False)` in the study's spice file). The
backend is unchanged by this decision.

## Rules

1. **A constant that is a quantity of its own stays**: a rate's offset that goes through a sigmoid (learning rate,
   move probability), the base rate of a stateless module (braun2018's switch values, bustamante2023's leave
   threshold), a reward reference, a perceptual offset.
2. **Constants on value states drop when a choice module exists.** Constants on states updated for all items shift
   every logit equally (pure gauge). On action-masked value states a constant push of the chosen item, or a
   constant decrease of the unchosen ones, is a choice kernel and trades against the choice module.
   Exception: keep it when the state must drift the same way from both signs. This is why the working-memory
   modules of dezfouli2019 and eckstein2026 keep theirs (see below).
3. **Several constants that only add into one logit become one shared constant**: kolff2025's four module
   constants become one `groom_bias` (`SpiceConfig.constants`).

braun2018 follows rule 3 for its two stateless modules (`reward_switch`, `fatigue_switch`): their constants become
one shared `switch_bias`. The stateful `task_switch` keeps its constant: added every trial, it accumulates in the state
and is no offset. (Decided 2026-12-15 after first keeping the final model because the constants appear in
significant mechanisms, below; only their sum is identified, so which module carried them was partly arbitrary.)

## Decisions

| Study | Modules without a constant | Keep a constant |
|---|---|---|
| dezfouli2019 | `value_reward_chosen`, `value_reward_not_chosen`, `value_choice` | both working-memory modules |
| eckstein2026 | `value_reward_chosen`, `value_reward_not_chosen`, `value_choice`, `bias_attention` | both working-memory modules |
| ganesh2024a | `value_reward_chosen`, `value_reward_not_chosen`, `value_choice` | `perception_certainty` |
| bustamante2023 | `value_reward_chosen`, `value_reward_not_chosen`, `value_choice` | `leave_threshold` |
| kolff2025 | all four modules | one shared `groom_bias` constant on the groom logit |
| braun2018 | `reward_switch`, `fatigue_switch` | `task_switch`, plus one shared `switch_bias` on the switch logit |
| bruckner2025, foucault2026, weber2024 | — (unchanged) | all |

The SPICE checkpoints of dezfouli2019, ganesh2024a, bustamante2023, kolff2025 and braun2018 from before this change are in
`studies/<study>/params/archive_2026-12-15_module_biases/`. Their rows in `model_evaluation` and the other result
folders are stale until the 10-seed refits are in. eckstein2026's old checkpoints are still in `params/`.

## Evidence (seed 0, final hyperparameters)

Criterion: held-out likelihood within the range of the final model's 10 seeds, and BIC no worse. Final models:
mean [min, max] over 10 seeds. Discrete studies report the per-trial likelihood; bruckner2025 and foucault2026
report the per-trial log density (only differences count). Numbers from
`studies/<study>/results/variants/<variant>/model_evaluation/comparison_final.csv`. In "only *X* kept", every
other module constant is removed.

| Study | Variant | Held-out SPICE-EQ | BIC | Parameters |
|---|---|---|---|---|
| dezfouli2019 | final | 0.750 [0.743, 0.754] | 0.672 [0.664, 0.683] | 11.2 |
| | value modules unbiased (**adopted**) | 0.748 | 0.657 | 8.4 |
| | all unbiased (incl. working memory) | 0.704 | 0.761 | 7.6 |
| ganesh2024a | final | 0.659 [0.655, 0.662] | 1.114 [1.075, 1.147] | 17.1 |
| | uncertainty inputs + value modules unbiased (**adopted**) | 0.661 | 1.025 | 13.5 |
| bustamante2023 | final | 0.814 [0.812, 0.816] | 0.593 [0.581, 0.606] | 13.7 |
| | only `leave_threshold` kept (**adopted**) | 0.813 | 0.551 | 10.7 |
| | all unbiased | 0.810 | 0.548 | 9.2 |
| kolff2025 | final | 0.572 [0.571, 0.573] | 1.100 [1.094, 1.105] | 18.1 |
| | all unbiased | 0.527 | 1.241 | 11.0 |
| | only `negotiation_given` kept | 0.572 | 1.092 | 15.0 |
| | only `grooming_given` kept | 0.573 | 1.094 | 16.0 |
| | one shared `groom_bias` (**adopted**) | 0.571 | 1.093 | 12.0 |
| braun2018 | final (constants in all three modules) | 0.650 [0.648, 0.650] | 0.894 [0.892, 0.896] | 7.8 |
| | all unbiased | 0.637 | 0.924 | 6.0 |
| | `fatigue_switch` constant dropped | 0.650 | 0.896 | 7.4 |
| | `task_switch` constant dropped | 0.645 | 0.902 | 7.9 |
| | only `task_switch` kept | 0.647 | 0.894 | 6.5 |
| bruckner2025 | final (**kept**) | −3.158 [−3.162, −3.153] | 6.921 [6.903, 6.944] | 16.5 |
| | all unbiased | −3.224 | 6.967 | 13.2 |
| | only `perseveration` kept | −3.172 | 6.832 | 13.8 |
| foucault2026 (change point) | final (**kept**) | −2.670 [−2.671, −2.667] | 5.436 [5.432, 5.440] | 14.6 |
| | all unbiased | −2.857 | 5.804 | 11.7 |
| | only `move_probability` kept | −2.684 | 5.470 | 13.7 |
| foucault2026 (random walk) | final (**kept**) | −3.436 [−3.438, −3.432] | 7.027 [7.024, 7.034] | 14.0 |
| | all unbiased | −3.521 | 7.162 | 12.2 |

Notes:
- **kolff2025.** Without any constant, the `grooming_given` module gate closes in 7/10 (seed 0) and 9/10 (seed 1)
  ensemble members, and the fit collapses. Any one kept constant keeps the module open. The shared groom bias is
  -0.2 to -0.45 across members; `negotiation_given` is empty in all members.
- **braun2018.** The constants are part of significant mechanisms (β on the switch-cost RT criterion):
  `reward_switch` {1−, dr+, dr²−} β = +1.63 (q = 1e-4) and {1+, dr²+} β = −2.74 (q = 8e-5);
  `fatigue_switch` {1−, block−, block²−} β = +1.48 (q = 8e-5). Dropping only the fatigue constant fits as well,
  but the constant is part of the mechanism, so braun2018 keeps its final model.
- **bruckner2025, foucault2026.** The constants are base rates of learning rates and move probabilities (rule 1);
  removing them costs fit. weber2024 has the same structure and was left unchanged without a run.

## Working-memory constants (dezfouli2019, eckstein2026)

Without the `value_wm_reward_not_chosen` constant, dezfouli2019 fits clearly worse. This run also trained with the
new output noise (below):

| dezfouli2019, seed 0 | WM-unchosen constant kept (adopted) | WM-unchosen constant dropped |
|---|---|---|
| Held-out, SPICE-EQ | 0.748 | 0.698 |
| Held-out, SPICE-RNN | 0.753 | 0.716 |
| Train, SPICE-EQ | 0.749 | 0.715 |
| Terms per participant | 8.4 | 9.3 |
| BIC (total) | 66,105 | 76,326 |

The RNN loses as much as the equations, and the training fit drops too, so the cost is underfitting by the
network, not a failure of SINDy. The fully unbiased run without output noise lands at the same level (0.704).
eckstein2026 keeps both working-memory constants for the same reason (not separately ablated).

**Interpretation of the kept constant.** In dezfouli2019's net logit contrast, the working memory carries the
stay tendency and the choice module opposes it. A rewarded, then unchosen item loses its working-memory value
within one to three trials, which acts as an exploration bias that settles. The data show the patterns this
produces: P(stay) grows with streak length (0.42/0.77/0.82/0.90 after 1/2/3/6 repeats), and P(stay | no reward) >
P(stay | reward) (0.89 vs 0.78; win-stay > lose-stay in only 27/101 participants).

## Numerical failure without a constant (fixed in the backend)

Training dezfouli2019 without the WM-unchosen constant went NaN in Stage 1 in every run (epochs 10–144). The cause:
- `value_wm_reward_chosen` is stateless and writes an exact 0 for a participant whose gates are closed.
- The constant-free `value_wm_reward_not_chosen` maps 0 to 0, so that working memory stays at exactly 0 for the
  rest of the session.
- The module's slope at 0 is invisible to the loss there and grew to |1 + n'(0)| ≈ 4.8.
- Backpropagation through about 60 unchosen trials multiplied dL/dh up to 1.3e38. This overflowed to inf in the
  input projection's backward pass, and inf × 0 at the module gate gave NaN.

Non-zero initial states and removing gate dropout did not prevent it.

**Fix:** `OUTPUT_NOISE = 1e-3` (`spice/resources/model.py`), Gaussian noise on every module's output state in
training only, keeps states off the exact 0. With it the run trained through without NaN. Gate dropout was removed
at the same time: dropping gate outputs works against the gate sparsity penalty. Both changes apply to all refits
from 2026-12-15. The archived checkpoints were trained without the noise and with gate dropout. The noise was not
tested against the noise-free setup on the standard model.

## Not adopted (for now): log gate penalty

A log penalty on the gates (`--gate_norm log --dictionary_penalty 0.01 --dictionary_bias`, without gate dropout)
was tested at seed 0. All studies stay on the default L1 gate penalty for the 2026-12-15 refits; the log options
remain in the backend (off by default).
- **Continuous studies: no effect.** Same held-out fit and term count as L1: foucault2026 change point −2.667
  (14.6 → 15.0 terms), random walk −3.436 (14.0 → 14.4), bruckner2025 −3.157 (16.5 → 16.3).
- **Discrete studies: fewer parameters at equal fit.** With unbiased value modules:
  - dezfouli2019: held-out 0.7465 vs 0.7475, 8.1 vs 8.4 parameters, BIC equal;
  - ganesh2024a: 0.6616 vs 0.6611, 11.6 vs 13.5 parameters, BIC 0.982 vs 1.025.
- **Gate dropout explains only a small part.** ganesh2024a, seed 0, L1 without gate dropout (the new default, with
  output noise): held-out 0.658, 13.0 parameters, BIC 27,200 in total (L1 with gate dropout 27,762; log ≈ 26,600).
  About a quarter of the gap to the log run closes; the log penalty's own share is about 1.4 parameters per
  participant. dezfouli2019 not checked.
- **Recovery (synthetic, 128 participants, precoded choice model without constants, seed 0).** Log: precision 0.69,
  recall 0.98; L1: 0.68, 0.97 (`results/parameter_recovery/exploratory_unbiased[_loggates_dictionary_bias]_128p_0_0_rs0/`).
  Without constants the log penalty no longer misses perseveration next to reward learning (Reward + Choice recall 1.00);
  with constants it did (0.61). The recovery gain came from removing the constants, not from the log penalty.
