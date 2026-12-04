# Behavioral data

| Folder | Experiment |
| :-- | :-- |
| `change-point-env/` | Experiment 1: change-point environment |
| `random-walk-env/` | Experiment 2: random-walk environment |

Each experiment has 30 participants, identified by pseudonymous IDs. Each
participant completed 15 blocks of 100 trials.

## Files

`subjects.csv` lists the participants and the path of each participant's main
file. Each participant's folder, `sub-<ID>/`, contains:

| File | Contents |
| :-- | :-- |
| `infer-bet_sub-data_sub-<ID>.json` | Main file: the names of the other files, the total score, and the bonus payment |
| `infer-bet_sub-<ID>_block-<k>.json` | Trial data of block `k` (1–15) |
| `infer-bet_exp-events_sub-<ID>.json` | Times of the session's events (consent, instructions, quiz answers, block start and end), in milliseconds since the page loaded |

In Experiment 2, the file names start with `infer-bet_version-rw_`. The main
file also names per-block logs of within-trial interface events (such as mouse
movements), which were recorded for quality assurance; no analysis uses them,
so they are not included.

## Trial data

Each block file holds one value per trial for these fields; values at the
same index belong to the same trial. On each trial, the participant set the
paddle, then the beam landed. Angles are in degrees on the circle (0–360).

| Field | Meaning |
| :-- | :-- |
| `betloc` | Paddle location, set before the trial's beam landed |
| `betwid` | Paddle width: 60 (small) or 120 (large) |
| `obs` | Location where the trial's beam landed |
| `hmean` | Mean of the distribution from which the trial's beam location was drawn (hidden from the participant) |
| `hsd` | Standard deviation of that distribution: 10 (low) or 30 (high) (hidden) |
| `trialIdx` | Trial number within the block, from 0 |

The block files also give the block's score (`score`, in points) and bonus
(`pounds`). The prediction error on a trial is the circular difference between
`obs` and `betloc` on that trial.
