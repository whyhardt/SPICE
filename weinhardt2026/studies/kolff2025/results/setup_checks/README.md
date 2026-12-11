# kolff2025 — setup checks (2026-12-10, closed)

Quick GRU checks of alternatives to the reported setup. That setup is: the focal ape's next grooming as target, the act
categories as the only inputs, and a group model. **None of the alternatives raised held-out likelihood, so the reported
setup stays. Don't re-run these checks without a new idea that they don't cover.**

Setup of every run: test on held-out dyads (fold 0 of `dyad_folds`; every test ape also appears in training), GRU with
the final settings (lr 0.01, no scheduler, hidden 8, dropout 0.5, 1000 epochs, Adam on the full batch), 3 seeds
(mean ± sd), no label smoothing in the evaluation. Likelihood = exp(mean log p) over the scored targets. The scripts
were throwaway scratch code: rebuilding them from this description takes minutes.

## 1. Per-ape targets (both perspectives, 12 act categories as input)

The rank difference is (own − partner), normalised within community. "Centred" means centred within the ape
(as `rank_diff_centered` in `build_dataframe`).

| Target | Inputs added | Test |
|---|---|---|
| Grooming next (reported target) | — | 0.581 ± 0.002 |
| | rank diff, centred | 0.583 ± 0.000 |
| | ape embedding (8) | 0.561 ± 0.001 |
| | both | 0.560 ± 0.015 |
| Turn-taking (acts at t+1 after a partner act; class frequencies 0.517) | — | 0.576 ± 0.002 |
| | rank diff, centred | 0.573 ± 0.002 |
| | own rank (not centred) | 0.576 ± 0.002 |
| | rank diff (not centred) | 0.574 ± 0.002 |
| | ape embedding (8) | 0.562 ± 0.006 |
| | rank diff, centred + embedding | 0.553 ± 0.004 |

Files: `grooming_rank_embedding.csv`, `turntaking_rank_embedding.csv`.

## 2. Dyad-level target: the next event's 4 classes

One sequence per interaction. Classes: approacher negotiates / approacher grooms / recipient negotiates /
recipient grooms, where only the `Groom` category counts as grooming. The approacher is ID1 of the interaction's first
row. Chance is 0.25; the class frequencies (0.35, 0.33, 0.24, 0.08) give 0.270. The ranks are the recipient's and the
approacher's, or the signed difference (recipient − approacher).

| Model | Input: previous event | Test (no rank) | Test (+ ranks) |
|---|---|---|---|
| Lag-1 multinomial logistic | 4-class one-hot | 0.297 | 0.297 (both) / 0.297 (diff) |
| | module split (to be groomed / to groom × role) | 0.293 | 0.293 |
| | 12 categories × role | 0.323 | 0.323 |
| GRU | 4-class one-hot | 0.314 ± 0.001 | 0.313 (both) / 0.314 (diff) |
| | module split | 0.307 ± 0.002 | 0.306 / 0.307 |
| | 12 categories × role | 0.329 ± 0.001 | 0.329 (both) |
| GRU, 12 categories + concat(emb[approacher], emb[recipient]) | emb 0 / 2 / 8 | 0.331 / 0.318 / 0.312 | — |

What the dyad runs show:
- **Rank** adds nothing at hidden sizes 2, 4 and 8 (`dyad_hidden_size_rank.csv`), nor at the first five events of a
  bout, where little history is available (rank vs none: +0.003 at hidden 8 only, offset on later events). At hidden 2 the
  GRU performs like the memoryless lag-1 model, which also doesn't profit from rank. So memory isn't standing in for rank.
- **Category detail** matters more than memory. Lag-1 on the 12 categories beats the GRU on the 4 classes, and memory
  adds only +0.006 on top of it. The module split loses information: grooming alternates with maintain contact
  (Grooming_Process). After an approacher groom, the next event is the approacher's negotiation 59% of the time, and the
  split merges these two acts.
- **Ape embeddings** fit the training pairings: train likelihood rises and held-out likelihood falls, the more the larger
  the embedding.

Files: `dyad_input_rank.csv`, `dyad_hidden_size_rank.csv`, `dyad_categories_rank.csv`, `dyad_ape_embeddings.csv`.

## Background

Kolff et al. (2025, `kolff2025.pdf` in the repository root) ask how age, dominance rank, social bonds and relatedness
shape turn-taking in grooming. They report effects of age and rank on the likelihood of turn transitions (a GLMM on all
data, without sequence history). Our data has only rank, and on held-out dyads rank predicts nothing beyond the act
sequence.
