"""Paper runner: the mechanism tree of every study (spice.utils.analysis.mechanism_tree).

``run_study`` is the whole analysis in order; every step is one function:

    1. load_equations       final SPICE seeds -> coefficients per seed, participant and term
    2. consensus            a participant has a term when >= VOTES_SHARE of the seeds give it with the same sign
    3. mechanism_tree       shared core (>= CORE_SHARE of the participants) and the tree of changes to it
    4. load_criteria        labels and behavioural statistics of the participants -> beta effects of the rows
    5. embedding            principal components and distances between the rows' means
    6. shuffle_test         the tree as a whole against shuffled terms
    7. save                 tables and figure

Output: weinhardt2026/studies/<study>/results/mechanism_tree/ (foucault2026: .../<environment>/)
    tree.csv            one line per row: new terms, people, where they end
    participants.csv    one line per participant: last row, full core, embedding components
    betas.csv           beta effect, p, q per row and criterion
    distances.csv       distances between the means of all rows in the full embedding
    shuffle_test.csv    coverage of the tree and of shuffled data
    figure_mechanism_tree[_clean].pdf/.png
    equation_matrices.pkl   cache of the coefficients (reused while params/ holds the same file names)

Usage:
    python weinhardt2026/analysis/discovery/run_mechanism_tree.py                # every study
    python weinhardt2026/analysis/discovery/run_mechanism_tree.py dezfouli2019   # some studies
"""

import argparse
import importlib
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

from spice.utils.analysis.coefficient_betas import get_criterion
from spice.utils.analysis.embedding_map import load_embeddings, mean_distances, participant_space, principal_components
from spice.utils.analysis.equation_discovery import load_dataset, model_loader, seed_matrices
from spice.utils.analysis.mechanism_tree import (
    consensus_coefficients, consensus_signs, mechanism_tree, participant_table, row_betas, shuffle_test, stack_seeds,
    tree_table)
from spice.utils.analysis.mechanism_tree_figure import plot_tree
from weinhardt2026.utils.final_models import final_checkpoints
from weinhardt2026.utils.participant_metrics import study_data
from weinhardt2026.utils.studies import STUDIES, checkpoint_pattern, results_path, spice_module_name

VOTES_SHARE = 0.6       # share of the seeds that must give a term with the same sign (6 of 10)
CORE_SHARE = 0.75       # share of the participants that must have all core terms together
MIN_PEOPLE = 5          # smallest row

# What the rows are compared on. Each entry: (name in the figure, kind, source)
#   'statistic'  a statistic of the posterior predictive checks, computed on the participants' own data
#   'column'     the participant's mean of a data column (utils/participant_metrics.study_data)
#   'group'      (column, group, reference): 1 for the group, 0 for the reference, everyone else left out
BANDIT = [('P(best arm)', 'statistic', 'p_best'), ('P(stay | win)', 'statistic', 'stay_win'),
          ('P(switch | lose)', 'statistic', 'switch_lose'), ('reward per trial', 'statistic', 'reward_rate')]
FOUCAULT = [('points per trial', 'column', 'trial_points'), ('learning rate', 'statistic', 'learning_rate'),
            ('P(move)', 'statistic', 'move')]
CRITERIA = {
    'dezfouli2019': [('depression vs control', 'group', ('diag', 'Depression', 'Control')),
                     ('bipolar vs control', 'group', ('diag', 'Bipolar', 'Control'))] + BANDIT,
    'ganesh2024a': BANDIT,
    'eckstein2026': BANDIT + [('cyclic sequences / block', 'statistic', 'cyclic')],
    'bustamante2023': [('reward per second', 'statistic', 'reward_rate'), ('mean exit reward', 'statistic', 'exit_reward'),
                       ('P(exit)', 'statistic', 'exit_last_reward')],
    # age groups: 1 children (7-11 y), 3 younger adults (20-28 y), 4 older adults (61-76 y)
    'bruckner2025': [('children vs younger', 'group', ('age_group', 1, 3)), ('older vs younger', 'group', ('age_group', 4, 3)),
                     ('reward per trial', 'column', 'trial_reward'),
                     ('learning rate, no push', 'statistic', 'learning_rate_no_push'),
                     ('learning rate, push', 'statistic', 'learning_rate_push'), ('anchoring', 'statistic', 'anchoring'),
                     ('P(move)', 'statistic', 'move')],
    'braun2018': [('P(switch)', 'statistic', 'switch_points_repeats'), ('RT switch cost', 'column', 'rt_switch_cost'),
                  ('points per second', 'column', 'points_per_second')],
    'foucault2026_changepoint': FOUCAULT,
    'foucault2026_randomwalk': FOUCAULT,
    'weber2024': [('catch rate', 'column', 'catch_rate'), ('learning rate', 'statistic', 'learning_rate'),
                  ('P(move)', 'statistic', 'move'), ('response time (s)', 'statistic', 'response_time')],
}


# ---------------------------------------------------------------------------
# 1. Equations
# ---------------------------------------------------------------------------

def load_equations(study, cache_path):
    """Coefficients (S, P, T) of the final seeds, the terms [(module, term)] and which terms the model could use."""
    # the study's model definition (SpiceModel, CONFIG)
    spice_module = importlib.import_module(spice_module_name(study, package='weinhardt2026.studies'))
    # the data as the model saw it; only its sizes (participants, actions) are needed to rebuild the model
    _, dataset = load_dataset(study_data(study), spice_module, **STUDIES[study]['data_kwargs'])
    # glob of the final seeds: params/spice_<study>_*.pkl
    pattern = checkpoint_pattern(study, 'spice')
    # per seed and module: coefficients (mean over members), presence (majority of members), term names
    matrices = seed_matrices(os.path.dirname(pattern), model_loader(spice_module, dataset), cache_path,
                             pattern=os.path.basename(pattern))
    # all modules side by side: (seeds, participants, terms)
    coefficients, terms = stack_seeds(matrices)
    return coefficients, terms, available_terms(study, matrices[0])


def available_terms(study, modules):
    """(T,) bool: the candidate terms the architecture does not exclude from the start (prior mask)."""
    # every seed has the same prior mask, so the first one is enough
    checkpoint = torch.load(final_checkpoints(study, 'spice')[0], map_location='cpu', weights_only=False)
    # 1 where the architecture allows the term, 0 where it was excluded before training
    masks = checkpoint['sindy_coefficients_prior_mask']
    # the mask is the same for every member and participant: take the first, modules side by side
    return np.hstack([masks[module].reshape(-1, masks[module].shape[-1])[0].bool().numpy() for module in modules])


# ---------------------------------------------------------------------------
# 4. Criteria
# ---------------------------------------------------------------------------

def behavioural_statistics(study):
    """{statistic: (P,) values} of the posterior predictive checks, computed on the data (all blocks)."""
    from weinhardt2026.analysis.evaluation.run_posterior_predictive import STUDY_SPECS, load_study_module
    # all blocks (training and test), and the study's definition of its behavioural statistics
    dataset, spec = load_study_module(study).load_dataset(), STUDY_SPECS[study]
    # per statistic and condition: (numerator, denominator) of every session
    counts = spec.counts(dataset, spec.bins(dataset))
    # last input column: participant index; max over trials skips the padding (NaN -> -1)
    participant = dataset.xs[:, :, 0, -1].nan_to_num(-1).max(dim=1).values.long().numpy()     # of every session

    def per_participant(name):
        """Sum over the statistic's conditions ('move[0]', ...), then numerator / denominator per participant."""
        # a statistic can be split by condition ('move[0]', 'move[1]', ...): collect all its parts
        parts = [value for key, value in counts.items() if key == name or key.startswith(name + '[')]
        # add up conditions, then sessions, so that every trial counts the same
        numerator, denominator = (np.bincount(participant, np.sum([part[i] for part in parts], axis=0)) for i in (0, 1))
        # NaN where a participant has no trial that counts for the statistic
        return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 0)

    # only the statistics this study is compared on
    return {name: per_participant(name) for _, kind, name in CRITERIA[study] if kind == 'statistic'}


def load_criteria(study):
    """{name in the figure: (P,) values} in model (data) order."""
    # the trial table with derived columns, and the statistics from above
    data, statistics = study_data(study), behavioural_statistics(study)
    # the column that identifies participants in this study
    participant_col = STUDIES[study]['data_kwargs'].get('df_participant_id', 'participant')

    def values(kind, source):
        # already one value per participant
        if kind == 'statistic':
            return statistics[source]
        # participant mean of a data column, in order of first appearance (= model order)
        if kind == 'column':
            return get_criterion(data, source, participant_col)[source].to_numpy(float)
        # kind 'group': compare one label with a reference label
        column, group, reference = source
        # a label is constant within a participant: take the first
        labels = get_criterion(data, column, participant_col, 'first')[column].to_numpy()
        # 1 = group, 0 = reference, NaN = other labels, left out of this comparison
        return np.where(labels == group, 1., np.where(labels == reference, 0., np.nan))

    return {name: values(kind, source) for name, kind, source in CRITERIA[study]}


# ---------------------------------------------------------------------------
# 5. Embedding
# ---------------------------------------------------------------------------

def embedding_tables(study, tree):
    """Principal components per participant, and the distances between the means of everyone, the core and every row."""
    # embeddings of all seeds and members side by side: (participants, dimensions)
    space = participant_space(load_embeddings(final_checkpoints(study, 'spice')))
    # first three components: for plotting only
    components, variance = principal_components(space)
    # column names carry the share of variance
    components = pd.DataFrame(components, columns=[f'PC{i + 1} ({share:.1%})' for i, share in enumerate(variance)])
    # groups to compare: everyone, the people with the full core, every row
    names = ['all', 'core'] + [row.code for row in tree.rows]
    # the same groups as participant masks
    groups = [np.ones(len(space), bool), tree.has_core] + [row.people for row in tree.rows]
    # distances are measured in the full space, not in the components
    return components, pd.DataFrame(mean_distances(space, groups), index=names, columns=names)


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def run_study(study, output_dir=None):
    # default: studies/<study>/results/mechanism_tree/
    output_dir = output_dir or results_path(study, 'mechanism_tree')
    os.makedirs(output_dir, exist_ok=True)
    path = lambda name: os.path.join(output_dir, name)

    # step 1: the fitted equations of all seeds
    coefficients_per_seed, terms, available = load_equations(study, path('equation_matrices.pkl'))
    n_seeds = len(coefficients_per_seed)
    # step 2: one signed equation per participant; 6 of 10 votes (1e-9: 0.6 * 10 must not round up to 7)
    signs = consensus_signs(coefficients_per_seed, votes=math.ceil(VOTES_SHARE * n_seeds - 1e-9))
    # step 2: its coefficients, used for colours only, never to build the tree
    coefficients = consensus_coefficients(coefficients_per_seed, signs)

    # step 3: shared core, then rows of shared changes to it
    tree = mechanism_tree(signs, CORE_SHARE, MIN_PEOPLE)
    # step 4: people in the row vs everyone else, per criterion
    betas = row_betas(tree.rows, load_criteria(study), MIN_PEOPLE)
    # step 5: where the rows lie in the embedding
    components, distances = embedding_tables(study, tree)
    # step 6: do groups of changes describe more than in shuffled data?
    observed, shuffled, p = shuffle_test(signs, tree.core, MIN_PEOPLE)

    # step 7: save the tables
    tree_table(tree, terms).to_csv(path('tree.csv'), index=False)
    pd.concat([participant_table(tree), components], axis=1).to_csv(path('participants.csv'), index=False)
    betas.to_csv(path('betas.csv'), index=False)
    distances.to_csv(path('distances.csv'))
    pd.DataFrame([dict(coverage=observed, coverage_shuffled=shuffled, p=p)]).to_csv(path('shuffle_test.csv'), index=False)
    # step 7: the figure with and without numbers
    for clean in (False, True):
        plot_tree(tree, terms, signs, coefficients, betas, available, path('figure_mechanism_tree' + '_clean' * clean),
                  f'{study} ({n_seeds} seed{"s" * (n_seeds > 1)})', clean)
    print(f'{study}: core {len(tree.core)} terms ({tree.has_core.sum()} of {len(signs)} participants), {len(tree.rows)} '
          f'rows; groups describe {observed:.0%} of all changes, shuffled {shuffled:.0%}, p = {p:.3f}')
    return tree, betas, distances


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # kolff2025 is not in CRITERIA: one group model, no individual differences
    parser.add_argument('studies', nargs='*', help=f'any of {", ".join(CRITERIA)} (default: all)')
    studies = parser.parse_args().studies or list(CRITERIA)
    for study in studies:
        if study not in CRITERIA:
            parser.error(f'unknown study {study}')
    for study in studies:
        print(f'\n=== {study}')
        run_study(study)
