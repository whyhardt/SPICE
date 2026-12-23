"""The mechanism analysis of one SPICE model that was fitted several times to the same data (seeds).

    matrices = [get_module_matrices(estimator) for estimator in fitted_seeds]
    analyse_mechanisms(matrices, 'results', criteria={'reward': participant_values(data, 'reward')})

``analyse_mechanisms`` is the whole analysis in order; every step is one function of its own module:

    1. stack_seeds, consensus_signs    a participant has a term when enough seeds give it with the same sign
    2. mechanism_forest                core 1, core 2 among the rest, ...; the tree of changes of each core
       chance_table                    every core and row against its parts shuffled independently
       drop_chance_cores               cores with nothing above chance (core or a row) are dropped
    3. forest_betas                    beta effects of the criteria on carrying a core or a row's full path
    4. embedding_tables                principal components, distances between the means of the cores and rows
    5. plot_forest, plot_dynamics      figures; the dynamics of core 1 and its top-level rows

Written to the output directory:
    tree.csv            one line per core and row: new terms, people, where they end, carriers, chance level, p, q
    participants.csv    one line per participant: core, last row, embedding components
    betas.csv           number of carriers, beta effect, p, q per core or row and criterion
    distances.csv       distances between the means of all cores and rows in the full embedding
    dynamics.csv        equations, fixed points and outputs of core 1 and its top-level rows
    figure_mechanism_tree[_clean].pdf/.png, figure_mechanism_dynamics[_clean].pdf/.png
"""

import math
import os

import numpy as np
import pandas as pd

from spice.utils.analysis.embedding_map import load_embeddings, mean_distances, participant_space, principal_components
from spice.utils.analysis.mechanism_dynamics import plot_dynamics
from spice.utils.analysis.mechanism_tree import (
    Tree, chance_table, consensus_coefficients, consensus_signs, drop_chance_cores, forest_betas, forest_groups,
    mechanism_forest, participant_table, stack_seeds, tree_table, without_core,
)
from spice.utils.analysis.mechanism_tree_figure import plot_forest


def embedding_tables(checkpoints: list[str], forest: list[Tree], signs: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe where the cores and rows lie in the participant embedding.

    Args:
        checkpoints (list[str], length S): Files of the fitted seeds.
        forest (list[Tree]): The trees, with G cores and rows together.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.

    Returns:
        components (pd.DataFrame, (P, 3)): Principal components of every participant.
        distances (pd.DataFrame, (G + 1, G + 1)): Distances between the means of everyone and of the carriers of every
            core and row (``forest_groups``), named 'all', 'C1', 'C1 M1', ...
    """
    # embeddings of all seeds and members side by side: (participants, dimensions)
    space = participant_space(load_embeddings(checkpoints))
    # first three components: for plotting only
    components, variance = principal_components(space)
    # column names carry the share of variance
    columns = []
    for number, share in enumerate(variance, start=1):
        columns.append(f'PC{number} ({share:.1%})')
    components = pd.DataFrame(components, columns=columns)
    # groups to compare, as participant masks: everyone, then the carriers of every core and row
    names, groups = ['all'], [np.ones(len(space), bool)]
    for (number, code), carriers in forest_groups(forest, signs).items():
        names.append(f'C{number}' if code == 'core' else f'C{number} {code}')
        groups.append(carriers)
    # distances are measured in the full space, not in the components
    return components, pd.DataFrame(mean_distances(space, groups), index=names, columns=names)


def analyse_mechanisms(matrices_per_seed: list[dict], output_dir: str, criteria: dict[str, np.ndarray] | None = None,
                       checkpoints: list[str] | None = None, levels: dict | None = None, title: str = '',
                       clean: bool = False, votes_share: float = 0.6, min_people: int = 5,
                       drop_cores: bool = True) -> tuple[list[Tree], pd.DataFrame]:
    """Run the whole mechanism analysis and save its tables and figures.

    Args:
        matrices_per_seed (list[dict], length S): One ``equations.get_module_matrices`` per seed.
        output_dir (str): Folder of the tables and figures; created if missing.
        criteria (dict[str, np.ndarray] | None, float, (P,) each): Criteria of the beta effects: continuous, or 0/1;
            NaN: participant left out.
        checkpoints (list[str] | None, length S): Files of the fitted seeds, for the embedding tables; None: without
            them.
        levels (dict | None): {module: inputs} at which the dynamics are drawn (``mechanism_dynamics``).
        title (str): Name in the figures.
        clean (bool): Also write the figures without numbers and titles.
        votes_share (float): Share of the seeds that must give a term with the same sign.
        min_people (int): Fewest participants of a core and of a row.
        drop_cores (bool): Drop the cores with nothing above chance (``drop_chance_cores``); False keeps every core, for
            an exploratory look at a model whose cores the rule would drop.

    Returns:
        forest (list[Tree]): One tree per core.
        betas (pd.DataFrame, one line per core or row and criterion): Beta effects (``forest_betas``).

    Raises:
        ValueError: If a seed has NaN coefficients (from ``stack_seeds``).
    """
    os.makedirs(output_dir, exist_ok=True)
    path = lambda name: os.path.join(output_dir, name)

    # step 1: the fitted equations of all seeds: (seeds, participants, terms)
    coefficients_per_seed, terms, available = stack_seeds(matrices_per_seed)
    n_seeds = len(coefficients_per_seed)
    # one signed equation per participant; 6 of 10 votes (1e-9: 0.6 * 10 must not round up to 7)
    signs = consensus_signs(coefficients_per_seed, votes=math.ceil(votes_share * n_seeds - 1e-9))
    # its coefficients, used for colours and curves only, never to build the tree
    coefficients = consensus_coefficients(coefficients_per_seed, signs)

    # step 2: the cores one after another, each with the tree of changes of its members
    forest = mechanism_forest(signs, min_people)
    # every core and row against its parts shuffled independently
    chance = chance_table(forest, signs)
    # a core with nothing above chance, neither itself nor a row: its members have no core
    n_found = len(forest)
    if drop_cores:
        forest, chance = drop_chance_cores(forest, chance)
    if not forest:
        # nothing to draw or compare: say so and stop
        print(f'{title}: no core ({n_found} found, all dropped: nothing above chance)')
        return forest, pd.DataFrame()
    # step 3: carriers of each core and row vs everyone else, per criterion
    betas = forest_betas(forest, signs, criteria or {}, min_people)

    # tables of steps 2 and 3
    tree_table(forest, terms, chance).to_csv(path('tree.csv'), index=False)
    betas.to_csv(path('betas.csv'), index=False)
    participants = participant_table(forest, len(signs))
    # step 4: where the cores and rows lie in the embedding
    if checkpoints:
        components, distances = embedding_tables(checkpoints, forest, signs)
        participants = pd.concat([participants, components], axis=1)
        distances.to_csv(path('distances.csv'))
    participants.to_csv(path('participants.csv'), index=False)

    # step 5: the figures with and without numbers
    n_without = without_core(forest, len(signs)).sum()
    title = f'{title} ({n_seeds} seed{"s" * (n_seeds > 1)})'.lstrip()
    figure_title = f'{title}: {len(forest)} core{"s" * (len(forest) != 1)}, {n_without} of {len(signs)} participants without a core'
    for bare in (False, True) if clean else (False,):
        suffix = '_clean' * bare
        plot_forest(forest, terms, signs, coefficients, betas, chance, available, path('figure_mechanism_tree' + suffix),
                    figure_title, bare)
        # the dynamics of core 1, the largest
        dynamics = plot_dynamics(forest[0], terms, signs, coefficients, path('figure_mechanism_dynamics' + suffix), levels,
                                 f'{title}: core 1', bare)
    dynamics.to_csv(path('dynamics.csv'), index=False)

    # cores: (terms x members)
    sizes = []
    for tree in forest:
        sizes.append(f'{len(tree.core)}x{tree.members.sum()}')
    print(f'{title}: cores (terms x members) {", ".join(sizes)} ({n_found - len(forest)} dropped); '
          f'{n_without} of {len(signs)} participants without a core; above chance (q < .05): {int(chance["significant"].sum())} of {int(chance["p"].notna().sum())} tested')
    return forest, betas
