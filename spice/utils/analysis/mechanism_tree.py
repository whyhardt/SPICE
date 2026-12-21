"""Mechanism tree: a shared core equation and the changes to it that groups of participants have in common.

Reads fitted equations only: no model is refitted and no discovery model is trained. The steps, in reading order:

    1. CONSENSUS   seeds -> one signed equation per participant          stack_seeds, consensus_signs,
                                                                         consensus_coefficients
    2. CORE        the largest set of signed terms that enough           largest_cores
                   participants have together
    3. CHANGES     everything in a participant's equation that           find_changes
                   differs from the core
    4. TREE        participants sorted into rows by shared changes       grow_tree
         4a. cluster the changes, open the best group                    best_group
         4b. when no group is left, open single changes                  most_common_change
         4c. tidy up: merge equal rows, nest rows that contain another   merge_equal_rows, nest_rows
    5. DESCRIPTION counts, mean coefficients, beta effects               mean_coefficient, row_betas, tree_table
    6. CHECK       does the tree hold more than shuffled data?           coverage, shuffle_test

``mechanism_tree`` runs 2-4. Participants x terms arrays are (P, T); seeds come first (S, P, T). A *signed term* is the
pair (term index, sign) with sign +1 or -1; in a *change*, sign 0 means that a core term is missing.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from spice.utils.analysis.coefficient_betas import add_fdr, presence_beta


@dataclass
class Row:
    """One row of the tree: the participants on the path to it who also share its `changes`."""
    changes: list               # [(term, sign)] new in this row
    people: np.ndarray          # (P,) bool: participants of the row, including those of the rows below it
    depth: int                  # 0: top-level branch
    ends_here: np.ndarray = None        # (P,) bool: participants of the row who are in no row below it
    inherited: list = field(default_factory=list)   # changes of the rows above, from the top down
    code: str = ''              # 'M1', 'M1.1', ...


@dataclass
class Tree:
    core: dict                  # {term: sign}
    has_core: np.ndarray        # (P,) bool: participants with every core term
    rows: list                  # [Row] from top to bottom
    ends_at_root: np.ndarray    # (P,) bool: participants in no row


# ---------------------------------------------------------------------------
# 1. Consensus: seeds -> one signed equation per participant
# ---------------------------------------------------------------------------

def stack_seeds(matrices_per_seed):
    """Coefficients (S, P, T) of all modules side by side, 0 where a term is absent, and the terms [(module, term)].

    `matrices_per_seed`: ``equation_discovery.seed_matrices``. Within a seed a term is present when more than half of
    the ensemble members have it; its value is the mean over the members that have it."""
    # (S, P, T): does the majority of the seed's members have the term?
    present = np.stack([np.hstack([module['presence'] > 0 for module in seed.values()]) for seed in matrices_per_seed])
    # (S, P, T): mean coefficient over the members that have it
    values = np.stack([np.hstack([module['values'] for module in seed.values()]) for seed in matrices_per_seed])
    # a present term without a value can only come from a NaN coefficient (see the error below)
    diverged = [seed for seed in range(len(values)) if (present[seed] & ((values[seed] == 0) | np.isnan(values[seed]))).any()]
    if diverged:        # get_sindy_coefficients turns NaN into 0, which would read as "term absent"
        raise ValueError(f'Seeds {diverged} (in file order) have terms without a value: their coefficients are NaN')
    # a term that only a minority of members has counts as absent: set it to 0
    coefficients = np.where(present, values, 0.).astype(float)
    # the column names, in the same order as the columns
    terms = [(name, term) for name, module in matrices_per_seed[0].items() for term in module['terms']]
    return coefficients, terms


def consensus_signs(coefficients, votes):
    """(P, T) in {-1, 0, +1}: the sign that at least `votes` seeds give the term, else 0 (term absent).

    `votes` must be more than half of the seeds, so that only one sign can win."""
    # with a majority, + and - cannot both win
    if 2 * votes <= len(coefficients):
        raise ValueError(f'votes={votes} is not a majority of {len(coefficients)} seeds')
    # enough seeds with a positive coefficient?
    positive = (coefficients > 0).sum(axis=0) >= votes
    # enough seeds with a negative coefficient?
    negative = (coefficients < 0).sum(axis=0) >= votes
    # +1, -1, or 0 when neither sign has enough votes
    return positive.astype(int) - negative.astype(int)


def consensus_coefficients(coefficients, signs):
    """(P, T): mean coefficient over the seeds that give the term its consensus sign; NaN where the term is absent."""
    # seeds that have the term with the consensus sign; the others do not enter the mean
    agrees = (np.sign(coefficients) == signs) & (signs != 0)
    # sum and number of these seeds
    totals, counts = np.where(agrees, coefficients, 0.).sum(axis=0), agrees.sum(axis=0)
    # their mean; NaN where the participant does not have the term
    return np.divide(totals, counts, out=np.full(signs.shape, np.nan), where=counts > 0)


# ---------------------------------------------------------------------------
# 2. Core: the largest equation that enough participants share
# ---------------------------------------------------------------------------

def largest_cores(signs, share=0.75):
    """All best cores [{term: sign}]: the most signed terms that at least `share` of the participants have together.

    Exact search over all sets. Of equally large sets the one with most participants is best. Several cores can tie; the
    first one is then the one whose terms are most common one by one. The tree depends on this choice."""
    # smallest number of participants that reaches the share (1e-9: guard against rounding)
    needed = int(np.ceil(share * len(signs) - 1e-9))
    # a core term must reach the share already on its own, which leaves few candidates
    candidates = [(term, sign) for term in range(signs.shape[1]) for sign in (-1, 1)
                  if (signs[:, term] == sign).sum() >= needed]
    best_size, best = (0, len(signs)), [[]]                 # (terms, participants) and the cores that reach it

    def extend(chosen, people, start):
        nonlocal best_size, best
        # compared as a pair: first the number of terms, then the number of participants
        size = (len(chosen), int(people.sum()))
        # better than everything before: start a new list
        if size > best_size:
            best_size, best = size, [chosen]
        # equally good: keep both, the caller is told about ties
        elif size == best_size and chosen:
            best.append(chosen)
        # add one more term; going forward only, so that every set is visited once
        for index in range(start, len(candidates)):
            if len(chosen) + len(candidates) - index < best_size[0]:
                return                                      # too few candidates left to reach the best size
            term, sign = candidates[index]
            # participants who have the chosen terms and this one
            still = people & (signs[:, term] == sign)
            # adding terms can only lose participants: stop as soon as too few are left
            if still.sum() >= needed:
                extend(chosen + [(term, sign)], still, index + 1)

    # start with no term and everyone
    extend([], np.ones(len(signs), bool), 0)
    # tied cores: the one with the most common single terms comes first
    return [dict(core) for core in sorted(best, key=lambda core: -sum((signs[:, t] == s).sum() for t, s in core))]


def has_terms(signs, terms):
    """(P,) bool: participants who have every (term, sign) of `terms`."""
    # start with everyone
    people = np.ones(len(signs), bool)
    for term, sign in terms:
        # keep those who have this term too
        people &= signs[:, term] == sign
    return people


# ---------------------------------------------------------------------------
# 3. Changes: what differs from the core
# ---------------------------------------------------------------------------

def find_changes(signs, core, min_people=5):
    """All changes to the core that at least `min_people` participants have, and who has them (P, n_changes).

    Core term: missing (sign 0) or with the opposite sign. Any other term: present with sign -1 or +1."""
    # core.get(term, 0): a term outside the core is expected to be absent, so "absent" is no change there
    changes = [(term, sign) for term in range(signs.shape[1]) for sign in (-1, 0, 1)
               if sign != core.get(term, 0) and (signs[:, term] == sign).sum() >= min_people]
    # one column per change: who has it (reshape keeps the shape when there is no change at all)
    carriers = np.array([signs[:, term] == sign for term, sign in changes]).reshape(len(changes), len(signs)).T
    return changes, carriers


# ---------------------------------------------------------------------------
# 4. Tree: participants sorted into rows by shared changes
# ---------------------------------------------------------------------------

def candidate_groups(carriers):
    """Every cluster of changes (lists of column indices) in a hierarchical clustering, smallest first.

    Distance: 1 - Jaccard similarity of who has the two changes; average linkage. No cut height: all clusters count."""
    # (changes, changes): number of people who have both changes
    both = carriers.T.astype(float) @ carriers.astype(float)
    # number of people who have each change
    count = np.diag(both)
    # 1 - Jaccard: people with both / people with at least one
    distance = 1 - both / (count[:, None] + count[None] - both)
    # exact 0 on the diagonal, as squareform expects
    np.fill_diagonal(distance, 0)
    # the linkage numbers clusters: first the single changes, then one new cluster per merge
    clusters = [[column] for column in range(carriers.shape[1])]
    # every merge of two clusters is one candidate group
    for left, right, _, _ in linkage(squareform(distance, checks=False), 'average'):
        # the merged cluster gets the next number
        clusters.append(clusters[int(left)] + clusters[int(right)])
    # without the single changes
    return clusters[carriers.shape[1]:]


def group_score(carriers, group):
    """(participants with the whole group - participants expected if its changes were independent) x changes."""
    # people x product of the shares of each change: what independence would give
    expected = len(carriers) * np.prod(carriers[:, group].sum(axis=0) / len(carriers))
    # many extra people and many changes both make a group better
    return (carriers[:, group].all(axis=1).sum() - expected) * len(group)


def best_group(carriers, waiting, unused, min_people):
    """4a. Among the `waiting` participants: the group of >= 2 unused changes with the highest ``group_score``.

    Returns (changes, participants) or None. Changes that all of its participants also share are added to it."""
    # rare changes cannot form a row of min_people
    columns = [c for c in unused if carriers[waiting, c].sum() >= min_people]
    if len(columns) < 2:
        return None
    # only the people not yet placed: the clustering is redone at every step
    local = carriers[np.ix_(waiting, columns)]
    # groups that enough people have as a whole
    groups = [g for g in candidate_groups(local) if local[:, g].all(axis=1).sum() >= min_people]
    # chance level is computed among the waiting people as well
    scores = [group_score(local, g) for g in groups]
    if not scores or max(scores) <= 1e-9:                   # nothing beyond chance
        return None
    # the waiting people who have every change of the best group (ties: the first)
    people = waiting & carriers[:, [columns[c] for c in groups[int(np.argmax(scores))]]].all(axis=1)
    # these people may share further changes: they belong to the row, too
    return shared_changes(carriers, people, columns), people


def most_common_change(carriers, waiting, unused, min_people):
    """4b. Among the `waiting` participants: the most common unused change. Returns like ``best_group``."""
    # how many of the waiting people have each unused change
    counts = [carriers[waiting, c].sum() for c in unused]
    if not counts or max(counts) < min_people:
        return None
    # the waiting people who have the most common one (ties: the first)
    people = waiting & carriers[:, unused[int(np.argmax(counts))]]
    # again with every other change all of them share
    return shared_changes(carriers, people, unused), people


def shared_changes(carriers, people, columns):
    """The changes in `columns` that all `people` have."""
    # a set, so that rows can be compared: equal, or one inside the other
    return frozenset(c for c in columns if carriers[people, c].all())


def merge_equal_rows(rows):
    """4c. Rows [(changes, people)] with the same changes become one row."""
    merged = {}
    # two rows with the same changes can open one after the other: put their people together
    for changes, people in rows:
        merged[changes] = merged[changes] | people if changes in merged else people
    return merged


def nest_rows(merged):
    """4c. A row with all changes of a sibling and more goes below it: of several, the one with most changes, then most
    people. Returns [(changes, people, rows moved below it)], most people first."""
    # rows whose changes contain no other row's changes stay at this level
    tops = [changes for changes in merged if not any(other < changes for other in merged)]
    # for every row that stays: the rows that move below it
    below = {top: [] for top in tops}
    for changes, people in merged.items():
        if changes not in below:
            # the most similar row above it; with equally many changes, the one with more people
            parent = max((top for top in tops if top < changes), key=lambda top: (len(top), merged[top].sum()))
            # only what the row adds to its new parent is new in it
            below[parent].append((changes - parent, people))
    # a row includes the people of the rows that moved below it
    rows = [(top, np.any([merged[top]] + [people for _, people in below[top]], axis=0), below[top]) for top in tops]
    # largest row first; this fixes the codes M1, M2, ...
    return sorted(rows, key=lambda row: -row[1].sum())


def grow_tree(changes, carriers, min_people=5, single_changes=True):
    """4. The rows of the tree and the participants in none of them.

    At every node the participants are still `waiting`. Rows open one after the other, and each takes its participants
    away, so that every participant follows exactly one path: an earlier row can take people who would also fit a later
    one. Then every row is split further in the same way, with the changes not yet used on its path.
    `single_changes=False` stops after the groups (used by ``shuffle_test``)."""
    rows = []

    def split(people, used, depth, inherited, moved_here):
        # participants of this node who are not in a row below it yet
        waiting = people.copy()
        opened = list(moved_here)                           # rows nest_rows moved below this one
        # the people of moved rows are placed already
        for _, group_people in opened:
            waiting &= ~group_people
        # changes of the rows above are shared by everyone here
        unused = [c for c in range(len(changes)) if c not in used]
        # first groups of changes until none is left, then single changes
        for find_next in (best_group, most_common_change) if single_changes else (best_group,):
            # stop when the people left are too few for a row
            while waiting.sum() >= min_people:
                # (changes, people) of the next row
                found = find_next(carriers, waiting, unused, min_people)
                if found is None:
                    break
                # open the row ...
                opened.append(found)
                # ... and take its people out: this makes the order of the rows matter
                waiting &= ~found[1]
        # tidy up this level, then split every row further
        for columns, row_people, moved_below in nest_rows(merge_equal_rows(opened)):
            # the row with its new changes and those of the rows above
            row = Row([changes[c] for c in sorted(columns)], row_people, depth, inherited=inherited)
            # added before its sub-rows, so that `rows` is in reading order
            rows.append(row)
            # split the row's people in the same way; whoever is in no row below ends here
            row.ends_here = split(row_people, used | columns, depth + 1, inherited + row.changes, moved_below)
        # participants of this node who are in no row below it
        return waiting

    # the root holds all participants, with or without the full core
    everyone = np.ones(len(carriers), bool)
    # start at the root: no changes used yet
    ends_at_root = split(everyone, frozenset(), 0, [], [])
    return rows, ends_at_root


def number_rows(rows):
    """Codes by position: M1, M1.1, M1.2, M2, ..."""
    path = []
    for row in rows:
        # position at each level; going up a level forgets the deeper positions
        path = path[:row.depth + 1] + [0] * (row.depth + 1 - len(path))
        # next row at this level
        path[row.depth] += 1
        row.code = 'M' + '.'.join(map(str, path))


def mechanism_tree(signs, share=0.75, min_people=5, core=None):
    """Steps 2-4 on the consensus equations `signs` (``consensus_signs``). `core` replaces the search of step 2."""
    if core is None:
        # step 2; more than one when several cores are equally good
        cores = largest_cores(signs, share)
        if len(cores) > 1:
            print(f'Warning: {len(cores)} cores of {len(cores[0])} terms are shared by equally many participants; '
                  f'the tree uses the one with the most common terms')
        core = cores[0]
    # steps 3 and 4
    rows, ends_at_root = grow_tree(*find_changes(signs, core, min_people), min_people)
    number_rows(rows)
    # safety check: nobody lost, nobody counted twice
    if ends_at_root.sum() + sum(row.ends_here.sum() for row in rows) != len(signs):
        raise AssertionError('every participant must end in exactly one place')
    return Tree(core, has_terms(signs, core.items()), rows, ends_at_root)


# ---------------------------------------------------------------------------
# 5. Description of the rows
# ---------------------------------------------------------------------------

def mean_coefficient(coefficients, signs, people, term, sign):
    """Mean coefficient of the `people` who have `term` with this sign, NaN if nobody has."""
    # only people who have the term with this sign
    people = people & (signs[:, term] == sign)
    # sign 0 (dropped term) has no coefficient
    return coefficients[people, term].mean() if sign and people.any() else np.nan


def row_beta(people, criterion, min_count=5):
    """Beta effect of a criterion on being in the row rather than anywhere else (Firth logistic regression).

    Continuous criterion: log odds per SD. Binary 0/1 criterion: log odds ratio. NaN participants are left out.
    Needs >= `min_count` participants in and outside the row (and per group of a binary criterion)."""
    # leave out participants without a value (e.g. the third diagnosis group)
    known = np.isfinite(criterion)
    # 1 = in the row, 0 = anywhere else, also if the person has the row's changes but sits in another row
    inside, values = people[known].astype(float), criterion[known]
    # a label comparison (0/1) or a continuous statistic?
    binary = len(np.unique(values)) == 2
    # the smallest of these counts decides whether an estimate makes sense
    counts = [inside.sum(), (1 - inside).sum()] + ([values.sum(), (1 - values).sum()] if binary else [])
    if min(counts) < min_count:
        return dict(beta=np.nan, p=np.nan, status='too few people')
    # Firth logistic regression: P(in the row) ~ criterion, finite even if the groups separate perfectly
    result = presence_beta(inside, values, standardize=not binary)
    return dict(beta=result['beta'], p=result['p'], status='' if result['estimable'] else 'too strong to estimate')


def row_betas(rows, criteria, min_count=5):
    """Long table (row, criterion, beta, p, q, significant, status); BH correction over the rows of each criterion.

    `criteria`: {name: (P,) values}, NaN for participants outside the comparison."""
    # one table per criterion
    tables = []
    for name, criterion in criteria.items():
        # one beta per row of the tree
        table = pd.DataFrame([dict(row=row.code, criterion=name, **row_beta(row.people, criterion, min_count))
                              for row in rows], columns=['row', 'criterion', 'beta', 'p', 'status'])
        # correct for the number of rows, separately for each criterion
        tables.append(add_fdr(table))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def format_changes(changes, terms, core):
    """'+module: term | drop module: term', readable without the figure."""
    def label(term, sign):
        # sign 0: core term missing; a core term with another sign: flipped; else added
        word = 'drop ' if sign == 0 else ('flip to ' if term in core else '') + ('+' if sign > 0 else '-')
        return f'{word}{terms[term][0]}: {terms[term][1]}'
    return ' | '.join(label(*change) for change in changes)


def tree_table(tree, terms):
    """One line per row of the tree, with everyone and the core on top."""
    # all participants; here end those without the full core who fit no row
    everyone = dict(row='all', depth=-1, new_terms='', people=len(tree.has_core),
                    ends_here=int((tree.ends_at_root & ~tree.has_core).sum()), with_full_core=int(tree.has_core.sum()))
    # people with every core term; here end those of them who fit no row
    core = dict(row='core', depth=-1, new_terms=format_changes(tree.core.items(), terms, {}),
                people=int(tree.has_core.sum()), ends_here=int((tree.ends_at_root & tree.has_core).sum()),
                with_full_core=int(tree.has_core.sum()))
    # every row of the tree
    rows = [dict(row=row.code, depth=row.depth, new_terms=format_changes(row.changes, terms, tree.core),
                 people=int(row.people.sum()), ends_here=int(row.ends_here.sum()),
                 with_full_core=int((row.people & tree.has_core).sum())) for row in tree.rows]
    return pd.DataFrame([everyone, core] + rows)


def participant_table(tree):
    """One line per participant (model index): the row they end in and whether they have the full core."""
    # default for people in no row: the core, or 'all' without the full core
    ends_in = np.where(tree.has_core, 'core', 'all').astype(object)
    for row in tree.rows:
        # everyone else: the last row on their path
        ends_in[row.ends_here] = row.code
    return pd.DataFrame(dict(participant=np.arange(len(ends_in)), ends_in=ends_in, has_full_core=tree.has_core))


# ---------------------------------------------------------------------------
# 6. Check against shuffled data
# ---------------------------------------------------------------------------

def coverage(changes, carriers, min_people=5):
    """Share of all changes (participant x term) that the groups of >= 2 changes describe (no single changes)."""
    # groups only: single changes would describe shuffled data just as well
    rows, _ = grow_tree(changes, carriers, min_people, single_changes=False)
    # entries described by the rows (new changes x people) / all entries
    return sum(len(row.changes) * row.people.sum() for row in rows) / max(carriers.sum(), 1)


def shuffle_test(signs, core, min_people=5, n_shuffles=200, seed=0):
    """Is the coverage higher than when every term is shuffled over participants on its own?

    Tests the tree as a whole, not single rows. The core stays fixed. Returns (coverage, mean shuffled coverage, p)."""
    rng = np.random.default_rng(seed)
    # the real data
    observed = coverage(*find_changes(signs, core, min_people), min_people)
    shuffled = []
    for _ in range(n_shuffles):
        # each term keeps how common it is, but loses its link to the other terms
        mixed = np.column_stack([rng.permutation(signs[:, term]) for term in range(signs.shape[1])])
        # same core, same rules, shuffled data
        shuffled.append(coverage(*find_changes(mixed, core, min_people), min_people))
    # p: share of shuffles that reach the real coverage (the real data counts as one of them)
    return observed, float(np.mean(shuffled)), (1 + sum(value >= observed for value in shuffled)) / (1 + n_shuffles)
