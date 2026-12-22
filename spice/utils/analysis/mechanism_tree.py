"""Mechanism forest: shared core equations and the changes to them that groups of participants have in common.

Reads fitted equations only: no model is refitted and no discovery model is trained. Rows are counts: a row says which
participants share an equation; whether its changes go with it more often than chance is the separate step 7. The
steps, in reading order:

    1. CONSENSUS   seeds -> one signed equation per participant          stack_seeds, consensus_signs,
                                                                         consensus_coefficients
    2. TILES       the largest tile (number of terms x participants      closed_sets, largest_tiles
                   who have all of them) of a set of participants
    3. CORES       core 1: the largest tile of signed terms of everyone; largest_cores, mechanism_forest
                   core k: the same among those without cores 1..k-1,
                   where lacking a term present in cores 1..k-1 counts
                   as a state (sign 0).
                   Each core gets a tree of its own members only
    4. CHANGES     everything in a member's equation beyond the core     find_changes
    5. TREE        members sorted into rows by shared changes            grow_tree, mechanism_tree
         5a. open the largest tile of changes as the next row            best_tile
         5b. tidy up: merge equal rows, nest rows that contain another   merge_equal_rows, nest_rows
    6. DESCRIPTION counts, mean coefficients, beta effects               row_equation, mean_coefficient, forest_betas,
                                                                         tree_table, participant_table
    7. CHANCE      carriers against their parts shuffled independently   split_test, independence_test, chance_table,
                                                                         drop_chance_cores
                   over the participants: a core against its single
                   terms (missing core-1 terms as absences), among the
                   participants it was chosen from; a row against its parent (core and rows above, one
                   block) and each of its own changes, among everyone.
                   A core with nothing above chance (itself or a row) is
                   dropped

``mechanism_forest`` runs 3-5. Letters in the shapes of arrays:

    S seeds, P participants, T terms of all modules side by side, C changes to the core, K columns of a 0/1 table

A *signed term* is the pair (term index, sign) with sign +1 or -1; in a later core, sign 0 marks a term present in an
earlier core that all its members lack. A *tile* is a set of columns of a 0/1 table together
with the participants who have all of them; its size is the number of columns x the number of participants.
"""

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from spice.utils.analysis.betas import add_fdr, group_beta


@dataclass
class Row:
    """One row of a tree: the members on the path to it who also share its `changes`."""
    changes: list               # [(term, sign)] new in this row
    people: np.ndarray          # (P,) bool: participants of the row, including those of the rows below it
    depth: int                  # 0: top-level branch
    ends_here: np.ndarray = None        # (P,) bool: participants of the row who are in no row below it
    inherited: list = field(default_factory=list)   # changes of the rows above, from the top down
    code: str = ''              # 'M1', 'M1.1', ...


@dataclass
class Tree:
    """One core and the tree of changes to it, over the core's members only."""
    number: int                 # 1: the largest core of everyone; k: the largest among those without cores 1..k-1
    core: dict                  # {term: sign}; sign 0 (later cores only): a term of an earlier core all members lack
    pool: np.ndarray            # (P,) bool: participants the core was chosen from
    members: np.ndarray         # (P,) bool: participants of the pool with every core term
    rows: list                  # [Row] from top to bottom
    ends_at_core: np.ndarray    # (P,) bool: members in no row


# ---------------------------------------------------------------------------
# 1. Consensus: seeds -> one signed equation per participant
# ---------------------------------------------------------------------------

def stack_modules(matrices_per_seed: list[dict], key: str) -> np.ndarray:
    """Put one entry of all modules side by side, for every seed.

    Args:
        matrices_per_seed (list[dict], length S): One {module: {key: array}} per seed.
        key (str): Entry to stack: 'presence' or 'values', (P, terms of the module), or 'available', (terms of the
            module,).

    Returns:
        stacked (np.ndarray, (S, ..., T)): The entry of every seed, modules side by side on the last axis.
    """
    seeds = []
    for matrices in matrices_per_seed:
        modules = []
        for module in matrices.values():
            modules.append(module[key])
        # modules of one seed next to each other
        seeds.append(np.concatenate(modules, axis=-1))
    return np.stack(seeds)


def stack_seeds(matrices_per_seed: list[dict]) -> tuple[np.ndarray, list[tuple[str, str]], np.ndarray]:
    """Collect the fitted equations of all seeds in one array.

    Within a seed a term is present when more than half of the ensemble members have it; its value is the mean over the
    members that have it.

    Args:
        matrices_per_seed (list[dict], length S): One ``equations.get_module_matrices`` per seed.

    Returns:
        coefficients (np.ndarray, float, (S, P, T)): Coefficients; 0 where a term is absent.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        available (np.ndarray, bool, (T,)): Terms the model could use.

    Raises:
        ValueError: If a seed has NaN coefficients. They arrive here as 0 and would read as "term absent".
    """
    # (S, P, T): does the majority of the seed's members have the term?
    present = stack_modules(matrices_per_seed, 'presence') > 0
    # (S, P, T): mean coefficient over the members that have it
    values = stack_modules(matrices_per_seed, 'values')
    # a present term without a value can only come from a NaN coefficient: get_sindy_coefficients turns NaN into 0, which
    # would read as "term absent"
    without_value = present & ((values == 0) | np.isnan(values))
    # seeds where this happens for any participant and term
    diverged = np.flatnonzero(without_value.any(axis=(1, 2)))
    if len(diverged):
        raise ValueError(f'seeds {diverged.tolist()} (in file order) have NaN coefficients')
    # a term that only a minority of members has counts as absent: set it to 0
    coefficients = np.where(present, values, 0.).astype(float)
    # the column names, in the same order as the columns
    terms = []
    for module_name, module in matrices_per_seed[0].items():
        for term in module['terms']:
            terms.append((module_name, term))
    # excluded before training or not: the same in every seed, so the first one is enough
    available = stack_modules(matrices_per_seed[:1], 'available')[0]
    return coefficients, terms, available


def consensus_signs(coefficients: np.ndarray, votes: int) -> np.ndarray:
    """Combine the equations of all seeds into one signed equation per participant.

    A participant has a term if at least `votes` seeds give it with the same sign.

    Args:
        coefficients (np.ndarray, float, (S, P, T)): Coefficients of every seed (``stack_seeds``); 0 where a term is
            absent.
        votes (int): Number of seeds that must agree; more than half of S, so that only one sign can win.

    Returns:
        signs (np.ndarray, int, (P, T)): +1 or -1 for the sign of the term, 0 if the participant does not have it.

    Raises:
        ValueError: If `votes` is not more than half of the seeds.
    """
    # with a majority, + and - cannot both win
    if 2 * votes <= len(coefficients):
        raise ValueError(f'votes={votes} is not a majority of {len(coefficients)} seeds')
    # enough seeds with a positive coefficient?
    positive = (coefficients > 0).sum(axis=0) >= votes
    # enough seeds with a negative coefficient?
    negative = (coefficients < 0).sum(axis=0) >= votes
    # +1, -1, or 0 when neither sign has enough votes
    return positive.astype(int) - negative.astype(int)


def consensus_coefficients(coefficients: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Average the coefficients over the seeds that give a term its consensus sign.

    Args:
        coefficients (np.ndarray, float, (S, P, T)): Coefficients of every seed (``stack_seeds``).
        signs (np.ndarray, int, (P, T)): Consensus signs (``consensus_signs``).

    Returns:
        means (np.ndarray, float, (P, T)): Mean coefficients; NaN where the participant does not have the term.
    """
    # seeds that have the term with the consensus sign; the others do not enter the mean
    agrees = (np.sign(coefficients) == signs) & (signs != 0)
    # sum and number of these seeds
    totals, counts = np.where(agrees, coefficients, 0.).sum(axis=0), agrees.sum(axis=0)
    # their mean; NaN where the participant does not have the term
    return np.divide(totals, counts, out=np.full(signs.shape, np.nan), where=counts > 0)


# ---------------------------------------------------------------------------
# 2. Tiles: the largest set of columns that participants have together
# ---------------------------------------------------------------------------

def closed_sets(table: np.ndarray, min_people: int) -> list[tuple[frozenset, np.ndarray]]:
    """List every closed set of columns that at least `min_people` participants have together.

    A set of columns is closed when no further column is shared by all of its participants. The largest tile is always
    a closed set, so these are the only candidates. Exact depth-first search: every closed set is reached once, from
    the closed set before it, by adding one column and then all columns its participants share (LCM, Uno et al. 2004).

    Args:
        table (np.ndarray, bool, (P, K)): Which participant has which column.
        min_people (int): Fewest participants who must have the whole set.

    Returns:
        sets (list[tuple[frozenset, np.ndarray]]): Column indices of every closed set with at least one column, and
            its participants, bool (P,).
    """
    found = []

    def shared_columns(people: np.ndarray) -> frozenset:
        """Find the columns that all of some participants have.

        Args:
            people (np.ndarray, bool, (P,)): The participants.

        Returns:
            columns (frozenset): Column indices.
        """
        return frozenset(np.flatnonzero(table[people].all(axis=0)).tolist())

    def adds_nothing_below(closed: frozenset, columns: frozenset, column: int) -> bool:
        """Check that a new closed set adds no column below the one just added (so that each set is found once).

        Args:
            closed (frozenset): Column indices of the new closed set.
            columns (frozenset): Column indices of the closed set it was reached from.
            column (int): The column just added.

        Returns:
            ok (bool): True if every column of `closed` below `column` is in `columns` already.
        """
        for other in closed:
            if other < column and other not in columns:
                return False
        return True

    def extend(columns: frozenset, people: np.ndarray, start: int):
        """Add every column from `start` on to a closed set, and go on from each new closed set (depth-first search).

        Adds the new closed sets to `found` of the outer function.

        Args:
            columns (frozenset): Column indices of the closed set so far.
            people (np.ndarray, bool, (P,)): Participants who have all of them.
            start (int): First column that may be added.
        """
        for column in range(start, table.shape[1]):
            if column in columns:
                continue
            # participants who have the set and this column
            still = people & table[:, column]
            # adding columns can only lose participants: too few now means too few for every larger set
            if still.sum() < min_people:
                continue
            # the closed set: every column these participants share
            closed = shared_columns(still)
            # reached from its smallest new column only: skip it if it holds a column below `column` that `columns` lacks
            if not adds_nothing_below(closed, columns, column):
                continue
            found.append((closed, still))
            extend(closed, still, column + 1)

    everyone = np.ones(len(table), bool)
    # columns everyone has form the first closed set
    shared_by_all = shared_columns(everyone)
    if shared_by_all and len(table) >= min_people:
        found.append((shared_by_all, everyone))
    extend(shared_by_all, everyone, 0)
    return found


def largest_tiles(table: np.ndarray, min_people: int) -> list[tuple[frozenset, np.ndarray]]:
    """Find the largest tiles: the sets of columns with the most columns x participants who have all of them.

    Of tiles of equal size the one with more participants is larger. Several tiles can tie.

    Args:
        table (np.ndarray, bool, (P, K)): Which participant has which column.
        min_people (int): Fewest participants of a tile.

    Returns:
        tiles (list[tuple[frozenset, np.ndarray]]): Column indices and participants, bool (P,), of every largest tile,
            in the order of the search; empty if no column has `min_people` participants.
    """
    best, best_size = [], (0, 0)
    for columns, people in closed_sets(table, min_people):
        # compared as a pair: first columns x participants, then participants
        size = (len(columns) * int(people.sum()), int(people.sum()))
        # larger than everything before: start a new list
        if size > best_size:
            best, best_size = [(columns, people)], size
        # equally large: keep both, the caller decides
        elif size == best_size:
            best.append((columns, people))
    return best


# ---------------------------------------------------------------------------
# 3. Cores: the largest tile of signed terms
# ---------------------------------------------------------------------------

def largest_cores(signs: np.ndarray, min_people: int = 5, absent_terms: Iterable[int] = ()) -> list[dict]:
    """Find a core: the largest tile of signed terms of some participants (terms x participants who have all).

    Several cores can tie; the first one is then the one whose terms are most common one by one. The tree depends on
    this choice.

    Args:
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1} of the participants to search.
        min_people (int): Fewest participants who must have the whole core.
        absent_terms (Iterable[int]): Terms whose absence (sign 0) can be part of the core too: the terms present in
            the earlier cores, when a later core is searched.

    Returns:
        cores (list[dict]): All largest cores, each {term index: sign}; [{}] if no term has `min_people` participants.
    """
    # one column per signed term, (term, -1) and (term, +1), and one per absence that may count, (term, 0)
    absent_terms = set(absent_terms)
    signed_terms, columns = [], []
    for term in range(signs.shape[1]):
        for sign in (-1, 0, 1):
            if sign == 0 and term not in absent_terms:
                continue
            signed_terms.append((term, sign))
            columns.append(signs[:, term] == sign)
    table = np.stack(columns, axis=1)
    cores = []
    for tile_columns, _ in largest_tiles(table, min_people):
        core = []
        for column in sorted(tile_columns):
            core.append(signed_terms[column])
        cores.append(core)
    if not cores:
        return [{}]

    def commonness(core: list[tuple[int, int]]) -> int:
        """Measure how common the terms of a core are one by one.

        Args:
            core (list[tuple[int, int]]): (term index, sign) of its terms.

        Returns:
            total (int): Participants with each term, summed over the terms.
        """
        total = 0
        for term, sign in core:
            total += (signs[:, term] == sign).sum()
        return total

    # tied cores: the one with the most common single terms comes first
    cores = sorted(cores, key=commonness, reverse=True)
    # lists of (term, sign) -> {term: sign}
    return list(map(dict, cores))


def has_terms(signs: np.ndarray, terms: Iterable[tuple[int, int]]) -> np.ndarray:
    """Find the participants who have all of some terms.

    Args:
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        terms (Iterable[tuple[int, int]]): (term index, sign) of the required terms.

    Returns:
        people (np.ndarray, bool, (P,)): Participants who have every one of them.
    """
    # start with everyone
    people = np.ones(len(signs), bool)
    for term, sign in terms:
        # keep those who have this term too
        people &= signs[:, term] == sign
    return people


# ---------------------------------------------------------------------------
# 4. Changes: what differs from the core
# ---------------------------------------------------------------------------

def find_changes(signs: np.ndarray, core: dict, members: np.ndarray,
                 min_people: int = 5) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Find all changes to the core that enough members have: terms outside the core, with sign -1 or +1.

    Members have every core term, so a core term cannot be missing or flipped among them.

    Args:
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        core (dict): Core equation, {term index: sign}.
        members (np.ndarray, bool, (P,)): Members of the core.
        min_people (int): Fewest members who must have a change.

    Returns:
        changes (list[tuple[int, int]], length C): (term index, sign) of every change.
        carriers (np.ndarray, bool, (P, C)): Which member has which change; False for everyone else.
    """
    changes, carriers = [], []
    for term in range(signs.shape[1]):
        # core terms are shared by every member
        if term in core:
            continue
        for sign in (-1, 1):
            # which members have this change
            people = members & (signs[:, term] == sign)
            if people.sum() >= min_people:
                changes.append((term, sign))
                carriers.append(people)
    # one column per change (reshape keeps the shape when there is no change at all)
    carriers = np.array(carriers, dtype=bool).reshape(len(changes), len(signs)).T
    return changes, carriers


# ---------------------------------------------------------------------------
# 5. Tree: participants sorted into rows by shared changes
# ---------------------------------------------------------------------------

def best_tile(carriers: np.ndarray, waiting: np.ndarray, unused: list[int],
              min_people: int) -> tuple[frozenset, np.ndarray] | None:
    """Find the next row: the largest tile of unused changes among the waiting participants (step 5a).

    Size: number of changes x number of waiting participants who have all of them. Ties: the first one found.

    Args:
        carriers (np.ndarray, bool, (P, C)): Which participant has which change.
        waiting (np.ndarray, bool, (P,)): Participants who are in no row yet.
        unused (list[int]): Column indices of the changes not used on the path so far.
        min_people (int): Fewest participants of a row.

    Returns:
        row (tuple[frozenset, np.ndarray] | None): Column indices of the changes and the participants, bool (P,); None
            if no change has `min_people` waiting participants.
    """
    # rare changes cannot be part of a row of min_people
    columns = []
    for column in unused:
        if carriers[waiting, column].sum() >= min_people:
            columns.append(column)
    if not columns:
        return None
    # only the waiting people and the possible changes
    local = carriers[np.ix_(waiting, columns)]
    tiles = largest_tiles(local, min_people)
    if not tiles:
        return None
    # positions in `local` -> column numbers of `carriers`
    chosen = []
    for position in sorted(tiles[0][0]):
        chosen.append(columns[position])
    # the waiting people who have every change of the tile
    people = waiting & carriers[:, chosen].all(axis=1)
    return frozenset(chosen), people


def merge_equal_rows(rows: list[tuple]) -> dict:
    """Make one row of rows with the same changes (step 5b).

    Args:
        rows (list[tuple]): (changes, participants) of every row: frozenset of column indices, bool (P,).

    Returns:
        merged (dict): {changes: participants}, the participants of equal rows put together.
    """
    merged = {}
    # two rows with the same changes can open one after the other: put their people together
    for changes, people in rows:
        if changes in merged:
            people = merged[changes] | people
        merged[changes] = people
    return merged


def nest_rows(merged: dict) -> list[tuple]:
    """Move a row that has all changes of a sibling and more below this sibling (step 5b).

    Of several possible siblings, the one with most changes, then most participants.

    Args:
        merged (dict): {changes: participants} of the rows of one level (``merge_equal_rows``).

    Returns:
        rows (list[tuple]): (changes, participants, rows moved below it) of the rows that stay, most participants first.
            The moved rows are a list of (changes, participants).
    """
    def contained_rows(changes: frozenset, candidates: Iterable[frozenset]) -> list[frozenset]:
        """Find the rows whose changes are all in `changes`, which has more.

        Args:
            changes (frozenset): Column indices of a row.
            candidates (Iterable[frozenset]): Changes of the rows to look at.

        Returns:
            contained (list[frozenset]): Those that are a proper subset of `changes`.
        """
        contained = []
        for other in candidates:
            if other < changes:
                contained.append(other)
        return contained

    def similarity(top: frozenset) -> tuple[int, int]:
        """Order possible parents: more changes first; with equally many, more participants.

        Args:
            top (frozenset): Changes of the possible parent.

        Returns:
            key (tuple[int, int]): Number of changes and number of participants.
        """
        return len(top), merged[top].sum()

    # {row that stays at this level: rows that move below it}: it contains no other row's changes
    below = {}
    for changes in merged:
        if not contained_rows(changes, merged):
            below[changes] = []
    for changes, people in merged.items():
        if changes not in below:
            # the most similar of the rows that it can move below
            parent = max(contained_rows(changes, below), key=similarity)
            # only what the row adds to its new parent is new in it
            below[parent].append((changes - parent, people))

    rows = []
    for top, moved_rows in below.items():
        # a row includes the people of the rows that moved below it
        people = merged[top].copy()
        for _, moved_people in moved_rows:
            people |= moved_people
        rows.append((top, people, moved_rows))
    # largest row first; this fixes the codes M1, M2, ...
    return sorted(rows, key=lambda row: -row[1].sum())


def grow_tree(changes: list[tuple[int, int]], carriers: np.ndarray, members: np.ndarray,
              min_people: int = 5) -> tuple[list[Row], np.ndarray]:
    """Sort the members of a core into rows by shared changes (step 5).

    At every node the members are still waiting. Rows open one after the other, the largest tile of changes first
    (``best_tile``), and each takes its participants away, so that every participant follows exactly one path: an
    earlier row can take people who would also fit a later one. Then every row is split further in the same way, with
    the changes not yet used on its path.

    Args:
        changes (list[tuple[int, int]], length C): (term index, sign) of every change (``find_changes``).
        carriers (np.ndarray, bool, (P, C)): Which member has which change.
        members (np.ndarray, bool, (P,)): Members of the core: the people at the root.
        min_people (int): Fewest participants of a row.

    Returns:
        rows (list[Row]): Rows from top to bottom.
        ends_at_core (np.ndarray, bool, (P,)): Members in no row.
    """
    rows = []

    def split(people: np.ndarray, used: frozenset, depth: int, inherited: list[tuple[int, int]],
              moved_here: list[tuple]) -> np.ndarray:
        """Sort the participants of one node into rows and split each of these rows in the same way.

        Adds the new rows to `rows` of the outer function.

        Args:
            people (np.ndarray, bool, (P,)): Participants of the node.
            used (frozenset): Column indices of the changes on the path to this node.
            depth (int): Level of the new rows, 0 for the top level.
            inherited (list[tuple[int, int]]): (term index, sign) of the changes of the rows above.
            moved_here (list[tuple]): (changes, participants) of the rows that ``nest_rows`` moved below this node.

        Returns:
            waiting (np.ndarray, bool, (P,)): Participants who are in no row below the node.
        """
        # participants of this node who are not in a row below it yet
        waiting = people.copy()
        opened = list(moved_here)                           # rows nest_rows moved below this one
        # the people of moved rows are placed already
        for _, group_people in opened:
            waiting &= ~group_people
        # changes of the rows above are shared by everyone here
        unused = sorted(set(range(len(changes))) - used)
        # stop when the people left are too few for a row
        while waiting.sum() >= min_people:
            # (changes, people) of the next row
            found = best_tile(carriers, waiting, unused, min_people)
            if found is None:
                break
            # open the row ...
            opened.append(found)
            # ... and take its people out: this makes the order of the rows matter
            waiting &= ~found[1]
        # tidy up this level, then split every row further
        for columns, row_people, moved_below in nest_rows(merge_equal_rows(opened)):
            # column numbers -> (term, sign)
            row_changes = []
            for column in sorted(columns):
                row_changes.append(changes[column])
            # the row with its new changes and those of the rows above
            row = Row(row_changes, row_people, depth, inherited=inherited)
            # added before its sub-rows, so that `rows` is in reading order
            rows.append(row)
            # split the row's people in the same way; whoever is in no row below ends here
            row.ends_here = split(row_people, used | columns, depth + 1, inherited + row.changes, moved_below)
        # participants of this node who are in no row below it
        return waiting

    # start at the root, the core: no changes used yet
    ends_at_core = split(members, frozenset(), 0, [], [])
    return rows, ends_at_core


def number_rows(rows: list[Row]):
    """Name the rows by their position: M1, M1.1, M1.2, M2, ... Sets `code` of every row.

    Args:
        rows (list[Row]): Rows from top to bottom.
    """
    path = []
    for row in rows:
        # position at each level; going up a level forgets the deeper positions
        path = path[:row.depth + 1] + [0] * (row.depth + 1 - len(path))
        # next row at this level
        path[row.depth] += 1
        row.code = 'M' + '.'.join(map(str, path))


def mechanism_tree(signs: np.ndarray, core: dict, pool: np.ndarray, number: int, min_people: int = 5) -> Tree:
    """Build the tree of one core over its members (steps 4 and 5).

    Args:
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        core (dict): Core equation, {term index: sign}.
        pool (np.ndarray, bool, (P,)): Participants the core was chosen from.
        number (int): Number of the core.
        min_people (int): Fewest participants of a row.

    Returns:
        tree (Tree): Core, rows and the members outside of them.

    Raises:
        AssertionError: If a member does not end in exactly one place (an error in the code, not in the data).
    """
    members = pool & has_terms(signs, core.items())
    rows, ends_at_core = grow_tree(*find_changes(signs, core, members, min_people), members, min_people)
    number_rows(rows)
    # safety check: no member lost, no member counted twice
    n_placed = ends_at_core.sum()
    for row in rows:
        n_placed += row.ends_here.sum()
    if n_placed != members.sum():
        raise AssertionError('every member must end in exactly one place')
    return Tree(number, core, pool, members, rows, ends_at_core)


def mechanism_forest(signs: np.ndarray, min_people: int = 5) -> list[Tree]:
    """Find the cores one after another and build the tree of each (steps 3-5).

    Core 1 is the largest tile of signed terms of everyone. Core k is the largest tile among the participants without
    cores 1..k-1, where lacking a term present in one of cores 1..k-1 counts as a state of its own: a later core can be
    an earlier core without some of its terms. It stops when fewer than `min_people` participants are left or none of them share a core. Prints a
    warning when several cores are equally large.

    Args:
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        min_people (int): Fewest participants of a core and of a row.

    Returns:
        forest (list[Tree]): One tree per core, core 1 first.
    """
    forest = []
    # participants without a core so far
    pool = np.ones(len(signs), bool)
    while pool.sum() >= min_people:
        # step 3 among the participants left; the terms present in an earlier core can also count by being absent
        absent_terms = set()
        for earlier in forest:
            for term, sign in earlier.core.items():
                if sign != 0:
                    absent_terms.add(term)
        # more than one when several cores are equally large
        cores = largest_cores(signs[pool], min_people, absent_terms)
        if not cores[0]:
            break
        if len(cores) > 1:
            print(f'Warning: {len(cores)} cores {len(forest) + 1} are equally large (terms x participants); '
                  f'the one with the most common terms is used')
        tree = mechanism_tree(signs, cores[0], pool, len(forest) + 1, min_people)
        forest.append(tree)
        # the members leave the pool
        pool = pool & ~tree.members
    return forest


def without_core(forest: list[Tree], n_people: int) -> np.ndarray:
    """Find the participants who are in no tree.

    Args:
        forest (list[Tree]): The trees.
        n_people (int): Number of participants.

    Returns:
        people (np.ndarray, bool, (P,)): Participants without a core.
    """
    people = np.ones(n_people, bool)
    for tree in forest:
        people &= ~tree.members
    return people


# ---------------------------------------------------------------------------
# 6. Description of the rows
# ---------------------------------------------------------------------------

def row_equation(row: Row, core: dict) -> dict:
    """Write out the complete equation of a row: the core, the changes of the rows above, its own changes.

    Args:
        row (Row): The row.
        core (dict): Core equation, {term index: sign}.

    Returns:
        equation (dict): {term index: sign}; sign 0: core term missing.
    """
    # later entries win: a change replaces the core's sign of the same term
    return {**core, **dict(row.inherited), **dict(row.changes)}


def mean_coefficient(coefficients: np.ndarray, signs: np.ndarray, people: np.ndarray, term: int, sign: int) -> float:
    """Average the coefficient of a term over the participants who have it with a given sign.

    Args:
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        people (np.ndarray, bool, (P,)): Participants to average over.
        term (int): Term index.
        sign (int): Sign of the term, 0 for a missing core term.

    Returns:
        mean (float): Mean coefficient; NaN for sign 0 or if nobody has the term.
    """
    # only people who have the term with this sign
    people = people & (signs[:, term] == sign)
    # sign 0 (dropped term) has no coefficient
    if sign == 0 or not people.any():
        return np.nan
    return coefficients[people, term].mean()


def path_terms(tree: Tree, row: Row | None = None) -> list[tuple[int, int]]:
    """List the signed terms of a row's full path: the core, the changes of the rows above and its own.

    Args:
        tree (Tree): The tree of the row.
        row (Row | None): The row; None: the core alone.

    Returns:
        terms (list[tuple[int, int]]): (term index, sign) of every term on the path.
    """
    if row is None:
        return list(tree.core.items())
    return list(tree.core.items()) + row.inherited + row.changes


def forest_groups(forest: list[Tree], signs: np.ndarray) -> dict:
    """Collect the carriers of every core and row, as compared in the beta effects.

    Core: its members. Row: the members of its core with the row's full path, wherever they sit in the tree.

    Args:
        forest (list[Tree]): The trees.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.

    Returns:
        groups (dict): {(core number, 'core' or row code): carriers, bool (P,)}.
    """
    groups = {}
    for tree in forest:
        groups[tree.number, 'core'] = tree.members
        for row in tree.rows:
            groups[tree.number, row.code] = tree.members & has_terms(signs, path_terms(tree, row))
    return groups


def forest_betas(forest: list[Tree], signs: np.ndarray, criteria: dict[str, np.ndarray],
                 min_count: int = 5) -> pd.DataFrame:
    """Estimate the beta effect of every criterion on being a carrier of a core or a row, against everyone else.

    Carriers: ``forest_groups``. Everyone else: all other participants of the study, in any tree or none. A row's beta
    thus holds the effect of its core and of its changes together. Benjamini-Hochberg correction over all cores and
    rows, separately for each criterion.

    Args:
        forest (list[Tree]): The trees.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        criteria (dict[str, np.ndarray], float, (P,) each): Values per participant; NaN: outside the comparison.
        min_count (int): Fewest participants on each side of the comparison for an estimate.

    Returns:
        betas (pd.DataFrame, one line per core or row and criterion): Columns core, row ('core', 'M1', ...),
            criterion, carriers (number of carriers), beta, p, q, significant, status; empty without criteria.
    """
    groups = forest_groups(forest, signs)
    tables = []
    for name, criterion in criteria.items():
        # one beta per core and row
        lines = []
        for (number, code), carriers in groups.items():
            effect = group_beta(carriers, criterion, min_count)
            lines.append(dict(core=number, row=code, criterion=name, carriers=int(carriers.sum()), **effect))
        table = pd.DataFrame(lines, columns=['core', 'row', 'criterion', 'carriers', 'beta', 'p', 'status'])
        # correct for the number of cores and rows, separately for each criterion
        tables.append(add_fdr(table))
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def format_changes(changes: Iterable[tuple[int, int]], terms: list[tuple[str, str]]) -> str:
    """Write signed terms as text: '+module: term | -module: term | absent module: term'.

    Args:
        changes (Iterable[tuple[int, int]]): (term index, sign) of every term.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.

    Returns:
        text (str): The terms, separated by ' | '.
    """
    symbols = {1: '+', -1: '-', 0: 'absent '}
    labels = []
    for term, sign in changes:
        module, name = terms[term]
        labels.append(f'{symbols[sign]}{module}: {name}')
    return ' | '.join(labels)


def tree_table(forest: list[Tree], terms: list[tuple[str, str]], chance: pd.DataFrame | None = None) -> pd.DataFrame:
    """Summarize the forest with one line per core and row.

    Args:
        forest (list[Tree]): The trees.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        chance (pd.DataFrame | None): Tests against chance (``chance_table``), joined on core and row; None: without them.

    Returns:
        table (pd.DataFrame, one line per core and row): Columns core, row ('core', 'M1', ...), depth (-1 for the
            core), new_terms, people, ends_here, and with `chance` also parts, carriers, chance, p, q, significant.
    """
    lines = []
    for tree in forest:
        # the core; here end its members who fit no row
        lines.append(dict(core=tree.number, row='core', depth=-1, new_terms=format_changes(tree.core.items(), terms),
                          people=int(tree.members.sum()), ends_here=int(tree.ends_at_core.sum())))
        for row in tree.rows:
            lines.append(dict(core=tree.number, row=row.code, depth=row.depth, new_terms=format_changes(row.changes, terms),
                              people=int(row.people.sum()), ends_here=int(row.ends_here.sum())))
    table = pd.DataFrame(lines)
    if chance is None:
        return table
    return table.merge(chance, on=['core', 'row'], how='left')


def participant_table(forest: list[Tree], n_people: int) -> pd.DataFrame:
    """List for every participant their core and the row they end in.

    Args:
        forest (list[Tree]): The trees.
        n_people (int): Number of participants.

    Returns:
        table (pd.DataFrame, P lines): Columns participant (model index), core (0: none), ends_in ('core', 'M1', ...;
            '' without a core).
    """
    core, ends_in = np.zeros(n_people, int), np.full(n_people, '', dtype=object)
    for tree in forest:
        core[tree.members] = tree.number
        # members in no row end at the core
        ends_in[tree.ends_at_core] = 'core'
        for row in tree.rows:
            # everyone else: the last row on their path
            ends_in[row.ends_here] = row.code
    return pd.DataFrame(dict(participant=np.arange(n_people), core=core, ends_in=ends_in))


# ---------------------------------------------------------------------------
# 7. Chance: carriers of a set against its parts shuffled independently
# ---------------------------------------------------------------------------

def split_test(part_a: np.ndarray, part_b: np.ndarray) -> dict:
    """Compare the carriers of two parts together with chance: each part shuffled over the participants on its own.

    The shuffle has an exact distribution (hypergeometric), so no random shuffles are needed.

    Args:
        part_a (np.ndarray, bool, (P,)): Participants who carry the first part.
        part_b (np.ndarray, bool, (P,)): Participants who carry the second part.

    Returns:
        test (dict): carriers (participants with both parts), chance (expected carriers), p (one-sided: at least this
            many carriers).
    """
    n_people, n_a, n_b = len(part_a), int(part_a.sum()), int(part_b.sum())
    carriers = int((part_a & part_b).sum())
    # P(X >= carriers) when the n_b carriers of B are drawn at random from everyone
    p = float(hypergeom.sf(carriers - 1, n_people, n_a, n_b))
    return dict(carriers=carriers, chance=n_a * n_b / n_people, p=p)


def independence_test(parts: np.ndarray, n_shuffles: int, rng: np.random.Generator, batch: int = 500) -> dict:
    """Compare the carriers of all parts together with chance: every part shuffled over the participants on its own.

    Two parts: exact (``split_test``). More parts: `n_shuffles` random shuffles; the real data count as one of them.

    Args:
        parts (np.ndarray, bool, (P, K)): Which participant carries which part; K >= 2.
        n_shuffles (int): Number of shuffles for K > 2.
        rng (np.random.Generator): Random numbers.
        batch (int): Shuffles computed at once (memory: batch x P x K booleans).

    Returns:
        test (dict): carriers (participants with all parts), chance (participants x product of the parts'
            frequencies), p (one-sided: share of shuffles with at least this many carriers).
    """
    if parts.shape[1] == 2:
        return split_test(parts[:, 0], parts[:, 1])
    carriers = int(parts.all(axis=1).sum())
    chance = len(parts) * float(np.prod(parts.mean(axis=0)))
    n_reached, n_done = 0, 0
    while n_done < n_shuffles:
        size = min(batch, n_shuffles - n_done)
        # (size, P, K): every column shuffled on its own in every copy
        shuffled = rng.permuted(np.broadcast_to(parts, (size,) + parts.shape), axis=1)
        # carriers of all parts in each shuffled copy
        n_reached += int((shuffled.all(axis=2).sum(axis=1) >= carriers).sum())
        n_done += size
    return dict(carriers=carriers, chance=chance, p=(1 + n_reached) / (1 + n_shuffles))


def term_columns(signs: np.ndarray, terms: Iterable[tuple[int, int]]) -> np.ndarray:
    """Make one column per signed term or change: who has it.

    Args:
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        terms (Iterable[tuple[int, int]]): (term index, sign); sign 0: the term is missing.

    Returns:
        columns (np.ndarray, bool, (P, K)): One column per entry of `terms`.
    """
    columns = []
    for term, sign in terms:
        columns.append(signs[:, term] == sign)
    return np.stack(columns, axis=1)


def chance_table(forest: list[Tree], signs: np.ndarray, n_shuffles: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Test every core and every row against chance.

    Core: its single terms shuffled independently among the participants it was chosen from (its pool): do they occur
    together more often than if each occurred with its own frequency? The core-1 terms a later core lacks are parts of
    their own (absent, a third state besides + and -): is lacking them tied to the rest of the core? Row: its parent (core and the changes of the rows
    above, as one block) and each of its own changes shuffled independently among all participants: are the changes
    tied to the parent, or to each other, more often than chance? The parent's own co-occurrence is kept, so a row does
    not inherit the significance of its core. q: Benjamini-Hochberg over all cores and rows. The p values are nominal:
    cores and rows were chosen on the same data.

    Args:
        forest (list[Tree]): The trees.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        n_shuffles (int): Shuffles for sets of more than two parts.
        seed (int): Seed of the random numbers.

    Returns:
        table (pd.DataFrame, one line per core and row): Columns core, row ('core', 'M1', ...), parts ('terms',
            'parent | change ...' or 'none'), carriers, chance, p, q, significant; chance, p and q NaN where nothing is
            tested (a core of one term).
    """
    rng = np.random.default_rng(seed)
    lines = []
    for tree in forest:
        core = list(tree.core.items())
        if len(core) >= 2:
            # the core's terms among the participants it was chosen from
            test = independence_test(term_columns(signs[tree.pool], core), n_shuffles, rng)
            lines.append(dict(core=tree.number, row='core', parts='terms', **test))
        else:
            lines.append(dict(core=tree.number, row='core', parts='none', carriers=int(tree.members.sum()),
                              chance=np.nan, p=np.nan))
        for row in tree.rows:
            # the parent as one block, then every own change on its own
            parts = [has_terms(signs, core + row.inherited)]
            for change in row.changes:
                parts.append(signs[:, change[0]] == change[1])
            test = independence_test(np.stack(parts, axis=1), n_shuffles, rng)
            lines.append(dict(core=tree.number, row=row.code, parts='parent' + ' | change' * len(row.changes), **test))
    return add_fdr(pd.DataFrame(lines, columns=['core', 'row', 'parts', 'carriers', 'chance', 'p']))


def drop_chance_cores(forest: list[Tree], chance: pd.DataFrame) -> tuple[list[Tree], pd.DataFrame]:
    """Drop the cores with nothing above chance, with their trees.

    A core stays if it is above chance itself (q < .05) or if at least one row of its tree is. Otherwise it is a group
    of participants who share some terms without any of them, or any change to them, occurring together more often than
    chance: its members then have no core. A core of a single term has no test of its own and stays only through its
    rows. The q values stay as corrected over all cores and rows.

    Args:
        forest (list[Tree]): The trees.
        chance (pd.DataFrame): Tests of all cores and rows (``chance_table``).

    Returns:
        forest (list[Tree]): The cores that stay, numbered 1, 2, ... again.
        chance (pd.DataFrame): The tests of these cores and their rows, with the new numbers.
    """
    kept = []
    for tree in forest:
        # the core's own test and those of all its rows
        if chance.loc[chance['core'] == tree.number, 'significant'].any():
            kept.append(tree)
    # number the kept cores 1, 2, ... again
    renumber = {}
    for number, tree in enumerate(kept, start=1):
        renumber[tree.number] = number
        tree.number = number
    chance = chance[chance['core'].isin(renumber)].reset_index(drop=True)
    return kept, chance.assign(core=chance['core'].map(renumber))
