"""kolff2025: from the element-level data to the data the models see.

    python weinhardt2026/studies/kolff2025/data_kolff2025.py

data/kolff2025_categories.csv    the elements recoded into the agreed behavioural categories; all steps and the
                                 reasoning behind them are documented in data_raw/PREPROCESSING.md
data/kolff2025.csv               the modelling dataset: both perspectives of every interaction
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset


STUDY_DIR = Path(__file__).resolve().parent
RAW_DIR, DATA_DIR = STUDY_DIR / 'data_raw', STUDY_DIR / 'data'
PATH_ELEMENTS = RAW_DIR / 'Original_data_with_dominance_rank - with dominance rank_ turntaking_df.csv'
CATEGORIES = ('Grooming_Solicitation', 'Self_Reposition', 'Directed_Scratch', 'Reposition_Body', 'Grooming_Process', 'Groom')

N_ACTIONS = 2       # [not groom, groom]


def indicator_columns(ape: str) -> list[str]:
    """Names of the indicator columns of one ape's acts.

    Args:
        ape (str): 'partner' or 'self'.

    Returns:
        columns (list[str], one entry per category): '<ape>_<category>'.
    """
    columns = []
    for category in CATEGORIES:
        columns.append(f'{ape}_{category.lower()}')
    return columns


# the partner's and the participant's own act at every event, one indicator per category, then the target mask
ADDITIONAL_INPUTS = (
    *indicator_columns('partner'), *indicator_columns('self'),
    'self_acts_next',       # which events are scored; never a model input (future information)
)
COL_TARGET_MASK = N_ACTIONS + ADDITIONAL_INPUTS.index('self_acts_next')     # column of xs


# -------------------------------------------------------------------------------------------
# RAW FILE -> CSV
# -------------------------------------------------------------------------------------------

CATEGORY_OF_ELEMENT = {
    'groom': 'Groom',
    'reposition': 'Self_Reposition',
    'touch': 'Reposition_Body',
    'grab-pull limb': 'Reposition_Body',
    'push': 'Reposition_Body',
    'touch hold': 'Reposition_Body',
    'maintain contact': 'Grooming_Process',
    'directed scratch': 'Directed_Scratch',
    'hold': 'Grooming_Solicitation',
    'kiss': 'Grooming_Solicitation',
}
SOLICITATION_PREFIXES = ('present', 'raise', 'extend')

EXCLUDED_ELEMENTS = {
    'approach', 'follow', 'mount',   # socially directed actions, not negotiation
    'leave', 'move away',            # exits from the interaction, not negotiation
    'handclasp',                     # span around mutual grooming that is already coded per ape
    'peer', 'leaf groom',            # function unclear
    'display', 'drumming',           # not covered by the categorisation
}


def element_to_category(element: Any) -> str:
    """Category of an element of behaviour.

    Args:
        element (Any): Name of the element; NaN: no act.

    Returns:
        category (str | float | None): The category; NaN for no act; None for an excluded element.

    Raises:
        ValueError: If the element is unknown.
    """
    if pd.isna(element):
        return np.nan
    if element in CATEGORY_OF_ELEMENT:
        return CATEGORY_OF_ELEMENT[element]
    if element.startswith(SOLICITATION_PREFIXES):
        return 'Grooming_Solicitation'
    if element in EXCLUDED_ELEMENTS:
        return None
    raise ValueError(f'element {element!r} has no category -- extend the mapping')


def recode(df: pd.DataFrame) -> pd.DataFrame:
    """Map elements to categories and delete every row that contains an excluded element.

    Args:
        df (pd.DataFrame, one row per event): Elements 'SigAct_ID1' and 'SigAct_ID2'; not changed.

    Returns:
        df (pd.DataFrame, one row per kept event): The data with 'Category_ID1' and 'Category_ID2'.
    """
    df = df.copy()
    df['Category_ID1'] = df['SigAct_ID1'].map(element_to_category)
    df['Category_ID2'] = df['SigAct_ID2'].map(element_to_category)

    # `None` marks an excluded element; NaN marks "no act" and is kept
    excluded = df['SigAct_ID1'].notna() & df['Category_ID1'].isna()
    excluded |= df['SigAct_ID2'].notna() & df['Category_ID2'].isna()

    return df[~excluded]


def both_perspectives(df: pd.DataFrame) -> pd.DataFrame:
    """Every interaction twice: from the approached ape's (ID2's) and the approacher's (ID1's) point of view.

    ID1 and ID2 are taken from the interaction's first row; in two interactions some rows list the apes the other way
    round, so acts are assigned by ape name. Columns are self_<category> (the participant's own act) and
    partner_<category> (the other ape's act), one indicator per category. The target at event t is whether the
    participant grooms at event t+1 (`choice`, shifted by csv_to_dataset), defined only if it acts at t+1
    (`self_acts_next`). Both perspectives of an interaction share its interaction_id, so a block split keeps them on the
    same side.

    Context columns (not model inputs, kept for analyses): `is_approacher` (1 = the participant is ID1), ranks
    normalized within community (hierarchies of depth 27 and 15), their difference centred within the participant and
    scaled to [-1, 1], and the own rank scaled to [-1, 1].

    Args:
        df (pd.DataFrame, one row per event): Data of ``recode``.

    Returns:
        df (pd.DataFrame, two rows per event): Columns of data/kolff2025.csv.
    """
    ranks_long = pd.concat([
        df[['community_id', 'rank_ID1']].rename(columns={'rank_ID1': 'rank'}),
        df[['community_id', 'rank_ID2']].rename(columns={'rank_ID2': 'rank'}),
    ])
    max_rank = ranks_long.groupby('community_id')['rank'].max().to_dict()

    records = []
    for interaction_id, bout in df.groupby('interaction_id', sort=False):
        id1, id2 = bout['ID1'].iloc[0], bout['ID2'].iloc[0]
        for focal, other in ((id2, id1), (id1, id2)):
            for event, row in enumerate(bout.itertuples()):
                act_self = row.Category_ID1 if row.ID1 == focal else row.Category_ID2
                act_partner = row.Category_ID1 if row.ID1 == other else row.Category_ID2
                rank_self = row.rank_ID1 if row.ID1 == focal else row.rank_ID2
                rank_partner = row.rank_ID1 if row.ID1 == other else row.rank_ID2
                scale = max_rank[row.community_id]
                records.append({
                    'participant': focal,
                    'partner': other,
                    'interaction_id': interaction_id,
                    'event': event,
                    'is_approacher': float(focal == id1),
                    **{f'partner_{category.lower()}': float(act_partner == category) for category in CATEGORIES},
                    **{f'self_{category.lower()}': float(act_self == category) for category in CATEGORIES},
                    'self_acts': float(isinstance(act_self, str)),
                    'rank_own': rank_self / scale,
                    'rank_partner': rank_partner / scale,
                    'community_id': row.community_id,
                })

    out = pd.DataFrame.from_records(records)
    out['rank_diff'] = out['rank_own'] - out['rank_partner']
    out['rank_diff_centered'] = out['rank_diff'] - out.groupby('participant')['rank_diff'].transform('mean')
    out['rank_diff_centered'] = out['rank_diff_centered'] / out['rank_diff_centered'].abs().max()
    out['rank_own_scaled'] = 2 * out['rank_own'] - 1
    # readout: the participant grooms (1) or not (0); csv_to_dataset shifts it by one event
    out['choice'] = out['self_groom']
    out['self_acts_next'] = out.groupby(['participant', 'interaction_id'])['self_acts'].shift(-1).fillna(0.)
    return out


def main():
    """Write data/kolff2025_categories.csv and data/kolff2025.csv from the raw elements."""
    elements = pd.read_csv(PATH_ELEMENTS).rename(columns={
        'Dominance rank_ID1': 'rank_ID1',
        'Dominance rank_ID2': 'rank_ID2',
    })
    # row order within an interaction is event order and is preserved as is
    categories = recode(elements)[[
        'interaction_id', 'community_id', 'ID1', 'ID2', 'rank_ID1', 'rank_ID2',
        'SigAct_ID1', 'SigAct_ID2', 'Category_ID1', 'Category_ID2',
    ]]
    categories.to_csv(DATA_DIR / 'kolff2025_categories.csv', index=False)
    both_perspectives(categories).to_csv(DATA_DIR / 'kolff2025.csv', index=False)
    print(f'{len(categories)} events, {categories["interaction_id"].nunique()} interactions')

# -------------------------------------------------------------------------------------------
# LOADING (weinhardt2026/utils/studies.py)
# -------------------------------------------------------------------------------------------

def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the target mask into ys. The choice column is 0/1 on every event, so events where only the partner acts stay
    valid input steps; which of them are scored is decided by the mask alone.

    Args:
        dataset (SpiceDataset, xs: (B, T, 1, F), ys: (B, T, 1, 2)): Data from ``csv_to_dataset``.

    Returns:
        dataset (SpiceDataset, ys: (B, T, 1, 3)): The data with ys = [not groom, groom, participant acts next].
    """
    mask = dataset.xs[..., COL_TARGET_MASK:COL_TARGET_MASK + 1].clone()
    return SpiceDataset(dataset.xs, torch.cat((dataset.ys, mask), dim=-1), n_reward_features=0)


def target_mask(ys: torch.Tensor) -> torch.Tensor:
    """Find the events with a target.

    Args:
        ys (torch.Tensor, float, (..., 3)): Targets of ``prepare_dataset``.

    Returns:
        mask (torch.Tensor, bool, (...)): The participant acts at the next event.
    """
    return (ys[..., N_ACTIONS] == 1) & ~torch.isnan(ys[..., 0])


def scored_targets(ys: torch.Tensor) -> torch.Tensor:
    """Targets for the scoring of every model (utils/scoring.py).

    Args:
        ys (torch.Tensor, float, (..., 3)): Targets of ``prepare_dataset``.

    Returns:
        targets (torch.Tensor, float, (..., 2)): [not groom, groom]; NaN where the participant does not act next.
    """
    return torch.where(target_mask(ys)[..., None], ys[..., :N_ACTIONS], float('nan'))

# -------------------------------------------------------------------------------------------
# HELD-OUT DYADS
# -------------------------------------------------------------------------------------------

def dyad_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[list[int]]:
    """Split the dyads into folds of whole dyads, balanced by number of targets. Dyads are visited in random order and
    each goes to the fold with the fewest targets so far. Testing on a fold asks whether the mechanism carries over to
    pairings the model was never fit on.

    Args:
        df (pd.DataFrame, one row per event and perspective): Data of ``both_perspectives``.
        n_folds (int): Number of folds.
        seed (int): Seed of the random order.

    Returns:
        folds (list[list[int]], n_folds lists): Interaction ids of every fold, sorted.
    """
    bouts = df.groupby('interaction_id').agg(a=('participant', 'first'), b=('partner', 'first'), n_targets=('self_acts_next', 'sum'))
    bouts['dyad'] = [tuple(sorted(pair)) for pair in zip(bouts['a'], bouts['b'])]
    targets_per_dyad = bouts.groupby('dyad')['n_targets'].sum()

    rng = np.random.default_rng(seed)
    fold_of_dyad, load = {}, np.zeros(n_folds)
    for dyad in targets_per_dyad.index[rng.permutation(len(targets_per_dyad))]:
        fold = int(np.argmin(load))
        fold_of_dyad[dyad] = fold
        load[fold] += targets_per_dyad[dyad]

    # interactions go to the fold of their dyad
    interactions_per_fold = []
    for _ in range(n_folds):
        interactions_per_fold.append([])
    for interaction, dyad in bouts['dyad'].items():
        interactions_per_fold[fold_of_dyad[dyad]].append(int(interaction))
    for interactions in interactions_per_fold:
        interactions.sort()
    return interactions_per_fold


def held_out_dyads(df: pd.DataFrame) -> list[int]:
    """The interactions held out in the paper: the first of five folds of dyads.

    Args:
        df (pd.DataFrame, one row per event and perspective): Data of ``both_perspectives``.

    Returns:
        interactions (list[int]): Interaction ids.
    """
    return dyad_folds(df)[0]


if __name__ == '__main__':
    main()
