"""bruckner2025 (helicopter task): from the raw files to the data the models see.

    python weinhardt2026/studies/bruckner2025/data_bruckner2025.py      # data_raw/sub_*/behav/*.tsv -> data/bruckner2025.csv

Columns of the CSV:
    participant  – subject ID (from subj_num)
    experiment   – condition label (main_noPush, main_push)
    block        – sequential block number per participant (derived from new_block)
    trial        – 0-based trial index within block
    b_t          – participant prediction (bucket position)
    x_t          – outcome (helicopter drop position)
    mu_t         – true mean of outcome distribution
    c_t          – change point indicator (0/1)
    r_t          – reward value (coin type: 1 = gold/high, 0.25 = stone/low)
    catch        – bag caught flag (1 if |b_t - x_t| <= sigma/2, else 0)
    sigma        – outcome noise (std)
    v_t          – helicopter visibility (0 = hidden, 1 = visible / catch trial)
    z_t          – initial bucket position at trial start
    age_group    – age group code (1 = children, 3 = younger adults, 4 = older adults)
"""

import os

import pandas as pd
import torch

from spice import SpiceDataset

STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR, DATA_DIR = (os.path.join(STUDY_DIR, name) for name in ('data_raw', 'data'))

POSITION_SCALE = 300.       # pixels: screen positions (bucket, outcome, helicopter) are divided by it, to [0, 1]
# the benchmark reads the first seven by position (columns of xs, benchmarking_bruckner2025.py)
ADDITIONAL_INPUTS = ('z_next', 'catch', 'v_t', 'sigma', 'r_t', 'mu_t', 'c_t', 'v_next', 'mu_next', 'push_condition')


# -------------------------------------------------------------------------------------------
# RAW FILES -> CSV
# -------------------------------------------------------------------------------------------

def process_data() -> pd.DataFrame:
    """Join the raw files of all participants and derive the block, the trial and whether the bag was caught. A
    participant without a file is reported and left out.

    Returns:
        df (pd.DataFrame, one row per trial): Columns of data/bruckner2025.csv.
    """

    frames = []
    for entry in sorted(os.listdir(RAW_DIR)):
        sub_dir = os.path.join(RAW_DIR, entry)
        if not os.path.isdir(sub_dir) or not entry.startswith('sub_'):
            continue

        # Raw data layout: sub_<num>/behav/sub-<num>_task-helicopter_behav.tsv
        num = entry.split('_', 1)[1]
        tsv_file = os.path.join(sub_dir, 'behav', f'sub-{num}_task-helicopter_behav.tsv')
        if not os.path.isfile(tsv_file):
            print(f'Warning: missing TSV for {entry}, skipping.')
            continue

        df = pd.read_csv(tsv_file, sep='\t')
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)

    # derive block number per participant from cumulative sum of new_block
    df_all['block'] = df_all.groupby('subj_num')['new_block'].cumsum().astype(int)

    # derive 0-based trial index within each block
    df_all['trial'] = df_all.groupby(['subj_num', 'block']).cumcount()

    # derive catch flag: bag caught if |b_t - x_t| <= bucket_half_width (= sigma/2)
    df_all['catch'] = (abs(df_all['b_t'] - df_all['x_t']) <= df_all['sigma'] / 2).astype(int)

    # rename for csv_to_dataset compatibility
    df_all = df_all.rename(columns={'subj_num': 'participant', 'cond': 'experiment'})

    # reorder: identifiers first, then task variables
    col_order = [
        'participant', 'experiment', 'block', 'trial',
        'b_t', 'x_t', 'mu_t', 'c_t', 'r_t', 'catch',
        'sigma', 'v_t', 'z_t', 'age_group',
    ]
    df_all = df_all[col_order]

    return df_all


def main():
    """Write data/bruckner2025.csv from the raw files."""
    df = process_data()
    path = os.path.join(DATA_DIR, 'bruckner2025.csv')
    df.to_csv(path, index=False)
    print(f'Saved {len(df)} rows ({df["participant"].nunique()} participants) → {path}')

# -------------------------------------------------------------------------------------------
# LOADING (weinhardt2026/utils/studies.load_dataset)
# -------------------------------------------------------------------------------------------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 'z_next', 'v_next', 'mu_next' and 'push_condition', normalize screen positions and mask unobserved
    helicopter positions.

    Args:
        df (pd.DataFrame, one row per trial): Columns of the CSV; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    # next trial's initial bucket position (within each block)
    df['z_next'] = df.groupby(['participant', 'experiment', 'block'])['z_t'].shift(-1)

    # normalize positions to [0, 1]
    for col in ['b_t', 'x_t', 'mu_t', 'z_next', 'sigma']:
        df[col] = df[col] / POSITION_SCALE

    # participants can only observe the helicopter position when v_t = 1
    df.loc[df['v_t'] != 1, 'mu_t'] = float('nan')

    # the upcoming trial's visibility and helicopter (seen before b_{t+1} is placed); mu_next NaN unless visible
    blocks = df.groupby(['participant', 'experiment', 'block'])
    df['v_next'] = blocks['v_t'].shift(-1)
    df['mu_next'] = blocks['mu_t'].shift(-1)

    # shifting-bucket (push) condition
    df['push_condition'] = (df['experiment'] == 'main_push').astype(float)

    return df


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the current bucket position into ys, which the update likelihood needs.

    Args:
        dataset (SpiceDataset, xs: (B, T, 1, F), ys: (B, T, 1, 1)): Data from ``csv_to_dataset``.

    Returns:
        dataset (SpiceDataset, ys: (B, T, 1, 2)): The data with ys = [b_{t+1}, b_t].
    """
    ys = torch.cat([dataset.ys, dataset.xs[..., :1]], dim=-1)
    return SpiceDataset(dataset.xs, ys, n_reward_features=dataset.n_reward_features, continuous_action=True)


if __name__ == '__main__':
    main()
