"""bustamante2023: from the authors' post-exclusion choice data (Experiment 1) to the data the models see.

Input:  data/bustamante2023_unprocessed.csv
        (= choiceData_experiment_1.csv of the authors' OSF repository; 537 participants after their
        exclusions in effort_foraging_task_exclusions_experiment_1.Rmd, from 711 pre-exclusion)
Output: data/bustamante2023.csv (default; see --output)

Steps (all participants and all trials are kept; rows and columns keep their original order):
  - decision: 'stay' -> 0 (harvest), 'exit' -> 1; missed trials stay NaN
  - harvest_duration: one harvest period in seconds = (choice_duration + harvest_duration) / 1000
  - travel_duration: milliseconds -> seconds
  - appended per-participant columns:
      decision_duration  copy of decision (as in the earlier 250-participant file)
      mean_rt            mean response time over all trials (ms)
      mean_reward        reward summed per round, averaged over rounds

The earlier data/bustamante2023.csv was the first 164,220 rows of the input processed this way:
the first 249 participants in full plus the first 419 of 735 trials of the 250th.

Usage:
    python weinhardt2026/studies/bustamante2023/data_bustamante2023.py [--output PATH]
"""

import argparse
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / 'data'
PATH_INPUT = DATA_DIR / 'bustamante2023_unprocessed.csv'
PATH_OUTPUT = DATA_DIR / 'bustamante2023.csv'

DECISION_CODES = {'stay': 0., 'exit': 1.}
MS_PER_SECOND = 1000.

ADDITIONAL_INPUTS = ('harvest_duration', 'travel_duration', 'is_msit', 'is_high')


# -------------------------------------------------------------------------------------------
# PREPARATION (python data_bustamante2023.py)
# -------------------------------------------------------------------------------------------


def recode_decision(df: pd.DataFrame) -> pd.DataFrame:
    """Code the decisions as actions (DECISION_CODES); missing decisions stay NaN.

    Args:
        df (pd.DataFrame, one row per trial): Data with 'decision'; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The recoded data.

    Raises:
        ValueError: If the data contain another decision.
    """
    unknown = set(df['decision'].dropna()) - set(DECISION_CODES)
    if unknown:
        raise ValueError(f'unknown decision values: {unknown}')
    df['decision'] = df['decision'].map(DECISION_CODES)
    return df


def convert_durations(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the durations to seconds and add the time of the choice to the harvest.

    Args:
        df (pd.DataFrame, one row per trial): Data with the durations in ms; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The converted data.
    """
    df['harvest_duration'] = (df['choice_duration'] + df['harvest_duration']) / MS_PER_SECOND
    df['travel_duration'] = df['travel_duration'] / MS_PER_SECOND
    return df


def add_participant_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Add decision_duration (the recoded decision) and, per participant, the mean RT and the mean reward per round.

    Args:
        df (pd.DataFrame, one row per trial): Recoded data; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    df['decision_duration'] = df['decision']
    df['mean_rt'] = df.groupby('subject_id')['rt'].transform('mean')
    reward_per_round = df.groupby(['subject_id', 'round'])['reward'].sum()
    df['mean_reward'] = df['subject_id'].map(reward_per_round.groupby('subject_id').mean())
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Recode the decisions, convert the durations and add the summaries.

    Args:
        df (pd.DataFrame, one row per trial): Raw data; not changed.

    Returns:
        df (pd.DataFrame, one row per trial): The preprocessed data.
    """
    df = recode_decision(df.copy())
    df = convert_durations(df)
    return add_participant_summaries(df)


def main():
    """Preprocess the raw file and write the CSV of the study (paths from the command line)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=PATH_INPUT)
    parser.add_argument('--output', type=Path, default=PATH_OUTPUT)
    args = parser.parse_args()

    df = preprocess(pd.read_csv(args.input, low_memory=False))
    df.to_csv(args.output, index=False)
    print(f"{df['subject_id'].nunique()} participants, {len(df)} trials -> {args.output}")

# -------------------------------------------------------------------------------------------
# LOADING (weinhardt2026/utils/studies.load_dataset)
# -------------------------------------------------------------------------------------------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add the block's effort condition as binary inputs (participants knew it from the background colour): is_msit =
    cognitive travel task (MSIT) vs. physical (button pressing), is_high = high vs. low effort level.

    Args:
        df (pd.DataFrame, one row per trial): Columns of the CSV; changed in place.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    df['is_msit'] = (df['travelTask'] == 'MSIT').astype(float)
    df['is_high'] = (df['effort_level'] == 'high').astype(float)
    return df


if __name__ == '__main__':
    main()
