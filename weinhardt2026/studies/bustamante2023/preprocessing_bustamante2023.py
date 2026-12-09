"""Build the bustamante2023 fitting data from the authors' post-exclusion choice data (Experiment 1).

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
    python weinhardt2026/studies/bustamante2023/preprocessing_bustamante2023.py [--output PATH]
"""

import argparse
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / 'data'
PATH_INPUT = DATA_DIR / 'bustamante2023_unprocessed.csv'
PATH_OUTPUT = DATA_DIR / 'bustamante2023.csv'

DECISION_CODES = {'stay': 0., 'exit': 1.}
MS_PER_SECOND = 1000.


def recode_decision(df: pd.DataFrame) -> pd.DataFrame:
    unknown = set(df['decision'].dropna()) - set(DECISION_CODES)
    if unknown:
        raise ValueError(f'unknown decision values: {unknown}')
    df['decision'] = df['decision'].map(DECISION_CODES)
    return df


def convert_durations(df: pd.DataFrame) -> pd.DataFrame:
    df['harvest_duration'] = (df['choice_duration'] + df['harvest_duration']) / MS_PER_SECOND
    df['travel_duration'] = df['travel_duration'] / MS_PER_SECOND
    return df


def add_participant_summaries(df: pd.DataFrame) -> pd.DataFrame:
    df['decision_duration'] = df['decision']
    df['mean_rt'] = df.groupby('subject_id')['rt'].transform('mean')
    reward_per_round = df.groupby(['subject_id', 'round'])['reward'].sum()
    df['mean_reward'] = df['subject_id'].map(reward_per_round.groupby('subject_id').mean())
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = recode_decision(df.copy())
    df = convert_durations(df)
    return add_participant_summaries(df)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=PATH_INPUT)
    parser.add_argument('--output', type=Path, default=PATH_OUTPUT)
    args = parser.parse_args()

    df = preprocess(pd.read_csv(args.input, low_memory=False))
    df.to_csv(args.output, index=False)
    print(f"{df['subject_id'].nunique()} participants, {len(df)} trials -> {args.output}")


if __name__ == '__main__':
    main()
