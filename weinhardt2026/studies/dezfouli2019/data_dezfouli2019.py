"""dezfouli2019: adds the reward probabilities of every block to the published data.

    python weinhardt2026/studies/dezfouli2019/data_dezfouli2019.py

The published data (data/dezfouli2019_original.csv) do not say which reward probabilities a block had; the authors' raw
data do (data_raw/choices_diagno.csv, column `condition`; source: weinhardt2026/docs/studies.md). The participants of the
two files are matched by their complete trial sequences, which are unique for all 101.
"""

from pathlib import Path

import numpy as np
import pandas as pd

STUDY_DIR = Path(__file__).resolve().parent
CONDITION_LEVELS = {1: 0.25, 2: 0.25, 3: 0.125, 4: 0.125, 5: 0.08, 6: 0.08}     # condition -> better arm's P(reward)
REWARD_WORSE = 0.05                                                             # the other arm's
REWARD_COLUMNS = ('p_reward_0', 'p_reward_1')                                   # P(reward) of each arm, in data/dezfouli2019.csv


def trial_sequences(trials: pd.DataFrame, participant: str, columns: list[str]) -> dict:
    """Index the participants by their trials, to find the same participant in another file.

    Args:
        trials (pd.DataFrame, one row per trial): Data.
        participant (str): Column with the participant.
        columns (list[str]): Columns that make up a trial; converted to int.

    Returns:
        sequences (dict, {trials: participant}): Participant of every sequence of trials.
    """
    return {tuple(map(tuple, group[columns].astype(int).values)): name
            for name, group in trials.groupby(participant, sort=False)}


def add_reward_probabilities(published: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Add the reward probabilities of the arms. The participants of the published data are found in the raw data by
    their trials; a participant without a counterpart raises a KeyError.

    Args:
        published (pd.DataFrame, one row per trial): Published data; not changed.
        raw (pd.DataFrame, one row per trial): Raw data with the condition of every block.

    Returns:
        df (pd.DataFrame, one row per trial of `published`): The published data with the columns condition, p_reward_0
            and p_reward_1.
    """
    raw = raw.assign(action=raw['key'] == 'R2', best=raw['choice'] == 'R1')     # R1 (right) = action 0; choice R1 = better arm
    trials = published.dropna(subset=['choice'])
    raw_ids = trial_sequences(raw, 'ID', ['trial', 'action', 'reward', 'best'])
    sequences = trial_sequences(trials, 'participant', ['block', 'choice', 'reward', 'best_action'])
    raw_id = {participant: raw_ids[sequence] for sequence, participant in sequences.items()}

    blocks = trials.groupby(['participant', 'block'], sort=False)[['best_action', 'choice']].first().reset_index()
    conditions = raw.groupby(['ID', 'trial'])['condition'].first()
    blocks['condition'] = [conditions[raw_id[participant], block] for participant, block in zip(blocks['participant'], blocks['block'])]
    better_arm = np.where(blocks['best_action'], blocks['choice'], 1 - blocks['choice']).astype(int)
    for arm, column in enumerate(REWARD_COLUMNS):
        blocks[column] = np.where(better_arm == arm, blocks['condition'].map(CONDITION_LEVELS), REWARD_WORSE)
    return published.merge(blocks[['participant', 'block', 'condition', *REWARD_COLUMNS]], on=['participant', 'block'], how='left')


if __name__ == '__main__':
    add_reward_probabilities(
        pd.read_csv(STUDY_DIR / 'data' / 'dezfouli2019_original.csv'),
        pd.read_csv(STUDY_DIR / 'data_raw' / 'choices_diagno.csv'),
    ).to_csv(STUDY_DIR / 'data' / 'dezfouli2019.csv', index=False)
