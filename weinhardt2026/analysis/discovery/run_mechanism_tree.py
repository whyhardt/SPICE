"""Paper runner: mechanism forest (cores and their trees), beta effects and mechanism dynamics of every study
(spice.utils.analysis.mechanisms).

The equations are those of the study's final SPICE seeds (utils/models.seed_matrices). What is specific to a study is in
its analysis_<study>.py:
    CRITERIA            what the cores and rows are compared on; each entry: (name in the figure, kind, source)
                          'statistic'  a statistic of the posterior predictive checks, computed on the participants' data
                          'column'     the participant's mean of a data column
                          'group'      (column, group, reference): 1 for the group (or any of several), 0 for the
                                       reference, everyone else left out
    participant_data    adds derived columns to the study's data (optional)
    DYNAMICS_LEVELS     {module: the inputs at which its dynamics are drawn} (spice/utils/analysis/mechanism_dynamics.py)

Output: weinhardt2026/studies/<study>/results/mechanism_tree/ (foucault2026: .../<dataset>/), files as listed in
spice/utils/analysis/mechanisms.py.

Usage:
    python weinhardt2026/analysis/discovery/run_mechanism_tree.py                # every study
    python weinhardt2026/analysis/discovery/run_mechanism_tree.py dezfouli2019   # some studies
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

from spice.utils.analysis.betas import participant_values
from spice.utils.analysis.mechanism_tree import Tree
from spice.utils.analysis.mechanisms import analyse_mechanisms
from weinhardt2026.utils.models import final_checkpoints, seed_matrices
from weinhardt2026.utils.studies import (
    STUDIES, analysis_settings, data_path, load_dataset, results_path, run_studies,
)


def behavioural_statistics(study: str) -> dict[str, np.ndarray]:
    """Statistics of the posterior predictive checks per participant, computed on the real data (all blocks).

    Args:
        study (str): Name of the study.

    Returns:
        statistics (dict[str, np.ndarray], float, (P,) per statistic): The statistics that the study's CRITERIA use.
    """
    # all blocks (training and test), and the study's definition of its behavioural statistics
    dataset, checks = load_dataset(study), analysis_settings(study, 'PREDICTIVE_CHECKS')
    # per statistic and condition: (numerator, denominator) of every session
    counts = checks.counts(dataset, checks.bins(dataset))
    # last input column: participant index; max over trials skips the padding (NaN -> -1)
    participant = dataset.xs[:, :, 0, -1].nan_to_num(-1).max(dim=1).values.long().numpy()     # of every session

    def per_participant(name: str) -> np.ndarray:
        """Sum over the statistic's conditions ('move[0]', ...), then numerator / denominator per participant.

        Args:
            name (str): Name of the statistic.

        Returns:
            values (np.ndarray, float, (P,)): Value of every participant; NaN without trials.
        """
        # add up everything, so that every trial counts the same
        numerator, denominator = 0, 0
        for key, (session_numerator, session_denominator) in counts.items():
            # a statistic can be split by condition ('move[0]', 'move[1]', ...): all its parts count
            if key == name or key.startswith(name + '['):
                # sum over the sessions of every participant
                numerator = numerator + np.bincount(participant, session_numerator)
                denominator = denominator + np.bincount(participant, session_denominator)
        # NaN where a participant has no trial that counts for the statistic
        return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 0)

    # only the statistics this study is compared on
    return {name: per_participant(name) for _, kind, name in analysis_settings(study, 'CRITERIA') if kind == 'statistic'}


def load_criteria(study: str) -> dict[str, np.ndarray]:
    """Criteria of the beta analysis of a study.

    Args:
        study (str): Name of the study.

    Returns:
        criteria (dict[str, np.ndarray], float, (P,) per criterion): {name in the figure: values}, participants in the
            order of the model.
    """
    # the trial table with derived columns, and the statistics from above
    data, statistics = pd.read_csv(data_path(study), low_memory=False), behavioural_statistics(study)
    derive_columns = analysis_settings(study, 'participant_data', default=None)
    if derive_columns is not None:
        data = derive_columns(data)
    # the column that identifies participants in this study
    participant_col = STUDIES[study].data_kwargs.get('df_participant_id', 'participant')

    def values(kind: str, source: str | tuple) -> np.ndarray:
        """Values of one criterion.

        Args:
            kind (str): 'statistic' (behavioural statistic), 'column' (column of the data) or 'group' (group against a
                reference group).
            source (str | tuple): Name of the statistic or column, or (column, group, reference group).

        Returns:
            values (np.ndarray, float, (P,)): Values; for groups 1 (group), 0 (reference) or NaN (others).
        """
        # already one value per participant
        if kind == 'statistic':
            return statistics[source]
        # participant mean of a data column, in order of first appearance (= model order)
        if kind == 'column':
            return participant_values(data, source, participant_col).astype(float)
        # kind 'group': compare one label with a reference label
        column, group, reference = source
        # a label is constant within a participant: take the first
        labels = participant_values(data, column, participant_col, 'first')
        # 1 = group, 0 = reference, NaN = other labels, left out of this comparison
        in_group = np.isin(labels, group)
        return np.where(in_group, 1., np.where(labels == reference, 0., np.nan))

    return {name: values(kind, source) for name, kind, source in analysis_settings(study, 'CRITERIA')}


def run_study(study: str, output_dir: str | None = None) -> tuple[list[Tree], pd.DataFrame]:
    """Mechanism analysis of one study (``analyse_mechanisms``).

    Args:
        study (str): Name of the study.
        output_dir (str | None): Folder of the results. None: results/mechanism_tree/ of the study.

    Returns:
        forest (list[Tree]): One mechanism tree per core.
        betas (pd.DataFrame): Beta effects of the cores and rows on the criteria.
    """
    return analyse_mechanisms(list(seed_matrices(study).values()), output_dir or results_path(study, 'mechanism_tree'),
                              criteria=load_criteria(study), checkpoints=final_checkpoints(study, 'spice'),
                              levels=analysis_settings(study, 'DYNAMICS_LEVELS', default=None), title=study, clean=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='*', help='study names (default: all)')
    # a study that fails (e.g. seeds with NaN coefficients) is reported; the others still run
    run_studies(run_study, parser.parse_args().studies)
