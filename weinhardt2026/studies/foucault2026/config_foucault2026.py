"""foucault2026: data, held-out blocks, loss and models (weinhardt2026/utils/study.py)."""

from weinhardt2026.studies.foucault2026.data_foucault2026 import (
    ADDITIONAL_INPUTS, N_ACTIONS, prepare_dataframe, prepare_dataset,
)
from weinhardt2026.utils.circular_response import location_log_likelihood, location_mixture_nll
from weinhardt2026.utils.study import Study


def _environment(learner: str, label: str) -> Study:
    """Config of one of the two environments; its benchmark is the environment's own normative learner.

    Args:
        learner (str): 'change_point' or 'random_walk'.
        label (str): Name of the environment in figures.

    Returns:
        study (Study): The config.
    """
    return Study(
        label=f'Circular Predictive Inference,\n{label} (Foucault 2026)',
        domain='Predictive inference',
        data_kwargs=dict(df_participant_id='participant', df_experiment_id='experiment', df_block='block',
                         df_choice=['paddle_sin', 'paddle_cos'], df_feedback=['beam_sin', 'beam_cos'],
                         additional_inputs=list(ADDITIONAL_INPUTS),
                         continuous_action=True),
        prepare_dataframe=prepare_dataframe, prepare_dataset=prepare_dataset, normalize_rewards=False,
        test_blocks=(3, 6, 9, 12),      # of 15
        loss_fn=location_mixture_nll, log_likelihood=location_log_likelihood,
        benchmark='BayesianObserverModel', benchmark_kwargs=dict(learner=learner),
        gru='CaughtResponseGRU',
        # ys holds the next and the current paddle and the next width, so its width is not n_actions
        spice_kwargs=dict(n_actions=N_ACTIONS, n_items=1, n_experiments=1),
    )


STUDIES = {
    'foucault2026_changepoint': _environment('change_point', 'change point'),
    'foucault2026_randomwalk': _environment('random_walk', 'random walk'),
}
