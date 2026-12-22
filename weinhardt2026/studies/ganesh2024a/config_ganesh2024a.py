"""ganesh2024a: data, held-out blocks, loss and models (weinhardt2026/utils/study.py)."""

from weinhardt2026.studies.ganesh2024a.data_ganesh2024a import prepare_dataset
from weinhardt2026.utils.study import Study

STUDIES = {
    'ganesh2024a': Study(
        label='Perceptual Bandit\n(Ganesh 2024)',
        domain='Reinforcement learning',
        # contrast_difference_next is derived by prepare_dataset
        data_kwargs=dict(df_participant_id='subjID', df_choice='choice', df_feedback='reward', df_block='blocks',
                         additional_inputs=['contrast_difference']),
        prepare_dataset=prepare_dataset,
        test_blocks=(3, 6, 9),
        benchmark='BayesianModel',
        gru_kwargs=dict(n_actions=2, additional_inputs=2),
    ),
}
