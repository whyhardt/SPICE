"""braun2018: data, held-out blocks and models (weinhardt2026/utils/study.py)."""

from weinhardt2026.utils.study import Study

STUDIES = {
    'braun2018': Study(
        label='Task Switching\n(Braun 2018)',
        domain='Switching behavior',
        # the inputs are the state shown before the next choice
        data_kwargs=dict(df_participant_id='subject', df_choice='transcode', df_feedback=None, df_block='block',
                         additional_inputs=['difference', 'current', 'other'],
                         timeshift_additional_inputs=[-1, -1, -1]),
        test_blocks=(3, 6, 9),
        benchmark='ExpectedValueControl',
        gru_kwargs=dict(n_actions=2, additional_inputs=4, n_reward_features=0),
        trim_long_blocks=True,
    ),
}
