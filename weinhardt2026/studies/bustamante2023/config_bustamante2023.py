"""bustamante2023: data, held-out blocks, loss and models (weinhardt2026/utils/study.py)."""

from weinhardt2026.studies.bustamante2023.data_bustamante2023 import ADDITIONAL_INPUTS, prepare_dataframe
from weinhardt2026.utils.study import Study

STUDIES = {
    'bustamante2023': Study(
        label='Patch Foraging\n(Bustamante 2023)',
        domain='Switching behavior',
        data_kwargs=dict(df_participant_id='subject_id', df_choice='decision', df_feedback='reward',
                         df_block='overall_round', additional_inputs=list(ADDITIONAL_INPUTS)),
        prepare_dataframe=prepare_dataframe,
        test_blocks=(3, 6),
        benchmark='EffortCostMVTModel', benchmark_reads_data=True,
        # the durations are constant: scaled to [0, 1]
        gru_kwargs=dict(n_actions=2, additional_inputs=4, additional_inputs_scale=(10., 10., 1., 1.)),
    ),
}
