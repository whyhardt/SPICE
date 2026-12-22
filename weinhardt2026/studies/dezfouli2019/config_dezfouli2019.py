"""dezfouli2019: data, held-out blocks and models (weinhardt2026/utils/study.py)."""

from weinhardt2026.utils.study import Study

STUDIES = {
    'dezfouli2019': Study(
        label='Two-Armed Bandit\n(Dezfouli 2019)',
        domain='Reinforcement learning',
        test_blocks=(3, 6, 9),
        benchmark='GQLModel',
        gru_kwargs=dict(n_actions=2, additional_inputs=2),
        spice_kwargs=dict(dictionary_bias=False),       # the final fits were made without this penalty
    ),
}
