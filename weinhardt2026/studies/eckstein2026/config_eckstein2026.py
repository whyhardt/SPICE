"""eckstein2026: data, held-out blocks and models (weinhardt2026/utils/study.py)."""

from weinhardt2026.utils.study import Study

STUDIES = {
    'eckstein2026': Study(
        label='Four-Armed Bandit\n(Eckstein 2026)',
        domain='Reinforcement learning',
        test_blocks=(2,),
        benchmark='BestRLModel', benchmark_kwargs=dict(n_actions=4),
        gru_kwargs=dict(n_actions=4, additional_inputs=2),
    ),
}
