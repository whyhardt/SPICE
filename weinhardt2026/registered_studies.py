"""The studies of the paper, by their folder in weinhardt2026/studies/, in the order of the figures.

Every analysis runs over this list (utils/studies.py: run_studies). To add a study: give its folder a config_<folder>.py
and add the folder here. A folder can hold several datasets (foucault2026: its two environments).
"""

REGISTERED_STUDIES = (
    # reinforcement learning
    'dezfouli2019',
    'eckstein2026',
    'ganesh2024a',
    # switching behavior
    'braun2018',
    'bustamante2023',
    # predictive inference
    'bruckner2025',
    'foucault2026',
    'weber2024',
    # communication
    'kolff2025',
)
