"""weber2024: data, held-out blocks, loss and models (weinhardt2026/utils/study.py)."""

import torch

from weinhardt2026.studies.weber2024.data_weber2024 import (
    ADDITIONAL_INPUTS, FRAMES_PER_BIN, MAX_FRAMES, N_ACTIONS, prepare_dataset,
)
from weinhardt2026.utils.study import Study


def log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Log likelihood per frame of the next move.

    Args:
        prediction (torch.Tensor, float, (..., 3)): Logits (or log probabilities) of the moves [-1, stay, +1].
        target (torch.Tensor, float, (..., 3)): One-hot next move; NaN: no target.

    Returns:
        log_likelihood (torch.Tensor, float, (...)): Log likelihood; NaN where there is no target.
    """
    log_probability = torch.log_softmax(prediction, dim=-1)
    return (log_probability * target.nan_to_num(0.)).sum(dim=-1).masked_fill(torch.isnan(target).any(dim=-1), float('nan'))


def frame_nll(prediction: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
    """Mean negative log likelihood per scored frame. Frames without a target are dropped before the likelihood is
    computed.

    Args:
        prediction (torch.Tensor, float, (..., 3)): Logits of the moves [-1, stay, +1].
        target (torch.Tensor, float, (..., 3)): One-hot next move; NaN: no target.
        **kwargs (Any): Ignored (further arguments of the training loop).

    Returns:
        loss (torch.Tensor, float, scalar): Mean negative log likelihood.
    """
    scored = ~torch.isnan(target).any(dim=-1)
    return -(torch.log_softmax(prediction[scored], dim=-1) * target[scored]).sum(dim=-1).mean()


STUDIES = {
    'weber2024': Study(
        label='Circular Predictive\nInference (Weber 2024)',
        domain='Predictive inference',
        # frame resolution: one trial per beam, its frames within it (prepare_dataset)
        data_kwargs=dict(df_participant_id='participant', df_experiment_id='experiment', df_block='block',
                         df_choice='move', df_feedback=None, df_trial='step', df_time='frame',
                         additional_inputs=list(ADDITIONAL_INPUTS)),
        prepare_dataset=prepare_dataset, normalize_rewards=False,
        dataset_cache=f'frames{MAX_FRAMES}_bin{FRAMES_PER_BIN}',     # building it from 5M frames takes minutes
        # of 0-15; volatility is counterbalanced per participant and stochasticity fixed per block: these four hold out
        # every volatility x stochasticity cell once per participant
        test_blocks=(3, 5, 9, 12),
        loss_fn=frame_nll, log_likelihood=log_likelihood,
        benchmark='ChangePointMoveModel',
        gru='FrameGRU',
        # stage 1 on sub-blocks of 50 beams (+ 5 warm-up beams) instead of sessions of 560 beams: ~5x faster; gradient
        # checkpointing keeps all ~4,000 sub-blocks in one batch (~6 GB of GPU memory). Stage 2.2: the shooting loss is
        # flat long before 150 epochs
        # gate penalty: the default 0.01 collapses the model
        spice_kwargs=dict(n_actions=N_ACTIONS, n_items=N_ACTIONS, n_experiments=1, gate_penalty=1e-4,
                          subblock_trials=50, subblock_warmup=5, checkpoint_trials=True, sindy_refit_epochs=150),
    ),
}
