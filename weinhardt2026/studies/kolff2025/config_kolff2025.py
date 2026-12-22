"""kolff2025: data, held-out blocks, loss and models (weinhardt2026/utils/study.py)."""

import torch

from weinhardt2026.studies.kolff2025.data_kolff2025 import (
    ADDITIONAL_INPUTS, N_ACTIONS, held_out_dyads, prepare_dataset, scored_targets, target_mask,
)
from weinhardt2026.utils.study import Study


def masked_cross_entropy(prediction: torch.Tensor, target: torch.Tensor, label_smoothing: float = 0., **kwargs) -> torch.Tensor:
    """Cross-entropy over the events where the participant acts next.

    Args:
        prediction (torch.Tensor, float, (..., 2)): Logits of [not groom, groom].
        target (torch.Tensor, float, (..., 3)): [not groom, groom, participant acts next].
        label_smoothing (float): Label smoothing.
        **kwargs (Any): Ignored (further arguments of the training loop).

    Returns:
        loss (torch.Tensor, float, scalar): Mean cross-entropy; 0 if no event is scored.
    """
    prediction = prediction.reshape(-1, N_ACTIONS)
    target = target.reshape(-1, target.shape[-1])
    mask = target_mask(target)
    if not mask.any():
        return prediction.sum() * 0.
    return torch.nn.functional.cross_entropy(
        prediction[mask], target[mask, :N_ACTIONS].argmax(-1), label_smoothing=label_smoothing,
    )


STUDIES = {
    'kolff2025': Study(
        label='Chimpanzee Grooming\n(Kolff 2025)',
        domain='Communication',
        # P(the focal ape grooms | it acts next), both perspectives of every interaction
        data_kwargs=dict(df_participant_id='participant', df_block='interaction_id', df_choice='choice', df_feedback=None,
                         additional_inputs=list(ADDITIONAL_INPUTS)),
        prepare_dataset=prepare_dataset, normalize_rewards=False, scored_targets=scored_targets,
        test_blocks=held_out_dyads,
        loss_fn=masked_cross_entropy,
        benchmark='LogisticRegressionModel',
        gru='ModelInputGRU',
        group_model=True,       # about 110 targets per ape are too few for individual models
        # ys carries the target mask as a third column, so its width is not n_actions
        spice_kwargs=dict(n_actions=N_ACTIONS, n_items=N_ACTIONS, sindy_library_polynomial_degree=1),
    ),
}
