"""bruckner2025: data, held-out blocks, loss and models (weinhardt2026/utils/study.py)."""

import math

import torch

from weinhardt2026.studies.bruckner2025.data_bruckner2025 import (
    ADDITIONAL_INPUTS, POSITION_SCALE, prepare_dataframe, prepare_dataset,
)
from weinhardt2026.utils.mle import masked_nll
from weinhardt2026.utils.study import Study

# Probability floor of the authors' likelihood (al_task_agent_int_rbm.py: corrected_0_p)
MIN_PROB = 1e-10
# scipy's norm.pdf underflows to exactly 0 below this log density; the authors then substitute MIN_PROB
LOG_PDF_UNDERFLOW = -745.13


def update_log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Log likelihood per trial of the update a_t = b_{t+1} - b_t under the authors' perseveration mixture (Bruckner et
    al. 2025, eqs. 16-20; al_task_agent_int_rbm.py of the original code), in pixels:

        p(a_t) = lambda_t * delta(a_t) + (1 - lambda_t) * N(a_t; a_hat_t, epsilon_t^2)

    with delta(a_t) = 1 - MIN_PROB if a_t = 0 (perseveration: the bucket stays exactly at b_t), MIN_PROB otherwise, and
    lambda_t clipped to [MIN_PROB, 1 - MIN_PROB].

    Args:
        prediction (torch.Tensor, float, (..., 3)): Predicted next bucket position b_t + a_hat_t, update s.d. epsilon_t,
            P(perseveration) lambda_t; position and s.d. normalized by POSITION_SCALE.
        target (torch.Tensor, float, (..., 2)): [b_{t+1}, b_t], normalized (``prepare_dataset``).

    Returns:
        log_likelihood (torch.Tensor, float, (...)): Log density per pixel.
    """
    update = (target[..., 0] - target[..., 1]) * POSITION_SCALE
    predicted_update = (prediction[..., 0] - target[..., 1]) * POSITION_SCALE
    epsilon = prediction[..., 1] * POSITION_SCALE
    perseveration = prediction[..., 2].clamp(MIN_PROB, 1 - MIN_PROB)

    log_normal = -0.5 * ((update - predicted_update) / epsilon) ** 2 - torch.log(epsilon) - 0.5 * math.log(2 * math.pi)
    log_normal = torch.where(log_normal < LOG_PDF_UNDERFLOW, torch.full_like(log_normal, math.log(MIN_PROB)), log_normal)
    log_delta = torch.where(update == 0, math.log1p(-MIN_PROB), math.log(MIN_PROB))
    # logsumexp, not logaddexp: logaddexp's 2nd derivative can be NaN
    return torch.logsumexp(torch.stack([log_delta + torch.log(perseveration), torch.log1p(-perseveration) + log_normal]), dim=0)


STUDIES = {
    'bruckner2025': Study(
        label='Predictive Inference\n(Bruckner 2025)',
        domain='Predictive inference',
        data_kwargs=dict(df_choice='b_t', df_feedback='x_t', continuous_action=True,
                         additional_inputs=list(ADDITIONAL_INPUTS),
                         timeshift_additional_inputs=[0] * len(ADDITIONAL_INPUTS)),
        prepare_dataframe=prepare_dataframe, prepare_dataset=prepare_dataset, normalize_rewards=False,
        test_blocks=(2, 4),     # blocks 1-2 no push, 3-4 push (same order for everyone): one held-out block per condition
        loss_fn=masked_nll(update_log_likelihood), log_likelihood=update_log_likelihood,
        benchmark='RationalResourceModel',
        gru='UpdateGRU',
        # ys holds [b_{t+1}, b_t], so its width is not n_actions; the push condition is a module input, so both
        # experiments share one coefficient set
        spice_kwargs=dict(n_actions=1, n_items=1, n_experiments=1),
    ),
}
