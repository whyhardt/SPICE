"""ganesh2024a: the trial table as the models see it."""

import torch

from spice import SpiceDataset


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Add the next trial's contrast difference as an additional input. It is no column of the CSV but the
    within-session lead of 'contrast_difference'; the last trial of each session has none and is dropped.

    Args:
        dataset (SpiceDataset, xs: (B, T, 1, F)): Data from ``csv_to_dataset``.

    Returns:
        dataset (SpiceDataset, xs: (B, T - 1, 1, F + 1)): The data with 'contrast_difference_next' after
            'contrast_difference'.
    """
    n_actions = dataset.ys.shape[-1]
    contr_diff = dataset.xs[..., n_actions * 2].unsqueeze(-1)
    contr_diff_next = contr_diff[:, 1:]
    xs = torch.cat((
        dataset.xs[:, :-1, :, :n_actions * 2],
        contr_diff[:, :-1, :],
        contr_diff_next,
        dataset.xs[:, :-1, :, 2 * n_actions + 1:],
    ), dim=-1)
    return SpiceDataset(xs, dataset.ys[:, :-1])
