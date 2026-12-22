"""Participant embedding of all seeds and ensemble members: principal components for a map, distances between groups.

    1. load_embeddings        checkpoints -> one (P, D) block per ensemble member, on a common scale
    2. participant_space      all blocks side by side, centred
    3. principal_components   coordinates for plotting (they hold only part of the variance)
    4. mean_distances         distances between group means in the full space, not in the plotted components
"""

import numpy as np
import torch


def load_embeddings(checkpoint_paths: list[str]) -> list[np.ndarray]:
    """Load the participant embedding of every ensemble member, on a common scale.

    Every embedding is centred and scaled to a root-mean-square participant norm of 1, so that no member dominates
    because its embedding happens to be large.

    Args:
        checkpoint_paths (list[str], length S): Files of the fitted seeds, each with an embedding (E members, P, D).

    Returns:
        blocks (list[np.ndarray], float, S x E arrays (P, D)): One embedding per ensemble member.
    """
    blocks = []
    for path in checkpoint_paths:
        # (members, participants, dimensions) of one seed
        members = torch.load(path, map_location='cpu', weights_only=False)['model']['participant_embedding.weight'].numpy()
        # every member is its own block
        for embedding in members.astype(float):             # (E, P, D) -> (P, D)
            # only differences between participants matter
            embedding = embedding - embedding.mean(axis=0)
            # divide by the typical length of a participant's vector
            blocks.append(embedding / np.sqrt((embedding ** 2).sum(axis=1).mean()))
    return blocks


def participant_space(blocks: list[np.ndarray]) -> np.ndarray:
    """Put all embeddings side by side.

    Separate fits need no alignment, because only distances between participants are used and these do not change when
    an embedding is rotated.

    Args:
        blocks (list[np.ndarray], float, (P, D) each): Embeddings; D may differ.

    Returns:
        space (np.ndarray, float, (P, sum of D)): Joint space, centred.
    """
    # participants x (dimensions of all members and seeds)
    space = np.concatenate(blocks, axis=1)
    # the mean of everyone is the origin
    return space - space.mean(axis=0)


def principal_components(space: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Project the participants on the first principal components. Signs are arbitrary.

    Args:
        space (np.ndarray, float, (P, D)): Centred coordinates of the participants.
        n_components (int): Number of components K.

    Returns:
        coordinates (np.ndarray, float, (P, K)): Coordinates on the components.
        variance (np.ndarray, float, (K,)): Share of variance of each component.
    """
    # singular value decomposition of the centred space = PCA
    left, singular, _ = np.linalg.svd(space, full_matrices=False)
    # coordinates of the participants, and variance explained by each component
    return (left * singular)[:, :n_components], (singular ** 2 / (singular ** 2).sum())[:n_components]


def mean_distances(space: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Measure the distances between the means of groups of participants in the full space.

    Unit: root-mean-square distance of a participant from the mean of everyone. Not corrected for group size: the mean
    of n random participants lies about 1 / sqrt(n) from the mean of everyone.

    Args:
        space (np.ndarray, float, (P, D)): Centred coordinates of the participants.
        groups (list[np.ndarray], bool, G masks (P,)): Participants of every group.

    Returns:
        distances (np.ndarray, float, (G, G)): Distance of every group mean to every other.
    """
    # typical distance of a participant from the mean of everyone
    unit = np.sqrt((space ** 2).sum(axis=1).mean())
    # one mean per group
    means = np.empty((len(groups), space.shape[1]))
    for index, group in enumerate(groups):
        means[index] = space[group].mean(axis=0)
    # distance of every mean to every other mean, in this unit
    return np.linalg.norm(means[:, None] - means[None], axis=-1) / unit
