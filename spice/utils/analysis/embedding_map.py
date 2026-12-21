"""Participant embedding of all seeds and ensemble members: principal components for a map, distances between groups.

    1. load_embeddings        checkpoints -> one (P, D) block per ensemble member, on a common scale
    2. participant_space      all blocks side by side, centred
    3. principal_components   coordinates for plotting (they hold only part of the variance)
    4. mean_distances         distances between group means in the full space, not in the plotted components
"""

import numpy as np
import torch


def load_embeddings(checkpoint_paths):
    """One (P, D) block per ensemble member of every checkpoint: centred, and scaled to a root-mean-square participant
    norm of 1, so that no member dominates because its embedding happens to be large."""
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


def participant_space(blocks):
    """(P, sum of D): all blocks side by side. Separate fits need no alignment, because only distances between
    participants are used and these do not change when a block is rotated."""
    # participants x (dimensions of all members and seeds)
    space = np.concatenate(blocks, axis=1)
    # the mean of everyone is the origin
    return space - space.mean(axis=0)


def principal_components(space, n_components=3):
    """Participant coordinates (P, n_components) and the share of variance of each component. Signs are arbitrary."""
    # singular value decomposition of the centred space = PCA
    left, singular, _ = np.linalg.svd(space, full_matrices=False)
    # coordinates of the participants, and variance explained by each component
    return (left * singular)[:, :n_components], (singular ** 2 / (singular ** 2).sum())[:n_components]


def mean_distances(space, groups):
    """(G, G) distances between the means of `groups` (list of (P,) bool masks) in the full space.

    Unit: root-mean-square distance of a participant from the mean of everyone. Not corrected for group size: the mean of
    n random participants lies about 1 / sqrt(n) from the mean of everyone."""
    # typical distance of a participant from the mean of everyone
    unit = np.sqrt((space ** 2).sum(axis=1).mean())
    # one mean per group
    means = np.array([space[group].mean(axis=0) for group in groups])
    # distance of every mean to every other mean, in this unit
    return np.linalg.norm(means[:, None] - means[None], axis=-1) / unit
