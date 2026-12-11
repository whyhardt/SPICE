"""weber2024 (frame resolution): data loading and the GRU baseline (spice_weber2024.py for the conventions).

GRU (`FrameGRU`): one GRU step per step (FRAMES_PER_BIN frames), over every session's valid steps in order (the beams' within-trial padding
is skipped, so the hidden state runs on from a beam's last frame into the next beam's onset). Inputs per frame: the
move into the frame (one-hot), shield and beam (sin, cos), onset indicator, frames since onset (/ 60, at most 1),
laser_caught, volatility and stochasticity; never the hidden mean or the learner's ideal location. Output: logits of
the next move [-1, stay, +1], scored by spice_weber2024.log_likelihood.
"""

import os

import pandas as pd
import torch
import torch.nn as nn

from spice import SpiceDataset, csv_to_dataset, split_data_along_blockdim

from weinhardt2026.studies.weber2024.spice_weber2024 import AI, DATA_KWARGS, FRAMES_PER_BIN, MAX_FRAMES, N_ACTIONS, prepare_dataset


TEST_BLOCKS = (3, 5, 9, 12)     # of 0-15: every volatility x stochasticity cell once per participant
PATH_DATA = 'weinhardt2026/studies/weber2024/data/weber2024.csv'
# csv_to_dataset takes minutes on 5M frames; one cache per resolution
PATH_CACHE = f'weinhardt2026/studies/weber2024/data/weber2024_frames{MAX_FRAMES}_bin{FRAMES_PER_BIN}.pt'

FRAME_SCALE = float(MAX_FRAMES)  # longest beam (frames)


# -------------------------------------------------------------------------------------------
# GRU
# -------------------------------------------------------------------------------------------

def compact_order(valid: torch.Tensor) -> torch.Tensor:
    """(B, L) validity -> (B, L) indices that put every row's valid positions first, in order."""
    return torch.argsort((~valid).int(), dim=1, stable=True)


class FrameGRU(nn.Module):

    def __init__(self, n_participants: int, hidden_size: int = 32, embedding_size: int = 8, dropout: float = 0.,
                 **kwargs):
        super().__init__()
        self.n_actions = N_ACTIONS
        self.n_participants = n_participants
        self.participant_embedding = nn.Embedding(n_participants, embedding_size)
        n_inputs = N_ACTIONS + 2 + 2 + 1 + 1 + 3 + embedding_size
        self.linear_in = nn.Linear(n_inputs, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.linear_out = nn.Linear(hidden_size, N_ACTIONS)

    def features(self, xs: torch.Tensor) -> torch.Tensor:
        """(..., F) data -> (..., n_inputs) without the embedding."""
        xs = xs.nan_to_num(0.)
        shield, laser = (torch.deg2rad(xs[..., AI[name]]) for name in ('shield', 'laser'))
        frame = xs[..., AI['frame']]
        return torch.cat([
            xs[..., :N_ACTIONS],
            torch.stack((torch.sin(shield), torch.cos(shield), torch.sin(laser), torch.cos(laser),
                         (frame == 0).float(), (frame / FRAME_SCALE).clamp(max=1.)), dim=-1),
            xs[..., [AI['laser_caught'], AI['volatility'], AI['stochasticity']]],
        ], dim=-1)

    def forward(self, xs: torch.Tensor, state: torch.Tensor = None):
        """xs: (B, T, W, F) -> logits (B, T, W, 3) and the final hidden state."""
        B, T, W, F = xs.shape
        flat = xs.reshape(B, T * W, F)
        valid = ~torch.isnan(flat[..., :N_ACTIONS]).any(dim=-1)
        order = compact_order(valid)[:, :int(valid.sum(dim=1).max())]            # the longest session's frames
        compact = flat.gather(1, order.unsqueeze(-1).expand(-1, -1, F))

        participants = xs[:, 0, 0, -1].nan_to_num(0.).long()
        embedding = self.participant_embedding(participants).unsqueeze(1).expand(-1, order.shape[1], -1)
        hidden = self.dropout(self.linear_in(torch.cat((self.features(compact), embedding), dim=-1)))
        hidden, state = self.gru(hidden, state)
        logits_compact = self.linear_out(self.dropout(hidden))

        logits = logits_compact.new_zeros(B, T * W, N_ACTIONS).scatter(
            1, order.unsqueeze(-1).expand(-1, -1, N_ACTIONS), logits_compact)
        return logits.reshape(B, T, W, N_ACTIONS), state


# -------------------------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------------------------

def load_dataset(path_data: str = PATH_DATA, path_cache: str = PATH_CACHE) -> SpiceDataset:
    """The frame-level dataset with next-frame targets (cached as a tensor file next to the CSV)."""
    if path_cache is not None and os.path.exists(path_cache) and os.path.getmtime(path_cache) > os.path.getmtime(path_data):
        xs, ys = torch.load(path_cache)
        return SpiceDataset(xs, ys, n_reward_features=0)
    dataset = prepare_dataset(csv_to_dataset(file=pd.read_csv(path_data), **DATA_KWARGS))
    if path_cache is not None:
        torch.save((dataset.xs, dataset.ys), path_cache)
    return dataset


def get_dataset(path_data: str = None, test_blocks: tuple[int] = TEST_BLOCKS) -> tuple[SpiceDataset, SpiceDataset]:
    """Train/test split of the study's data (cached), or of another frame CSV (path_data, e.g. simulated; not cached)."""
    dataset = load_dataset() if path_data is None else load_dataset(path_data, path_cache=None)
    if test_blocks is not None:
        return split_data_along_blockdim(dataset, list(test_blocks))
    return dataset, None
