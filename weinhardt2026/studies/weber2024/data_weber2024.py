"""weber2024: from the raw files to the data the models see, at frame resolution.

    python weinhardt2026/studies/weber2024/data_weber2024.py       # data_raw/<participant>/*baseline*.csv -> data/weber2024.csv

Every block's raw frames (20 per second) are split into beams (a new laser position appears; the beam's first frame
is its onset). One row per frame of the CSV:
    beam            beam index within the block (after the crop)
    frame           frames since the beam's onset (0 = onset frame)
    step            the model's trial (= beam)
    move            the key state that brought the shield to this frame's position: 0 = -1 degree, 1 = stay,
                    2 = +1 degree (the shield moves exactly 1 degree per frame while a key is held); the target of a
                    frame is the next frame's move (prepare_dataset)
    shield          shield position at this frame (degrees, [0, 360))
    laser           the current beam's position (degrees), constant within the beam
    laser_caught    the beam fell on the shield at its onset frame
    volatility, stochasticity, trueMean as in the raw data; ideal_location: the normative change-point learner's
    ideal shield after the beam (ideal_location_column, from each block's first beam).

Blocks are cropped to start at the participant's first catch.
"""

import os
import re

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from spice import SpiceDataset
from weinhardt2026.utils.circular_response import wrap_degrees

STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR, TARGET_FILE = os.path.join(STUDY_DIR, 'data_raw'), os.path.join(STUDY_DIR, 'data', 'weber2024.csv')

N_ACTIONS = 3               # moves: -1 degree, stay, +1 degree
STAY = 1

ADDITIONAL_INPUTS = (
    'shield',                   # shield position at the frame (degrees)
    'laser',                    # the current beam's position (degrees)
    'frame',                    # frames since the beam's onset
    'laser_caught',             # the beam fell on the shield at its onset
    'volatility',               # 1: change-point rate 1/11 per beam, 0: 1/30
    'stochasticity',            # 1: beam s.d. 20 degrees, 0: 10
    'trueMean',                 # generative mean (hidden from participants): diagnostics only
    'ideal_location',           # the normative change-point learner's ideal shield after the beam: benchmark only
)
AI_START = N_ACTIONS        # no reward columns: the beam is an additional input
AI = {name: AI_START + index for index, name in enumerate(ADDITIONAL_INPUTS)}

# Beams are cut at 60 frames (3 s; 99th percentile 58, longest 90): bounds the within-trial loop that torch.compile
# unrolls (W = 90 took > 13 min to compile); the cut frames are mostly a held key or a resting shield
MAX_FRAMES = 60
# Time resolution of the model (2026-12-11): one step per FRAMES_PER_BIN frames (100 ms) halves the within-trial loop
# (W = 30); a key press changes within 1.3 % of the bins (8.8 % of the bins with a move), dated to 100 ms then
FRAMES_PER_BIN = 2
FRAMES_PER_SECOND = 20

# The task's generative process (estimated from the data: change points per beam 0.034 / 0.091, beam s.d. 10.2 / 20.3)
HAZARD = {0: 1 / 30, 1: 1 / 11}     # change-point rate per beam, by volatility
NOISE_SD = (10., 20.)               # beam s.d. (degrees), by stochasticity
CATCH_HALF_WIDTH = 10.              # degrees: the shield is 20 degrees wide
GRID_STEP = 1.                      # degrees

# -------------------------------------------------------------------------------------------
# NORMATIVE LEARNER (no free parameters): ideal shield location after every beam
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def ideal_locations(laser: torch.Tensor, hazard: torch.Tensor) -> torch.Tensor:
    """The change-point learner's ideal shield location after every beam: inference of the beam's mean and noise level,
    prediction with possible change points, and the location with the highest expected catch.

    Args:
        laser (torch.Tensor, float, (B, T)): Beam positions in degrees; NaN after a block's end.
        hazard (torch.Tensor, float, (B,)): Change-point rate per beam of each block.

    Returns:
        ideal (torch.Tensor, float, (B, T)): Ideal locations in degrees; NaN where padded.
    """
    grid = torch.arange(0., 360., GRID_STEP, dtype=torch.float64)                       # (S,)
    sd = torch.tensor(NOISE_SD, dtype=torch.float64)                                    # (L,)
    n_blocks, n_beams = laser.shape
    prior = torch.full((n_blocks, len(sd), len(grid)), 1. / (len(sd) * len(grid)), dtype=torch.float64)
    offsets = wrap_degrees(grid)                                                        # catch kernel per offset
    normal = torch.distributions.Normal(torch.tensor(0., dtype=torch.float64), 1.)
    catch_kernel = normal.cdf((offsets + CATCH_HALF_WIDTH) / sd[:, None]) - normal.cdf((offsets - CATCH_HALF_WIDTH) / sd[:, None])
    catch_kernel_fft = torch.fft.rfft(catch_kernel, dim=-1)                             # (L, S/2+1)
    hazard = hazard.to(torch.float64)[:, None, None]

    ideal = torch.full((n_blocks, n_beams), float('nan'), dtype=torch.float64)
    for t in range(n_beams):
        valid = ~torch.isnan(laser[:, t])
        x = laser[:, t].nan_to_num(0.).to(torch.float64)
        # 1. inference: (B, L, S)
        log_likelihood = -0.5 * (wrap_degrees(x[:, None, None] - grid) / sd[:, None]) ** 2 - torch.log(sd)[:, None]
        log_posterior = log_likelihood + torch.log(prior.clamp(min=1e-300))
        posterior = torch.exp(log_posterior - log_posterior.amax(dim=(1, 2), keepdim=True))
        posterior = posterior / posterior.sum(dim=(1, 2), keepdim=True)
        # 2. prediction: a change point redraws the mean uniformly and keeps the noise level
        predicted = (1 - hazard) * posterior + hazard * posterior.sum(dim=2, keepdim=True) / len(grid)
        prior = torch.where(valid[:, None, None], predicted, prior)
        # 3. response: expected catch of the next beam per location, its argmax
        expected_catch = torch.fft.irfft((torch.fft.rfft(predicted, dim=-1) * catch_kernel_fft).sum(dim=1),
                                         n=len(grid), dim=-1)
        ideal[:, t] = torch.where(valid, grid[expected_catch.argmax(dim=-1)], ideal[:, t])
    return ideal.float()


def ideal_location_column(df: pd.DataFrame) -> np.ndarray:
    """The learner's ideal location for every row of the beam table.

    Args:
        df (pd.DataFrame, one row per beam): 'participant', 'block', 'laserRotation', 'volatility'; the rows of a block
            in beam order, from its first beam.

    Returns:
        ideal (np.ndarray, float, (n_beams,)): Ideal locations in degrees.
    """
    keys = ['participant', 'block']
    position = df.groupby(keys, sort=False).cumcount().to_numpy()
    block_index = df.groupby(keys, sort=False).ngroup().to_numpy()
    n_blocks, n_beams = block_index.max() + 1, position.max() + 1
    laser = torch.full((n_blocks, n_beams), float('nan'))
    laser[block_index, position] = torch.tensor(df['laserRotation'].to_numpy(), dtype=torch.float32)
    volatility = df.groupby(keys, sort=False)['volatility'].first().to_numpy()
    hazard = torch.tensor([HAZARD[int(v)] for v in volatility])
    return ideal_locations(laser, hazard)[block_index, position].numpy()

# -------------------------------------------------------------------------------------------
# RAW FILES -> CSV
# -------------------------------------------------------------------------------------------

def circular_distance(a: float | np.ndarray, b: float | np.ndarray) -> np.ndarray:
    """Distance of two angles on the circle.

    Args:
        a (float | np.ndarray, any): Degrees.
        b (float | np.ndarray, as `a`): Degrees.

    Returns:
        distance (np.ndarray, as `a`): Distance in degrees, 0 to 180.
    """
    difference = np.abs((a % 360) - (b % 360))
    return np.minimum(difference, 360 - difference)


def process_block(block: pd.DataFrame) -> pd.DataFrame:
    """Build the frames of one block: beam and frame indices, moves and the inputs per beam (before the crop).

    Args:
        block (pd.DataFrame, one row per frame): Raw data of the block.

    Returns:
        frames (pd.DataFrame, one row per frame): Columns of the CSV without participant, experiment, block, step and
            ideal location.

    Raises:
        ValueError: If the shield moves by more than one degree between two frames.
    """
    block = block.reset_index(drop=True)
    laser = block['laserRotation'].to_numpy(dtype=float)
    shield = block['shieldRotation'].to_numpy(dtype=float) % 360.

    onset = np.r_[True, np.diff(laser) != 0]
    beam = np.cumsum(onset) - 1
    frame = np.arange(len(block)) - np.flatnonzero(onset)[beam]

    step_degrees = (np.diff(shield, prepend=shield[0]) + 180.) % 360. - 180.
    if not np.isin(step_degrees, (-1., 0., 1.)).all():
        raise ValueError('shield steps other than -1, 0, +1 degrees within a block')

    caught_onset = circular_distance(shield, laser) <= block['shieldDegrees'].to_numpy() / 2
    return pd.DataFrame({
        'beam': beam,
        'frame': frame,
        'move': (step_degrees + 1).astype(int),
        'shield': shield,
        'laser': laser,
        'laser_caught': caught_onset[np.flatnonzero(onset)][beam].astype(float),
        'volatility': block['volatility'].to_numpy(),
        'stochasticity': block['stochasticity'].to_numpy(),
        'trueMean': block['trueMean'].to_numpy(),
    })


def main():
    """Write the CSV of the study from the raw files: all blocks, with the normative learner's ideal location, each
    cropped to start at the participant's first catch."""
    frames = []
    for directory in tqdm(sorted(d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d)))):
        participant = float(re.search(r'\d+', directory).group())
        files = sorted(f for f in os.listdir(os.path.join(RAW_DIR, directory)) if 'baseline' in f)
        block_offset = 0
        for file in files:
            df = pd.read_csv(os.path.join(RAW_DIR, directory, file))
            for raw_block, block in df.groupby('blockID', sort=True):
                block_frames = process_block(block)
                block_frames.insert(0, 'block', raw_block - 1 + block_offset)
                block_frames.insert(0, 'experiment', block_frames['volatility'].astype(int) * 2
                                    + block_frames['stochasticity'].astype(int))
                block_frames.insert(0, 'participant', participant)
                frames.append(block_frames)
            block_offset += df['blockID'].nunique()
    frames = pd.concat(frames, ignore_index=True)

    # the normative learner's ideal location after every beam, from each block's first beam (before the crop)
    beams = frames[frames['frame'] == 0][['participant', 'block', 'beam', 'laser', 'volatility']]
    beams = beams.sort_values(['participant', 'block', 'beam']).rename(columns={'laser': 'laserRotation'})
    beams['ideal_location'] = ideal_location_column(beams)
    frames = frames.merge(beams[['participant', 'block', 'beam', 'ideal_location']],
                          on=['participant', 'block', 'beam'], how='left')

    # crop every block to start at the participant's first catch
    keys = ['participant', 'block']
    caught_beam = frames['laser_caught'].astype(bool) & (frames['frame'] == 0)
    first_caught = frames['beam'].where(caught_beam).groupby([frames[k] for k in keys]).transform('min')
    frames = frames[frames['beam'] >= first_caught].reset_index(drop=True)
    frames['beam'] = frames['beam'] - frames.groupby(keys)['beam'].transform('min')

    frames['step'] = frames['beam']

    columns = ['participant', 'experiment', 'block', 'beam', 'step', 'frame', 'move', 'shield', 'laser',
               'laser_caught', 'volatility', 'stochasticity', 'trueMean', 'ideal_location']
    frames[columns].to_csv(TARGET_FILE, index=False)
    n_beams = frames.groupby(keys)['beam'].nunique().sum()
    print(f'{TARGET_FILE}: {len(frames)} frames, {n_beams} beams, {frames.groupby(keys).ngroups} blocks')

# -------------------------------------------------------------------------------------------
# LOADING (weinhardt2026/utils/studies.load_dataset)
# -------------------------------------------------------------------------------------------

def next_step_targets(xs: torch.Tensor, n_actions: int) -> torch.Tensor:
    """The action of the next valid step (in trial and within-trial order) of a session as the target of each step.

    Args:
        xs (torch.Tensor, float, (B, T, W, F)): Input features; NaN where padded.
        n_actions (int): Number of actions A.

    Returns:
        ys (torch.Tensor, float, (B, T, W, A)): Next actions; NaN where there is no next step.
    """
    B, T, W, _ = xs.shape
    actions = xs[..., :n_actions].reshape(B, T * W, n_actions)
    valid = ~torch.isnan(actions).any(dim=-1)
    order = torch.argsort((~valid).int(), dim=1, stable=True)                  # valid steps first, in time order
    compact = actions.gather(1, order.unsqueeze(-1).expand(-1, -1, n_actions))
    following = torch.cat((compact[:, 1:], torch.full_like(compact[:, :1], float('nan'))), dim=1)
    ys = torch.full_like(actions, float('nan'))
    ys.scatter_(1, order.unsqueeze(-1).expand(-1, -1, n_actions), following)
    ys[~valid] = float('nan')
    return ys.reshape(B, T, W, n_actions)


def bin_frames(xs: torch.Tensor, frames_per_bin: int) -> torch.Tensor:
    """Keep every frames_per_bin-th frame of each beam (frames 0, k, 2k, ... since the onset), with the net move since
    the session's previous kept frame as its action: the sign of the summed moves (-1, stay, +1), so a short press
    within a bin still counts as a move. A beam's last frames up to the next onset fall into the onset's bin.

    Args:
        xs (torch.Tensor, float, (B, T, W, F)): Frames; NaN where padded.
        frames_per_bin (int): Frames per bin; 1 returns `xs` itself.

    Returns:
        binned (torch.Tensor, float, (B, T, ceil(W / frames_per_bin), F)): The kept frames.
    """
    if frames_per_bin == 1:
        return xs
    B, T, W, F = xs.shape
    actions = xs[..., :N_ACTIONS].reshape(B, T * W, N_ACTIONS)
    valid = ~torch.isnan(actions).any(dim=-1)
    order = torch.argsort((~valid).int(), dim=1, stable=True)                  # valid frames first, in time order
    moves = (actions.nan_to_num(0.).argmax(dim=-1) - STAY).float() * valid     # -1, 0, +1; 0 on padding
    moves_compact = moves.gather(1, order)
    kept = (torch.arange(W).expand(B, T, W) % frames_per_bin == 0).reshape(B, T * W) & valid
    kept_compact = kept.gather(1, order)

    # net move of each kept frame: cumulative moves at the frame minus those at the previous kept frame
    cumulative = moves_compact.cumsum(dim=1)
    position = torch.arange(T * W).expand(B, -1)
    last_kept = torch.where(kept_compact, position, -1).cummax(dim=1).values
    previous_kept = torch.cat((torch.full_like(last_kept[:, :1], -1), last_kept[:, :-1]), dim=1)
    net = cumulative - torch.where(previous_kept >= 0, cumulative.gather(1, previous_kept.clamp(min=0)), 0.)
    net_actions = torch.nn.functional.one_hot(net.sign().long() + STAY, N_ACTIONS).float()

    binned = xs.clone().reshape(B, T * W, F)
    binned_actions = binned[..., :N_ACTIONS].clone()
    binned_actions.scatter_(1, order.unsqueeze(-1).expand(-1, -1, N_ACTIONS), net_actions)
    binned[..., :N_ACTIONS] = torch.where(valid.unsqueeze(-1), binned_actions, binned[..., :N_ACTIONS])
    return binned.reshape(B, T, W, F)[:, :, ::frames_per_bin].contiguous()


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Cut the beams at MAX_FRAMES frames, bin them to FRAMES_PER_BIN frames per step (``bin_frames``) and set the next
    step's move as the target (csv_to_dataset's within-trial targets are the next trial's first action).

    Args:
        dataset (SpiceDataset, xs: (B, T, W, F)): Data from ``csv_to_dataset``, one step per frame.

    Returns:
        dataset (SpiceDataset, xs: (B, T, ceil(MAX_FRAMES / FRAMES_PER_BIN), F)): The binned data.
    """
    xs = bin_frames(dataset.xs[:, :, :MAX_FRAMES], FRAMES_PER_BIN)
    return SpiceDataset(xs, next_step_targets(xs, N_ACTIONS), n_reward_features=0)


if __name__ == '__main__':
    main()
