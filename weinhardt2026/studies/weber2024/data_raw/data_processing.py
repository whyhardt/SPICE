"""Frame-level weber2024 dataset: one row per frame, grouped into steps of one beam each.

Every block's raw frames (20 per second) are split into beams (a new laser position appears; the beam's first frame
is its onset). One row per frame with
    beam            beam index within the block (after the crop)
    frame           frames since the beam's onset (0 = onset frame)
    step            the model's trial: one per beam, or one per chunk of at most FRAMES_PER_STEP frames of a beam
                    (None: one step per beam; chunking only trims the within-trial padding to the longest beam)
    move            the key state that brought the shield to this frame's position: 0 = -1 degree, 1 = stay,
                    2 = +1 degree (the shield moves exactly 1 degree per frame while a key is held); the target of a
                    frame is the next frame's move (spice_weber2024.prepare_dataset)
    shield          shield position at this frame (degrees, [0, 360))
    laser           the current beam's position (degrees), constant within the beam
    laser_caught    the beam fell on the shield at its onset frame (scored as in data_processing.py)
    volatility, stochasticity, trueMean as in the raw data; ideal_location: the normative change-point learner's
    ideal shield after the beam (benchmarking_weber2024.ideal_location_column, from each block's first beam).

Blocks are cropped to start at the participant's first catch, as in data_processing.py.

Usage (from the SPICE root):
    python weinhardt2026/studies/weber2024/data_raw/data_processing.py
"""

import os
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.getcwd())     # run from the SPICE root
from weinhardt2026.studies.weber2024.benchmarking_weber2024 import ideal_location_column

FRAMES_PER_STEP = None      # None: one step per beam

path = 'weinhardt2026/studies/weber2024/data_raw'
target_file = 'weinhardt2026/studies/weber2024/data/weber2024.csv'
data_condition = lambda filename: 'baseline' in filename


def circular_distance(a, b):
    difference = np.abs((a % 360) - (b % 360))
    return np.minimum(difference, 360 - difference)


def process_block(block: pd.DataFrame) -> pd.DataFrame:
    """One block's frames: beam and frame indices, key states and beam-level inputs (before the crop)."""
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
    frames = []
    for directory in tqdm(sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))):
        participant = float(re.search(r'\d+', directory).group())
        files = sorted(f for f in os.listdir(os.path.join(path, directory)) if data_condition(f))
        block_offset = 0
        for file in files:
            df = pd.read_csv(os.path.join(path, directory, file))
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

    # crop every block to start at the participant's first catch (data_processing.py)
    keys = ['participant', 'block']
    caught_beam = frames['laser_caught'].astype(bool) & (frames['frame'] == 0)
    first_caught = frames['beam'].where(caught_beam).groupby([frames[k] for k in keys]).transform('min')
    frames = frames[frames['beam'] >= first_caught].reset_index(drop=True)
    frames['beam'] = frames['beam'] - frames.groupby(keys)['beam'].transform('min')

    if FRAMES_PER_STEP is None:
        frames['step'] = frames['beam']
    else:
        new_step = (frames['frame'] % FRAMES_PER_STEP == 0).astype(int)
        frames['step'] = new_step.groupby([frames[k] for k in keys]).cumsum() - 1

    columns = ['participant', 'experiment', 'block', 'beam', 'step', 'frame', 'move', 'shield', 'laser',
               'laser_caught', 'volatility', 'stochasticity', 'trueMean', 'ideal_location']
    frames[columns].to_csv(target_file, index=False)
    n_beams = frames.groupby(keys)['beam'].nunique().sum()
    print(f'{target_file}: {len(frames)} frames, {n_beams} beams, {frames.groupby(keys).ngroups} blocks')


if __name__ == '__main__':
    main()
