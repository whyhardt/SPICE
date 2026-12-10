"""weber2024: does training on sub-blocks change the fit? The frame GRU trained on whole sessions vs. on sub-blocks.

Sub-blocks (fit_spice's subblock_trials / subblock_warmup) cut every session into blocks of `subblock_trials` beams,
each preceded by `subblock_warmup` warm-up beams without targets, so the gradient does not reach back further than a
block. A GRU can use long dependencies if the data hold them: if it reaches the same log likelihood when trained on
sub-blocks, the cut gradients cost nothing on this dataset (a check of the training side; the warm-up length needed at
prediction time was checked on the trained GRU before).

Both variants start from the same seed with the same hyperparameters as the study's GRU (weber2024.py) and make the
same number of updates per epoch: the sub-blocks are batched into as many batches as the sessions. Both are scored on
whole sessions (training and test blocks), as log likelihood per frame and per beam.

Results: weinhardt2026/studies/weber2024/results/gru_subblocks/gru_subblocks_rs<seed>.csv (+ the fitted GRUs).

Usage (from the SPICE root; the whole training set in one batch needs ~18 GB of GPU memory -> --batch_size 60 on
smaller GPUs, ~3 GB):
    python weinhardt2026/studies/weber2024/gru_subblocks.py [--seed 0] [--epochs 1000] [--batch_size 60]
        [--subblock_trials 50] [--subblock_warmup 5]
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import torch

from spice import SpiceDataset
from spice.resources.spice_training import _split_into_subblocks
from weinhardt2026.studies.weber2024.benchmarking_weber2024 import TEST_BLOCKS, FrameGRU, get_dataset
from weinhardt2026.studies.weber2024.spice_weber2024 import frame_nll, log_likelihood
from weinhardt2026.studies.weber2024.weber2024 import GRU_EMBEDDING_SIZE, score
from weinhardt2026.utils.benchmarking_gru import training


RESULTS_DIR = 'weinhardt2026/studies/weber2024/results/gru_subblocks'
SESSIONS_PER_PASS = 30      # scoring: sessions per forward pass (GPU memory)


def subblocks(dataset: SpiceDataset, n_trials: int, n_warmup: int) -> SpiceDataset:
    """The sessions cut into sub-blocks as fit_spice does for Stage 1 (warm-up beams without targets)."""
    xs, ys = _split_into_subblocks(dataset.xs.unsqueeze(0), dataset.ys.unsqueeze(0), n_trials, n_warmup)
    return SpiceDataset(xs[0], ys[0], n_reward_features=0)


@torch.no_grad()
def log_likelihoods(gru: FrameGRU, dataset: SpiceDataset, device: torch.device) -> tuple[float, float]:
    """(log likelihood per frame, per beam) of whole sessions, in passes of SESSIONS_PER_PASS sessions."""
    gru.eval()
    per_frame = []
    for start in range(0, dataset.xs.shape[0], SESSIONS_PER_PASS):
        xs = dataset.xs[start:start + SESSIONS_PER_PASS]
        logits, _ = gru(xs.to(device))
        per_frame.append(log_likelihood(logits.cpu(), dataset.ys[start:start + SESSIONS_PER_PASS]))
    return score(torch.cat(per_frame), dataset.xs)


def fit(dataset_fit: SpiceDataset, batch_size: int, dataset_train: SpiceDataset, dataset_test: SpiceDataset,
        n_participants: int, args, device: torch.device) -> tuple[FrameGRU, float]:
    torch.manual_seed(args.seed)
    gru = FrameGRU(n_participants=n_participants, hidden_size=args.hidden_size, embedding_size=GRU_EMBEDDING_SIZE,
                   dropout=0.1)
    start = time.time()
    gru = training(model=gru, optimizer=torch.optim.Adam(gru.parameters(), lr=0.01), dataset_train=dataset_fit,
                   dataset_test=dataset_test, epochs=args.epochs, batch_size=batch_size, loss_fn=frame_nll,
                   scheduler=False, device=device)
    return gru, time.time() - start


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset_train, dataset_test = get_dataset(test_blocks=TEST_BLOCKS)
    n_participants = int(dataset_train.xs[..., -1].nan_to_num(-1).max().item()) + 1
    n_sessions = dataset_train.xs.shape[0]
    batch_size_sessions = n_sessions if args.batch_size is None else min(args.batch_size, n_sessions)
    n_batches = math.ceil(n_sessions / batch_size_sessions)

    dataset_sub = subblocks(dataset_train, args.subblock_trials, args.subblock_warmup)
    n_blocks = dataset_sub.xs.shape[0]
    batch_size_blocks = math.ceil(n_blocks / n_batches)        # as many updates per epoch as with the sessions

    variants = {
        'sessions': (dataset_train, batch_size_sessions),
        f'subblocks_{args.subblock_trials}_warmup_{args.subblock_warmup}': (dataset_sub, batch_size_blocks),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for name, (dataset_fit, batch_size) in variants.items():
        print(f'\n{name}: {dataset_fit.xs.shape[0]} training units of {dataset_fit.xs.shape[1]} beams, '
              f'batch size {batch_size} ({n_batches} updates per epoch), {args.epochs} epochs')
        gru, seconds = fit(dataset_fit, batch_size, dataset_train, dataset_test, n_participants, args, device)
        torch.save(gru.cpu().state_dict(), os.path.join(RESULTS_DIR, f'gru_{name}_hs{args.hidden_size}_rs{args.seed}.pkl'))
        gru.to(device)
        (frame_train, beam_train), (frame_test, beam_test) = (log_likelihoods(gru, dataset, device)
                                                              for dataset in (dataset_train, dataset_test))
        rows.append(dict(variant=name, seed=args.seed, hidden_size=args.hidden_size, epochs=args.epochs,
                         training_units=dataset_fit.xs.shape[0], beams_per_unit=dataset_fit.xs.shape[1],
                         batch_size=batch_size, updates_per_epoch=n_batches, seconds=round(seconds, 1),
                         ll_frame_train=frame_train, ll_frame_test=frame_test,
                         ll_beam_train=beam_train, ll_beam_test=beam_test))

    results = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f'gru_subblocks_rs{args.seed}.csv')
    results.to_csv(path, index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        print('\n', results.to_string(index=False))
    print(f'\nSaved to {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=None, help='sessions per batch (default: all)')
    parser.add_argument('--subblock_trials', type=int, default=50)
    parser.add_argument('--subblock_warmup', type=int, default=5)
    main(parser.parse_args())
