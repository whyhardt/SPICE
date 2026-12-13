"""weber2024 (frame resolution): fit (or load) the benchmark, load (or refit) the frame GRU, and print a quick evaluation of
them and of the SPICE fits.

Benchmark: ChangePointMoveModel (benchmarking_weber2024.py; the normative change-point learner's aim + a softmax move
choice per frame), fitted by maximum likelihood on the training blocks (--train_benchmark) and saved as
params/benchmark_weber2024_change_point_rs<seed>.pkl.

GRU: FrameGRU (benchmarking_weber2024.py), fitted by the GRU grid search (weinhardt2026/analysis/grid_search/
benchmark_grid_search.py, --study weber2024; all training sessions in one batch, ~18 GB of GPU memory); the final
checkpoint of the seed in params/ (gru_weber2024_<grid point>_rs<seed>.pkl, utils/final_models.py) is loaded, and
--train_gru refits it at that grid point as the grid search fits it (benchmark_grid_search.fit_final). Scored by
spice_weber2024.log_likelihood: the log likelihood of the next frame's move [-1, stay, +1], per scored frame and summed
per beam (the frames of a beam until the next onset).

Reference points: a per-participant constant move distribution ("chance"), and the same for frames where the key is
held versus not ("persistence": the next move given the current one). Per-beam values are not comparable with the
beam-level models (archive_2026-12-09_beams/), which scored only the shield at the next beam on a degree scale.

SPICE (spice_weber2024.py): fitted by weinhardt2026/run.py (slurm_jobs/grid_search.sh, STUDY=weber2024); every checkpoint
params/spice_weber2024_*_rs<seed>.pkl is scored as its best ensemble member (highest SPICE-EQ training log likelihood
per frame), as SPICE-RNN and SPICE-EQ.

Usage (from the SPICE root):
    python weinhardt2026/studies/weber2024/weber2024.py [--train_benchmark] [--train_gru] [--seed 0] [--analysis]

--analysis prints the evaluation table (default: only fit the models requested by --train_benchmark / --train_gru).
"""

import argparse
import os
import sys
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from weinhardt2026.analysis.grid_search.benchmark_grid_search import fit_final
from weinhardt2026.studies.weber2024.benchmarking_weber2024 import (
    TEST_BLOCKS, ChangePointMoveModel, FrameGRU, fit_benchmark, get_dataset,
)
from weinhardt2026.studies.weber2024 import spice_weber2024
from weinhardt2026.studies.weber2024.spice_weber2024 import AI, N_ACTIONS, log_likelihood
from weinhardt2026.utils.final_models import load_gru, seed_checkpoint
from weinhardt2026.utils.studies import load_spice


PARAMS_DIR = 'weinhardt2026/studies/weber2024/params'


def score(log_likelihood_frames: torch.Tensor, xs: torch.Tensor) -> tuple[float, float]:
    """Mean log likelihood per scored frame and per beam (scored onset frames)."""
    scored = ~torch.isnan(log_likelihood_frames)
    onsets = scored & (xs[..., AI['frame']] == 0)
    total = log_likelihood_frames[scored].sum()
    return (total / scored.sum()).item(), (total / onsets.sum()).item()


def reference_log_likelihoods(dataset_train, dataset) -> dict:
    """Per-participant move frequencies fitted on the training data: unconditional and given the current move."""
    def frequencies(xs, ys, condition):
        participants = xs[..., -1].nan_to_num(0.).long()
        scored = ~torch.isnan(ys).any(dim=-1)
        counts = torch.ones(int(participants.max()) + 1, 3, N_ACTIONS)       # +1 smoothing
        index = participants[scored] * 3 + condition[scored]
        counts.view(-1, N_ACTIONS).index_add_(0, index, ys[scored])
        return counts / counts.sum(dim=-1, keepdim=True)

    def evaluate(probabilities, xs, ys, condition):
        participants = xs[..., -1].nan_to_num(0.).long()
        logits = torch.log(probabilities[participants, condition])
        return score(log_likelihood(logits, ys), xs)

    results = {}
    for name, condition_fn in (('chance', lambda xs: torch.zeros(xs.shape[:-1], dtype=torch.long)),
                               ('persistence', lambda xs: xs[..., :N_ACTIONS].nan_to_num(0.).argmax(dim=-1))):
        probabilities = frequencies(dataset_train.xs, dataset_train.ys, condition_fn(dataset_train.xs))
        results[name] = evaluate(probabilities, dataset.xs, dataset.ys, condition_fn(dataset.xs))
    return results


@torch.no_grad()
def model_log_likelihood(model, dataset) -> tuple[float, float]:
    """(log likelihood per frame, per beam) of the GRU or the benchmark."""
    model.eval()
    logits, _ = model(dataset.xs)
    return score(log_likelihood(logits, dataset.ys), dataset.xs)


@torch.no_grad()
def spice_scores(estimator, dataset, use_sindy: bool) -> list[tuple[float, float]]:
    """(log likelihood per frame, per beam) of every ensemble member."""
    estimator.model.eval(use_sindy=use_sindy)
    estimator.model.init_state(batch_size=dataset.xs.shape[0])
    prediction, _ = estimator.model(dataset.xs.to(estimator.model.device))
    log_likelihoods = log_likelihood(prediction.cpu(), dataset.ys.unsqueeze(0))       # (E, B, T, W)
    return [score(member, dataset.xs) for member in log_likelihoods]


def main(train_benchmark: bool, train_gru: bool, seed: int, analysis: bool):
    torch.manual_seed(seed)
    dataset_train, dataset_test = get_dataset(test_blocks=TEST_BLOCKS)
    n_participants = int(dataset_train.xs[..., -1].nan_to_num(-1).max().item()) + 1
    print(f'weber2024: {n_participants} participants; test blocks {TEST_BLOCKS}')

    # benchmark: fitted by maximum likelihood (on request), else loaded
    path_benchmark = os.path.join(PARAMS_DIR, f'benchmark_weber2024_change_point_rs{seed}.pkl')
    benchmark = None
    if train_benchmark:
        benchmark = fit_benchmark(dataset_train, n_participants, seed=seed, verbose=True)
        torch.save(benchmark.state_dict(), path_benchmark)
    elif os.path.exists(path_benchmark):
        benchmark = ChangePointMoveModel(n_participants)
        benchmark.load_state_dict(torch.load(path_benchmark, map_location='cpu'))

    # GRU: the final checkpoint of this seed (selected grid point; refit on request)
    path_gru = fit_final('weber2024', 'gru', seed) if train_gru else seed_checkpoint('weber2024', 'gru', seed)
    if not analysis:
        return

    print(f'{"model":24s} {"LL/frame train":>15s} {"LL/frame test":>14s} {"LL/beam train":>14s} {"LL/beam test":>13s}')

    references_train = reference_log_likelihoods(dataset_train, dataset_train)
    references_test = reference_log_likelihoods(dataset_train, dataset_test)
    for name in references_train:
        (frame_train, beam_train), (frame_test, beam_test) = references_train[name], references_test[name]
        print(f'{name:24s} {frame_train:15.4f} {frame_test:14.4f} {beam_train:14.4f} {beam_test:13.4f}')

    models = {'benchmark': benchmark, 'gru': load_gru(path_gru, FrameGRU) if path_gru is not None else None}
    for name, model in models.items():
        if model is None:
            continue
        (frame_train, beam_train), (frame_test, beam_test) = (model_log_likelihood(model, dataset)
                                                              for dataset in (dataset_train, dataset_test))
        print(f'{name:24s} {frame_train:15.4f} {frame_test:14.4f} {beam_train:14.4f} {beam_test:13.4f}')

    # SPICE: best member of every checkpoint of this seed
    for path in sorted(glob(os.path.join(PARAMS_DIR, f'spice_weber2024_*_rs{seed}.pkl'))):
        estimator = load_spice(path, spice_weber2024, dataset_train)
        equations_train = spice_scores(estimator, dataset_train, use_sindy=True)
        member = int(np.argmax([frame for frame, _ in equations_train]))
        print(f'{os.path.basename(path)} (member {member})')
        for name, use_sindy in (('spice_rnn', False), ('spice_eq', True)):
            (frame_train, beam_train) = equations_train[member] if use_sindy else spice_scores(estimator, dataset_train, False)[member]
            (frame_test, beam_test) = spice_scores(estimator, dataset_test, use_sindy)[member]
            print(f'{name:24s} {frame_train:15.4f} {frame_test:14.4f} {beam_train:14.4f} {beam_test:13.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train_benchmark', action='store_true', help='fit the benchmark (otherwise load it from params/)')
    parser.add_argument('--train_gru', action='store_true', help='refit the GRU (otherwise load it from params/)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--analysis', action='store_true', help='print the evaluation table')
    args = parser.parse_args()
    main(args.train_benchmark, args.train_gru, args.seed, args.analysis)
