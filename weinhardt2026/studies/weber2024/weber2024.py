"""weber2024: fit (or load) the benchmark and GRU and print a quick evaluation.

Benchmarks (benchmarking_weber2024.py): the normative change-point learner with the response model of Foucault, Weber
& Hunt (2026; lapse, sigma_resp, kappa_move per participant), scored by the speed-limited mixture likelihood
(spice_weber2024.log_likelihood); `change_point_duration` adds one parameter, the response time constant tau_resp
(P(move) scaled by 1 - exp(-tau_t / tau_resp), tau_t the time until the next beam).

GRU: WeberGRU (participant embedding 8, hidden size 32, dropout 0.1, Adam lr 0.01, 1000 epochs, no scheduler).

SPICE (spice_weber2024.py): fitted by weinhardt2026/run.py (slurm_jobs/grid_search.sh, STUDY=weber2024); here every
checkpoint spice_weber2024_*_rs<seed>.pkl in params/ is loaded and scored as its best ensemble member (highest SPICE-EQ
training likelihood), as SPICE-RNN and SPICE-EQ.

AIC and BIC per participant on the training blocks (averaged over participants), for the benchmarks and SPICE-EQ.

Usage (from the SPICE root):
    python weinhardt2026/studies/weber2024/weber2024.py [--train] [--train_gru]
"""

import argparse
import os
import sys
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from weinhardt2026.studies.weber2024 import spice_weber2024
from weinhardt2026.studies.weber2024.benchmarking_weber2024 import (
    TEST_BLOCKS, ChangePointObserver, WeberGRU, fit_benchmark, get_dataset,
)
from weinhardt2026.studies.weber2024.spice_weber2024 import log_likelihood, mixture_nll
from weinhardt2026.utils.benchmarking_gru import training
from weinhardt2026.utils.mle import log_likelihood_per_trial, participant_log_likelihood, session_participants
from weinhardt2026.utils.studies import load_spice


PARAMS_DIR = 'weinhardt2026/studies/weber2024/params'
GRU_EMBEDDING_SIZE = 8
GRU_HIDDEN_SIZE = 32

BENCHMARKS = {'change_point': False, 'change_point_duration': True}     # name: duration


def information_criteria(model, dataset, n_parameters: float) -> tuple[float, float]:
    """AIC and BIC per participant (n_parameters per participant), averaged over participants."""
    log_likelihood_sum = participant_log_likelihood(model, dataset, log_likelihood)
    scored = (~torch.isnan(dataset.ys).any(dim=-1)).reshape(dataset.ys.shape[0], -1).sum(dim=1).double()
    n_trials = torch.zeros(model.n_participants, dtype=torch.float64).index_add_(
        0, session_participants(dataset.xs), scored)
    aic = 2 * n_parameters - 2 * log_likelihood_sum.double()
    bic = n_parameters * torch.log(n_trials) - 2 * log_likelihood_sum.double()
    return aic.mean().item(), bic.mean().item()


@torch.no_grad()
def spice_log_likelihood(estimator, dataset, use_sindy: bool) -> np.ndarray:
    """Log likelihood per beam of every ensemble member, (E,)."""
    estimator.model.eval(use_sindy=use_sindy)
    prediction, _ = estimator.model(dataset.xs.to(estimator.model.device))
    scores = log_likelihood(prediction.cpu(), dataset.ys.unsqueeze(0))                 # (E, B, T, W)
    return np.array([member[~torch.isnan(member)].mean().item() for member in scores])


def main(train: bool, train_gru: bool, seed: int):
    torch.manual_seed(seed)
    dataset_train, dataset_test = get_dataset(test_blocks=TEST_BLOCKS)
    n_participants = int(dataset_train.xs[..., -1].nan_to_num(-1).max().item()) + 1

    print(f'weber2024: {n_participants} participants; test blocks {TEST_BLOCKS}')
    print(f'{"model":24s} {"params":>6s} {"LL/beam train":>14s} {"LL/beam test":>13s} {"AIC":>10s} {"BIC":>10s}')
    for name, duration in BENCHMARKS.items():
        path = os.path.join(PARAMS_DIR, f'benchmark_weber2024_{name}_rs{seed}.pkl')
        if train:
            model = fit_benchmark(dataset_train, duration=duration, n_participants=n_participants, seed=seed)
            torch.save(model.state_dict(), path)
        else:
            model = ChangePointObserver(n_participants, duration=duration)
            model.load_state_dict(torch.load(path, map_location='cpu'))
        aic, bic = information_criteria(model, dataset_train, model.count_parameters())
        print(f'{name:24s} {model.count_parameters():6d} '
              f'{log_likelihood_per_trial(model, dataset_train, log_likelihood):14.4f} '
              f'{log_likelihood_per_trial(model, dataset_test, log_likelihood):13.4f} {aic:10.1f} {bic:10.1f}')

    # GRU
    path_gru = os.path.join(PARAMS_DIR, f'gru_weber2024_rs{seed}.pkl')
    gru = WeberGRU(hidden_size=GRU_HIDDEN_SIZE, dropout=0.1, n_participants=n_participants,
                   embedding_size=GRU_EMBEDDING_SIZE)
    if train_gru:
        gru = training(model=gru, optimizer=torch.optim.Adam(gru.parameters(), lr=0.01), dataset_train=dataset_train,
                       dataset_test=dataset_test, epochs=1000, loss_fn=mixture_nll, scheduler=False,
                       device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.save(gru.cpu().state_dict(), path_gru)
    if os.path.exists(path_gru):
        gru.load_state_dict(torch.load(path_gru, map_location='cpu'))
        gru.eval()
        with torch.no_grad():
            print(f'{"gru":24s} {"-":>6s} {log_likelihood_per_trial(gru, dataset_train, log_likelihood):14.4f} '
                  f'{log_likelihood_per_trial(gru, dataset_test, log_likelihood):13.4f}')

    # SPICE: best member of every checkpoint, parameters = SINDy terms + constants
    for path in sorted(glob(os.path.join(PARAMS_DIR, f'spice_weber2024_*_rs{seed}.pkl'))):
        estimator = load_spice(path, spice_weber2024, dataset_train)
        member = int(np.argmax(spice_log_likelihood(estimator, dataset_train, use_sindy=True)))
        n_parameters = estimator.count_parameters(aggregate=False)[member].float().mean().item()
        print(os.path.basename(path))
        for name, use_sindy in (('spice_rnn', False), ('spice_eq', True)):
            print(f'{name:24s} {f"{n_parameters:.1f}" if use_sindy else "-":>6s} '
                  f'{spice_log_likelihood(estimator, dataset_train, use_sindy)[member]:14.4f} '
                  f'{spice_log_likelihood(estimator, dataset_test, use_sindy)[member]:13.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', action='store_true', help='fit the benchmarks (otherwise load them from params/)')
    parser.add_argument('--train_gru', action='store_true', help='fit the GRU (otherwise load it from params/)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    main(args.train, args.train_gru, args.seed)
