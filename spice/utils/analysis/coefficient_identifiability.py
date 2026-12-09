"""
Identifiability of a SPICE model's SINDy coefficients from behavior: how collinear the library terms' effects on the
per-trial log-likelihood are, across all modules (the full library).

For every trial, the score J = d log p(trial) / d coefficient of every selected term in every module (the
participant's own coefficients; a term the model does not use is evaluated at coefficient 0, which leaves the model
unchanged). Per participant, the information F = sum over trials of J J^T. Its inverse is the coefficient covariance
the data alone predict:
  - predicted correlation of two coefficients: F^-1_ij / sqrt(F^-1_ii F^-1_jj); strong = the behavior constrains
    only a combination of the two terms (within a module: collinear terms; across modules: compensation through
    the shared output)
  - uniqueness of a term: 1 / (C^-1)_ii with C = F scaled to unit diagonal, i.e. 1 - R^2 of the term's score on the
    scores of all other terms; 1 = the term's effect on behavior is its own, 0 = other terms reproduce it

F is the outer product of scores, positive semi-definite by construction; the Hessian is not (the coefficients are fit
to the RNN's trajectories, not to the behavioral optimum). The prediction is local: along a ridge that bends between
solutions, it underestimates the trade-off.

Usage (any SpiceEstimator and its training data):
    information, participants = score_information(estimator, dataset, terms, log_likelihood_fn)
    predicted, uniqueness = predicted_correlations(information, include)
"""

from typing import Callable, Dict, List, Optional

import numpy as np
import torch

RIDGE = 1e-10  # relative to the unit diagonal: keeps the inverse finite for exactly collinear scores


def discrete_log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-trial log-probability of the chosen action (targets one-hot over the actions): (..., A) -> (...)."""
    return (torch.log_softmax(logits, dim=-1) * targets.nan_to_num(0.)).sum(dim=-1)


def _open_terms(model, terms: Dict[str, List[str]]) -> dict:
    """Zero the coefficients of absent terms and make every term in `terms` present (the model's outputs do not
    change). Returns what is needed to restore the model."""
    saved = {}
    candidate_terms = model.get_candidate_terms()
    with torch.no_grad():
        for module, module_terms in terms.items():
            presence = model.sindy_coefficients_presence[module]
            saved[module] = (model.sindy_coefficients[module].detach().clone(), presence.clone())
            model.sindy_coefficients[module].data[~presence.bool()] = 0.
            for term in module_terms:
                presence[..., candidate_terms[module].index(term)] = 1
    return saved


def _restore_terms(model, saved: dict):
    with torch.no_grad():
        for module, (coefficients, presence) in saved.items():
            model.sindy_coefficients[module].data.copy_(coefficients)
            model.sindy_coefficients_presence[module].copy_(presence)


def score_information(
    estimator,
    dataset,
    terms: Dict[str, List[str]],
    log_likelihood_fn: Optional[Callable] = None,
    chunk_size: int = 128,
):
    """Per ensemble member and participant, the information F = sum_trials J J^T over the given terms.

    Args:
        estimator: a fitted SpiceEstimator (its SPICE-EQ is used).
        dataset: the SpiceDataset it was fit to (xs, ys; NaN = padded trial).
        terms: per module, the terms to include, in the order of the returned axes.
        log_likelihood_fn: (outputs (E, B, T, W, A), targets (E, B, T, W, Y)) -> per-trial log-likelihood (E, B, T, W);
            None = softmax over the actions (discrete_log_likelihood).
        chunk_size: sessions per forward pass (sessions are independent).

    Returns:
        information: (E, P, K, K) numpy array, K = number of terms over all modules
        term_list: [(module, term)] in the order of K
    """
    log_likelihood_fn = log_likelihood_fn or discrete_log_likelihood
    model = estimator.model
    modules = [module for module in terms if terms[module]]
    candidate_terms = model.get_candidate_terms()
    indices = {module: [candidate_terms[module].index(term) for term in terms[module]] for module in modules}
    term_list = [(module, term) for module in modules for term in terms[module]]
    E, P, K = model.ensemble_size, model.n_participants, len(term_list)
    information = torch.zeros(E, P, K, K, dtype=torch.float64)

    saved = _open_terms(model, {module: terms[module] for module in modules})
    estimator.eval(use_sindy=True)
    parameters = [model.sindy_coefficients[module] for module in modules]
    device = estimator.device
    try:
        for start in range(0, dataset.xs.shape[0], chunk_size):
            xs = dataset.xs[start:start + chunk_size].to(device)
            ys = dataset.ys[start:start + chunk_size].to(device)
            valid = ~torch.isnan(xs[:, :, 0, 0])                                               # (B, T)
            participants = model.map_participant_ids(xs[:, 0, 0, -1].long()).cpu()             # (B,)

            model.init_state(batch_size=xs.shape[0])
            outputs, _ = estimator(xs)                                                         # (E, B, T, W, A)
            targets = ys.nan_to_num(0.).unsqueeze(0).expand(outputs.shape[0], *ys.shape)
            log_likelihood = log_likelihood_fn(outputs, targets).sum(dim=-1)                   # (E, B, T)
            log_likelihood = torch.where(valid[None], log_likelihood, torch.zeros_like(log_likelihood))

            # per-trial Jacobian by the double-backward trick: g(u) = J^T u is linear in u, d(g . v)/du = J v
            u = torch.zeros_like(log_likelihood, requires_grad=True)
            gradients = torch.autograd.grad(log_likelihood, parameters, grad_outputs=u, create_graph=True)
            jacobian = torch.zeros(*log_likelihood.shape, K, dtype=torch.float64)
            column = 0
            for position, module in enumerate(modules):
                for index in indices[module]:
                    direction = [torch.zeros_like(gradient) for gradient in gradients]
                    direction[position][..., index] = 1.
                    jacobian[..., column] = torch.autograd.grad(gradients, u, grad_outputs=direction,
                                                                retain_graph=True)[0].detach().cpu().double()
                    column += 1
            outer = torch.einsum('ebtk,ebtl->ebkl', jacobian, jacobian)                        # (E, B, K, K)
            information.index_add_(1, participants, outer)
            del outputs, log_likelihood, gradients, u
    finally:
        _restore_terms(model, saved)
    return information.numpy(), term_list


def predicted_correlations(information: np.ndarray, include: np.ndarray):
    """Predicted coefficient correlations and term uniqueness from the information.

    Args:
        information: (E, P, K, K) from score_information.
        include: (P, K) bool, the terms each participant's prediction conditions on (e.g. the terms some seed gives
            the participant); a term without any effect on the likelihood is left out as well.

    Returns:
        predicted: (E, P, K, K), NaN where a term is not included
        uniqueness: (E, P, K), NaN where a term is not included
    """
    E, P, K, _ = information.shape
    predicted = np.full((E, P, K, K), np.nan)
    uniqueness = np.full((E, P, K), np.nan)
    for member in range(E):
        for participant in range(P):
            block = information[member, participant]
            scale = np.sqrt(np.diag(block))
            index = np.where(include[participant] & (scale > 0))[0]
            if len(index) == 0:
                continue
            scaled = block[np.ix_(index, index)] / np.outer(scale[index], scale[index])
            inverse = np.linalg.inv(scaled + RIDGE * np.eye(len(index)))
            deviation = np.sqrt(np.diag(inverse))
            predicted[member, participant][np.ix_(index, index)] = inverse / np.outer(deviation, deviation)
            uniqueness[member, participant, index] = 1. / np.diag(inverse)
    return predicted, uniqueness
