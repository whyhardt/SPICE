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

from spice import BaseModel, SpiceDataset, SpiceEstimator

RIDGE = 1e-10  # relative to the unit diagonal: keeps the inverse finite for exactly collinear scores


def discrete_log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Log probability of the chosen actions.

    Args:
        logits (torch.Tensor, float, (..., A)): Logits.
        targets (torch.Tensor, float, (..., A)): One-hot choices; NaN counts as 0.

    Returns:
        log_likelihood (torch.Tensor, float, (...)): Log probability per trial; 0 without a target.
    """
    return (torch.log_softmax(logits, dim=-1) * targets.nan_to_num(0.)).sum(dim=-1)


def _open_terms(model: BaseModel, terms: Dict[str, List[str]]) -> dict:
    """Make the given terms present in all equations. Coefficients of absent terms are set to 0 first, so the model's
    outputs do not change.

    Args:
        model (BaseModel): Model; changed in place.
        terms (Dict[str, List[str]], {module: terms}): Terms to open.

    Returns:
        saved (dict, {module: two tensors (E, P, X, n_terms)}): Coefficients and masks before the change, for
            ``_restore_terms``.
    """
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


def _restore_terms(model: BaseModel, saved: dict):
    """Undo ``_open_terms``.

    Args:
        model (BaseModel): Model; changed in place.
        saved (dict, {module: two tensors (E, P, X, n_terms)}): Result of ``_open_terms``.
    """
    with torch.no_grad():
        for module, (coefficients, presence) in saved.items():
            model.sindy_coefficients[module].data.copy_(coefficients)
            model.sindy_coefficients_presence[module].copy_(presence)


def score_information(estimator: SpiceEstimator, dataset: SpiceDataset, terms: Dict[str, List[str]],
                      log_likelihood_fn: Optional[Callable] = None,
                      chunk_size: int = 128) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Information about the coefficients in the data, per ensemble member and participant: F = sum over trials of J
    J^T, with J the gradient of a trial's log likelihood with respect to the coefficients.

    Args:
        estimator (SpiceEstimator): Fitted estimator; its equations are used.
        dataset (SpiceDataset, xs: (B, T, W, F)): Data it was fitted to; NaN marks padded trials.
        terms (Dict[str, List[str]], {module: terms}): Terms to include, in the order of the returned axes.
        log_likelihood_fn (Optional[Callable]): (outputs (E, B, T, W, A), targets (E, B, T, W, Y)) -> (E, B, T, W).
            None: ``discrete_log_likelihood``.
        chunk_size (int): Sessions per forward pass (sessions are independent).

    Returns:
        information (np.ndarray, float, (E, P, K, K)): Information matrices of the K terms.
        term_list (list[tuple[str, str]], K entries): (module, term) in the order of the matrices.
    """
    log_likelihood_fn = log_likelihood_fn or discrete_log_likelihood
    model = estimator.model
    modules = [module for module in terms if terms[module]]
    candidate_terms = model.get_candidate_terms()
    # per module the positions of its terms in the library, and all terms in the order of K
    indices, term_list = {}, []
    for module in modules:
        indices[module] = []
        for term in terms[module]:
            indices[module].append(candidate_terms[module].index(term))
            term_list.append((module, term))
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


def predicted_correlations(information: np.ndarray, include: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlations of the coefficients and uniqueness of the terms that follow from the information.

    Args:
        information (np.ndarray, float, (E, P, K, K)): Result of ``score_information``.
        include (np.ndarray, bool, (P, K)): Terms each participant's prediction conditions on (e.g. those some seed
            gives the participant); a term without any effect on the likelihood is left out as well.

    Returns:
        predicted (np.ndarray, float, (E, P, K, K)): Predicted correlations; NaN where a term is not included.
        uniqueness (np.ndarray, float, (E, P, K)): Share of a term's information that no other term explains; NaN where
            a term is not included.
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
