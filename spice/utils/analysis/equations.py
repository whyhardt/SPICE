"""The equations of one fitted SPICE model as arrays: participants x terms, one array per module."""

from typing import Dict

from spice.resources.estimator import SpiceEstimator


def get_module_matrices(estimator: SpiceEstimator, experiment: int = 0) -> Dict[str, dict]:
    """Read the equations of all participants from one fitted model.

    T is the number of terms of the module.

    Args:
        estimator (SpiceEstimator): Fitted model with P participants.
        experiment (int): Index of the experiment.

    Returns:
        matrices (Dict[str, dict]): Per module 'values', float (P, T): coefficients, averaged over the ensemble members
            that have the term; 'presence', float (P, T): 1 where more than half of the members have the term, else 0;
            'terms': list of T names; 'available', bool (T,): terms the architecture did not exclude before training.
    """
    coefficients = estimator.get_sindy_coefficients(aggregate=True)     # (P, X, T)
    terms = estimator.get_candidate_terms()
    matrices = {}
    for module in estimator.get_modules():
        # share of the ensemble members with the term: (E, P, X, T) -> (P, T)
        share = estimator.model.sindy_coefficients_presence[module].float().mean(dim=0)[:, experiment]
        # the same for every member and participant: (E, P, X, T) -> (T,)
        available = estimator.model.sindy_coefficients_prior_mask[module][0, 0, experiment]
        matrices[module] = {
            'values': coefficients[module][:, experiment].detach().cpu().numpy(),
            'presence': (share > 0.5).cpu().numpy().astype(float),
            'terms': list(terms[module]),
            'available': available.cpu().numpy().astype(bool),
        }
    return matrices
