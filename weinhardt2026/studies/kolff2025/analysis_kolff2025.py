"""kolff2025: settings of the paper analyses (weinhardt2026/utils/studies.py)."""

import numpy as np

from spice import SpiceDataset
from weinhardt2026.studies.kolff2025.benchmarking_kolff2025 import COLUMNS_PARTNER, COLUMNS_SELF
from weinhardt2026.utils.statistics import MIN_COUNT, Panel, PredictiveChecks, ratio
from weinhardt2026.utils.study import SimulatedData


# -------------------------------------------------------------------------------------------
# POSTERIOR PREDICTIVE CHECKS (analysis/evaluation/run_posterior_predictive.py)
# -------------------------------------------------------------------------------------------

# Decision events: the focal ape acts, from the second event on; groom = its act is grooming (the partner's acts are
# replayed).

def counts(dataset: SpiceDataset, bins: dict) -> dict:
    """P(groom) at the participant's own acts, overall and after given acts of the partner or itself; and the number of
    own acts before the first grooming.

    Args:
        dataset (SpiceDataset, xs: (n_sessions, n_events, 1, F)): Real or simulated data.
        bins (dict): Not used (no bins).

    Returns:
        counts (dict, {statistic: two arrays (n_sessions,)}): Numerator and denominator of every statistic.
    """
    xs = dataset.xs[:, :, 0].numpy()
    valid = ~np.isnan(xs[..., 0])
    own = np.nan_to_num(xs[..., list(COLUMNS_SELF.values())])
    partner = np.nan_to_num(xs[..., list(COLUMNS_PARTNER.values())])
    category = {name: index for index, name in enumerate(COLUMNS_SELF)}

    decision = np.zeros_like(valid)
    decision[:, 1:] = valid[:, 1:] & (own[:, 1:].sum(axis=-1) > 0)
    groom = np.where(decision, own[..., category['groom']], np.nan)
    previous_partner = np.zeros_like(partner)
    previous_partner[:, 1:] = partner[:, :-1]
    previous_own_groom = np.zeros_like(valid)
    previous_own_groom[:, 1:] = own[:, :-1, category['groom']] == 1

    groomed = groom == 1
    first = groomed.argmax(axis=1)
    acts_before = np.cumsum(decision, axis=1) - decision
    any_groom = groomed.any(axis=1)
    latency = np.where(any_groom, acts_before[np.arange(len(first)), first], 0.)
    return {
        'p_groom': ratio(groom, decision),
        'groom_partner_solicitation': ratio(groom, previous_partner[..., category['grooming_solicitation']] == 1),
        'groom_partner_preparation': ratio(groom, (previous_partner[..., category['reposition_body']] == 1)
                                            | (previous_partner[..., category['grooming_process']] == 1)),
        'groom_partner_groom': ratio(groom, previous_partner[..., category['groom']] == 1),
        'groom_own_groom': ratio(groom, previous_own_groom),
        'first_groom_latency': (latency, any_groom.astype(float)),
    }


def panels(bins: dict) -> list[Panel]:
    """Panels of the statistics.

    Args:
        bins (dict): Not used (no bins).

    Returns:
        panels (list[Panel], one entry per panel): Panels in the order of the figure.
    """
    return [
        Panel('p_groom', 'P(Groom)'),
        Panel('groom_partner_solicitation', 'P(Groom | Partner Solicited)', min_count=MIN_COUNT),
        Panel('groom_partner_preparation', 'P(Groom | Partner Prepared)', min_count=MIN_COUNT),
        Panel('groom_partner_groom', 'P(Groom | Partner Groomed)', min_count=MIN_COUNT),
        Panel('groom_own_groom', 'P(Groom | Own Groom)', min_count=MIN_COUNT),
        Panel('first_groom_latency', 'Own Acts Before First Groom'),
    ]


PREDICTIVE_CHECKS = PredictiveChecks(counts=counts, panels=panels)


# -------------------------------------------------------------------------------------------
# SIMULATED DATASETS (analysis/validation/model_identification/generate_datasets.py)
# -------------------------------------------------------------------------------------------

# the partner's acts and the timing are replayed
SIMULATED_DATA = SimulatedData(inputs=tuple(f'self_{act}' for act in COLUMNS_SELF))
