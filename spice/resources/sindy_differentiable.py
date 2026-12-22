"""
Differentiable SINDy implementation in PyTorch for end-to-end training.
Based on SINDy-SHRED approach: sparse coefficients learned during RNN training.
"""

import torch
from typing import List, Iterable
from itertools import combinations_with_replacement


def compute_library_size(n_features: int, degree: int) -> int:
    """Number of terms of a polynomial library.

    Args:
        n_features (int): Number of input features (state and controls).
        degree (int): Highest polynomial degree.

    Returns:
        size (int): Number of terms, including the constant.
    """
    size = 0
    for d in range(degree + 1):
        # Number of d-degree monomials from n_features
        size += len(list(combinations_with_replacement(range(n_features), d)))
    return size


def get_library_feature_names(feature_names: List[str], degree: int) -> List[str]:
    """Names of the terms of a polynomial library.

    Args:
        feature_names (List[str], n_features entries): Names of the input features.
        degree (int): Highest polynomial degree.

    Returns:
        library_names (List[str], n_terms entries): Term names, by degree, e.g. ['1', 'x', 'u', 'x^2', 'x*u', 'u^2'].
    """
    n_features = len(feature_names)
    library_names = []

    for d in range(degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            if len(combo) == 0:
                library_names.append('1')
            else:
                term_parts = []
                feature_counts = {}
                for idx in combo:
                    feature_counts[idx] = feature_counts.get(idx, 0) + 1

                for idx, count in sorted(feature_counts.items()):
                    if count == 1:
                        term_parts.append(feature_names[idx])
                    else:
                        term_parts.append(f"{feature_names[idx]}^{count}")

                library_names.append('*'.join(term_parts))

    return library_names


def get_polynomial_degree_from_term(term: str) -> int:
    """Polynomial degree of a library term.

    Args:
        term (str): Name of the term, e.g. '1', 'x', 'x^2', 'x*u' or 'x^2*u'.

    Returns:
        degree (int): Sum of the exponents; 0 for the constant '1'.
    """
    # Constant term
    if term == '1':
        return 0

    # Default degree for single variable terms without exponent
    degree = 1

    # Count multiplicative terms (separated by '*')
    if '*' in term:
        parts = term.split('*')
        degree = 0
        for part in parts:
            # Check if this part has an exponent
            if '^' in part:
                # Extract the number after '^'
                exponent = int(part.split('^')[1])
                degree += exponent
            else:
                # Single variable without exponent contributes degree 1
                degree += 1
    else:
        # Single term, check for exponent
        if '^' in term:
            degree = int(term.split('^')[1])
        else:
            degree = 1

    return degree


def get_library_term_degrees(library_names: List[str]) -> List[int]:
    """Polynomial degree of every term of a library.

    Args:
        library_names (List[str], n_terms entries): Term names.

    Returns:
        degrees (List[int], n_terms entries): Degree of each term, e.g. [0, 1, 1, 2, 2, 2].
    """
    return [get_polynomial_degree_from_term(term) for term in library_names]


def precompute_library_structure(
    feature_names: List[str],
    library: List[str],
) -> dict:
    """Parse the names of the library terms once and group the terms by type, so that each type can be computed in one
    vectorized step:

        - bias: the constant '1'
        - linear: one feature with exponent 1 (indexing only)
        - power: one feature with another exponent
        - interaction: product of two or more features with exponent 1
        - general: anything else (products with exponents)

    Args:
        feature_names (List[str], n_features entries): Names of the input features.
        library (List[str], n_terms entries): Term names.

    Returns:
        structure (dict): Number of terms and, for each type, the indices of its terms and features.
    """
    bias_indices = []

    # Vectorizable groups: (library_index, feature_index) pairs
    linear_lib_idx = []
    linear_feat_idx = []

    power_terms = []       # (lib_idx, feat_idx, exponent)
    interaction_terms = [] # (lib_idx, [feat_idx1, feat_idx2, ...])
    general_terms = []     # (lib_idx, [(feat_idx, exp), ...])

    for index_term, term in enumerate(library):
        if term == '1':
            bias_indices.append(index_term)
            continue

        factors = []
        for tp in term.split('*'):
            tp_pow = tp.split('^')
            feat_idx = feature_names.index(tp_pow[0])
            exp = float(tp_pow[-1]) if len(tp_pow) > 1 else 1.0
            factors.append((feat_idx, exp))

        if len(factors) == 1:
            fi, exp = factors[0]
            if exp == 1.0:
                linear_lib_idx.append(index_term)
                linear_feat_idx.append(fi)
            else:
                power_terms.append((index_term, fi, exp))
        else:
            # Check if all exponents are 1 (pure interaction)
            if all(exp == 1.0 for _, exp in factors):
                interaction_terms.append((index_term, [fi for fi, _ in factors]))
            else:
                general_terms.append((index_term, factors))

    return {
        'n_terms': len(library),
        'bias_indices': bias_indices,
        'linear_lib_idx': linear_lib_idx,
        'linear_feat_idx': linear_feat_idx,
        'power_terms': power_terms,
        'interaction_terms': interaction_terms,
        'general_terms': general_terms,
    }


# Module-level cache: (tuple(feature_names), tuple(library)) -> precomputed structure
_library_structure_cache: dict = {}


def compute_polynomial_library(
    x: torch.Tensor,
    controls: torch.Tensor,
    degree: int,
    feature_names: Iterable[str],
    library: Iterable[str],
) -> torch.Tensor:
    """Values of all library terms, differentiable. B*E stands for batch times ensemble, folded into one dimension.

    Args:
        x (torch.Tensor, float, (W, B*E, I)): State values.
        controls (torch.Tensor, float, (W, B*E, I, n_controls)): Input signals.
        degree (int): Highest polynomial degree.
        feature_names (Iterable[str], n_controls + 1 entries, or n_controls without the state): Names of the input
            features.
        library (Iterable[str], n_terms entries): Term names.

    Returns:
        library_values (torch.Tensor, float, (W, B*E, I, n_terms)): Value of each term.

    Raises:
        ValueError: If the number of feature names fits neither the controls nor the controls plus the state.
    """

    x_expanded = x.unsqueeze(-1)
    if len(feature_names) == controls.shape[-1]:
        features = controls
    elif len(feature_names) > controls.shape[-1]:
        if len(feature_names) == controls.shape[-1]+1:
            features = torch.cat([x_expanded, controls], dim=-1)
        else:
            raise ValueError(f"Size of feature names ({len(feature_names)}) must be size of control features ({controls.shape[-1]}) + 1")
    else:
        raise ValueError(f"Size of feature names ({len(feature_names)}) must be at least of size of control features ({controls.shape[-1]})")

    # Look up or build the cached term structure (avoids per-call string parsing)
    cache_key = (tuple(feature_names), tuple(library))
    if cache_key not in _library_structure_cache:
        _library_structure_cache[cache_key] = precompute_library_structure(
            list(feature_names), list(library),
        )
    structure = _library_structure_cache[cache_key]

    library_values = torch.zeros((*features.shape[:-1], structure['n_terms']), device=x.device)

    if degree > 0:
        # Bias terms: single write
        for idx in structure['bias_indices']:
            library_values[..., idx] = 1.0

        # Linear terms: one batched gather (e.g. x, c1, c2, c3 → 1 kernel)
        if structure['linear_lib_idx']:
            library_values[..., structure['linear_lib_idx']] = features[..., structure['linear_feat_idx']]

        # Power terms: individual pow calls (rare — only x^2, c^3, etc.)
        for lib_idx, feat_idx, exp in structure['power_terms']:
            library_values[..., lib_idx] = torch.pow(features[..., feat_idx], exp)

        # Interaction terms (exp=1 products): vectorized where possible
        # Group by number of factors for batched computation
        if structure['interaction_terms']:
            # Degree-2 interactions: one gather-multiply (e.g. x*c1, x*c2, c1*c2 → 2 kernels)
            deg2_lib = [t[0] for t in structure['interaction_terms'] if len(t[1]) == 2]
            deg2_left = [t[1][0] for t in structure['interaction_terms'] if len(t[1]) == 2]
            deg2_right = [t[1][1] for t in structure['interaction_terms'] if len(t[1]) == 2]
            if deg2_lib:
                library_values[..., deg2_lib] = features[..., deg2_left] * features[..., deg2_right]

            # Higher-degree interactions: loop (rare with degree≤2)
            for lib_idx, feat_indices in structure['interaction_terms']:
                if len(feat_indices) != 2:
                    val = features[..., feat_indices[0]]
                    for fi in feat_indices[1:]:
                        val = val * features[..., fi]
                    library_values[..., lib_idx] = val

        # General terms (mixed exponents in products): loop
        for lib_idx, factors in structure['general_terms']:
            fi0, exp0 = factors[0]
            val = torch.pow(features[..., fi0], exp0) if exp0 != 1.0 else features[..., fi0]
            for fi, exp in factors[1:]:
                val = val * (torch.pow(features[..., fi], exp) if exp != 1.0 else features[..., fi])
            library_values[..., lib_idx] = val

    return library_values
