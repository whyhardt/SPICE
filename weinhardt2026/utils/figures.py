"""Colours and marks shared by the paper's figures (value colours: spice/utils/plotting.py)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex

from spice.utils.plotting import VALUE_CMAP

# Model families: the comparison models in purple shades (PRGn, the purple end of VALUE_CMAP), SPICE in blue-green shades
MODEL_COLORS = {
    'GRU': to_hex(plt.get_cmap('PRGn')(0.25)),        # light purple
    'Benchmark': to_hex(plt.get_cmap('PRGn')(0.12)),  # purple
    'SPICE-EQ': to_hex(VALUE_CMAP(0.75)),             # blue-green
    'SPICE-RNN': to_hex(VALUE_CMAP(0.64)),            # light blue-green
}


HIGHLIGHT_COLOR = to_hex(VALUE_CMAP(1.))      # yellow end of VALUE_CMAP: marks a selected element


def significance_stars(p: float) -> str:
    """Stars for a p value.

    Args:
        p (float): p value.

    Returns:
        stars (str): '***' (p < .001), '**' (< .01), '*' (< .05), else ''.
    """
    return '*' * int(np.sum(p < np.array([.05, .01, .001])))
