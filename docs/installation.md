---
layout: default
title: Installation
nav_order: 2
---

# Installation

SPICE needs Python 3.11 or later. Its dependencies (PyTorch, NumPy, pandas, SciPy, scikit-learn, Matplotlib, tqdm) are
installed with it; the versions are in `pyproject.toml`.

```bash
pip install autospice
```

From source, in editable mode:

```bash
git clone https://github.com/whyhardt/SPICE.git
cd SPICE
pip install -e .            # the package
pip install -e ".[paper]"   # also what the analyses of the paper (weinhardt2026/) need
pip install -e ".[dev]"     # also the tests: pytest
```

Check the installation:

```python
from spice import SpiceEstimator
```

If something does not work, please open an issue on [GitHub](https://github.com/whyhardt/SPICE/issues).
