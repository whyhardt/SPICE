---
layout: default
title: Quick Start
nav_order: 3
---

# Quick Start

SPICE needs a table with one row per trial: who (`participant`), which session (`block`), what they chose (`choice`) and what
they got (`reward`). This example simulates one: 20 learners on a two-armed bandit.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
rows = []
for participant in range(20):
    learning_rate, inverse_temperature = rng.uniform(0.2, 0.6), 5.
    for block in (1, 2):
        value, p_reward = np.full(2, 0.5), rng.permutation([0.8, 0.2])
        for trial in range(100):
            p_second = 1 / (1 + np.exp(-inverse_temperature * (value[1] - value[0])))
            choice = int(rng.random() < p_second)
            reward = float(rng.random() < p_reward[choice])
            value[choice] += learning_rate * (reward - value[choice])
            rows.append((participant, block, choice, reward))
pd.DataFrame(rows, columns=['participant', 'block', 'choice', 'reward']).to_csv('bandit.csv', index=False)
```

Now fit SPICE to the first block of every participant and test it on the second:

```python
from spice import SpiceEstimator, csv_to_dataset, split_data_along_blockdim
from spice.precoded.rescorlawagner import SpiceModel, CONFIG

dataset = csv_to_dataset('bandit.csv', df_participant_id='participant', df_block='block',
                         df_choice='choice', df_feedback='reward')
train, test = split_data_along_blockdim(dataset, test_blocks=[2])

estimator = SpiceEstimator(
    spice_class=SpiceModel,
    spice_config=CONFIG,
    n_actions=train.n_actions,
    n_participants=train.n_participants,
    epochs=100,
    ensemble_size=5,
    sindy_refit_epochs=100,
    compiled_forward=False,
    save_path_spice='bandit.pkl',
    verbose=True,
)
estimator.fit(train.xs, train.ys, test.xs, test.ys)

estimator.print_spice_model(participant_id=0)            # the equations of one participant
coefficients = estimator.get_sindy_coefficients()        # {module: coefficients of all participants}

estimator.eval(use_sindy=True)                           # equations; use_sindy=False: the RNN
logits = estimator.predict(test.xs)                      # for the choice after every trial
```

The result is one equation per module and participant, for example

```
value_reward_chosen[t+1] = -0.341 1 + 0.449 value_reward_chosen[t] + 1.683 reward + 0.887 reward^2
```

`reward` is 0 or 1 here, so `reward^2` is the same signal. In your own model you can leave such terms out
(`BaseModel.mask_redundant_terms`).

These settings are small, to try things out. For real data use more epochs (the paper: 1000) and ten ensemble members; a GPU
helps (`device=torch.device('cuda')`).

## Next steps

- [API](api.html): the main classes and functions
- [How SPICE is trained, and all settings](https://github.com/whyhardt/SPICE/blob/main/docs/training.md)
- [How to design your own model](https://github.com/whyhardt/SPICE/blob/main/docs/guidelines_polynomial_amenable_architectures.md)
