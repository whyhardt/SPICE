"""kolff2025: the benchmark and the GRU (both group models), and behavior generation."""

from typing import Any

import torch
from sklearn.linear_model import LogisticRegression

from spice import SpiceDataset

from weinhardt2026.utils.benchmarking_gru import GRUModel
from weinhardt2026.studies.kolff2025.data_kolff2025 import ADDITIONAL_INPUTS, COL_TARGET_MASK, N_ACTIONS, scored_targets


# columns of xs: the partner's and the participant's own act, one indicator per category
COLUMNS_PARTNER = {name.removeprefix('partner_'): N_ACTIONS + index
                   for index, name in enumerate(ADDITIONAL_INPUTS) if name.startswith('partner_')}
COLUMNS_SELF = {name.removeprefix('self_'): N_ACTIONS + index
                for index, name in enumerate(ADDITIONAL_INPUTS) if name.startswith('self_') and name != 'self_acts_next'}


# -------------------------------------------------------------------------------------------
# BENCHMARK: LAG-1 LOGISTIC REGRESSION (GROUP MODEL)
# -------------------------------------------------------------------------------------------

class LogisticRegressionModel(torch.nn.Module):
    """Baseline: logit P(groom next) = w . acts(t) + b, one model for all apes.

    The inputs are the 12 act indicators of the current event (the partner's and the participant's category), the same
    acts the SPICE model sees but without memory beyond the current event.
    """

    def __init__(self, n_participants: int = 1):
        """Create the weights, shared by all participants.

        Args:
            n_participants (int): Number of participants; only stored.
        """
        super().__init__()
        self.n_participants = n_participants
        self.columns = [*COLUMNS_PARTNER.values(), *COLUMNS_SELF.values()]
        self.weight = torch.nn.Parameter(torch.zeros(len(self.columns)))
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def acts(self, xs: torch.Tensor) -> torch.Tensor:
        """Read the predictors: the partner's and the participant's acts.

        Args:
            xs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset.

        Returns:
            acts (torch.Tensor, float, (B, T, n_columns)): Indicators; NaN is 0.
        """
        return xs[:, :, 0, self.columns].nan_to_num(0.)

    def forward(self, xs: torch.Tensor, prev_state: Any = None) -> tuple[torch.Tensor, None]:
        """Predict whether the participant's next act is grooming.

        Args:
            xs (torch.Tensor, float, (B, T, 1, F)): Input features.
            prev_state (Any): Ignored (the model has no state).

        Returns:
            logits (torch.Tensor, float, (B, T, 1, 2)): Logits of [not groom, groom]; NaN where padded.
            state (None): No state.
        """
        logit_groom = self.acts(xs) @ self.weight + self.bias                              # (B, T)
        logits = torch.stack((torch.zeros_like(logit_groom), logit_groom), dim=-1)         # (B, T, 2)
        logits = torch.where(torch.isnan(xs[:, :, 0, :1]), float('nan'), logits)
        return logits.unsqueeze(2), None

    def count_parameters(self) -> int:
        """Count the free parameters: the weights and the intercept.

        Returns:
            n_parameters (int): Number of parameters.
        """
        return len(self.columns) + 1


@torch.no_grad()
def fit_benchmark(dataset_train: SpiceDataset, seed: int = 0) -> LogisticRegressionModel:
    """Fit a nearly unpenalized (C = 1e4) logistic regression on the scored events.

    Args:
        dataset_train (SpiceDataset, xs: (B, T, 1, F), ys: (B, T, 1, 3)): Training data.
        seed (int): Not used: the problem is convex, so a seed would change nothing.

    Returns:
        model (LogisticRegressionModel): The fitted model.
    """
    model = LogisticRegressionModel()
    ys = scored_targets(dataset_train.ys)[:, :, 0]
    scored = ~torch.isnan(ys[..., 0])
    regression = LogisticRegression(C=1e4, max_iter=10000).fit(model.acts(dataset_train.xs)[scored].numpy(), ys[scored][:, 1].numpy())
    model.weight.copy_(torch.tensor(regression.coef_[0], dtype=torch.float32))
    model.bias.copy_(torch.tensor(regression.intercept_[0], dtype=torch.float32))
    return model


# -------------------------------------------------------------------------------------------
# GRU WITH THE SPICE MODEL'S INPUTS
# -------------------------------------------------------------------------------------------

class ModelInputGRU(GRUModel):
    """GRU (no participant embedding) that sees what the SPICE model sees.

    The input columns are ADDITIONAL_INPUTS without the last one (the target mask, which
    is future information); the choice input (a duplicate of the participant's own grooming) is zeroed.
    """

    def __init__(self, hidden_size: int = 8, **kwargs):
        """Create the GRU.

        Args:
            hidden_size (int): Hidden units.
            **kwargs (Any): Further arguments of ``GRUModel``.
        """
        super().__init__(n_actions=N_ACTIONS, additional_inputs=len(ADDITIONAL_INPUTS) - 1,
                         n_reward_features=0, hidden_size=hidden_size, **kwargs)

    def forward(self, inputs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict whether the next act is grooming. The choice column, a duplicate of the participant's own grooming,
        is set to 0.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features, xs of a SpiceDataset; not changed.
            state (torch.Tensor | None, (1, B, hidden_size)): Hidden state to start from. None: 0.

        Returns:
            logits (torch.Tensor, float, (B, T, 1, 2)): Logits of [not groom, groom].
            state (torch.Tensor, float, (1, B, hidden_size)): Hidden state after the last event.
        """
        inputs = inputs.clone()
        inputs[..., :self.n_actions] = 0.
        return super().forward(inputs, state)


# -------------------------------------------------------------------------------------------
# GENERATIVE BENCHMARKING: CLOSED LOOP ON THE PARTICIPANT'S OWN GROOMING
# -------------------------------------------------------------------------------------------

@torch.no_grad()
def generate_behavior(model: Any, dataset: SpiceDataset) -> SpiceDataset:
    """Simulate the participant's grooming in replayed interactions.

    The models predict only whether the participant's next act is grooming, so only that decision is closed-loop: the
    partner's acts and the timing of the participant's acts (whether it acts at an event, `self_acts_next`) are replayed
    from the real interaction. Wherever the participant acts at event t+1, its act is drawn from the model's P(groom)
    after event t: grooming, or else its real act if that was not grooming, or a non-grooming category drawn from the
    participants' observed non-grooming acts if it was. The participant's act at the first event is replayed. Sampled
    acts feed back into the model's inputs (self_*) and the choice columns.

    Args:
        model (Any): Fitted model; for SPICE one ensemble member (``models.EnsembleMember``).
        dataset (SpiceDataset, xs: (n_sessions, n_trials, 1, F)): Real sessions.

    Returns:
        dataset_sim (SpiceDataset, as `dataset`): Simulated sessions.
    """
    device = model.device if hasattr(model, 'device') else next(model.parameters()).device
    columns_self = list(COLUMNS_SELF.values())
    index_groom = list(COLUMNS_SELF).index('groom')
    n_sessions, n_trials = dataset.xs.shape[:2]
    valid = ~torch.isnan(dataset.xs[:, :, 0, 0])
    acts_real = dataset.xs[:, :, 0, columns_self].nan_to_num(0.)          # (S, T, 6) one-hot, 0 = no act
    acts_next = dataset.xs[:, :, 0, COL_TARGET_MASK].nan_to_num(0.) == 1    # participant acts at t+1

    # distribution of the observed non-grooming acts
    counts = acts_real[valid].sum(dim=0)
    counts[index_groom] = 0.
    p_other = counts / counts.sum()

    xs_sim = dataset.xs.clone()
    ys_sim = dataset.ys.clone()
    acts = acts_real[:, 0].clone()
    state = None
    for t in range(n_trials):
        xs_t = xs_sim[:, t].clone()
        xs_t[:, 0, columns_self] = acts
        groom = acts[:, index_groom]
        xs_t[:, 0, :N_ACTIONS] = torch.stack((1 - groom, groom), dim=-1)
        xs_t[~valid[:, t]] = 0.
        xs_sim[:, t] = xs_t

        logits, state = model(xs_t[:, None].to(device), state)
        if logits.dim() == 5:                                    # BaseModel: (E, B, T, W, A)
            logits = logits.mean(dim=0)
        p_groom = torch.softmax(logits[:, -1, 0, :N_ACTIONS].float().cpu(), dim=-1)[:, 1].nan_to_num(0.5)
        groom_next = torch.bernoulli(p_groom)

        if t + 1 < n_trials:
            real_next = acts_real[:, t + 1]
            other = torch.nn.functional.one_hot(torch.multinomial(p_other, n_sessions, replacement=True), len(columns_self)).float()
            not_groom = torch.where(real_next[:, index_groom:index_groom + 1] == 1, other, real_next)
            acts = torch.where(groom_next[:, None] == 1, torch.nn.functional.one_hot(torch.tensor(index_groom), len(columns_self)).float(), not_groom)
            acts = acts * acts_next[:, t, None]
            ys_sim[:, t, 0, :N_ACTIONS] = torch.stack((1 - acts[:, index_groom], acts[:, index_groom]), dim=-1)

    xs_sim[~valid] = float('nan')
    ys_sim[~valid] = float('nan')
    return SpiceDataset(xs_sim, ys_sim, n_reward_features=0)
