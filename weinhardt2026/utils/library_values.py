"""RMS of the candidate terms' library values along a model's own trajectories: |coefficient| x RMS is a term's effect size."""

import numpy as np
import torch

from spice import BaseModel
from spice.resources.sindy_differentiable import compute_polynomial_library
from spice.resources.spice_utils import SpiceSignals


class TrackedTrials:
    """The trial indices of a forward pass; records the current trial while the model iterates over them."""

    def __init__(self, trials: torch.Tensor, context: dict):
        """Wrap the trials of a forward loop so that the current trial is known outside of it.

        Args:
            trials (torch.Tensor, int, (T,)): Trials of the loop.
            context (dict): Receives the current trial as context['trial'].
        """
        self.trials, self.context = trials, context

    def __iter__(self):
        """Go through the trials and record each one.

        Yields:
            trial (torch.Tensor, int, scalar): Next trial.
        """
        for trial in self.trials:
            self.context['trial'] = int(trial)
            yield trial

    def __len__(self) -> int:
        """Number of trials.

        Returns:
            n_trials (int): Number of trials.
        """
        return len(self.trials)

    def __getitem__(self, index: int | slice) -> torch.Tensor:
        """Select trials without recording them.

        Args:
            index (int | slice): Trial(s).

        Returns:
            trials (torch.Tensor, int): Selected trial(s).
        """
        return self.trials[index]


@torch.no_grad()
def term_library_rms(model: BaseModel, inputs: torch.Tensor) -> dict[str, np.ndarray]:
    """Size of every library term: root mean square of its value along the model's own trajectories of the equations,
    over valid trials and updated items. Works on any BaseModel, e.g. a simulated Q-learning model.

    Args:
        model (BaseModel): Model; three of its methods are replaced during the run and restored afterwards.
        inputs (torch.Tensor, float, (B, T, 1, F)): Input features.

    Returns:
        rms (dict[str, np.ndarray], float, (E, P, n_terms) per module): Root mean square of every term.
    """
    model.eval(use_sindy=True)
    inputs = inputs.to(next(iter(model.sindy_coefficients.values())).device)
    valid_trials = ~inputs[:, :, :, 0].isnan().all(dim=2)  # (B, T)
    n_members, n_participants = model.ensemble_size, model.n_participants
    squares, counts, context = {}, {}, {'trial': 0, 'mask': None}
    init_forward_pass, call_module, forward_sindy = model.init_forward_pass, model.call_module, model.forward_sindy

    def tracked_init_forward_pass(inputs: torch.Tensor, state: dict[str, torch.Tensor] | None) -> SpiceSignals:
        """The model's init_forward_pass; the trial loop additionally records the current trial in `context`.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F)): Input features.
            state (dict[str, torch.Tensor] | None): Memory states to start from.

        Returns:
            signals (SpiceSignals): Signals with tracked trials.
        """
        signals = init_forward_pass(inputs, state)
        signals.trials = TrackedTrials(signals.trials, context)
        return signals

    def tracked_call_module(*args, **kwargs) -> torch.Tensor:
        """The model's call_module; remembers the action mask of the call for ``tracked_forward_sindy``.

        Args:
            *args (Any): Arguments of call_module.
            **kwargs (Any): Arguments of call_module.

        Returns:
            next_value (torch.Tensor, float, (W, E, B, I)): Next value of the module.
        """
        context['mask'] = kwargs.get('action_mask', args[2] if len(args) > 2 else None)
        return call_module(*args, **kwargs)

    def tracked_forward_sindy(h_current: torch.Tensor, key_module: str, participant_ids: torch.Tensor,
                              experiment_ids: torch.Tensor, controls: torch.Tensor,
                              polynomial_degree: int) -> torch.Tensor:
        """The model's forward_sindy; before it runs, the values of the module's library terms are added up.

        Args:
            h_current (torch.Tensor, float, (W, E, B, I)): Current state.
            key_module (str): Name of the module.
            participant_ids (torch.Tensor, int, (E, B)): Participant of every session.
            experiment_ids (torch.Tensor, int, (E, B)): Experiment of every session.
            controls (torch.Tensor, float, (W, E, B, I, n_controls)): Input signals.
            polynomial_degree (int): Highest polynomial degree.

        Returns:
            h_next_sindy (torch.Tensor, float, (W, E, B, I)): Next state.
        """
        n_within, _, n_batch, n_items = h_current.shape
        library = compute_polynomial_library(
            h_current.reshape(n_within, n_members * n_batch, n_items),
            controls.reshape(n_within, n_members * n_batch, n_items, -1),
            degree=polynomial_degree,
            feature_names=model.sindy_specs[key_module]['input_names'],
            library=model.sindy_candidate_terms[key_module],
        ).reshape(n_members, n_batch, n_items, -1)
        mask = context['mask']
        if mask is None:
            mask = torch.ones(n_members, n_batch, n_items, device=library.device)
        elif mask.dim() >= 4:
            mask = mask[-1]
        weight = (mask == 1).float() * valid_trials[:, context['trial']].view(1, n_batch, 1).float()
        if key_module not in squares:
            squares[key_module] = torch.zeros(n_members, n_participants, library.shape[-1], device=library.device)
            counts[key_module] = torch.zeros(n_members, n_participants, device=library.device)
        square = (library ** 2 * weight.unsqueeze(-1)).sum(dim=2)  # (E, B, terms)
        for member in range(n_members):
            squares[key_module][member].index_add_(0, participant_ids[member], square[member])
            counts[key_module][member].index_add_(0, participant_ids[member], weight[member].sum(dim=-1))
        return forward_sindy(h_current, key_module, participant_ids, experiment_ids, controls, polynomial_degree)

    model.init_forward_pass, model.call_module, model.forward_sindy = (
        tracked_init_forward_pass, tracked_call_module, tracked_forward_sindy)
    try:
        model(inputs)
    finally:
        del model.init_forward_pass, model.call_module, model.forward_sindy  # back to the class methods
    return {module: (squares[module] / counts[module].clamp_min(1).unsqueeze(-1)).sqrt().cpu().numpy() for module in squares}
