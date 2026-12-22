
import os
import math
import time
import numpy as np
import gc
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, Tuple
import shutil

from .model import BaseModel
from .spice_utils import SpiceDataset
from .sindy_differentiable import get_library_term_degrees


def _get_terminal_width() -> int:
    """Width of the terminal.

    Returns:
        width (int): Number of columns; 160 if it cannot be determined.
    """
    try:
        terminal_width = shutil.get_terminal_size().columns
    except:
        terminal_width = 160
    return terminal_width

def _check_cuda_oom(exception: Exception) -> bool:
    """Is the error something other than running out of GPU memory? Such errors are raised again by the callers, the
    others lead to a retry with a smaller batch.

    Args:
        exception (Exception): Caught error.

    Returns:
        is_other_error (bool): True for a RuntimeError that does not report missing GPU memory.
    """
    return isinstance(exception, RuntimeError) and "out of memory" not in str(exception) and "CUBLAS_STATUS_ALLOC_FAILED" not in str(exception)

def _expand_ensemble(x: torch.Tensor, ensemble_size: int) -> torch.Tensor:
    """Add the ensemble dimension as a view (stride 0 along E): all members share one copy of the data.

    Args:
        x (torch.Tensor, float, (B, T, W, F)): Data.
        ensemble_size (int): Number of ensemble members E.

    Returns:
        x_expanded (torch.Tensor, float, (E, B, T, W, F)): View on x.
    """
    return x.unsqueeze(0).expand(ensemble_size, *x.shape)

def _is_shared_ensemble(x: torch.Tensor) -> bool:
    """Do the ensemble members share one copy of the data (a view made by ``_expand_ensemble``)?

    Args:
        x (torch.Tensor, any, (E, ...)): Data.

    Returns:
        is_shared (bool): True for shared data.
    """
    return x.shape[0] > 1 and x.stride(0) == 0

def _select_sessions(x: torch.Tensor, session_idx: torch.Tensor) -> torch.Tensor:
    """Select sessions; shared data stays shared instead of becoming one copy per member.

    Args:
        x (torch.Tensor, float, (E, B, T, W, F)): Data.
        session_idx (torch.Tensor, int, (n_selected,)): Indices of the sessions.

    Returns:
        x_selected (torch.Tensor, float, (E, n_selected, T, W, F)): Data of these sessions.
    """
    if _is_shared_ensemble(x):
        return x[:1, session_idx].expand(x.shape[0], -1, -1, -1, -1)
    return x[:, session_idx]

def _free_after_oom(model: BaseModel) -> None:
    """Free the memory of a failed attempt before retrying with a smaller batch. Call it after the except block: until
    that is left, the exception's traceback keeps the attempt's tensors alive.

    Args:
        model (BaseModel): Model of the failed attempt; its gradients and state are dropped.
    """
    model.zero_grad(set_to_none=True)
    model.state = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _flatten_samples(x: torch.Tensor) -> torch.Tensor:
    """Fold sessions, trials and within-trial steps into one dimension of samples; shared data stays shared instead of
    becoming one copy per member.

    Args:
        x (torch.Tensor, float, (E, a, b, c, F)): Data.

    Returns:
        x_flat (torch.Tensor, float, (E, a*b*c, F)): Samples.
    """
    if _is_shared_ensemble(x):
        return x[:1].reshape(1, -1, x.shape[-1]).expand(x.shape[0], -1, -1)
    return x.reshape(x.shape[0], -1, x.shape[-1])

def _select_samples(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Select samples; shared data stays shared.

    Args:
        x (torch.Tensor, any, (E, N, ...)): Samples.
        keep (torch.Tensor, bool, (N,)): Samples to keep.

    Returns:
        x_selected (torch.Tensor, as x, (E, n_kept, ...)): Kept samples.
    """
    if _is_shared_ensemble(x):
        return x[:1, keep.to(x.device)].expand(x.shape[0], *([-1] * (x.dim() - 1)))
    return x[:, keep.to(x.device)]

def _to_device(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move data to a device; shared data is moved once and expanded again instead of becoming one copy per member.

    Args:
        x (torch.Tensor, float, (E, B, T, W, F)): Data.
        device (torch.device): Target device.

    Returns:
        x (torch.Tensor, float, (E, B, T, W, F)): Data on the device.
    """
    if _is_shared_ensemble(x):
        return x[:1].to(device).expand_as(x)
    return x.to(device)

def _split_into_subblocks(xs: torch.Tensor, ys: torch.Tensor, n_trials: int, n_warmup: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cut the sessions into sub-blocks for Stage 1.

    Every session is cut into consecutive blocks of n_trials trials; each block is preceded by the n_warmup trials
    before it (fewer at the start of the session) and padded with NaN trials to the common length. The warm-up trials
    have NaN targets, so only the block's own trials count in the loss (mask_missing_targets). Blocks without any target
    are dropped. Shared data (``_expand_ensemble``) stays shared.

    Args:
        xs (torch.Tensor, float, (E, B, T, W, F)): Input features.
        ys (torch.Tensor, float, (E, B, T, W, A)): Targets.
        n_trials (int): Trials per sub-block.
        n_warmup (int): Warm-up trials before every sub-block.

    Returns:
        xs_sub (Tuple[torch.Tensor, torch.Tensor], float, (E, B_sub, n_warmup + n_trials, W, F)): Input features of the
            sub-blocks.
        ys_sub (Tuple[torch.Tensor, torch.Tensor], float, (E, B_sub, n_warmup + n_trials, W, A)): Targets of the
            sub-blocks.
    """
    if _is_shared_ensemble(xs) and _is_shared_ensemble(ys):
        xs_sub, ys_sub = _split_into_subblocks(xs[:1], ys[:1], n_trials, n_warmup)
        return xs_sub.expand(xs.shape[0], -1, -1, -1, -1), ys_sub.expand(ys.shape[0], -1, -1, -1, -1)

    E, B, T = xs.shape[:3]
    length = n_warmup + n_trials
    xs_blocks, ys_blocks = [], []
    for start in range(0, T, n_trials):
        first = max(0, start - n_warmup)
        xs_block = xs[:, :, first:start + n_trials]
        ys_block = ys[:, :, first:start + n_trials].clone()
        ys_block[:, :, :start - first] = float('nan')                       # warm-up trials: no targets
        padding = length - xs_block.shape[2]
        if padding > 0:
            xs_block = torch.cat((xs_block, xs_block.new_full((E, B, padding, *xs.shape[3:]), float('nan'))), dim=2)
            ys_block = torch.cat((ys_block, ys_block.new_full((E, B, padding, *ys.shape[3:]), float('nan'))), dim=2)
        xs_blocks.append(xs_block)
        ys_blocks.append(ys_block)
    xs_sub = torch.stack(xs_blocks, dim=2).reshape(E, -1, length, *xs.shape[3:])  # session-major: (E, B, n_blocks, ...)
    ys_sub = torch.stack(ys_blocks, dim=2).reshape(E, -1, length, *ys.shape[3:])
    has_targets = (~torch.isnan(ys_sub)).flatten(2).any(dim=-1).any(dim=0)  # (B_sub,) for any member
    return xs_sub[:, has_targets], ys_sub[:, has_targets]

def _is_notebook() -> bool:
    """Does the code run in a Jupyter notebook?

    Returns:
        is_notebook (bool): True in a notebook; False elsewhere, also without IPython.
    """
    try:
        from IPython import get_ipython
        return get_ipython().__class__.__name__ == 'ZMQInteractiveShell'
    except Exception:
        return False


def _print_training_status(model: BaseModel, n_calls: int, epochs: int, loss_train: float, loss_test_rnn: float,
                           loss_test_sindy: float, time_elapsed: float, convergence_value: float, sindy_weight: float,
                           lr: float | None = None, converged: bool = False, finished: bool = False,
                           keep_log: bool = False, is_notebook: bool = False) -> int:
    """Print the block with the current state of the training, over the previous one unless the log is kept.

    Args:
        model (BaseModel): Model in training; its equations are printed.
        n_calls (int): Finished epochs.
        epochs (int): Epochs in total.
        loss_train (float): Training loss.
        loss_test_rnn (float): Held-out loss of the RNN, or None.
        loss_test_sindy (float): Held-out loss of the equations, or None.
        time_elapsed (float): Seconds since the start.
        convergence_value (float): Smoothed change of the loss.
        sindy_weight (float): Weight of the SINDy regularization.
        lr (float | None): Learning rate of the RNN.
        converged (bool): The training has converged.
        finished (bool): This is the last status.
        keep_log (bool): Keep the earlier blocks.
        is_notebook (bool): Print for a notebook instead of a terminal.

    Returns:
        n_lines (int): Number of printed lines.
    """
    
    # Build comprehensive status display
    terminal_width = _get_terminal_width()
    if is_notebook:
        terminal_width = terminal_width*2
    status_lines = []
    status_lines.append("=" * terminal_width)
    
    # Training progress bar (tqdm-style)
    postfix_parts = {}
    postfix_parts['L(Train)'] = f'{loss_train:.7f}'
    if loss_test_rnn is not None:
        postfix_parts['L(Val,RNN)'] = f'{loss_test_rnn:.7f}'
    if loss_test_sindy is not None:
        postfix_parts['L(Val,SINDy)'] = f'{loss_test_sindy:.7f}'
    if convergence_value is not None:
        postfix_parts['Conv'] = f'{convergence_value:.2e}'
    if lr is not None:
        postfix_parts['LR'] = f'{lr:.2e}'

    postfix_str = ', '.join(f'{k}={v}' for k, v in postfix_parts.items())
    bar_str = tqdm.format_meter(
        n=n_calls,
        total=epochs,
        elapsed=time_elapsed if time_elapsed is not None else 0,
        ncols=terminal_width,
        postfix=postfix_str,
    )
    status_lines.append(bar_str)
    
    max_len_module = max([len(module) for module in model.get_modules()])
    
    # Add SPICE model equations if SINDy is active
    if sindy_weight > 0:
        status_lines.append("-" * terminal_width)
        status_lines.append(f"SPICE Model (Parameters: {model.count_parameters()[0, 0]:.0f}):")
        status_lines.append(model.get_spice_model_string(participant_id=0))
        
        # Add patience summary
        status_lines.append("-" * terminal_width)
        status_lines.append("Pruning patience:")
        for m in model.submodules_rnn:
            # Build masks for terms
            n_terms = len(model.sindy_candidate_terms[m])
            # Linear terms with fit_linear=False: show "-" (fixed at 1.0)
            fixed_linear = [False] * n_terms
            if not model.sindy_specs[m].get('fit_linear', True):
                term_degrees = get_library_term_degrees(model.sindy_candidate_terms[m])
                for idx, degree in enumerate(term_degrees):
                    if degree == 1:
                        fixed_linear[idx] = True
            # State-containing terms with include_state=False: skip entirely (not printed)
            skip_state = [False] * n_terms
            if not model.sindy_specs[m].get('include_state', True):
                for idx, term in enumerate(model.sindy_candidate_terms[m]):
                    if m in term:
                        skip_state[idx] = True

            patience_list = ""
            for ip, p in enumerate(model.sindy_pruning_patience_counters[m][0, 0, 0]):
                if skip_state[ip]:
                    continue
                elif fixed_linear[ip]:
                    patience_list += "-"
                elif model.sindy_coefficients_presence[m][0, 0, 0, ip]:
                    patience_list += str(p.item())
                else:
                    patience_list += "-"
                patience_list += ", "
            space_filler = " "+" "*(max_len_module-len(m)) if max_len_module > len(m) else " "
            status_lines.append(m + ":" + space_filler + patience_list[:-2])

        status_lines.append("-" * terminal_width)
        status_lines.append(f"Term presence across SPICE models (number of models={model.n_participants*model.n_experiments}):")
        for m in model.get_modules():
            # (E, P, X, terms) -> mean across E, sum across P and X
            presence = model.sindy_coefficients_presence[m].float().mean(dim=0).sum(dim=0).sum(dim=0).int().detach().cpu().numpy()
            presence_list = ""
            for p in presence:
                presence_list += str(p)+", "
            space_filler = " "+" "*(max_len_module-len(m)) if max_len_module > len(m) else " "
            status_lines.append(m + ":" + space_filler + presence_list[:-2])
    status_lines.append("=" * terminal_width)
    
    # Convergence messages
    if converged:
        status_lines.append('Model converged!')
    elif finished:
        status_lines.append('Maximum number of training epochs reached.')
        if not converged:
            status_lines.append('Model did not converge yet.')
    
    msg = "\n".join(status_lines)
    current_line_count = len(status_lines)
    
    # Clear and reprint
    if not keep_log and n_calls > 1:
        if is_notebook:
            from IPython.display import clear_output
            clear_output(wait=True)
        else:
            os.system('clear' if os.name == 'posix' else 'cls')
    print(msg, flush=True)
    
    return current_line_count


def cross_entropy_loss(prediction: torch.Tensor, target: torch.Tensor, label_smoothing: float = 0.,
                       weight: torch.Tensor = None) -> torch.Tensor:
    """Cross entropy between predicted logits and one-hot targets, averaged over all samples.

    Args:
        prediction (torch.Tensor, float, (..., A)): Logits.
        target (torch.Tensor, float, (..., A)): One-hot choices.
        label_smoothing (float): Label smoothing of torch's cross entropy.
        weight (torch.Tensor, float, (A,) or (1, A)): Weight of each action. None: equal weights.

    Returns:
        loss (torch.Tensor, float, scalar): Mean loss.
    """
    n_actions = target.shape[-1]

    prediction = prediction.reshape(-1, n_actions)
    target = torch.argmax(target.reshape(-1, n_actions), dim=1)

    if weight is not None:
        weight = weight.reshape(-1).to(device=prediction.device, dtype=prediction.dtype)

    return torch.nn.functional.cross_entropy(prediction, target, weight=weight, label_smoothing=label_smoothing)


def _setup_warmup_scaler(n_warmup_steps: int, exp_max: float = 1) -> torch.Tensor:
    """Factors by which the SINDy weight rises exponentially during the warm-up.

    Args:
        n_warmup_steps (int): Number of warm-up epochs.
        exp_max (float): Exponent at the end; larger values give a later, steeper rise.

    Returns:
        warmup_scaler (torch.Tensor, float, (n_warmup_steps,)): Factors from about 0 to 1; None without a warm-up.
    """
    if n_warmup_steps <= 0:
        return None
    warmup_scaler = torch.exp(torch.linspace(0, exp_max, n_warmup_steps))
    warmup_scaler = (warmup_scaler - warmup_scaler.min()) / (warmup_scaler.max() - warmup_scaler.min()) + 1e-4
    return warmup_scaler



def _run_batch_training(model: BaseModel, xs: torch.Tensor, ys: torch.Tensor, optimizer: torch.optim.Optimizer = None,
                        sindy_weight: float = 0., sindy_alpha: float = 0., gate_penalty: float = 0.,
                        dictionary_penalty: float = 0., n_steps: int = None, loss_fn: callable = cross_entropy_loss,
                        loss_fn_kwargs: dict = {},
                        mask_missing_targets: bool = False) -> tuple[BaseModel, torch.optim.Optimizer | None, float]:

    """Run one batch and, with an optimizer, update the model. The sequence is split into chunks of n_steps trials
    (truncated BPTT) with one update each.

    Args:
        model (BaseModel): Model.
        xs (torch.Tensor, float, (E, B, T, W, F)): Input features, already bootstrapped.
        ys (torch.Tensor, float, (E, B, T, W, A)): Targets.
        optimizer (torch.optim.Optimizer): Optimizer. None: only compute the loss.
        sindy_weight (float): Weight of the SINDy regularization of the RNN.
        sindy_alpha (float): Strength of the L1 penalty on the coefficients.
        gate_penalty (float): Strength of the penalty on the individual-level gates.
        dictionary_penalty (float): Strength of the log penalty on the shared dictionary.
        n_steps (int): Trials per chunk. None: the whole sequence.
        loss_fn (callable): Loss of the behaviour.
        loss_fn_kwargs (dict): Further arguments of `loss_fn`.
        mask_missing_targets (bool): Also leave out steps whose target is NaN (the warm-up trials of sub-blocks).

    Returns:
        model (BaseModel): The model.
        optimizer (torch.optim.Optimizer | None): The optimizer.
        loss (float): Loss averaged over the chunks.
    """

    if n_steps is None:
        n_steps = xs.shape[2]

    # state=None on the first chunk so init_forward_pass applies learnable
    # per-participant initial values (model.py's else-branch there is the only
    # place that reads them) -- pre-populating via init_state()/get_state()
    # here would always hand forward() a non-None prev_state, permanently
    # bypassing that branch and leaving learnable_initial_values disconnected
    # from the loss. Later BPTT-truncation chunks (t>0) still carry the real
    # previous state forward as before.
    state = None

    loss_batch = 0
    iterations = 0
    for t in range(0, xs.shape[2], n_steps):
        n_steps = min(xs.shape[2]-t, n_steps)
        xs_step = xs[:, :, t:t+n_steps]
        ys_step = ys[:, :, t:t+n_steps]

        ys_pred, _ = model(xs_step, state)
        state = model.get_state(detach=True)

        # Mask out padding (NaN values)
        # xs_step is 5D: (E, B, T_out, T_in, F)
        mask = ~torch.isnan(xs_step[..., :model.n_actions].sum(dim=(-1)))
        if mask_missing_targets:
            mask = mask & ~torch.isnan(ys_step).any(dim=-1)
        ys_pred = ys_pred[mask]
        ys_step = ys_step[mask]

        loss_step = loss_fn(ys_pred, ys_step, **loss_fn_kwargs)
        loss_reported = loss_step.item()   # the equations' fit to the RNN is not part of the reported loss

        if torch.is_grad_enabled():
            # Decoupled SINDy losses: sindy_loss_reg → RNN only (weak pull, sindy_weight, warmed up),
            # sindy_loss_fit → SINDy coefficients only, unweighted from the first epoch on, so the
            # coefficients' balance of fit vs. L1 (sindy_alpha) is the same throughout training
            if sindy_weight > 0 and model.sindy_loss_reg != 0:
                loss_step = loss_step + sindy_weight * model.sindy_loss_reg + model.sindy_loss_fit
                loss_reported += sindy_weight * model.sindy_loss_reg.item()

            if sindy_weight > 0 and sindy_alpha > 0:
                coefficient_penalty = model.compute_coefficient_penalty(sindy_alpha=sindy_alpha)
                loss_step = loss_step + coefficient_penalty
                loss_reported += coefficient_penalty.item()

            if gate_penalty > 0:
                loss_step = loss_step + gate_penalty * model.gate_loss
                loss_reported += gate_penalty * model.gate_loss.item()

            if dictionary_penalty > 0:
                dictionary_loss = dictionary_penalty * model.compute_dictionary_penalty()
                loss_step = loss_step + dictionary_loss
                loss_reported += dictionary_loss.item()
                
            # backpropagation
            optimizer.zero_grad()
            loss_step.backward()
            optimizer.step()

        loss_batch += loss_reported
        iterations += 1

    return model, optimizer, loss_batch/iterations


def _initial_session_states(model: BaseModel, xs_train: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Initial state of every session, with the keys and shapes of model.init_state(). Learned initial values of the
    participants override the configured ones.

    Args:
        model (BaseModel): Model.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.

    Returns:
        session_states (Dict[str, torch.Tensor], float, (W, E, B, ...) per state): States without gradient. Memory
            states end in I; a model may add states of other shapes in its init_state() (e.g. a density over a grid).
    """
    _E, B, _T, W, _F = xs_train.shape
    E = model.ensemble_size
    session_states = {s: v.clone().detach() for s, v in model.init_state(batch_size=B, within_ts=W).items()}
    if hasattr(model, 'learnable_initial_values') and model.learnable_initial_values:
        participant_ids = model.map_participant_ids(xs_train[:, :, 0, 0, -1].long().to(model.device))  # (E, B)
        E_idx = torch.arange(E, device=model.device).unsqueeze(1)
        for key, param in model.learnable_initial_values.items():
            init_val = param[E_idx, participant_ids]  # [E, B]
            session_states[key] = init_val.unsqueeze(0).unsqueeze(-1).expand(
                W, -1, -1, model.n_items,
            ).clone().detach()
    return session_states


def _vectorize_state(
    model: BaseModel,
    xs_train: torch.Tensor,
    ys_train: torch.Tensor,
) -> tuple:
    """Run the frozen RNN over the training data and collect its states as independent samples for the ridge solve. Only
    samples that are valid in at least one member are kept, in the order (trial, session, within-trial step).

    Args:
        model (BaseModel): Model in evaluation mode with use_sindy=False.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.
        ys_train (torch.Tensor, float, (E, B, T, W, A)): Targets.

    Returns:
        state_buffer_current (dict[str, torch.Tensor], float, (1, E, n_samples, ...) per state): States before every
            sample's step.
        state_buffer_next (dict[str, torch.Tensor], float, (1, E, n_samples, ...) per state): States after every
            sample's step.
        xs_flat (torch.Tensor, float, (E, n_samples, 1, 1, F)): Input features of the samples.
        ys_flat (torch.Tensor, float, (E, n_samples, 1, 1, A)): Targets of the samples.
        valid_mask (torch.Tensor, bool, (E, n_samples)): Samples of each member that are no padding.
    """
    _E, B, T, W, F = xs_train.shape
    E = model.ensemble_size

    if xs_train.dim() == 4:
        xs_train = _expand_ensemble(xs_train, E)
        ys_train = _expand_ensemble(ys_train, E)

    # Per-session hidden state carried across timesteps: (W, E, B, ...)
    session_states = _initial_session_states(model, xs_train)
    state_keys = list(session_states.keys())
    state_shapes = {s: session_states[s].shape[3:] for s in state_keys}   # (n_items,) for memory states

    # Samples in (trial, session, within-trial step) order, flattened to (E, flat_total, F). Per-member validity
    # (bootstrapped members pad different samples): samples padded in every member are dropped, the rest keep
    # valid_mask so padded samples of individual members can be excluded downstream. Only the kept samples are
    # buffered, so padding costs no memory.
    xs_flat = _flatten_samples(xs_train.permute(0, 2, 1, 3, 4))
    ys_flat = _flatten_samples(ys_train.permute(0, 2, 1, 3, 4))
    valid_mask = ~torch.isnan(xs_flat[..., :model.n_actions].sum(dim=-1))                  # (E, flat_total)
    keep = valid_mask.any(dim=0)
    keep_per_trial = keep.reshape(T, B * W)
    offsets = torch.cat((keep.new_zeros(1, dtype=torch.long), keep_per_trial.sum(dim=1).cumsum(dim=0))).tolist()
    n_kept = offsets[-1]

    # State buffers of the kept samples: (1, E, n_kept, ...)
    state_buffer_current = {s: torch.zeros((1, E, n_kept, *state_shapes[s]), dtype=torch.float32, device=model.device) for s in state_keys}
    state_buffer_next = {s: torch.zeros((1, E, n_kept, *state_shapes[s]), dtype=torch.float32, device=model.device) for s in state_keys}

    def kept_samples(state_wb: torch.Tensor, t: int) -> torch.Tensor:
        """Kept samples of one trial's state, in the order (session, step).

        Args:
            state_wb (torch.Tensor, float, (W, E, B, ...)): State of trial t.
            t (int): Index of the trial.

        Returns:
            samples (torch.Tensor, float, (E, n_kept_t, ...)): Kept samples.
        """
        state_bw = state_wb.transpose(0, 1).transpose(1, 2).reshape(E, B * W, *state_wb.shape[3:])
        return state_bw[:, keep_per_trial[t].to(state_bw.device)]

    with torch.no_grad():
        for t in range(T):
            # Load the carried state into the model
            sub_state = {s: session_states[s].clone() for s in state_keys}
            carried = {s: sub_state[s][-1:].clone() for s in state_keys}
            model.set_state(sub_state)

            # Forward one timestep
            xs_sub = xs_train[:, :, t:t+1].to(model.device)
            updated_state = model(xs_sub, model.get_state())[1]

            # Record the pre-step state of every within-trial step (the carried state, then the updated
            # state of the preceding step) and the post-step state
            for s in state_keys:
                current = torch.cat((carried[s], updated_state[s][:-1]), dim=0)
                state_buffer_current[s][0, :, offsets[t]:offsets[t + 1]] = kept_samples(current, t)
                state_buffer_next[s][0, :, offsets[t]:offsets[t + 1]] = kept_samples(updated_state[s], t)

            # Save updated state for next timestep
            for s in state_keys:
                session_states[s] = updated_state[s]

    del session_states

    valid_mask = valid_mask[:, keep]
    xs_flat = _select_samples(xs_flat, keep).unsqueeze(2).unsqueeze(2)       # (E, n_kept, 1, 1, F)
    ys_flat = _select_samples(ys_flat, keep).unsqueeze(2).unsqueeze(2)

    return state_buffer_current, state_buffer_next, xs_flat, ys_flat, valid_mask


def _ensemble_pruning(model: BaseModel, sindy_ensemble_pruning: float, sindy_threshold_pruning: float, verbose: bool,
                      n_terms_pruning: int = None) -> tuple[BaseModel, bool]:
    """One pruning event with the ensemble ratio test (``_ensemble_ratio_test``): a term is removed from all members
    once it has failed the test in two events in a row.

    Args:
        model (BaseModel): Model; its coefficients and masks are changed in place.
        sindy_ensemble_pruning (float): Share of members that must support a term.
        sindy_threshold_pruning (float): Smallest |coefficient| that counts as support. None: 0.
        verbose (bool): Print how many terms pass the test.
        n_terms_pruning (int): Remove at most this many terms per participant and event (the smallest ones), across all
            modules. None: all that fail.

    Returns:
        model (BaseModel): The model.
        pruned (bool): True if any term was removed.
    """
    pruned = False
    module_list = list(model.submodules_rnn.keys())

    ensemble_test_kwargs = dict(
        threshold=sindy_threshold_pruning or 0.0,
        ratio=sindy_ensemble_pruning,
    )

    confidence_masks = _compute_pruning_masks(
        model,
        ensemble_test_kwargs=ensemble_test_kwargs,
        verbose=verbose,
    )

    # Update patience counters for all modules
    for module in module_list:
        mask = confidence_masks[module].to(model.device)  # (P, X, terms)
        still_active = model.sindy_coefficients_presence[module].any(dim=0)  # (P, X, terms)
        failed = ~mask & still_active

        counters = model.sindy_pruning_patience_counters[module]
        failed_e = failed.unsqueeze(0).expand_as(counters)
        counters.data = torch.where(failed_e, counters + 1, torch.zeros_like(counters))

    # Collect candidates across all modules: terms with counters >= 2
    all_prune_candidates = torch.cat(
        [model.sindy_pruning_patience_counters[m][0] >= 2 for m in module_list], dim=-1
    )  # (P, X, total_terms)

    if all_prune_candidates.any():
        # Rate-limit: only prune the n_terms_pruning smallest-magnitude candidates
        if n_terms_pruning is not None:
            all_coeffs_abs = torch.cat([
                (model.sindy_coefficients[m] * model.sindy_coefficients_presence[m].float())
                .detach().abs().mean(dim=0)
                for m in module_list
            ], dim=-1)  # (P, X, total_terms)

            # Set non-candidates to inf so they won't be selected
            temp_coeffs = all_coeffs_abs.clone()
            temp_coeffs[~all_prune_candidates] = torch.inf

            k = min(n_terms_pruning, all_prune_candidates.sum(dim=-1).max().item())
            if k > 0:
                _, indices = torch.topk(temp_coeffs, k, dim=-1, largest=False)
                limited_mask = torch.zeros_like(all_prune_candidates)
                limited_mask.scatter_(dim=-1, index=indices, src=torch.ones_like(indices, dtype=torch.bool))
                all_prune_candidates = all_prune_candidates & limited_mask

        # Split back to modules and apply pruning
        start_idx = 0
        for module in module_list:
            n_terms = model.sindy_coefficients[module].shape[-1]
            prune = all_prune_candidates[..., start_idx:start_idx + n_terms]  # (P, X, terms)
            if prune.any():
                prune_e = prune.unsqueeze(0).expand(model.ensemble_size, -1, -1, -1)
                model.sindy_coefficients_presence[module].data &= ~prune_e
                model.sindy_coefficients[module].data *= model.sindy_coefficients_presence[module].float()
                model.sindy_pruning_patience_counters[module].data *= (~prune_e).int()
                pruned = True
            start_idx += n_terms

    return model, pruned


def _ridge_solve_sindy(
    model: BaseModel,
    xs_train: torch.Tensor,
    ys_train: torch.Tensor,
    alpha: float = None,
) -> bool:
    """Set the coefficients to their least-squares optimum by a ridge regression on the states of the frozen RNN.

    The RNN runs over the samples in chunks, which are halved until they fit into the GPU memory. Every ``call_module``
    adds its chunk to the normal equations of its module (``sindy_ridge_accumulate``); ``sindy_ridge_finalize`` solves
    them after the last chunk.

    Args:
        model (BaseModel): Model; its coefficients are changed in place, its modes are restored.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.
        ys_train (torch.Tensor, float, (E, B, T, W, A)): Targets.
        alpha (float): Strength of the ridge penalty. None: model.sindy_alpha.

    Returns:
        success (bool): True if the solve worked for all modules.

    Raises:
        RuntimeError: If even one sample does not fit into the GPU memory. Other errors of the forward pass are raised
            again.
    """
    was_training = model.training
    prev_use_sindy = model.use_sindy
    prev_ridge_mode = model.ridge_mode

    prev_sindy_alpha = model.sindy_alpha
    if alpha is not None:
        model.sindy_alpha = alpha

    model.eval(use_sindy=False)
    input_state_buffer, _, xs_flat, _, valid_mask = _vectorize_state(model, xs_train, ys_train)

    flat_total = xs_flat.shape[1]
    chunk_size = flat_total

    # torch.compile's graph for each RNN submodule is specialized to the batch shape(s) it was
    # first traced with (the single full-flat_total shape from the pre-chunking code path).
    # Re-tracing it against a second, smaller chunk shape here (from OOM backoff, or an
    # unevenly-divisible final chunk) has been observed to hit a Triton kernel launch bug
    # ("invalid argument"). Ridge solves are infrequent and already run under no_grad, so
    # correctness matters far more than speed here -- run the uncompiled path instead.
    prev_compile_flags = {name: m._compile for name, m in model.submodules_rnn.items()}
    for rnn_module in model.submodules_rnn.values():
        rnn_module._compile = False

    with torch.no_grad():
        model.ridge_mode = True
        model.eval(use_sindy=True)  # eval: no dropout in embeddings/RNN during the solve

        while True:
            try:
                model.reset_ridge_accumulators()
                for start in range(0, flat_total, chunk_size):
                    end = min(start + chunk_size, flat_total)
                    chunk_state = {s: t[:, :, start:end].clone() for s, t in input_state_buffer.items()}
                    model.ridge_sample_mask = valid_mask[:, start:end].to(model.device)
                    model(xs_flat[:, start:end].to(model.device).contiguous(), chunk_state)
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                model.ridge_sample_mask = None
                if _check_cuda_oom(e):
                    raise
                if chunk_size <= 1:
                    raise RuntimeError(f"Automatic batch size probing was unsuccessful for the SINDy ridge solve. Current chunk size is {chunk_size} but could still not be started. Please try again with a smaller ensemble size (current: {model.ensemble_size}).")
            _free_after_oom(model)
            chunk_size = max(1, chunk_size // 2)

        model.ridge_sample_mask = None
        success = all(
            model.sindy_ridge_finalize(module_name)
            for module_name in model.submodules_rnn.keys()
        )

    for name, rnn_module in model.submodules_rnn.items():
        rnn_module._compile = prev_compile_flags[name]

    model.ridge_mode = prev_ridge_mode
    if was_training:
        model.train(use_sindy=prev_use_sindy)
    else:
        model.eval(use_sindy=prev_use_sindy)

    model.sindy_alpha = prev_sindy_alpha

    return success


def _vectorize_state_sequential(
    model: BaseModel,
    xs_train: torch.Tensor,
    ys_train: torch.Tensor,
) -> tuple:
    """Run the frozen RNN over the training data and collect its states as whole trajectories, from which windows of
    several trials can be cut for shooting (``_vectorize_state`` gives independent samples instead).

    Args:
        model (BaseModel): Model in evaluation mode with use_sindy=False.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.
        ys_train (torch.Tensor, float, (E, B, T, W, A)): Targets.

    Returns:
        state_trajectories (dict[str, torch.Tensor], float, (W, E, B, T+1, I) per state): States, starting with the
            initial one.
        nan_mask (torch.Tensor, bool, (E, B, T)): True for valid trials, per member because bootstrapped members hold
            different sessions.
    """
    _E, B, T, W, F = xs_train.shape
    E = model.ensemble_size

    if xs_train.dim() == 4:
        xs_train = _expand_ensemble(xs_train, E)
        ys_train = _expand_ensemble(ys_train, E)

    session_states = _initial_session_states(model, xs_train)
    state_keys = list(session_states.keys())
    state_trajectories = {
        s: torch.zeros((W, E, B, T + 1, *session_states[s].shape[3:]), dtype=torch.float32, device=model.device)
        for s in state_keys
    }

    # Record initial state at t=0
    for s in state_keys:
        state_trajectories[s][:, :, :, 0] = session_states[s]

    with torch.no_grad():
        for t in range(T):
            model.set_state({s: session_states[s].clone() for s in state_keys})
            xs_sub = xs_train[:, :, t:t + 1].to(model.device)
            updated_state = model(xs_sub, model.get_state())[1]

            for s in state_keys:
                state_trajectories[s][:, :, :, t + 1] = updated_state[s]
                session_states[s] = updated_state[s]

    del session_states

    # Build NaN mask: (E, B, T) — True where trial is valid
    nan_mask = ~torch.isnan(xs_train[:, :, :, 0, :model.n_actions].sum(dim=-1))  # (E, B, T)

    return state_trajectories, nan_mask


def _flatten_state_trajectories_onestep(
    xs_train: torch.Tensor,
    state_trajectories: dict,
    n_actions: int,
) -> tuple:
    """Cut the trajectories into independent sessions of one step each, so that every within-trial and across-trial
    transition becomes one sample of a one-step regression, whether a model's sequence lies in W (e.g. a DDM within a
    trial) or in T.

    Used with K = 1 in ``_run_shooting_epoch_vectorized``: ``init_forward_pass`` starts from the given state, so every
    sample starts from the RNN's state instead of the model's initial value. Steps that are padding in every member are
    dropped.

    Args:
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.
        state_trajectories (dict, float, (W, E, B, T+1, I) per state): Trajectories of ``_vectorize_state_sequential``.
        n_actions (int): Number of action columns; NaN there marks padding.

    Returns:
        xs_flat (torch.Tensor, float, (E, B_flat, 1, 1, F)): Input features of the samples.
        state_trajectories_flat (dict[str, torch.Tensor], float, (1, E, B_flat, 2, I) per state): State before and after
            each step.
        nan_mask_flat (torch.Tensor, bool, (E, B_flat, 1)): Valid samples of each member.
        B_flat (int): Number of samples.
    """
    E, B, T, W, F = xs_train.shape

    # Transitions in (session, trial, within-trial step) order; only those valid in at least one member are kept,
    # and only they are gathered from the trajectories (padding costs no memory)
    xs_samples = _flatten_samples(xs_train)                                                 # (E, B*T*W, F)
    nan_mask_flat = ~torch.isnan(xs_samples[..., :n_actions].sum(dim=-1))                   # (E, B*T*W)
    keep = nan_mask_flat.any(dim=0)
    kept = keep.nonzero().squeeze(-1)
    session_kept, trial_kept, step_kept = kept // (T * W), (kept // W) % T, kept % W

    state_trajectories_flat = {}
    for s, traj in state_trajectories.items():
        # h_current[w, t] = traj[w-1, t+1] for w>0, traj[-1, t] for w=0 (t=0 -> initial state); h_next[w, t] = traj[w, t+1]
        session, trial, step = (index.to(traj.device) for index in (session_kept, trial_kept, step_kept))
        first_step = step == 0
        h_current = traj[torch.where(first_step, W - 1, step - 1), :, session, torch.where(first_step, trial, trial + 1)]
        h_next = traj[step, :, session, trial + 1]                                          # (B_flat, E, I)
        state_trajectories_flat[s] = torch.stack((h_current, h_next), dim=2).transpose(0, 1).contiguous().unsqueeze(0)  # (1, E, B_flat, 2, I)

    # one copy per member, as the shooting epochs expect it (the same memory layout keeps the results bit-identical)
    xs_flat = _select_samples(xs_samples, keep).contiguous().unsqueeze(2).unsqueeze(2)      # (E, B_flat, 1, 1, F)
    nan_mask_flat = nan_mask_flat[:, keep.to(nan_mask_flat.device)].unsqueeze(-1)          # (E, B_flat, 1)

    return xs_flat, state_trajectories_flat, nan_mask_flat, len(kept)


def _run_shooting_epoch_vectorized(
    model: BaseModel,
    optimizer: torch.optim.Optimizer,
    xs_train: torch.Tensor,
    state_trajectories: dict,
    nan_mask: torch.Tensor,
    window_starts: list,
    K: int,
    batch_sessions: torch.Tensor,
    sindy_alpha: float = None,
) -> float:
    """One update of the coefficients by shooting: roll the equations out over K trials from the RNN's state at the
    start of each window and compare them with the RNN's trajectory. All windows are folded into the batch and run in
    parallel.

    Args:
        model (BaseModel): Model in SINDy training mode (use_sindy=True, RNN frozen).
        optimizer (torch.optim.Optimizer): Optimizer of the coefficients. None: only compute the loss.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.
        state_trajectories (dict, float, (W, E, B, T+1, I) per state): States of the RNN.
        nan_mask (torch.Tensor, bool, (E, B, T)): Valid trials.
        window_starts (list, n_windows entries): First trial of every window.
        K (int): Trials per window.
        batch_sessions (torch.Tensor, int, (n_sessions,)): Sessions of this batch.
        sindy_alpha (float): Strength of the L1 penalty on the coefficients. None or 0: off.

    Returns:
        loss (float): Mean squared error over the steps, plus the L1 penalty if there is an optimizer; 0 without valid
            steps.
    """
    T = nan_mask.shape[-1]
    B_batch = len(batch_sessions)
    n_windows = len(window_starts)
    B_eff = B_batch * n_windows

    if B_eff == 0:
        return 0.0

    # Build index arrays for all (window, session) pairs.
    # Window-major ordering: [w0_s0, w0_s1, …, w0_sB, w1_s0, …]
    ws = torch.tensor(window_starts, dtype=torch.long)
    session_idx = batch_sessions.repeat(n_windows)                     # (B_eff,)
    time_idx = ws.unsqueeze(1).expand(-1, B_batch).reshape(-1)         # (B_eff,)

    # Gather initial states for every (window, session) pair
    current_state = {
        s: state_trajectories[s][:, :, session_idx, time_idx].to(model.device)
        for s in state_trajectories
    }  # each value: (W, E, B_eff, I)

    state_noise_std = 0.05

    model.zero_grad()
    total_loss = torch.tensor(0.0, device=model.device)
    n_valid_steps = 0

    for k in range(K):
        t_k = time_idx + k

        # Validity: within temporal bounds AND not NaN-padded
        in_bounds = t_k < T
        if not in_bounds.any():
            break
        t_k_safe = torch.clamp(t_k, max=T - 1)       # safe index for gathering

        valid = (nan_mask[:, session_idx, t_k_safe] & in_bounds).to(model.device)  # (E, B_eff)
        if not valid.any():
            continue

        # Gather xs for this step: (E, B_eff, W, F) → insert T=1 → (E, B_eff, 1, W, F)
        xs_step = xs_train[:, session_idx, t_k_safe].unsqueeze(2).to(model.device)

        if state_noise_std > 0:
            current_state = {
                s: v + state_noise_std * torch.randn_like(v)
                for s, v in current_state.items()
            }
        
        # Forward pass through full model in SINDy mode
        _, next_state = model(xs_step, current_state)

        # MSE against pre-recorded RNN states
        step_loss = torch.tensor(0.0, device=model.device)
        # targets: states written by discovered modules, only on the items those modules wrote in
        # this step (items of the same state written by fixed modules are left out)
        for s_key in model.discovered_states:
            if s_key not in model.discovered_item_mask:
                continue  # not written in this step
            target = state_trajectories[s_key][:, :, session_idx, t_k_safe + 1].to(model.device)
            pred = next_state[s_key]
            item_mask = model.discovered_item_mask[s_key].expand_as(pred)
            mask = valid.unsqueeze(0).unsqueeze(-1).expand_as(pred) & item_mask  # (W, E, B_eff, I)
            diff = (pred - target) ** 2
            step_loss = step_loss + (diff * mask).sum() / mask.sum().clamp(min=1)

        total_loss = total_loss + step_loss
        n_valid_steps += 1
        current_state = next_state

    if n_valid_steps > 0:
        total_loss = total_loss / n_valid_steps

        if optimizer is not None:
            if sindy_alpha is not None and sindy_alpha > 0:
                total_loss = total_loss + model.compute_coefficient_penalty(sindy_alpha=sindy_alpha)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                for module in model.get_modules():
                    model.sindy_coefficients[module].data *= model.sindy_coefficients_presence[module]

        return total_loss.item()

    return 0.0


def _run_shooting_eval_batched(
    model: BaseModel,
    xs_train: torch.Tensor,
    state_trajectories: dict,
    nan_mask: torch.Tensor,
    window_starts: list,
    K: int,
    B_total: int,
    sindy_alpha: float,
    batch_size_sessions: int = None,
) -> tuple:
    """Shooting loss of the current coefficients over all sessions, in batches that are halved until they fit into the
    GPU memory. Call it under torch.no_grad().

    Args:
        model (BaseModel): Model in SINDy mode.
        xs_train (torch.Tensor, float, (E, B_total, T, W, F)): Input features.
        state_trajectories (dict, float, (W, E, B_total, T+1, I) per state): States of the RNN.
        nan_mask (torch.Tensor, bool, (E, B_total, T)): Valid trials.
        window_starts (list, n_windows entries): First trial of every window.
        K (int): Trials per window.
        B_total (int): Number of sessions.
        sindy_alpha (float): Strength of the L1 penalty; without effect here because there is no optimizer.
        batch_size_sessions (int): First batch size to try. None: all sessions.

    Returns:
        loss (float): Loss averaged over the batches.
        batch_size (int): Batch size that fitted, to start the training with.

    Raises:
        RuntimeError: If even one session does not fit into the GPU memory. Other errors of the forward pass are raised
            again.
    """
    if batch_size_sessions is None or batch_size_sessions > B_total:
        batch_size_sessions = B_total

    while True:
        try:
            loss_total = 0.0
            n_batches = 0
            for b_start in range(0, B_total, batch_size_sessions):
                b_end = min(b_start + batch_size_sessions, B_total)
                batch_sessions = torch.arange(b_start, b_end)
                loss_e = _run_shooting_epoch_vectorized(
                    model=model,
                    optimizer=None,
                    xs_train=xs_train,
                    state_trajectories=state_trajectories,
                    nan_mask=nan_mask,
                    window_starts=window_starts,
                    K=K,
                    batch_sessions=batch_sessions,
                    sindy_alpha=sindy_alpha,
                )
                loss_total += loss_e
                n_batches += 1
            return (loss_total / n_batches if n_batches > 0 else 0.0), batch_size_sessions
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if _check_cuda_oom(e):
                raise
            if batch_size_sessions <= 1:
                raise RuntimeError(f"Automatic batch size probing was unsuccessful for shooting evaluation. Current batch size is {batch_size_sessions} but could still not be started. Please try again with a smaller ensemble size (current: {model.ensemble_size}).")
        _free_after_oom(model)
        batch_size_sessions = max(1, batch_size_sessions // 2)


def _run_sindy_training(model: BaseModel, xs_train: torch.Tensor, ys_train: torch.Tensor,
                        xs_train_original: torch.Tensor = None, ys_train_original: torch.Tensor = None,
                        epochs: int = 1000, n_warmup_steps: int = 100, sindy_alpha: float = None,
                        sindy_pruning_frequency: int = None, sindy_ensemble_pruning: float = None,
                        sindy_threshold_pruning: float = None, sindy_pruning_terms: int = None,
                        shooting_steps: int = 20, sindy_ridge: bool = True, epochs_refit: int = None,
                        verbose: bool = True) -> BaseModel:

    """Stage 2: refit the equations on the states of the frozen RNN, in two phases.

    Stage 2.1 -- which terms: all terms are active again (except those masked by the model), the coefficients start from
    a ridge regression and are trained one step ahead (K = 1) with pruning and L1 penalty. It runs only if a pruning
    rule is given.

    Stage 2.2 -- coefficients: the found terms are fixed, the coefficients start again from a ridge regression (or at
    random) and are trained by shooting over `shooting_steps` trials without pruning and L1 penalty.

    Stage 2.1 uses the bootstrapped data. With the original data and more than one member, Stage 2.2 uses all sessions;
    every member is fitted to the states of its own RNN.

    Args:
        model (BaseModel): Model with a trained RNN.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features, bootstrapped.
        ys_train (torch.Tensor, float, (E, B, T, W, A)): Targets, bootstrapped.
        xs_train_original (torch.Tensor, float, (B, T, W, F)): Input features before bootstrapping. None: Stage 2.2 uses
            the bootstrapped data.
        ys_train_original (torch.Tensor, float, (B, T, W, A)): Targets before bootstrapping.
        epochs (int): Epochs of Stage 2.1.
        n_warmup_steps (int): Epochs without pruning at the start.
        sindy_alpha (float): Strength of the L1 penalty in Stage 2.1.
        sindy_pruning_frequency (int): Epochs between two pruning events.
        sindy_ensemble_pruning (float): Share of members that must support a term. None: no ensemble test.
        sindy_threshold_pruning (float): Smallest |coefficient| that counts as support. None: no threshold.
        sindy_pruning_terms (int): Terms removed at most per event. None: chosen such that all could be removed.
        shooting_steps (int): Trials per window in Stage 2.2.
        sindy_ridge (bool): Start Stage 2.2 from a ridge regression.
        epochs_refit (int): Epochs of Stage 2.2. None: `epochs`.
        verbose (bool): Print the progress.

    Returns:
        model (BaseModel): Model with refitted equations.

    Raises:
        RuntimeError: If even one session does not fit into the GPU memory; before that, the batch size is halved. Other
            errors are raised again. A KeyboardInterrupt ends only the current phase.
    """
    _E, B, T, W, F = xs_train.shape
    E = model.ensemble_size

    # Collect RNN state trajectories (shared across both stages)
    model.eval(use_sindy=False)
    state_trajectories, nan_mask = _vectorize_state_sequential(model, xs_train, ys_train)

    # LR constants (same schedule as Stage 1)
    lr_base = 0.01
    lr_warmup = 0.01
    lr_post_pruning = 0.01
    pruning_boost_duration = max(1, int(0.1 * sindy_pruning_frequency)) if sindy_pruning_frequency else 0

    has_sparsity = (sindy_ensemble_pruning is not None
                    or sindy_threshold_pruning is not None)

    # ── Stage 2.1: Sparsity discovery (K=1, with pruning) ────────────────
    if has_sparsity:
        # Auto-compute pruning rate for Stage 2.1 budget
        if sindy_pruning_terms is None and sindy_pruning_frequency is not None:
            total_terms = sum(model.sindy_coefficients[m].shape[-1] for m in model.submodules_rnn)
            n_pruning_events = max(1, (epochs - n_warmup_steps) // max(1, sindy_pruning_frequency))
            sindy_pruning_terms = math.ceil(total_terms / n_pruning_events)

        if verbose:
            terminal_width = _get_terminal_width()
            print("\n" + "=" * terminal_width)
            print(f"Stage 2.1: SINDy sparsity discovery (K={1})")
            print("=" * terminal_width)

        # Reset presence masks and re-initialize coefficients for full exploration,
        # but respect theory-driven prior masks (e.g. binary^2 terms)
        for module in model.get_modules():
            model.sindy_coefficients_presence[module].fill_(True)
            model.sindy_coefficients_presence[module] &= model.sindy_coefficients_prior_mask[module]
            model.sindy_pruning_patience_counters[module].zero_()
            model.sindy_coefficients[module].data = (
                torch.randn_like(model.sindy_coefficients[module].data) * 0.001
                * model.sindy_coefficients_prior_mask[module].float()
            )

        # Genuine one-step (dw=1) fitting: flatten every (w, t) transition into
        # its own independent T'=1, W'=1 pseudo-session, so K=1 here means one
        # teacher-forced step regardless of whether this model's sequential
        # structure lives in W (within-trial dynamics) or T (across-trial).
        xs_21, state_trajectories_21, nan_mask_21, B_21 = _flatten_state_trajectories_onestep(
            xs_train, state_trajectories, model.n_actions,
        )
        if xs_train_original is not None and E > 1:
            # Stage 2.2 recomputes the trajectories on the full data: free these before the ridge solve
            del state_trajectories, nan_mask
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        K_21 = 1
        window_starts_21 = [0]

        # Ridge solve with L2 penalty to initialize coefficients. Uses the
        # original (non-flattened) xs_train -- sindy_ridge_accumulate's h_current is
        # already the per-step preceding value regardless of how many within-trial
        # steps a single forward call spans, so this is already one-step-correct.
        ridge_success_21 = _ridge_solve_sindy(model, xs_train, ys_train)

        model.fit_sindy = False
        model.train(use_sindy=True)
        for rnn_module in model.submodules_rnn.values():
            rnn_module.eval()

        batch_size_sessions = B_21
        if ridge_success_21:
            # Evaluate ridge solution with the flattened one-step loss
            with torch.no_grad():
                ridge_loss_21, batch_size_sessions = _run_shooting_eval_batched(
                    model=model,
                    xs_train=xs_21,
                    state_trajectories=state_trajectories_21,
                    nan_mask=nan_mask_21,
                    window_starts=window_starts_21,
                    K=K_21,
                    B_total=B_21,
                    sindy_alpha=sindy_alpha,
                    batch_size_sessions=batch_size_sessions,
                )
            # A closed-form solve can "succeed" (no LinAlgError) while still
            # producing coefficients that are non-finite once evaluated --
            # don't hand those to SGD as a starting point.
            if not math.isfinite(ridge_loss_21):
                ridge_success_21 = False
            elif verbose:
                print(f"Ridge initialization succeeded (K={K_21} loss: {ridge_loss_21:.7f}). Running SGD refinement...")

        if not ridge_success_21:
            for module in model.get_modules():
                model.sindy_coefficients[module].data = (
                    torch.randn_like(model.sindy_coefficients[module].data) * 0.001
                    * model.sindy_coefficients_prior_mask[module].float()
                )
            if verbose:
                print("Ridge initialization failed. Starting from random init.")

        sindy_parameters = [p for name, p in model.named_parameters() if 'sindy' in name]
        optimizer_21 = torch.optim.AdamW(sindy_parameters, lr=lr_warmup, weight_decay=0)
        scheduler_21 = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer_21, mode='min', factor=0.5, patience=10, min_lr=1e-5,
        )

        lr_boost_end = 0  # epoch at which post-pruning LR boost expires

        while True:
            try:
                pbar = tqdm(range(epochs))
                for epoch in pbar:
                    session_perm = torch.randperm(B_21)

                    # LR schedule: warmup -> base, boost after pruning
                    if epoch == n_warmup_steps:
                        for pg in optimizer_21.param_groups:
                            pg['lr'] = lr_base
                    if lr_boost_end > 0 and epoch >= lr_boost_end:
                        for pg in optimizer_21.param_groups:
                            pg['lr'] = lr_base
                        lr_boost_end = 0

                    loss_epoch = 0.0
                    n_batches = 0

                    for b_start in range(0, B_21, batch_size_sessions):
                        b_end = min(b_start + batch_size_sessions, B_21)
                        batch_sessions = session_perm[b_start:b_end]
                        loss_e = _run_shooting_epoch_vectorized(
                            model=model,
                            optimizer=optimizer_21,
                            xs_train=xs_21,
                            state_trajectories=state_trajectories_21,
                            nan_mask=nan_mask_21,
                            window_starts=window_starts_21,
                            K=K_21,
                            batch_sessions=batch_sessions,
                            sindy_alpha=sindy_alpha,
                        )
                        loss_epoch += loss_e
                        n_batches += 1

                    if n_batches > 0:
                        loss_epoch /= n_batches

                    scheduler_21.step(loss_epoch)

                    pbar.set_postfix(
                        loss=f"{loss_epoch:.7f}",
                        lr=f"{optimizer_21.param_groups[0]['lr']:.1e}",
                        n_params=f"{model.count_parameters().mean():.2f}+/-{model.count_parameters().std():.2f}",
                    )

                    # Pruning
                    if sindy_pruning_frequency is not None:
                        if ((sindy_ensemble_pruning is None or model.ensemble_size==1)
                            and sindy_threshold_pruning is not None
                            and epoch >= n_warmup_steps
                            ):
                            model.sindy_coefficient_patience(threshold=sindy_threshold_pruning)

                        if (epoch % sindy_pruning_frequency == 0 or epoch == 1) and epoch >= n_warmup_steps:
                            pruned = False
                            if sindy_ensemble_pruning is not None and model.ensemble_size > 1:
                                model, pruned = _ensemble_pruning(
                                    model=model,
                                    sindy_ensemble_pruning=sindy_ensemble_pruning,
                                    sindy_threshold_pruning=sindy_threshold_pruning,
                                    n_terms_pruning=sindy_pruning_terms,
                                    verbose=verbose,
                                )
                            elif sindy_threshold_pruning is not None and sindy_threshold_pruning > 0:
                                model.sindy_coefficient_pruning(patience=sindy_pruning_frequency, n_terms_pruning=sindy_pruning_terms)
                                pruned = True

                            if pruned and pruning_boost_duration > 0:
                                for pg in optimizer_21.param_groups:
                                    pg['lr'] = lr_post_pruning
                                lr_boost_end = epoch + pruning_boost_duration

                break
            except KeyboardInterrupt:
                if verbose:
                    print('\nStage 2.1 interrupted. Continuing...')
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if _check_cuda_oom(e):
                    raise
                if batch_size_sessions <= 1:
                    raise RuntimeError(f"Automatic batch size probing was unsuccessful. Current batch size is {batch_size_sessions} but could still not be started. Please try again with a smaller ensemble size (current: {model.ensemble_size}).")
            _free_after_oom(model)
            batch_size_sessions = max(1, batch_size_sessions // 2)

    # Switch to full (non-bootstrapped) data with per-member targets
    if xs_train_original is not None and E > 1:
        if verbose:
            print("Re-computing state trajectories on full data (per-member targets)...")
        xs_full_5d = _expand_ensemble(xs_train_original, E)
        ys_full_5d = _expand_ensemble(ys_train_original, E)
        model.eval(use_sindy=False)
        state_trajectories, nan_mask = _vectorize_state_sequential(
            model, xs_full_5d, ys_full_5d
        )
        xs_train = xs_full_5d
        ys_train = ys_full_5d
        B = xs_train.shape[1]

    K = shooting_steps
    epochs_refit = epochs if epochs_refit is None else epochs_refit

    # Build shooting windows (shared by ridge evaluation and SGD)
    if K > 1:
        n_windows = T // K
        window_starts = [i * K for i in range(n_windows)]
        if T % K > 0 and T > K:
            window_starts.append(T - K)
        elif T % K > 0 and T <= K:
            window_starts = [0]
            K = T
    else:
        window_starts = list(range(T))

    if verbose:
        terminal_width = _get_terminal_width()
        print("\n" + "=" * terminal_width)
        # K here is the across-trial rollout horizon (clamped to T, the number of
        # outer trials) -- it says nothing about within-trial resolution. Any
        # within-trial (W) dynamics are already rolled out autoregressively
        # inside each of these K forward calls (see call_module's SINDy branch),
        # so a model with T=1 and W>1 (e.g. this study) still gets full W-length
        # supervision per step even though K clamps to 1.
        if K > 1:
            print(f"Stage 2.2: SINDy coefficient estimation (multi-step shooting across trials, K={K}, W={W})")
        else:
            print(f"Stage 2.2: SINDy coefficient estimation (one-step-ahead across trials, W={W})")
        print("=" * terminal_width)

    # Re-initialize coefficients within discovered support
    for module in model.get_modules():
        model.sindy_coefficients[module].data = (
            torch.randn_like(model.sindy_coefficients[module].data) * 0.001
            * model.sindy_coefficients_presence[module].float()
        )

    # ── Ridge regression (closed-form one-step solve) ──
    ridge_success = False
    batch_size_sessions = B
    if sindy_ridge:
        ridge_success = _ridge_solve_sindy(model, xs_train, ys_train)
        if ridge_success:
            sgd_epochs = min(1000, epochs_refit)
            # Evaluate ridge solution with K-step shooting loss
            model.fit_sindy = False
            model.train(use_sindy=True)
            for rnn_module in model.submodules_rnn.values():
                rnn_module.eval()
            with torch.no_grad():
                ridge_loss, batch_size_sessions = _run_shooting_eval_batched(
                    model=model,
                    xs_train=xs_train,
                    state_trajectories=state_trajectories,
                    nan_mask=nan_mask,
                    window_starts=window_starts,
                    K=K,
                    B_total=B,
                    sindy_alpha=sindy_alpha,
                    batch_size_sessions=batch_size_sessions,
                )
            # A closed-form solve can "succeed" (no LinAlgError) while still
            # producing a coefficient set that's unstable under the K-step
            # rollout used to evaluate it -- e.g. a self-coefficient a>0 blows
            # up to inf/NaN over many steps even though the linear solve
            # itself was well-posed. Treat that the same as an outright ridge
            # failure rather than handing NaN-producing coefficients to SGD.
            if not math.isfinite(ridge_loss):
                ridge_success = False
                ridge_fail_reason = f"solved but produced a non-finite loss (K={K}: {ridge_loss})"
            elif verbose:
                print(f"Ridge regression succeeded (K={K} loss: {ridge_loss:.7f}). Running SGD refinement...")
        else:
            ridge_fail_reason = "failed"

        if not ridge_success:
            # Re-initialize coefficients since ridge may have partially written
            for module in model.get_modules():
                model.sindy_coefficients[module].data = (
                    torch.randn_like(model.sindy_coefficients[module].data) * 0.001
                    * model.sindy_coefficients_presence[module].float()
                )
            if verbose:
                print(f"Ridge regression {ridge_fail_reason}. Falling back to full SGD...")

    if not ridge_success:
        sgd_epochs = epochs_refit

    # ── SGD shooting (refinement after ridge, or full fallback) ──
    sgd_lr_init = lr_base if ridge_success else lr_warmup
    sindy_parameters = [p for name, p in model.named_parameters() if 'sindy' in name]
    optimizer_22 = torch.optim.AdamW(sindy_parameters, lr=sgd_lr_init, weight_decay=0)
    scheduler_22 = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_22, mode='min', factor=0.5, patience=10, min_lr=1e-5,
    )

    model.fit_sindy = False
    model.train(use_sindy=True)
    for rnn_module in model.submodules_rnn.values():
        rnn_module.eval()

    while True:
        try:
            pbar = tqdm(range(sgd_epochs))
            for epoch in pbar:
                session_perm = torch.randperm(B)

                # LR schedule: warmup -> base (skip if ridge provided init)
                if not ridge_success and epoch == n_warmup_steps:
                    for pg in optimizer_22.param_groups:
                        pg['lr'] = lr_base

                loss_epoch = 0.0
                n_batches = 0

                for b_start in range(0, B, batch_size_sessions):
                    b_end = min(b_start + batch_size_sessions, B)
                    batch_sessions = session_perm[b_start:b_end]
                    loss_e = _run_shooting_epoch_vectorized(
                        model=model,
                        optimizer=optimizer_22,
                        xs_train=xs_train,
                        state_trajectories=state_trajectories,
                        nan_mask=nan_mask,
                        window_starts=window_starts,
                        K=K,
                        batch_sessions=batch_sessions,
                        sindy_alpha=None,  # unpenalized
                    )
                    loss_epoch += loss_e
                    n_batches += 1

                if n_batches > 0:
                    loss_epoch /= n_batches

                scheduler_22.step(loss_epoch)

                pbar.set_postfix(
                    loss=f"{loss_epoch:.7f}",
                    lr=f"{optimizer_22.param_groups[0]['lr']:.1e}",
                    n_params=f"{model.count_parameters().mean():.2f}+/-{model.count_parameters().std():.2f}",
                    K=K,
                )
            break
        except KeyboardInterrupt:
            if verbose:
                print('\nStage 2.2 interrupted. Continuing...')
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if _check_cuda_oom(e):
                raise
            if batch_size_sessions <= 1:
                raise RuntimeError(f"Automatic batch size probing was unsuccessful. Current batch size is {batch_size_sessions} but could still not be started. Please try again with a smaller ensemble size (current: {model.ensemble_size}).")
        _free_after_oom(model)
        batch_size_sessions = max(1, batch_size_sessions // 2)

    model.fit_sindy = True
    return model
    
    # return model.to(original_device)


def _run_joint_training(
    model: BaseModel,
    xs_train: torch.Tensor,
    ys_train: torch.Tensor,
    dataset_test: SpiceDataset,
    optimizer: torch.optim.Optimizer,

    epochs: int = 1,
    batch_size: int = None,
    n_warmup_steps: int = 0,
    n_steps: int = None,
    loss_fn: callable = cross_entropy_loss,
    loss_fn_kwargs: dict = {},
    mask_missing_targets: bool = False,

    sindy_weight: float = 0,
    sindy_alpha: float = 0,
    gate_penalty: float = 0,
    dictionary_penalty: float = 0.,
    sindy_pruning_frequency: int = None,
    sindy_threshold_pruning: float = None,
    sindy_ensemble_pruning: float = None,
    sindy_pruning_terms: int = None,

    convergence_threshold: float = 0,
    verbose: bool = False,
    keep_log: bool = False,
) -> Tuple[BaseModel, torch.optim.Optimizer, float, float, float]:
    """Stage 1: train the RNN on the behaviour together with its equations, with regular pruning of the terms.

    Loss: behaviour + sindy_weight * distance of the RNN to the equations + distance of the equations to the RNN +
    sindy_alpha * L1 of the coefficients + gate and dictionary penalties. Pruning takes place only if sindy_weight > 0.

    Args:
        model (BaseModel): Model.
        xs_train (torch.Tensor, float, (E, B, T, W, F)): Input features.
        ys_train (torch.Tensor, float, (E, B, T, W, A)): Targets.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F)): Held-out data, scored after every epoch. None: no scoring.
        optimizer (torch.optim.Optimizer): Optimizer of the RNN and the coefficients.
        epochs (int): Highest number of epochs.
        batch_size (int): Sessions per batch.
        n_warmup_steps (int): Epochs over which the SINDy weight rises; no pruning before.
        n_steps (int): Trials per backward pass. None: the whole sequence.
        loss_fn (callable): Loss of the behaviour.
        loss_fn_kwargs (dict): Further arguments of `loss_fn`.
        mask_missing_targets (bool): Leave out steps whose target is NaN.
        sindy_weight (float): Weight of the SINDy regularization of the RNN.
        sindy_alpha (float): Strength of the L1 penalty on the coefficients.
        gate_penalty (float): Strength of the penalty on the individual-level gates.
        dictionary_penalty (float): Strength of the log penalty on the shared dictionary.
        sindy_pruning_frequency (int): Epochs between two pruning events.
        sindy_threshold_pruning (float): Smallest |coefficient| that counts as support of a term.
        sindy_ensemble_pruning (float): Share of members that must support a term. None (or one member): terms are
            pruned per member by the threshold.
        sindy_pruning_terms (int): Terms removed at most per event.
        convergence_threshold (float): Stop once the smoothed change of the loss falls below this value.
        verbose (bool): Print the progress.
        keep_log (bool): Keep every line of the log.

    Returns:
        model (BaseModel): Trained model.
        optimizer (torch.optim.Optimizer): The optimizer.
        loss_train (float): Training loss of the last epoch.
        loss_test_rnn (float | None): Held-out loss of the RNN; None without held-out data.
        loss_test_sindy (float | None): Held-out loss of the equations; None without held-out data or SINDy weight. A
            KeyboardInterrupt ends the training early and returns the state so far.
    """
    
    B_total = xs_train.shape[1]
    iterations_per_epoch = max(B_total, 64) // batch_size if batch_size < max(B_total, 64) else 1
    
    dataloader_test = None
    if dataset_test is not None:
        dataloader_test = DataLoader(dataset_test, batch_size=len(dataset_test))

    warmup_scaler_sindy_weight = _setup_warmup_scaler(n_warmup_steps=n_warmup_steps, exp_max=5)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=50, 
        min_lr=[optimizer.param_groups[0]['lr']] + [1e-5] * (len(optimizer.param_groups) - 1), # SINDy stays at 0.01, RNN groups can reduce to 1e-5
    )

    # Training state
    continue_training = True
    converged = False
    n_calls_to_train_model = 0
    convergence_value = 1
    last_loss = 1
    recency_factor = 0.5
    t_start_total = time.time()
    loss_train = 0
    loss_test_rnn = None
    loss_test_sindy = None
    is_notebook = _is_notebook()
    
    # Main training loop
    while continue_training:
        try:  # try because of possibility for manual early stopping via keyboard interrupt
            if epochs > 0:
                loss_train = 0

                # Compute warmup-scaled SINDy weights
                if n_calls_to_train_model >= n_warmup_steps:
                    sindy_weight_epoch = sindy_weight
                else:
                    warmup_scale = warmup_scaler_sindy_weight[n_calls_to_train_model]
                    sindy_weight_epoch = sindy_weight * warmup_scale

                # Training iterations for this epoch
                for _ in range(iterations_per_epoch):
                    # Manual batching along session dim (dim 1) of 5D data
                    if batch_size < B_total:
                        batch_idx = torch.randperm(B_total, device=xs_train.device)[:batch_size]
                        xs = _select_sessions(xs_train, batch_idx)
                        ys = _select_sessions(ys_train, batch_idx)
                    else:
                        xs = xs_train
                        ys = ys_train

                    if xs.device != model.device:
                        xs = _to_device(xs, model.device)
                        ys = _to_device(ys, model.device)

                    model, optimizer, loss_i = _run_batch_training(
                        model=model,
                        xs=xs,
                        ys=ys,
                        optimizer=optimizer,
                        n_steps=n_steps,
                        sindy_weight=sindy_weight_epoch,
                        sindy_alpha=sindy_alpha,
                        gate_penalty=gate_penalty,
                        dictionary_penalty=dictionary_penalty,
                        loss_fn=loss_fn,
                        loss_fn_kwargs=loss_fn_kwargs,
                        mask_missing_targets=mask_missing_targets,
                    )
                    loss_train += loss_i

                n_calls_to_train_model += 1
                loss_train /= iterations_per_epoch
                
                lr_scheduler.step(loss_train)

            # Validation (test data is 4D, unsqueeze to 5D for _run_batch_training)
            if dataloader_test is not None:
                model = model.eval(use_sindy=False)
                with torch.no_grad():
                    xs, ys = next(iter(dataloader_test))
                    if xs.device != model.device:
                        xs = xs.to(model.device)
                        ys = ys.to(model.device)
                    _, _, loss_test_rnn = _run_batch_training(model=model, xs=_expand_ensemble(xs, model.ensemble_size), ys=_expand_ensemble(ys, model.ensemble_size), loss_fn=loss_fn, loss_fn_kwargs=loss_fn_kwargs)
                    
                if sindy_weight > 0:
                    model = model.eval(use_sindy=True)
                    with torch.no_grad():
                        xs, ys = next(iter(dataloader_test))
                        if xs.device != model.device:
                            xs = xs.to(model.device)
                            ys = ys.to(model.device)
                        _, _, loss_test_sindy = _run_batch_training(model=model, xs=_expand_ensemble(xs, model.ensemble_size), ys=_expand_ensemble(ys, model.ensemble_size), loss_fn=loss_fn, loss_fn_kwargs=loss_fn_kwargs)

                model = model.train()
            
            # Pruning event
            if (sindy_weight > 0
                and sindy_pruning_frequency is not None
                ):

                if ((sindy_ensemble_pruning is None or model.ensemble_size==1)
                    and sindy_threshold_pruning is not None
                    and n_calls_to_train_model >= n_warmup_steps
                    ):
                    # Fallback: per-epoch patience tracking for per-member threshold pruning
                    model.sindy_coefficient_patience(threshold=sindy_threshold_pruning)

                
                if (n_calls_to_train_model % sindy_pruning_frequency == 0
                    or n_calls_to_train_model == 1
                    ):
                    
                    # pruning
                    if n_calls_to_train_model >= n_warmup_steps:       
                        
                        if (sindy_ensemble_pruning is not None 
                            and model.ensemble_size > 1
                            ):
                            model, _ = _ensemble_pruning(
                                model=model,
                                sindy_ensemble_pruning=sindy_ensemble_pruning,
                                sindy_threshold_pruning=sindy_threshold_pruning,
                                n_terms_pruning=sindy_pruning_terms,
                                verbose=verbose,
                                )

                        elif sindy_threshold_pruning is not None and sindy_threshold_pruning > 0:
                            # Fallback: per-member threshold pruning only (no ensemble test)
                            model.sindy_coefficient_pruning(patience=sindy_pruning_frequency, n_terms_pruning=sindy_pruning_terms)


            # Check convergence
            dloss = last_loss - (loss_test_rnn if dataloader_test is not None else loss_train)
            convergence_value += recency_factor * (np.abs(dloss) - convergence_value)
            converged = convergence_value < convergence_threshold
            continue_training = not converged and n_calls_to_train_model < epochs
            last_loss = loss_test_rnn if dataloader_test is not None else loss_train

            # Display training status
            if verbose:
                _print_training_status(
                    model=model,
                    n_calls=n_calls_to_train_model,
                    epochs=epochs,
                    loss_train=loss_train,
                    loss_test_rnn=loss_test_rnn if dataloader_test is not None else None,
                    loss_test_sindy=loss_test_sindy if dataloader_test is not None else None,
                    time_elapsed=time.time() - t_start_total,
                    convergence_value=convergence_value,
                    sindy_weight=sindy_weight,
                    lr=optimizer.param_groups[1]["lr"],
                    converged=converged,
                    finished=not continue_training,
                    keep_log=keep_log,
                    is_notebook=is_notebook,
                )

        except KeyboardInterrupt:
            continue_training = False
            if verbose:
                print('\nTraining interrupted. Continuing with further operations...')

    return model, optimizer, loss_train, loss_test_rnn, loss_test_sindy


def _ensemble_ratio_test(
    coefficients: torch.Tensor,
    presence: torch.Tensor,
    threshold: float = 0.0,
    ratio: float = 0.6,
) -> torch.Tensor:
    """A term passes if a sufficient share of the ensemble members holds it with |coefficient| > threshold.

    Args:
        coefficients (torch.Tensor, float, (E, P, X, n_terms)): Coefficients.
        presence (torch.Tensor, bool, (E, P, X, n_terms)): Active terms.
        threshold (float): Smallest |coefficient| that counts as support.
        ratio (float): Share of members that must support the term.

    Returns:
        significant (torch.Tensor, bool, (P, X, n_terms)): Terms that pass.
    """
    effective_coeffs = (coefficients * presence.float()).detach()
    E = effective_coeffs.shape[0]

    # Count how many ensemble members exceed threshold per (P, X, term)
    n_above = (effective_coeffs.abs() > threshold).float().sum(dim=0)  # [P, X, terms]

    # Term survives if ratio of members above threshold >= required ratio
    significant = (n_above / E) >= ratio

    return significant


def _compute_ensemble_masks(
    model: BaseModel,
    verbose: bool = True,
    **test_fn_kwargs,
) -> dict:
    """Run the ensemble ratio test for every module.

    Args:
        model (BaseModel): Model.
        verbose (bool): Print how many terms pass.
        **test_fn_kwargs (float): `threshold` and `ratio` of ``_ensemble_ratio_test``.

    Returns:
        ensemble_masks (dict, bool, (P, X, n_terms) per module): Terms that pass.
    """
    ensemble_masks = {}

    if verbose:
        print("Ensemble confidence filtering:")

    for module in model.submodules_rnn:
        coeffs = model.sindy_coefficients[module].detach()
        presence = model.sindy_coefficients_presence[module]

        mask = _ensemble_ratio_test(coeffs, presence, **test_fn_kwargs)
        ensemble_masks[module] = mask

        if verbose:
            n_before = presence.any(dim=0).sum().item()
            n_after = mask.sum().item()
            total = mask.numel()
            print(f"\t{module}: {n_before} -> {n_after} / {total} (participant, experiment, term) slots")

    return ensemble_masks


def _compute_pruning_masks(
    model: BaseModel,
    ensemble_test_kwargs: dict = None,
    verbose: bool = True,
) -> dict:
    """Terms that survive a pruning event.

    Args:
        model (BaseModel): Model.
        ensemble_test_kwargs (dict): `threshold` and `ratio` of ``_ensemble_ratio_test``. None: no test, a term survives
            if any member holds it.
        verbose (bool): Print how many terms pass.

    Returns:
        masks (dict, bool, (P, X, n_terms) per module): Terms that survive.
    """
    if ensemble_test_kwargs is not None:
        return _compute_ensemble_masks(model, verbose=verbose, **ensemble_test_kwargs)

    # No ensemble filtering — term is present for (P, X) if any ensemble member has it
    return {
        module: model.sindy_coefficients_presence[module].any(dim=0)
        for module in model.submodules_rnn
    }


def fit_spice(
    model: BaseModel,
    dataset_train: SpiceDataset,
    dataset_test: SpiceDataset = None,
    optimizer: torch.optim.Optimizer = None,

    epochs: int = 1,
    batch_size: int = None,
    n_warmup_steps: int = 0,
    bootstrap: bool = True,
    n_steps: int = None,
    subblock_trials: int = None,
    subblock_warmup: int = 0,
    checkpoint_trials: bool = False,
    convergence_threshold: float = 1e-7,
    loss_fn: callable = cross_entropy_loss,
    loss_fn_kwargs: dict = {},
    
    sindy_weight: float = 0.,
    sindy_alpha: float = 0.,
    gate_penalty: float = 0.,
    dictionary_penalty: float = 0.,
    sindy_pruning_frequency: int = 1,
    sindy_threshold_pruning: float = None,
    sindy_ensemble_pruning: float = None,
    sindy_pruning_terms: int = None,
    sindy_refit: bool = True,
    sindy_ridge: bool = True,
    sindy_shooting_steps: int = 20,
    sindy_refit_epochs: int = 1000,

    verbose: bool = True,
    keep_log: bool = False,
    path_save_checkpoints: str = None,
) -> Tuple[BaseModel, torch.optim.Optimizer, float]:
    """Train a SPICE model in two stages.

    Stage 1 (``_run_joint_training``): the RNN learns to predict the behaviour, together with its equations. A term is
    pruned after it has failed the ensemble ratio test in two events in a row.

    Stage 2 (``_run_sindy_training``): the RNN is frozen and the equations are refitted on its states.

    Args:
        model (BaseModel): Model.
        dataset_train (SpiceDataset, xs: (B, T, W, F), ys: (B, T, W, A)): Training data.
        dataset_test (SpiceDataset, xs: (B_test, T, W, F), ys: (B_test, T, W, A)): Held-out data, scored during the
            training. None: no scoring.
        optimizer (torch.optim.Optimizer): Optimizer of the RNN and the coefficients.
        epochs (int): Epochs of Stage 1; 0 skips it.
        batch_size (int): Sessions per batch. None: all sessions. Halved until it fits into the GPU memory.
        n_warmup_steps (int): Epochs over which the SINDy weight rises; no pruning before. None: a quarter of the
            epochs.
        bootstrap (bool): Resample the training sessions with replacement for every member (only if E > 1). False: every
            member sees the full dataset, so members differ only by their initialization and dropout.
        n_steps (int): Trials per backward pass (truncated BPTT). None: the whole sequence.
        subblock_trials (int): Stage 1 trains on sub-blocks of this many trials instead of whole sessions: the
            sub-blocks of all sessions run in parallel, so a batch steps through subblock_warmup + subblock_trials
            trials. None: whole sessions. Stage 2, the validation and the final losses use whole sessions.
        subblock_warmup (int): Trials before every sub-block that run (from the initial state) but do not count in the
            loss, to bring the state to where the sub-block starts.
        checkpoint_trials (bool): Gradient checkpointing of the trials in Stage 1 (models that run their trials through
            ``BaseModel.run_trial``): same gradients, the backward pass keeps one trial's intermediate results instead
            of all, at the cost of computing every trial's forward pass once more.
        convergence_threshold (float): Stage 1 stops once the smoothed change of the loss falls below this value.
        loss_fn (callable): Loss of the behaviour.
        loss_fn_kwargs (dict): Further arguments of `loss_fn`.
        sindy_weight (float): Weight of the SINDy regularization of the RNN.
        sindy_alpha (float): Strength of the L1 penalty on the coefficients.
        gate_penalty (float): Strength of the penalty on the individual-level gates sigmoid(U @ embedding). 0: off.
        dictionary_penalty (float): Strength of the log penalty on the group-level feature weights. 0: off.
        sindy_pruning_frequency (int): Epochs between two pruning events.
        sindy_threshold_pruning (float): Smallest |coefficient| with which a member counts as supporting a term. Without
            `sindy_ensemble_pruning` terms are pruned per member by this threshold. None or 0: no threshold.
        sindy_ensemble_pruning (float): Share of members that must support a term for it to survive; the main pruning
            mechanism. None: off.
        sindy_pruning_terms (int): Terms removed at most per event. None: chosen such that all could be removed within
            the epochs after the warm-up.
        sindy_refit (bool): Run Stage 2.
        sindy_ridge (bool): Start Stage 2.2 from a ridge regression.
        sindy_shooting_steps (int): Trials rolled out in Stage 2.2 before the error is measured. 1: one step ahead;
            larger values penalize errors that add up and give more stable rollouts.
        sindy_refit_epochs (int): Epochs of Stage 2.2.
        verbose (bool): Print the progress.
        keep_log (bool): Keep every line of the log instead of updating one block.
        path_save_checkpoints (str): Path (.pkl) of the final model; the model after Stage 1 is saved next to it as
            <name>_stage1.pkl. None: not saved.

    Returns:
        model (BaseModel): Trained model, set to evaluation with its equations.
        optimizer (torch.optim.Optimizer): The optimizer.

    Raises:
        RuntimeError: If even one session does not fit into the GPU memory. Other errors of the training are raised
            again.
    """

    print(f"CUDA available: {torch.cuda.is_available()}; training on {model.device}")

    if n_warmup_steps is None:
        if epochs is not None:
            n_warmup_steps = epochs // 4
        else:
            n_warmup_steps = 0

    if verbose:
        status_lines = "=" * _get_terminal_width()
        print("\n" + status_lines)
        print("SPICE Training Configuration:")
        if epochs > 0:
            print("\tSPICE-RNN training: [x]")
        else:
            print("\tSPICE-RNN training: [ ]")
        if epochs > 0 and sindy_weight > 0:
            print("\tSINDy regularization: [x]")
        else:
            print("\tSINDy regularization: [ ]")
        # Pruning details
        pruning_details = []
        if sindy_ensemble_pruning is not None:
            pruning_details.append(f"ratio test ratio={sindy_ensemble_pruning}")
            if sindy_threshold_pruning is not None and sindy_threshold_pruning > 0:
                pruning_details.append(f"delta={sindy_threshold_pruning}")
        elif sindy_threshold_pruning is not None and sindy_threshold_pruning > 0:
            pruning_details.append(f"threshold={sindy_threshold_pruning} (per-member)")
        if pruning_details:
            print(f"\tPruning (every {sindy_pruning_frequency} epochs): {', '.join(pruning_details)}")
        else:
            print("\tPruning: [ ]")
        if subblock_trials is not None:
            print(f"\tSub-blocks: {subblock_trials} trials after {subblock_warmup} warm-up trials")
        if checkpoint_trials:
            print("\tGradient checkpointing of trials: [x]")
        if sindy_refit:
            print("\tSINDy refit: [x]")
        else:
            print("\tSINDy refit: [ ]")
        print(status_lines)
    
    # Promote training data once: 4D (B, T, W, F) -> 5D (E, B, T, W, F)
    E = model.ensemble_size
    B = dataset_train.xs.shape[0]
    bootstrap = bootstrap and E > 1
    if bootstrap:
        bootstrap_indices = torch.randint(0, B, (E, B))
        xs_train_5d = dataset_train.xs[bootstrap_indices]
        ys_train_5d = dataset_train.ys[bootstrap_indices]
    else:
        xs_train_5d = _expand_ensemble(dataset_train.xs, E)
        ys_train_5d = _expand_ensemble(dataset_train.ys, E)

    # Auto-compute sindy_pruning_terms: distribute total terms evenly across
    # available pruning events so the model can reach 0 coefficients within
    # (epochs - warmup) epochs.
    if sindy_pruning_terms is None and sindy_weight > 0 and sindy_pruning_frequency is not None:
        total_terms = sum(model.sindy_coefficients[m].shape[-1] for m in model.submodules_rnn)
        n_pruning_events = max(1, (epochs - n_warmup_steps) // max(1, sindy_pruning_frequency))
        sindy_pruning_terms = math.ceil(total_terms / n_pruning_events)

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 1: Joint RNN-SINDy Training with Fused Pruning
    # ══════════════════════════════════════════════════════════════════════════
    if epochs > 0:
        if verbose:
            terminal_width = _get_terminal_width()
            print("\n" + "=" * terminal_width)
            if sindy_weight > 0:
                print("Stage 1: SPICE joint training (RNN+SINDy)")
            else:
                print("Stage 1: SPICE-RNN training (without SINDy-regularization)")
            print("=" * terminal_width)

        if subblock_trials is not None:
            xs_stage1, ys_stage1 = _split_into_subblocks(xs_train_5d, ys_train_5d, subblock_trials, subblock_warmup)
        else:
            xs_stage1, ys_stage1 = xs_train_5d, ys_train_5d
        model.checkpoint_trials = checkpoint_trials

        if batch_size is None:
            batch_size = xs_stage1.shape[1]
        
        while True:    
            try:
                results = _run_joint_training(
                    model=model,
                    optimizer=optimizer,
                    xs_train=xs_stage1,
                    ys_train=ys_stage1,
                    dataset_test=dataset_test,

                    epochs=epochs,
                    n_warmup_steps=n_warmup_steps,
                    n_steps=n_steps,
                    batch_size=batch_size,
                    convergence_threshold=convergence_threshold,
                    loss_fn=loss_fn,
                    loss_fn_kwargs=loss_fn_kwargs,
                    mask_missing_targets=subblock_trials is not None,

                    sindy_weight=sindy_weight,
                    sindy_alpha=sindy_alpha,
                    gate_penalty=gate_penalty,
                    dictionary_penalty=dictionary_penalty,
                    sindy_threshold_pruning=sindy_threshold_pruning,
                    sindy_pruning_frequency=sindy_pruning_frequency,
                    sindy_ensemble_pruning=sindy_ensemble_pruning,
                    sindy_pruning_terms=sindy_pruning_terms,

                    verbose=verbose,
                    keep_log=keep_log,
                )
                model, optimizer, loss_train, loss_test_rnn, loss_test_sindy = results
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if _check_cuda_oom(e):
                    raise
                if batch_size <= 1:
                    raise RuntimeError(f"Automatic batch size probing was unsuccessful. Current batch size is {batch_size} but could still not be started. Please try again with a smaller ensemble size (current: {model.ensemble_size}).")
            # out of memory: the failed attempt's tensors are referenced by the exception's traceback until the
            # except block is left -- free them only here, else every smaller batch runs out of memory as well
            _free_after_oom(model)
            batch_size = max(1, batch_size // 2)
            if verbose:
                print(f"Out of GPU memory: retrying Stage 1 with a batch size of {batch_size}")
        model.checkpoint_trials = False
        
        # Save Stage 1 model checkpoint before Stage 2 overwrites coefficients
        if path_save_checkpoints is not None:
            stage1_path = path_save_checkpoints.replace('.pkl', '_stage1.pkl')
        elif hasattr(model, '_save_path') and model._save_path is not None:
            stage1_path = model._save_path.replace('.pkl', '_stage1.pkl')
        else:
            stage1_path = None
        if stage1_path is not None:
            os.makedirs(os.path.dirname(stage1_path) or '.', exist_ok=True)
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'sindy_coefficients_presence': model.sindy_coefficients_presence,
                'sindy_coefficients_prior_mask': model.sindy_coefficients_prior_mask,
                'module_gate': {name: rnn_module.use_module_gate for name, rnn_module in model.submodules_rnn.items()},
            }, stage1_path)
            if verbose:
                print(f"\nStage 1 model saved to: {stage1_path}")        
                

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 2: Final SINDy Refit
    # ══════════════════════════════════════════════════════════════════════════
    if sindy_refit:
        _run_sindy_training(
            model=model,
            xs_train=xs_train_5d.to(torch.device('cpu')),
            ys_train=ys_train_5d.to(torch.device('cpu')),
            # Only needed to undo bootstrapping for Stage 2.2
            xs_train_original=dataset_train.xs if bootstrap else None,
            ys_train_original=dataset_train.ys if bootstrap else None,
            epochs=1000,
            n_warmup_steps=100,
            sindy_alpha=sindy_alpha,
            sindy_pruning_frequency=sindy_pruning_frequency,
            sindy_ensemble_pruning=sindy_ensemble_pruning,
            sindy_threshold_pruning=sindy_threshold_pruning,
            sindy_pruning_terms=sindy_pruning_terms,
            shooting_steps=sindy_shooting_steps,
            sindy_ridge=sindy_ridge,
            epochs_refit=sindy_refit_epochs,
            verbose=verbose,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Module cleanup: remove SINDy terms without influence on the predictions
    # ══════════════════════════════════════════════════════════════════════════
    removed = model.module_cleanup(xs=dataset_train.xs, ys=dataset_train.ys,
                                   softmax_outputs=loss_fn is cross_entropy_loss)
    if verbose:
        n_removed = sum(mask.sum().item() for mask in removed.values())
        print(f"\nModule cleanup: removed {n_removed} SINDy terms without influence on the predictions "
              f"({n_removed / (model.ensemble_size * model.n_participants):.2f} per ensemble member and participant).")

    # ══════════════════════════════════════════════════════════════════════════
    # Final evaluation summary
    # ══════════════════════════════════════════════════════════════════════════
    if verbose:
        status_lines = "=" * _get_terminal_width()
        print("\n" + status_lines)
        print("Losses:")
        batch_size = xs_train_5d.shape[1]
        
        with torch.no_grad():
            _, _, _, loss_train_rnn, loss_train_sindy = _run_joint_training(
                model=model,
                optimizer=optimizer,
                xs_train=xs_train_5d,
                ys_train=ys_train_5d,
                dataset_test=dataset_train,

                epochs=0,
                n_warmup_steps=999,
                batch_size=batch_size,
                convergence_threshold=0,
                n_steps=n_steps,
                loss_fn=loss_fn,
                loss_fn_kwargs=loss_fn_kwargs,

                sindy_weight=1,
                sindy_alpha=0,
                sindy_threshold_pruning=None,
                sindy_pruning_frequency=None,
                sindy_ensemble_pruning=None,

                verbose=False,
                keep_log=False,
            )
           
        if dataset_test is not None:
            _, _, _, loss_test_rnn, loss_test_sindy = _run_joint_training(
                model=model,
                optimizer=optimizer,
                xs_train=xs_train_5d,
                ys_train=ys_train_5d,
                dataset_test=dataset_test,

                epochs=0,
                n_warmup_steps=999,
                batch_size=batch_size,
                convergence_threshold=0,
                n_steps=n_steps,
                loss_fn=loss_fn,
                loss_fn_kwargs=loss_fn_kwargs,

                sindy_weight=1,
                sindy_alpha=0,
                sindy_threshold_pruning=None,
                sindy_pruning_frequency=None,
                sindy_ensemble_pruning=None,

                verbose=False,
                keep_log=False,
            )

            msg_result = "\t         Training    Validation"
            msg_result += f"\n\tRNN      {loss_train_rnn:.5f}     {loss_test_rnn:.5f}"
            msg_result += f"\n\tSINDy    {loss_train_sindy:.5f}     {loss_test_sindy:.5f}"
        else:
            msg_result = "\t         Training"
            msg_result += f"\n\tRNN      {loss_train_rnn:.5f}"
            msg_result += f"\n\tSINDy    {loss_train_sindy:.5f}"
        print(msg_result)
        print(status_lines)

    return model.eval(use_sindy=True), optimizer
