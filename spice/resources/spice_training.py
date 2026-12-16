
import os
import math
import time
import numpy as np
import gc
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader, RandomSampler
from typing import Dict, Tuple, Union, Optional
import shutil
from torch.nn.functional import mse_loss  # using standard mse loss for spice should be fine most of the time

from .model import BaseModel
from .spice_utils import SpiceDataset
from .sindy_differentiable import get_library_term_degrees


# === DEBUG MODE: Set to False for live-updating display, True for line-by-line output ===
DEBUG_MODE = False


from spice.resources.spice_resume import ResumeState, restore, restore_model


def _get_terminal_width() -> int:
    try:
        terminal_width = shutil.get_terminal_size().columns
    except:
        terminal_width = 160
    return terminal_width

def _check_cuda_oom(exception) -> bool:
    return isinstance(exception, RuntimeError) and "out of memory" not in str(exception) and "CUBLAS_STATUS_ALLOC_FAILED" not in str(exception)

def _expand_ensemble(x: torch.Tensor, ensemble_size: int) -> torch.Tensor:
    """(B, T, W, F) -> (E, B, T, W, F) as a view (stride 0 along E): all members share one copy of the data."""
    return x.unsqueeze(0).expand(ensemble_size, *x.shape)

def _is_shared_ensemble(x: torch.Tensor) -> bool:
    """True if the members of 5D data share one copy of it (an expanded view, see _expand_ensemble)."""
    return x.shape[0] > 1 and x.stride(0) == 0

def _select_sessions(x: torch.Tensor, session_idx: torch.Tensor) -> torch.Tensor:
    """x[:, session_idx] of 5D data; shared data stays shared instead of becoming one copy per member."""
    if _is_shared_ensemble(x):
        return x[:1, session_idx].expand(x.shape[0], -1, -1, -1, -1)
    return x[:, session_idx]

def _free_after_oom(model) -> None:
    """Free the memory of a failed attempt before retrying with a smaller batch. Call it after the except block:
    until that is left, the exception's traceback keeps the attempt's tensors alive."""
    model.zero_grad(set_to_none=True)
    model.state = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _flatten_samples(x: torch.Tensor) -> torch.Tensor:
    """(E, a, b, c, F) -> (E, a*b*c, F); shared data stays shared instead of becoming one copy per member."""
    if _is_shared_ensemble(x):
        return x[:1].reshape(1, -1, x.shape[-1]).expand(x.shape[0], -1, -1)
    return x.reshape(x.shape[0], -1, x.shape[-1])

def _select_samples(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """x[:, keep] of (E, N, ...) samples; shared data stays shared."""
    if _is_shared_ensemble(x):
        return x[:1, keep.to(x.device)].expand(x.shape[0], *([-1] * (x.dim() - 1)))
    return x[:, keep.to(x.device)]

def _to_device(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """x.to(device) of 5D data; shared data is moved once and expanded again instead of becoming one copy per member."""
    if _is_shared_ensemble(x):
        return x[:1].to(device).expand_as(x)
    return x.to(device)

def _split_into_subblocks(xs: torch.Tensor, ys: torch.Tensor, n_trials: int, n_warmup: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sessions (E, B, T, W, F) -> sub-blocks (E, B_sub, n_warmup + n_trials, W, F) for Stage 1.

    Every session is cut into consecutive blocks of n_trials trials; each block is preceded by the n_warmup
    trials before it (fewer at the start of the session) and padded with NaN trials to the common length. The
    warm-up trials have NaN targets, so only the block's own trials count in the loss (mask_missing_targets).
    Blocks without any target are dropped. Shared data (an expanded view, see _expand_ensemble) stays shared.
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
    try:
        from IPython import get_ipython
        return get_ipython().__class__.__name__ == 'ZMQInteractiveShell'
    except Exception:
        return False


def _print_training_status(
    len_last_print: int,
    model: BaseModel,
    n_calls: int,
    epochs: int,
    loss_train: float,
    loss_test_rnn: float,
    loss_test_sindy: float,
    time_elapsed: float,
    convergence_value: float,
    sindy_weight: float,
    lr=None,
    warmup_steps: int = 0,
    converged: bool = False,
    finished: bool = False,
    keep_log: bool = False,
    is_notebook: bool = False,
):
    """Print live-updating training status block."""
    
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


def cross_entropy_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    label_smoothing=0.,
    weight: torch.Tensor = None,
    ) -> torch.Tensor:
    """Wrapper for torch's cross entropy loss which does all the reshaping when getting SpiceDataset.ys tensors as predicitons and targets.

    weight: Optional per-category loss weighting, shape (C,) or (1, C) -- passed straight
        through to torch.nn.functional.cross_entropy's own `weight` argument.
    """
    n_actions = target.shape[-1]

    prediction = prediction.reshape(-1, n_actions)
    target = torch.argmax(target.reshape(-1, n_actions), dim=1)

    if weight is not None:
        weight = weight.reshape(-1).to(device=prediction.device, dtype=prediction.dtype)

    return torch.nn.functional.cross_entropy(prediction, target, weight=weight, label_smoothing=label_smoothing)


def _setup_warmup_scaler(n_warmup_steps: int, exp_max: float = 1) -> torch.Tensor:
    """Create exponential warmup scaler for SINDy weight."""
    if n_warmup_steps <= 0:
        return None
    warmup_scaler = torch.exp(torch.linspace(0, exp_max, n_warmup_steps))
    warmup_scaler = (warmup_scaler - warmup_scaler.min()) / (warmup_scaler.max() - warmup_scaler.min()) + 1e-4
    return warmup_scaler



def _run_batch_training(
    model: BaseModel,
    xs: torch.Tensor,
    ys: torch.Tensor,
    optimizer: torch.optim.Optimizer = None,
    sindy_weight: float = 0.,
    sindy_alpha: float = 0.,
    gate_penalty: float = 0.,
    dictionary_penalty: float = 0.,
    n_steps: int = None,
    loss_fn: callable = cross_entropy_loss,
    loss_fn_kwargs: dict = {},
    mask_missing_targets: bool = False,
    ):

    """
    Trains a model with the given batch.
    xs/ys are 5D (E, B, T, W, F) — already bootstrapped.
    mask_missing_targets: also leave out steps whose target is NaN (the warm-up trials of sub-blocks).
    """

    E, B = xs.shape[0], xs.shape[1]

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
                coefficient_penalty = model.compute_weighted_coefficient_penalty(sindy_alpha=sindy_alpha)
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
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # Clip RNN and SINDy gradients independently so unweighted
            # sindy_loss_fit doesn't starve RNN gradients via shared norm
            # if len(optimizer.param_groups) > 1:
            #     torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]['params'], max_norm=1.0)
            #     torch.nn.utils.clip_grad_norm_(optimizer.param_groups[1]['params'], max_norm=1.0)
            # else:
            #     torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        loss_batch += loss_reported
        iterations += 1

    return model, optimizer, loss_batch/iterations


def _initial_session_states(model: BaseModel, xs_train: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Initial state of every session, with keys and shapes from model.init_state().

    States are (W, E, B, ...): memory states end in n_items, but a model may add states of
    other shapes in its init_state() (e.g. a density over a grid), which are carried along too.
    Learnable per-participant initial values override the configured ones.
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
    verbose: bool = False,
) -> tuple:
    """
    Run the frozen RNN forward on the full training data to collect state buffers
    for SINDy ridge solving.

    Args:
        model: RNN model (should be in eval mode with use_sindy=False)
        xs_train: 5D tensor (E, B, T, W, F)
        ys_train: 5D tensor matching xs_train
        verbose: unused

    Returns:
        Tuple of (input_state_buffer, target_state_buffer, xs_flat, ys_flat, valid_mask) over the samples
        that are valid in at least one member, in (trial, session, within-trial step) order; valid_mask
        (E, n_samples) marks each member's non-padded samples.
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
        """(W, E, B, ...) state of trial t -> its kept samples (E, n_kept_t, ...) in (session, step) order."""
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


def _ensemble_pruning(
    model: BaseModel,
    sindy_ensemble_pruning: float,
    sindy_threshold_pruning: float,
    verbose: bool,
    n_terms_pruning: int = None,
):
    """Ensemble-based pruning with optional rate limiting.

    Args:
        n_terms_pruning: Max terms to prune per event (across all modules).
            When set, only the smallest-magnitude candidates are pruned.
            None = no limit (prune all that fail the test).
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
    """
    Lightweight ridge solve: snap SINDy coefficients to their MSE-optimal
    values without touching the optimizer state.

    Runs a frozen RNN forward pass over flattened (trial, session) pairs, chunked with
    automatic OOM backoff (mirrors _run_shooting_eval_batched) -- a single-shot pass over the
    whole flattened dataset can OOM outright on models with large per-sample state (e.g.
    SpiceDDM's evidence_pdf grid), even though the batched SGD loop elsewhere handles the same
    dataset fine. Inside each call_module(), sindy_ridge_accumulate() scatter-adds this chunk's
    contribution to each module's per-participant normal equations; sindy_ridge_finalize()
    solves them once all chunks have been accumulated.

    Returns:
        True if the ridge solve succeeded for all modules, False otherwise.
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
    verbose: bool = False,
) -> tuple:
    """
    Run the frozen RNN forward on the full training data to collect sequential
    state trajectories for multi-step shooting in SINDy refit.

    Unlike _vectorize_state which flattens all (h_t, h_{t+1}) pairs into i.i.d.
    samples, this function preserves the session x trial structure so that
    multi-step windows can be extracted for shooting-based optimization.

    Args:
        model: RNN model (should be in eval mode with use_sindy=False)
        xs_train: 5D tensor (E, B, T, W, F)
        ys_train: 5D tensor matching xs_train
        verbose: Print info

    Returns:
        Tuple of (state_trajectories, nan_mask) where:
        - state_trajectories: Dict[state_key -> (W, E, B, T+1, I)] containing the
          full state trajectory including the initial state at t=0.
        - nan_mask: (E, B, T) boolean mask where True = valid trial (per member,
          since bootstrapped members hold different sessions)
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
    """
    Flatten (W, T) state trajectories into independent one-step (T'=1, W'=1)
    pseudo-sessions, so every within-trial and across-trial transition becomes
    its own teacher-forced one-step regression sample -- regardless of whether
    a given model's sequential structure lives in W (e.g. a within-trial DDM,
    W>1 T=1) or T (standard multi-trial models, W=1 T>1). Feeding the result
    into _run_shooting_epoch_vectorized with K=1 then does genuine one-step
    fitting: init_forward_pass() seeds state from the given prev_state whenever
    it's not None, bypassing memory_state-based initialization entirely, so each
    pseudo-session's teacher-forced h_current is used as-is instead of being
    overwritten by the model's own default initial value.

    Validity is per (trial, within-trial step): within-trial padding is not a
    valid transition, and pseudo-sessions that are padding in every ensemble
    member are dropped.

    Args:
        xs_train: 5D tensor (E, B, T, W, F)
        state_trajectories: Dict[state_key -> (W, E, B, T+1, I)] from
            _vectorize_state_sequential
        n_actions: number of action columns (NaN there marks padding)

    Returns:
        Tuple of (xs_flat, state_trajectories_flat, nan_mask_flat, B_flat):
        - xs_flat: (E, B_flat, 1, 1, F)
        - state_trajectories_flat: Dict[state_key -> (1, E, B_flat, 2, I)]
        - nan_mask_flat: (E, B_flat, 1)
        - B_flat: number of flattened pseudo-sessions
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
    """Vectorized shooting epoch: fold all windows into the batch dimension.

    Instead of looping over windows one at a time (each with its own forward,
    backward, and optimizer step), this function stacks all shooting windows
    into the batch dimension and processes them in parallel.  For K=1 this
    reduces T separate forward+backward passes to a single one; for K>1 it
    reduces T/K × K passes to just K batched passes.  A single backward +
    optimizer step is performed per call.

    Args:
        model: Model in SINDy training mode (use_sindy=True, RNN frozen)
        optimizer: SINDy coefficient optimizer
        xs_train: 5D training data (E, B, T, W, F)
        state_trajectories: Dict[state_key -> (W, E, B, T+1, I)]
        nan_mask: (E, B, T) boolean validity mask
        window_starts: List of trial indices where shooting windows begin
        K: Shooting window size
        batch_sessions: Session indices for this batch (tensor)
        sindy_alpha: L1 penalty strength (None or 0 = disabled)

    Returns:
        Mean loss over all valid steps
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
    # if state_noise_std > 0:
    #     current_state = {
    #         s: v + state_noise_std * torch.randn_like(v)
    #         for s, v in current_state.items()
    #     }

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
                total_loss = total_loss + model.compute_weighted_coefficient_penalty(sindy_alpha=sindy_alpha)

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
    """No-grad ridge-solution evaluation over all B_total sessions, chunked and with
    automatic OOM backoff -- mirrors the batching/backoff the SGD loops right after each
    call site already do. The plain `batch_sessions=torch.arange(B_total)` single-shot
    call this replaces has no such backoff, so on models with a large per-session state
    (e.g. SpiceDDM's evidence_pdf grid) it can OOM outright on datasets the subsequent
    (batched) SGD loop handles fine. Returns (mean_loss, safe_batch_size) so the caller
    can seed the SGD loop's batch size with a value already known to fit.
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


def _run_sindy_training(
    model: BaseModel,
    xs_train: torch.Tensor,
    ys_train: torch.Tensor,
    xs_train_original: torch.Tensor = None,
    ys_train_original: torch.Tensor = None,
    epochs: int = 1000,
    n_warmup_steps: int = 100,
    sindy_alpha: float = None,
    sindy_pruning_frequency: int = None,
    sindy_ensemble_pruning: float = None,
    sindy_threshold_pruning: float = None,
    sindy_pruning_terms: int = None,
    shooting_steps: int = 20,
    sindy_ridge: bool = True,
    epochs_refit: int = None,
    verbose: bool = True,
    resume_state: ResumeState = None,
    resume: dict = None,
    ):

    """
    Two-phase SINDy refit on frozen RNN hidden states.

    Stage 2.1 — Sparsity discovery:
        Reset all presence masks to fully active, re-initialize coefficients,
        and train with multi-step shooting (K=shooting_steps) + pruning + L1
        penalty. Uses the same LR adaptation as Stage 1: warmup at 0.01, then
        drop to 0.001, boost back to 0.01 after pruning events.

    Stage 2.2 — Coefficient estimation:
        Freeze the discovered sparsity pattern, re-initialize coefficients
        within the support, and fit using multi-step shooting (K=shooting_steps)
        without pruning or L1 penalty. Same LR schedule (warmup 0.01 -> 0.001).

    Stage 2.1 uses bootstrapped data. Stage 2.2 optionally re-computes
    trajectories on the full (non-bootstrapped) dataset and averages them
    across ensemble members to create consensus targets.

    Args:
        model: Trained RNN model with SINDy coefficients
        xs_train: 5D training data (E, B, T, W, F) — bootstrapped
        ys_train: 5D training targets — bootstrapped
        xs_train_original: 4D original training data (B, T, W, F) before
            bootstrapping. If provided and E > 1, Stage 2.2 re-computes
            trajectories on full data with ensemble-averaged targets.
        ys_train_original: 4D original training targets
        epochs: Training epochs per stage (default: 1000)
        n_warmup_steps: Warmup epochs per stage (default: 100)
        sindy_alpha: Degree-weighted L1 penalty strength for Stage 2.1
        sindy_pruning_frequency: Epochs between pruning events in Stage 2.1
        sindy_ensemble_pruning: CI test alpha level for Stage 2.1
        sindy_threshold_pruning: Minimum effect size delta for Stage 2.1
        shooting_steps: Rollout horizon K for Stage 2.2. (default: 20)
        epochs_refit: SGD epochs of Stage 2.2 (default None: epochs)
        verbose: Print progress

    Returns:
        BaseModel: Model with refitted SINDy coefficients
    """
    _E, B, T, W, F = xs_train.shape
    E = model.ensemble_size
    resume_stage = None if resume is None else resume['stage']   # '2.1' / '2.2': continue that stage

    # Collect RNN state trajectories (shared across both stages)
    model.eval(use_sindy=False)
    state_trajectories, nan_mask = _vectorize_state_sequential(model, xs_train, ys_train, verbose=verbose)

    # LR constants (same schedule as Stage 1)
    lr_base = 0.01
    lr_warmup = 0.01
    lr_post_pruning = 0.01
    pruning_boost_duration = max(1, int(0.1 * sindy_pruning_frequency)) if sindy_pruning_frequency else 0

    has_sparsity = (sindy_ensemble_pruning is not None
                    or sindy_threshold_pruning is not None)

    # ── Stage 2.1: Sparsity discovery (K=1, with pruning) ────────────────
    if has_sparsity and resume_stage != '2.2':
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
        # but respect theory-driven prior masks (e.g. binary^2 terms) (resumed: restored below)
        for module in (model.get_modules() if resume_stage != '2.1' else []):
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
        ridge_success_21 = _ridge_solve_sindy(model, xs_train, ys_train) if resume_stage != '2.1' else False

        model.fit_sindy = False
        model.train(use_sindy=True)
        for rnn_module in model.submodules_rnn.values():
            rnn_module.eval()

        batch_size_sessions = B_21 if resume_stage != '2.1' else resume['loop']['batch_size_sessions']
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

        if not ridge_success_21 and resume_stage != '2.1':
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
        start_epoch_21 = 0
        loop = restore(resume, '2.1', model, optimizer_21, scheduler_21)
        if loop is not None:
            lr_boost_end, start_epoch_21 = loop['lr_boost_end'], loop['epoch'] + 1
            if verbose:
                print(f'Resuming Stage 2.1 after epoch {start_epoch_21} of {epochs}')

        while True:
            try:
                pbar = tqdm(range(start_epoch_21, epochs))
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

                    if resume_state is not None:
                        resume_state.save('2.1', epoch, model, optimizer_21, scheduler_21,
                                          lr_boost_end=lr_boost_end, batch_size_sessions=batch_size_sessions)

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
            model, xs_full_5d, ys_full_5d, verbose=verbose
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

    # Re-initialize coefficients within discovered support (resumed: restored below)
    for module in (model.get_modules() if resume_stage != '2.2' else []):
        model.sindy_coefficients[module].data = (
            torch.randn_like(model.sindy_coefficients[module].data) * 0.001
            * model.sindy_coefficients_presence[module].float()
        )

    # ── Ridge regression (closed-form one-step solve) ──
    ridge_success = False
    batch_size_sessions = B
    if resume_stage == '2.2':
        ridge_success, sgd_epochs = resume['loop']['ridge_success'], resume['loop']['sgd_epochs']
        batch_size_sessions = resume['loop']['batch_size_sessions']
    elif sindy_ridge:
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

    if not ridge_success and resume_stage != '2.2':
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

    start_epoch_22 = 0
    loop = restore(resume, '2.2', model, optimizer_22, scheduler_22)
    if loop is not None:
        start_epoch_22 = loop['epoch'] + 1
        if verbose:
            print(f'Resuming Stage 2.2 after epoch {start_epoch_22} of {sgd_epochs}')

    while True:
        try:
            pbar = tqdm(range(start_epoch_22, sgd_epochs))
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
                if resume_state is not None:
                    resume_state.save('2.2', epoch, model, optimizer_22, scheduler_22, ridge_success=ridge_success,
                                      sgd_epochs=sgd_epochs, batch_size_sessions=batch_size_sessions)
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
    sindy_reconditioning_epochs: int = 3,

    convergence_threshold: float = 0,
    verbose: bool = False,
    keep_log: bool = False,
    path_save_checkpoints: str = None,
    resume_state: ResumeState = None,
    resume: dict = None,
) -> Tuple[BaseModel, torch.optim.Optimizer, float, float, float]:
    """
    Joint RNN-SINDy optimization with ensemble pruning.

    Trains RNN to predict behavior while SINDy regularization pushes
    dynamics toward sparse equations. Periodic pruning via minimum-effect
    CI test: a term survives iff |mean| - t_crit * SE > delta, combining
    statistical significance and practical significance in one test.
    Optional participant filtering for cross-participant consistency.
    After each pruning event, SINDy coefficients are ridge-recalibrated.

    Objective: L_total = L_CE(y, ŷ) + λ_sindy * L_SINDy + α * L_penalty

    Returns:
        Tuple of (model, optimizer, loss_train, loss_test_rnn, loss_test_sindy)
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

    # Handle zero epochs case
    # if epochs == 0:
    #     if verbose:
    #         print('No training epochs specified. Model will not be trained.')
    #     return model, optimizer, 0., 0.

    # Training state
    continue_training = True
    converged = False
    n_calls_to_train_model = 0
    convergence_value = 1
    last_loss = 1
    recency_factor = 0.5
    len_last_print = 0
    t_start_total = time.time()
    loss_train = 0
    loss_test_rnn = None
    loss_test_sindy = None
    is_notebook = _is_notebook()

    # resumed fit: continue after the last finished epoch
    loop = restore(resume, '1', model, optimizer, lr_scheduler)
    if loop is not None:
        n_calls_to_train_model, convergence_value, last_loss = loop['n_calls'], loop['convergence_value'], loop['last_loss']
        loss_train, loss_test_rnn, loss_test_sindy = loop['loss_train'], loop['loss_test_rnn'], loop['loss_test_sindy']
        continue_training = n_calls_to_train_model < epochs and not convergence_value < convergence_threshold
        if verbose:
            print(f'Resuming Stage 1 after epoch {n_calls_to_train_model} of {epochs}')

    # Main training loop
    while continue_training:
        try:  # try because of possibility for manual early stopping via keyboard interrupt
            # --- Learning rate adaptation ---
            # lr_scheduler.step(n_calls_to_train_model)

            if epochs > 0:
                loss_train = 0
                t_start = time.time()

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
            
            # Unified pruning event with ridge recalibration
            if (sindy_weight > 0
                and sindy_pruning_frequency is not None
                # and n_calls_to_train_model >= n_warmup_steps
                ):

                if ((sindy_ensemble_pruning is None or model.ensemble_size==1)
                    and sindy_threshold_pruning is not None
                    and n_calls_to_train_model >= n_warmup_steps
                    ):
                    # Fallback: per-epoch patience tracking for per-member threshold pruning
                    model.sindy_coefficient_patience(threshold=sindy_threshold_pruning)

                
                if (n_calls_to_train_model % sindy_pruning_frequency == 0
                    or n_calls_to_train_model == 1
                    # and n_calls_to_train_model >= n_warmup_steps
                    ):
                    
                    # pruning
                    if n_calls_to_train_model >= n_warmup_steps:       
                        
                        # Ridge solve before pruning: snap coefficients to MSE-optimal
                        # so pruning decisions are based on clean estimates
                        # _ridge_solve_sindy(model, xs_train, ys_train)
                        
                        pruned = False
                        if (sindy_ensemble_pruning is not None 
                            and model.ensemble_size > 1
                            ):
                            model, pruned = _ensemble_pruning(
                                model=model,
                                sindy_ensemble_pruning=sindy_ensemble_pruning,
                                sindy_threshold_pruning=sindy_threshold_pruning,
                                n_terms_pruning=sindy_pruning_terms,
                                verbose=verbose,
                                )

                        elif sindy_threshold_pruning is not None and sindy_threshold_pruning > 0:
                            # Fallback: per-member threshold pruning only (no ensemble test)
                            model.sindy_coefficient_pruning(patience=sindy_pruning_frequency, n_terms_pruning=sindy_pruning_terms)
                            pruned = True

                        # Reset coefficients + optimizer state, ridge solve + reconditioning
                        # if pruned:
                        #     _ridge_recalibrate_sindy(model, xs_train, ys_train, optimizer, n_reconditioning_epochs=sindy_reconditioning_epochs)

            # Check convergence
            dloss = last_loss - (loss_test_rnn if dataloader_test is not None else loss_train)
            convergence_value += recency_factor * (np.abs(dloss) - convergence_value)
            converged = convergence_value < convergence_threshold
            continue_training = not converged and n_calls_to_train_model < epochs
            last_loss = loss_test_rnn if dataloader_test is not None else loss_train

            # resume state after every epoch
            if resume_state is not None and epochs > 0:
                resume_state.save('1', n_calls_to_train_model, model, optimizer, lr_scheduler,
                                  n_calls=n_calls_to_train_model, convergence_value=convergence_value, last_loss=last_loss,
                                  loss_train=loss_train, loss_test_rnn=loss_test_rnn, loss_test_sindy=loss_test_sindy,
                                  batch_size=batch_size)

            # Display training status
            if verbose:
                len_last_print = _print_training_status(
                    len_last_print=len_last_print,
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
                    warmup_steps=n_warmup_steps,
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
    """
    Ensemble ratio test: a term survives iff a sufficient fraction of
    ensemble members have |coefficient| > threshold.

    Args:
        coefficients: [E, P, X, terms] raw coefficient values
        presence: [E, P, X, terms] boolean presence mask
        threshold: minimum absolute coefficient value for a member to
                   count as supporting the term (default: 0.0)
        ratio: minimum fraction of ensemble members that must exceed
               the threshold for the term to survive (default: 0.6)

    Returns:
        [P, X, terms] boolean mask — True where term passes the ratio test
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
    """
    Per-participant ensemble confidence filtering via the ensemble ratio test.

    For each (participant, experiment, term), tests whether a sufficient
    fraction of ensemble members agree the term is non-zero.

    Args:
        model: trained model with SINDy coefficients
        verbose: print filtering results
        **test_fn_kwargs: keyword arguments passed to _ensemble_ratio_test
            (threshold, ratio)

    Returns:
        Dict mapping module names to [P, X, terms] boolean masks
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
    """
    Ensemble ratio-test filtering per (participant, experiment, term).

    Args:
        model: trained model with SINDy coefficients
        ensemble_test_kwargs: keyword arguments passed to _ensemble_ratio_test
            (threshold, ratio). None skips ensemble filtering.
        verbose: print filtering results

    Returns:
        Dict mapping module names to [P, X, terms] boolean masks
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
    sindy_reconditioning_epochs: int = 3,
    sindy_refit: bool = True,
    sindy_ridge: bool = True,
    sindy_shooting_steps: int = 20,
    sindy_refit_epochs: int = 1000,

    verbose: bool = True,
    keep_log: bool = False,
    path_save_checkpoints: str = None,
) -> Tuple[BaseModel, torch.optim.Optimizer, float]:
    """
    Two-stage SPICE training pipeline with ensemble pruning.

    Stage 1 (Joint Training with Minimum-Effect CI Pruning):
        Train RNN + SINDy jointly with L_CE + λ_sindy * L_SINDy + α * L_penalty.
        Periodic pruning via minimum-effect CI test: a term survives iff
        |mean| - t_crit * SE > delta, where delta = sindy_threshold_pruning.
        This unifies statistical significance and practical significance in
        a single test, avoiding the cascade where per-member threshold pruning
        erodes ensemble consensus. Terms must fail 2 consecutive pruning events
        before permanent removal. After each pruning event, SINDy coefficients
        are ridge-recalibrated and the optimizer is reconditioned.

    Stage 2 (Final SINDy Refit):
        Freeze RNN weights and refit SINDy coefficients via ridge solve on
        stable hidden states. Single-pass: solve → prune → refit.

    Args:
        model: RNN model with SINDy integration
        dataset_train: Training dataset
        dataset_test: Validation dataset (optional)
        optimizer: PyTorch optimizer
        epochs: Total training epochs
        batch_size: Training batch size (None = auto-detect max via GPU probing, int = fixed)
        bootstrap: Resample training sessions with replacement per ensemble member
            (only when ensemble_size > 1). False = every member sees the full dataset,
            so members differ only by initialization and dropout.
        n_steps: BPTT truncation length
        subblock_trials: Stage 1 trains on sub-blocks of this many trials instead of whole sessions: the
            sub-blocks of all sessions run in parallel, so a batch steps through subblock_warmup + subblock_trials
            trials instead of a session's. None = whole sessions. Stage 2, the validation and the final losses
            use whole sessions.
        subblock_warmup: Trials before every sub-block that run (from the initial state) but do not count in the
            loss, to bring the state to where the sub-block starts.
        checkpoint_trials: Gradient checkpointing of the trials in Stage 1 (models that run their trials through
            BaseModel.run_trial): same gradients, the backward pass keeps one trial's intermediate results instead
            of all, at the cost of recomputing every trial's forward pass once.
        convergence_threshold: Early stopping threshold
        loss_fn: Loss function for behavioral prediction
        sindy_weight: λ_sindy regularization strength
        sindy_alpha: Degree-weighted L1 penalty strength
        gate_penalty: L1 penalty on the individual-level gates sigmoid(U @ embedding) of the RNN modules (0 = disabled)
        dictionary_penalty: Log penalty on the group-level feature weights of the RNN modules (0 = disabled)
        sindy_threshold_pruning: Minimum |coefficient| for a member to count as
            supporting a term in the ensemble ratio test. When
            sindy_ensemble_pruning is None, falls back to per-member hard
            thresholding. (None or 0 to disable; default: None)
        sindy_pruning_frequency: Epochs between pruning events
        sindy_ensemble_pruning: Minimum fraction of ensemble members that must
            exceed sindy_threshold_pruning for a term to survive (ensemble
            ratio test). Primary pruning mechanism. None to disable.
        sindy_reconditioning_epochs: Number of pure SINDy SGD epochs after each
            ridge recalibration to warm-start the optimizer. Uses one-shot
            gradient seeding on the first epoch. (default: 3, 0 to disable)
        sindy_refit_epochs: SGD epochs of Stage 2.2 (coefficient estimation). (default: 1000)
        sindy_shooting_steps: Number of consecutive trials to roll out in SINDy
            mode during Stage 2 coefficient fitting before computing loss.
            1 = one-step-ahead. Values > 1 enable multi-step shooting which
            penalizes error accumulation and produces more stable autoregressive
            rollouts. (default: 20)
        verbose: Print progress
        keep_log: Keep full training log (vs. live update)
        n_warmup_steps: Warmup epochs for SINDy weight (no pruning during warmup)
        path_save_checkpoints: Path for saving checkpoints

    Returns:
        Tuple of (trained_model, optimizer)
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
    
    # resumable fit: the state of the last finished epoch, saved next to the model (spice_resume.py)
    resume_state = ResumeState(path_save_checkpoints if path_save_checkpoints is not None else getattr(model, '_save_path', None))
    resume = resume_state.load()
    if resume is not None and verbose:
        print(f"Resuming the fit from {resume_state.path} (Stage {resume['stage']}, epoch {resume['epoch']})")

    # Promote training data once: 4D (B, T, W, F) -> 5D (E, B, T, W, F)
    E = model.ensemble_size
    B = dataset_train.xs.shape[0]
    bootstrap = bootstrap and E > 1
    if bootstrap:
        bootstrap_indices = torch.randint(0, B, (E, B))
        if resume is not None and 'bootstrap_indices' in resume['common']:
            bootstrap_indices = resume['common']['bootstrap_indices']
        resume_state.common['bootstrap_indices'] = bootstrap_indices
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
    if resume is not None and resume['stage'] != '1':
        restore_model(model, resume['model'])   # Stage 1 finished: continue in Stage 2 with its RNN
    elif epochs > 0:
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
        if resume is not None:
            batch_size = resume['loop']['batch_size']
        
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
                    sindy_reconditioning_epochs=sindy_reconditioning_epochs,

                    verbose=verbose,
                    keep_log=keep_log,
                    path_save_checkpoints=path_save_checkpoints,
                    resume_state=resume_state,
                    resume=resume,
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
            resume_state=resume_state,
            resume=resume if resume is not None and resume['stage'] != '1' else None,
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
                path_save_checkpoints=None,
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
                path_save_checkpoints=None,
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
