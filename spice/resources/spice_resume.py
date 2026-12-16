"""Resumable training: the state of a SPICE fit after every epoch of every stage, so that a fit that was killed
(e.g. a preempted cluster job) continues from its last finished epoch instead of starting over.

The state is written next to the model file, as <model>_resume.pt, after every epoch of Stage 1, 2.1 and 2.2: the
model (state dict and the SINDy masks and pruning counters, which are not in the state dict), the stage's optimizer
and lr scheduler, the stage's loop variables and the random number generators (torch CPU and CUDA, numpy, random).
It is written atomically (temporary file + rename), so a job killed while writing leaves the previous epoch's state.
SpiceEstimator.fit removes it once the fitted model is saved.

A resumed fit continues the same run (same seed, bootstrap, schedules and random streams), but it is not bit-identical
to an uninterrupted one: GPU kernels sum in a varying order, and a job may resume on other hardware or with other
compiled kernels.
"""

import os
import random
from typing import Optional

import numpy as np
import torch


class ResumeState:
    """Reads and writes the resume state of one fit; disabled (no-op) without a model path."""

    def __init__(self, path_model: Optional[str]):
        self.path = None if path_model is None else f'{os.path.splitext(path_model)[0]}_resume.pt'
        self.common = {}   # fixed for the whole fit (e.g. the bootstrap indices), saved with every epoch

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def load(self) -> Optional[dict]:
        if not self.enabled or not os.path.isfile(self.path):
            return None
        return torch.load(self.path, map_location='cpu', weights_only=False)

    def save(self, stage: str, epoch: int, model, optimizer=None, scheduler=None, **loop) -> None:
        """State after `epoch` (0-based, finished) of `stage` ('1', '2.1', '2.2'); `loop`: the stage's loop variables."""
        if not self.enabled:
            return
        state = dict(
            stage=stage, epoch=epoch, loop=loop, common=self.common, model=model_state(model),
            optimizer=None if optimizer is None else optimizer.state_dict(),
            scheduler=None if scheduler is None else scheduler.state_dict(),
            rng=rng_state(),
        )
        directory, name = os.path.split(self.path)
        os.makedirs(directory or '.', exist_ok=True)
        temporary = os.path.join(directory, f'.tmp{os.getpid()}_{name}')
        torch.save(state, temporary)
        os.replace(temporary, self.path)

    def clear(self) -> None:
        if self.enabled and os.path.isfile(self.path):
            os.remove(self.path)


def model_state(model) -> dict:
    """The model's state dict plus the SINDy masks and counters kept outside it."""
    copy = lambda tensors: {key: value.detach().cpu().clone() for key, value in tensors.items()}
    return dict(
        state_dict={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        presence=copy(model.sindy_coefficients_presence),
        prior_mask=copy(model.sindy_coefficients_prior_mask),
        patience=copy(model.sindy_pruning_patience_counters),
    )


def restore_model(model, state: dict) -> None:
    """Load a model_state into the model in place (masks and counters keep their tensors and devices)."""
    model.load_state_dict(state['state_dict'])
    for name in ('presence', 'prior_mask', 'patience'):
        target = {'presence': model.sindy_coefficients_presence, 'prior_mask': model.sindy_coefficients_prior_mask,
                  'patience': model.sindy_pruning_patience_counters}[name]
        for key, value in state[name].items():
            target[key].copy_(value.to(target[key].device))


def rng_state() -> dict:
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        numpy=np.random.get_state(),
        random=random.getstate(),
    )


def restore_rng(state: dict) -> None:
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available() and len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['random'])


def restore(resume: Optional[dict], stage: str, model, optimizer=None, scheduler=None) -> Optional[dict]:
    """If `resume` is the state of `stage`: restore model, optimizer, scheduler and RNG and return the loop variables
    (with 'epoch', the last finished epoch); otherwise None."""
    if resume is None or resume['stage'] != stage:
        return None
    restore_model(model, resume['model'])
    if optimizer is not None and resume['optimizer'] is not None:
        optimizer.load_state_dict(resume['optimizer'])
    if scheduler is not None and resume['scheduler'] is not None:
        scheduler.load_state_dict(resume['scheduler'])
    restore_rng(resume['rng'])
    return dict(resume['loop'], epoch=resume['epoch'])
