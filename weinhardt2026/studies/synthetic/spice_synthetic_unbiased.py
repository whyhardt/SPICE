"""Precoded choice model (spice.precoded.choice) without module constants, for the Q-learning recovery checks.

value_reward_chosen, value_reward_not_chosen and value_choice are set up with include_bias=False (no RNN feature bias,
no SINDy constant), as the value modules of the bandit studies since 2026-12-15: on the action-masked reward value a
constant mimics a choice kernel next to the choice module, and value_choice updates all items, so its constant shifts
every logit equally. The Q-learning ground truth has no such constants either."""

from spice.precoded.choice import CONFIG, SpiceModel as _ChoiceModel


class SpiceModel(_ChoiceModel):

    unbiased_modules = ('value_reward_chosen', 'value_reward_not_chosen', 'value_choice')

    def __init__(self, **kwargs):
        """Create the model and set the modules in `unbiased_modules` up again without a constant.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)
        for module in self.unbiased_modules:
            self.setup_module(key_module=module, include_bias=False)
