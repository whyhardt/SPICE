"""Input levels of the mechanism-dynamics figure per study (spice.utils.analysis.mechanism_dynamics), read by
run_equation_discovery.py.

LEVELS[study][module]:
    stateful module   [({input: value}, label)]: one return-map panel per level
    stateless module  dict(input=, range=(lo, hi), xlabel=[, series=[({other inputs}, label)]]): h over one input,
                      or dict(conditions=[({input: value}, label)]): h per condition
FIXED[study]: inputs held at a value other than 0 in every panel.
Modules not listed get the defaults (all inputs 0; h over the first input in [0, 1]). Values are on the scale the
model sees (its input normalization), labels say what they mean.
"""

_REWARD_01 = [({'reward[t]': 1}, 'rewarded (r = 1)'), ({'reward[t]': 0}, 'unrewarded (r = 0)')]
_CHOICE = [({'choice[t]': 1}, 'chosen (c = 1)'), ({'choice[t]': 0}, 'not chosen (c = 0)')]
_NOT_CHOSEN = [({}, 'not chosen')]
_PAYOUTS = [({'reward[t]': .2}, 'low payout (r = .2)'), ({'reward[t]': .5}, 'mean payout (r = .5)'),
            ({'reward[t]': .8}, 'high payout (r = .8)')]
_HARVESTS = [({'reward[t]': r}, f'harvest, r = {r}') for r in (.2, .5, .8)]
# circular tracking tasks: δ = |prediction error| / scale, c caught
_FOUCAULT = {
    'learning_rate': [({'|prediction_error|': .05, 'caught': 1}, 'caught (δ = .05, 9°)'),
                      ({'|prediction_error|': .3}, 'missed, δ = .3 (54°)'),
                      ({'|prediction_error|': .7}, 'missed, δ = .7 (126°)')],
    'move_probability': dict(input='|observed_error|', range=(0., 1.), xlabel='e = |beam − paddle| / 180°',
                             series=[({}, 'belief at paddle (d = 0)'), ({'|belief_paddle_distance|': .2}, 'd = .2 (36°)'),
                                     ({'|belief_paddle_distance|': .4}, 'd = .4 (72°)'),
                                     ({'|belief_paddle_distance|': .6}, 'd = .6 (108°)')]),
}

LEVELS = {
    'braun2018': {
        'task_switch': [({'switch': 0}, 'after a repeat (s = 0)'), ({'switch': 1}, 'after a switch (s = 1)')],
        'reward_switch': dict(input='dreward_tasks', range=(-.3, .3), xlabel='Δr = (other − current task value) / 10'),
        'fatigue_switch': dict(input='block', range=(1 / 12, 1.), xlabel='b = block / 12'),
    },
    'bustamante2023': {
        'value_wm_reward_chosen': _HARVESTS,
        'value_wm_reward_not_chosen': [({}, 'exit')],
        'value_reward_chosen': _HARVESTS,
        'value_reward_not_chosen': [({}, 'exit')],
        'value_choice': [({'choice[t]': 1}, 'after a harvest (c = 1)'), ({'choice[t]': 0}, 'after an exit (c = 0)')],
        'leave_threshold': dict(conditions=[
            ({'is_msit': 0, 'is_high': 0}, 'physical low'), ({'is_msit': 0, 'is_high': 1}, 'physical high'),
            ({'is_msit': 1, 'is_high': 0}, 'MSIT low'), ({'is_msit': 1, 'is_high': 1}, 'MSIT high')]),
    },
    'dezfouli2019': {
        'value_wm_reward_chosen': dict(conditions=[({'reward[t]': 0}, 'r = 0'), ({'reward[t]': 1}, 'r = 1')]),
        'value_wm_reward_not_chosen': _NOT_CHOSEN,
        'value_reward_chosen': _REWARD_01,
        'value_reward_not_chosen': _NOT_CHOSEN,
        'value_choice': _CHOICE,
    },
    'eckstein2026': {
        'value_wm_reward_chosen': dict(input='reward[t]', range=(0., 1.), xlabel='r = payout'),
        'value_wm_reward_not_chosen': _NOT_CHOSEN,
        'value_reward_chosen': [_PAYOUTS[0], _PAYOUTS[2]],
        'value_reward_not_chosen': _NOT_CHOSEN,
        'value_choice': _CHOICE,
        'bias_attention': [({}, 'chosen option'), ({'is_adjacent': 1}, 'adjacent (a = 1)'),
                           ({'is_opposite': 1}, 'opposite (o = 1)')],
    },
    'ganesh2024a': {
        'perception_certainty': dict(input='contr_diff[t]', range=(0., .45), xlabel='|Δ| = |contrast difference|'),
        # the value modules get the uncertainty u = 1 - κ
        'value_reward_chosen': [({'reward[t]': 1, 'uncertainty[t]': 0}, 'reward, certain (κ = 1)'),
                                ({'reward[t]': 1, 'uncertainty[t]': .5}, 'reward, uncertain (κ = .5)'),
                                ({'reward[t]': 0, 'uncertainty[t]': 0}, 'no reward, certain (κ = 1)')],
        'value_reward_not_chosen': [({'uncertainty[t]': 0}, 'certain (κ = 1)'), ({'uncertainty[t]': .5}, 'uncertain (κ = .5)')],
        'value_choice': [({'choice[t]': 1, 'uncertainty[t]': 0, 'uncertainty_next[t+1]': 0}, 'chosen, certain'),
                         ({'choice[t]': 1, 'uncertainty[t]': .5, 'uncertainty_next[t+1]': .5}, 'chosen, uncertain (κ = .5)'),
                         ({'choice[t]': 0, 'uncertainty[t]': 0, 'uncertainty_next[t+1]': 0}, 'not chosen, certain')],
    },
    'bruckner2025': {
        # δ = |PE| / 0.5 (clipped to 1), c caught, helicopter hidden (v = 0)
        'learning_rate': [({'|prediction_error|': .05, 'caught': 1}, 'caught (δ = .05)'),
                          ({'|prediction_error|': .3}, 'missed, δ = .3'),
                          ({'|prediction_error|': .8}, 'missed, δ = .8')],
        'anchoring': dict(input='push', range=(-1., 1.), xlabel='p = push of the bucket / 0.3',
                          series=[({}, 'helicopter hidden'), ({'helicopter_outcome_distance': .5}, 'visible, O = .5')]),
        'perseveration': dict(input='|predicted_update|', range=(0., 1.), xlabel='u = |predicted update| / 0.1'),
    },
    'weber2024': {
        # δ = |PE| / 180°, c caught; low volatility and noise
        'learning_rate': [({'|prediction_error|': .05, 'caught': 1}, 'caught (δ = .05, 9°)'),
                          ({'|prediction_error|': .2}, 'missed, δ = .2 (36°)'),
                          ({'|prediction_error|': .6}, 'missed, δ = .6 (108°)')],
        # move value of a direction: d = distance from the shield to the belief seen from that direction / 180°
        # (20° = .11, outside the 10° catch zone, near the median |error|), m moving that way, o the other way,
        # τ = frames moving that way / 20
        'move': [({'distance': 20 / 180}, 'at rest, belief 20° ahead'),
                 ({'distance': 20 / 180, 'move_continue': 1, 'move_duration': .5}, 'moving toward it for 10 frames'),
                 ({'distance': -20 / 180, 'move_other': 1}, 'moving away, belief 20° behind')],
    },
    'foucault2026_changepoint': _FOUCAULT,
    'foucault2026_randomwalk': _FOUCAULT,
}

FIXED = {}
