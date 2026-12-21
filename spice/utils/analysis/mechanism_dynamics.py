"""Mechanism dynamics: every mechanism's equation as a function, in one figure, one row per mechanism (M1, M2, ...).

A carrier's equation is its module's consensus equation: every signed term it carries in >= `votes` seeds, with the
median coefficient over the seeds that give it that term with that sign. The typical equation of a mechanism takes,
per term, the median coefficient over all its carriers (0 where a carrier lacks the term).

Stateful modules (the module's own state h is in its library) update residually, h_{t+1} = h_t + sum_k c_k term_k:
at fixed inputs this is a return map f(h) = h + g(h), g a polynomial in h. Its fixed points solve g(h*) = 0; one is
stable when |f'(h*)| < 1 (monotone for f' >= 0, oscillating below 0), with half-life ln 0.5 / ln |f'(h*)| updates.
One panel per input level (`levels[module]`: [({input: value}, label)]; default: all inputs 0): carriers' maps thin,
the typical map bold, the diagonal dashed, a cobweb from h_0 = 0, fixed points (filled = stable; small dots: the
carriers' stable ones).

Stateless modules (no state in the library, h = sum_k c_k term_k of the current inputs) get one panel: h over one
input (`levels[module]` = dict(input=, range=(lo, hi), xlabel=, series=[({other inputs}, label)])) or over discrete
conditions (dict(conditions=[({inputs}, label)])); default: h over the module's first input in [0, 1].

Inputs not set by a level are held at `fixed` (default 0).

A row may also compare several carrier groups (``plot_dynamics``; e.g. the carriers of a term with either sign): one
typical curve per group in its own colour, the carriers' thin curves in the same colour, no cobweb.

Written: figure_mechanism_dynamics (annotated: row labels, panel titles, fixed points; `clean`: marks, axes and tick
labels only) and mechanism_dynamics.csv (per mechanism and level: typical equation, fixed points, carrier counts).
"""

import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from spice.utils.analysis.coefficient_betas import consensus_presence
from spice.utils.analysis.equation_discovery import save_figure
from spice.utils.plotting import EMPTY_COLOR, palette_colors

PANEL = 3.0             # inches per panel
COBWEB_STEPS = 12
MAX_RANGE = 10.         # return maps are drawn on at most [-10, 10]
CARRIER_COLOR = '#80cbb7'
TYPICAL_COLOR = '#25a983'
INK, MUTE = '#1f3b47', '#5f6b70'


# ── Equations ───────────────────────────────────────────────────────

def factors(term):
    """'a^2*b' -> [('a', 2), ('b', 1)]; '1' -> []."""
    if term == '1':
        return []
    out = []
    for factor in term.split('*'):
        name, _, power = factor.partition('^')
        out.append((name, int(power or 1)))
    return out


def is_stateful(module, library):
    """The module's own state is one of its terms' factors."""
    return any(name == module for term in library for name, _ in factors(term))


def module_inputs(module, library):
    """The module's inputs in library order (every factor that is not its state)."""
    return list(dict.fromkeys(name for term in library for name, _ in factors(term) if name != module))


def carrier_equation(matrices_per_seed, consensus, module, participant):
    """{term: coefficient} of one participant: its consensus terms, each with the median coefficient over the seeds
    that give it the term with the consensus sign."""
    terms = matrices_per_seed[0][module]['terms']
    values = np.stack([m[module]['values'][participant] for m in matrices_per_seed])
    present = np.stack([m[module]['presence'][participant] > 0 for m in matrices_per_seed])
    equation = {}
    for key, held in zip(consensus[module]['terms'], consensus[module]['presence'][participant]):
        if not held:
            continue
        term, sign = key.rsplit(' (', 1)
        column = terms.index(term)
        same_sign = present[:, column] & ((values[:, column] > 0) if sign[0] == '+' else (values[:, column] < 0))
        equation[term] = float(np.median(values[same_sign, column]))
    return equation


def typical_equation(equations, library):
    """Per term the median coefficient over `equations` (0 where one lacks it); zero terms dropped."""
    typical = {term: float(np.median([e.get(term, 0.) for e in equations])) for term in library}
    return {term: c for term, c in typical.items() if c != 0}


def polynomial_in_state(equation, module, inputs, degree=2):
    """Coefficients (ascending powers of h) of g(h) = sum_k c_k term_k at fixed `inputs`."""
    polynomial = np.zeros(degree + 1)
    for term, coefficient in equation.items():
        power, value = 0, coefficient
        for name, p in factors(term):
            if name == module:
                power += p
            else:
                value *= inputs.get(name, 0.) ** p
        polynomial[power] += value
    return polynomial


def evaluate(equation, inputs):
    """sum_k c_k term_k at `inputs` ({input: value or array})."""
    total = 0.
    for term, coefficient in equation.items():
        value = coefficient
        for name, p in factors(term):
            value = value * np.asarray(inputs.get(name, 0.), dtype=float) ** p
        total = total + value
    return total


def fixed_points(polynomial):
    """Real roots h* of g = 0 with slope f'(h*) = 1 + g'(h*), stability and half-life; [] when g has none (a drift)."""
    if not np.any(polynomial[1:] != 0):
        return []
    points = []
    for root in np.roots(polynomial[::-1]):
        if abs(root.imag) > 1e-9:
            continue
        h = float(root.real)
        slope = float(1 + sum(k * polynomial[k] * h ** (k - 1) for k in range(1, len(polynomial))))
        stable = abs(slope) < 1
        points.append({'h': h, 'slope': slope, 'stable': bool(stable),
                       'half_life': float(np.log(.5) / np.log(abs(slope))) if 0 < abs(slope) < 1 else None,
                       'kind': 'stable' if 0 <= slope < 1 else 'stable, oscillating' if stable else 'unstable'})
    return points


def classify(points):
    if not points:
        return 'no fixed point'
    return 'stable' if any(p['stable'] for p in points) else 'unstable'


def equation_text(equation, module):
    """'−0.20 + 0.67 reward[t] − 0.15 h' (state written h)."""
    parts = []
    for term, coefficient in equation.items():
        if abs(coefficient) < 5e-3:
            continue
        symbol = '' if term == '1' else '·'.join(
            ('h' if name == module else name) + ('²' if p == 2 else f'^{p}' if p > 2 else '') for name, p in factors(term))
        parts.append(f"{'−' if coefficient < 0 else '+'} {abs(coefficient):.2f}{(' ' + symbol) if symbol else ''}")
    text = ' '.join(parts) if parts else '0'
    return text[2:] if text.startswith('+ ') else text.replace('− ', '−', 1)


# ── Panels ──────────────────────────────────────────────────────────

def default_setting(module, library):
    if is_stateful(module, library):
        return [({}, 'inputs = 0')]
    inputs = module_inputs(module, library)
    return dict(input=inputs[0] if inputs else None, range=(0., 1.), xlabel=inputs[0] if inputs else '')


def stateful_rows(code, module, equations, typical, levels, fixed, group=None):
    """Per level: the typical map's fixed points and the carriers' stability counts."""
    rows = []
    for value, label in levels:
        inputs = {**fixed, **value}
        polynomial = polynomial_in_state(typical, module, inputs)
        points = fixed_points(polynomial)
        counts = {'stable': 0, 'unstable': 0, 'no fixed point': 0}
        for equation in equations:
            counts[classify(fixed_points(polynomial_in_state(equation, module, inputs)))] += 1
        base = {'code': code, 'group': group, 'module': module, 'kind': 'stateful', 'level': label, 'n_carriers': len(equations),
                'equation': equation_text({'1': polynomial[0], module: polynomial[1],
                                           **{f'{module}^{k}': polynomial[k] for k in range(2, len(polynomial))}}, module),
                'carriers_stable': counts['stable'], 'carriers_unstable': counts['unstable'],
                'carriers_no_fixed_point': counts['no fixed point']}
        rows += [{**base, 'fixed_point': p['h'], 'slope': p['slope'], 'stability': p['kind'],
                  'half_life': p['half_life']} for p in points] or [{**base, 'stability': 'no fixed point'}]
    return rows


def plot_return_map(ax, module, groups, inputs, limit, annotated, title):
    """`groups`: [(label, carriers' equations, typical, colour, carrier colour)]; one group gets the cobweb from h_0 = 0
    and the note on its stable point."""
    states = np.linspace(-limit, limit, 400)
    ax.plot(states, states, color=MUTE, lw=0.9, ls='--', zorder=2)
    single = len(groups) == 1
    for label, equations, typical, color, carrier_color in groups:
        carrier_points = []
        for equation in equations:
            polynomial = polynomial_in_state(equation, module, inputs)
            ax.plot(states, states + np.polyval(polynomial[::-1], states), color=carrier_color, lw=0.6,
                    alpha=0.4 if single else 0.25, zorder=1)
            carrier_points += [p['h'] for p in fixed_points(polynomial) if p['stable'] and abs(p['h']) <= limit]
        polynomial = polynomial_in_state(typical, module, inputs)
        update = lambda h: h + np.polyval(polynomial[::-1], h)
        ax.plot(states, update(states), color=color, lw=2.4, zorder=3, label=label)
        if single:
            h, xs, ys = 0., [0.], [0.]
            for _ in range(COBWEB_STEPS):
                following = float(np.clip(update(h), -limit, limit))
                xs += [h, following]
                ys += [following, following]
                h = following
            ax.plot(xs, ys, color=INK, lw=0.8, zorder=4)
            ax.plot(carrier_points, carrier_points, 'o', ms=2.5, mec='none', mfc=INK,
                    alpha=min(0.6, 8 / max(len(carrier_points), 1)), zorder=4)
        points = [p for p in fixed_points(polynomial) if abs(p['h']) <= limit]
        edge = INK if single else color
        for p in points:
            ax.plot(p['h'], p['h'], 'o', ms=8, mec=edge, mew=1.4, mfc=edge if p['stable'] else 'white', zorder=5)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    if annotated:
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('$h_t$', fontsize=10)
        ax.set_ylabel('$h_{t+1}$', fontsize=10)
        if single:
            stable = [p for p in fixed_points(polynomial) if abs(p['h']) <= limit and p['stable']]
            if stable:
                p = stable[0]
                minus = lambda v: f'{v:.2f}'.replace('-', '−')
                note = f"h* = {minus(p['h'])}, f′ = {minus(p['slope'])}" + (f"\nhalf-life {p['half_life']:.1f}" if p['half_life'] else '')
            else:
                note = 'no stable point'
            ax.text(0.97, 0.03, note, transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color=INK)
        else:
            ax.legend(frameon=False, fontsize=7.5, loc='best')


def plot_stateless(ax, module, groups, setting, fixed, annotated):
    """h over one input (curves, one per series) or over conditions; `groups` as in ``plot_return_map`` (several
    groups: one curve each, at the first series). Returns the CSV rows' (group, label, input value, h)."""
    values = []
    single = len(groups) == 1
    if 'conditions' in setting:
        conditions = setting['conditions']
        positions = np.arange(len(conditions))
        for group, equations, typical, color, carrier_color in groups:
            for equation in equations:
                ax.plot(positions, [evaluate(equation, {**fixed, **c}) for c, _ in conditions], color=carrier_color,
                        lw=0.6, alpha=0.4 if single else 0.25, zorder=1)
            heights = [float(evaluate(typical, {**fixed, **c})) for c, _ in conditions]
            ax.plot(positions, heights, '-o', color=color, lw=2.4, ms=6, mfc=INK if single else color,
                    mec=INK if single else color, zorder=3, label=group)
            values += [(group, label, None, h) for (_, label), h in zip(conditions, heights)]
        ax.set_xticks(positions, [label for _, label in conditions] if annotated else [''] * len(conditions),
                      fontsize=8, rotation=20 if annotated else 0)
        ax.set_xlim(-0.3, len(conditions) - 0.7)
        if annotated and not single:
            ax.legend(frameon=False, fontsize=7.5)
    else:
        name, (low, high) = setting['input'], setting['range']
        series = setting.get('series', [({}, 'typical')])
        if not single:
            series = series[:1]
        xs = np.linspace(low, high, 200)
        for group, equations, typical, color, carrier_color in groups:
            for equation in equations:
                # + 0 * xs: an equation without the input evaluates to a scalar
                ax.plot(xs, evaluate(equation, {**fixed, **series[0][0], name: xs}) + 0 * xs, color=carrier_color,
                        lw=0.6, alpha=0.4 if single else 0.25, zorder=1)
            styles = [(color, '-'), (INK, '--'), (MUTE, ':'), (INK, '-.')]       # series told apart by colour and dash
            for (other, label), (line_color, dash) in zip(series, styles):
                ax.plot(xs, evaluate(typical, {**fixed, **other, name: xs}) + 0 * xs, color=line_color, ls=dash,
                        lw=2.4 if line_color == color else 1.8, zorder=3, label=label if single else group)
                values += [(group, label, x, float(evaluate(typical, {**fixed, **other, name: x})))
                           for x in (low, (low + high) / 2, high)]
        if low < 0 < high:
            ax.axvline(0, color=EMPTY_COLOR, lw=0.6, zorder=0)
        if annotated:
            xlabel = setting.get('xlabel', name)
            ax.set_xlabel(xlabel if single else f'{xlabel}\n({series[0][1]})', fontsize=10)
            if len(series) > 1 or not single:  # one curve needs no legend
                ax.legend(frameon=False, fontsize=7.5 if not single else 8)
    ax.axhline(0, color=EMPTY_COLOR, lw=0.6, zorder=0)
    if annotated:
        ax.set_ylabel('$h$', fontsize=10)
        ax.set_title('stateless: h = Σ terms', fontsize=10)
    return values


# ── Figure ──────────────────────────────────────────────────────────

def carrier_equations(matrices_per_seed, consensus, module, terms):
    """The equations of the participants carrying all signed `terms` of `module` by consensus (all participants for
    no terms)."""
    presence = consensus[module]
    held = presence['presence'][:, [presence['terms'].index(t) for t in terms]].all(axis=1)
    return [carrier_equation(matrices_per_seed, consensus, module, p) for p in np.flatnonzero(held)]


def add_fixed_point_key(fig):
    """Legend above the figure: what the large dots of the return maps mean."""
    marker = dict(marker='o', ls='none', ms=8, mec=INK, mew=1.4)
    handles = [plt.Line2D([], [], mfc=INK, label='stable fixed point (|f′| < 1)', **marker),
               plt.Line2D([], [], mfc='white', label='unstable fixed point', **marker),
               plt.Line2D([], [], color=MUTE, ls='--', lw=0.9, label='$h_{t+1} = h_t$')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)


def plot_dynamics(matrices_per_seed, rows, votes, output_path, levels=None, fixed=None, clean=False):
    """One row per entry of `rows` ({'code', 'module', 'title' (optional row label, default the module), 'groups':
    [(label, signed terms)]}): return maps per input level (stateful modules) or input -> h curves (stateless), with
    one typical curve per carrier group. `levels`: module -> setting (module docstring); `fixed`: inputs held
    constant. Returns the CSV table."""
    levels, fixed = levels or {}, fixed or {}
    consensus = consensus_presence(matrices_per_seed, votes)
    table, layout = [], []
    for row in rows:
        module = row['module']
        library = matrices_per_seed[0][module]['terms']
        setting = levels.get(module, default_setting(module, library))
        stateful = is_stateful(module, library)
        single = len(row['groups']) == 1
        colors = [TYPICAL_COLOR] if single else palette_colors(len(row['groups']))
        groups = []
        for (label, terms), color in zip(row['groups'], colors):
            equations = carrier_equations(matrices_per_seed, consensus, module, terms)
            typical = typical_equation(equations, library)
            groups.append((label if single else f'{label} ({len(equations)})', equations, typical, color,
                           CARRIER_COLOR if single else color))
            if stateful:
                table += stateful_rows(row['code'], module, equations, typical, setting, fixed,
                                       None if single else label)
        layout.append((row, groups, stateful, setting))
    n_columns = max([len(s) if st else 1 for _, _, st, s in layout] or [1])

    for annotated in ((True, False) if clean else (True,)):
        fig, axes = plt.subplots(len(layout), n_columns, figsize=(PANEL * n_columns + 1.2, PANEL * len(layout)),
                                 squeeze=False)
        for ax_row, (row, groups, stateful, setting) in zip(axes, layout):
            module = row['module']
            if stateful:
                limit = 1.
                for value, _ in setting:
                    for *_, typical, _, _ in groups:
                        polynomial = polynomial_in_state(typical, module, {**fixed, **value})
                        limit = max(limit, 1.15 * abs(polynomial[0]))     # the first cobweb step from h_0 = 0
                        for p in fixed_points(polynomial):
                            limit = max(limit, 1.3 * abs(p['h']))
                limit = min(limit, MAX_RANGE)
                for ax, (value, label) in zip(ax_row, setting):
                    plot_return_map(ax, module, groups, {**fixed, **value}, limit, annotated, label)
                used = len(setting)
            else:
                values = plot_stateless(ax_row[0], module, groups, setting, fixed, annotated)
                if annotated:
                    by_group = {g[0]: g for g in groups}
                    table += [{'code': row['code'], 'group': None if len(groups) == 1 else group, 'module': module,
                               'kind': 'stateless', 'level': label, 'n_carriers': len(by_group[group][1]),
                               'equation': equation_text(by_group[group][2], module), 'input': setting.get('input'),
                               'input_value': x, 'h': h} for group, label, x, h in values]
                used = 1
            for ax in ax_row[used:]:
                ax.axis('off')
            for ax in ax_row[:used]:
                if stateful:
                    ax.axhline(0, color=EMPTY_COLOR, lw=0.5, zorder=0)
                    ax.axvline(0, color=EMPTY_COLOR, lw=0.5, zorder=0)
                ax.tick_params(labelsize=8)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)
            if annotated:
                symbol = 'Δh' if stateful else 'h'
                if len(groups) == 1:
                    subtitle = f'{len(groups[0][1])} carriers'
                    equation = textwrap.fill(f"{symbol} = {equation_text(groups[0][2], module)}", 30)
                else:   # several typical equations do not fit beside the panel: in the CSV only
                    subtitle = 'carrier groups (n)'
                    equation = 'typical equations: see the CSV'
                title = textwrap.fill(f"{row['code']}  {row.get('title', module)}", 34)
                ax_row[0].annotate(f"{title}\n{subtitle}", xy=(0, 0.5),
                                   xycoords='axes fraction', xytext=(-62, 12), textcoords='offset points', ha='right',
                                   va='bottom', fontsize=10, fontweight='bold', color=INK)
                ax_row[0].annotate(equation, xy=(0, 0.5), xycoords='axes fraction', xytext=(-62, 6),
                                   textcoords='offset points', ha='right', va='top', fontsize=8 if len(groups) == 1 else 7,
                                   color=MUTE)
        fig.tight_layout(w_pad=2.5)
        fig.subplots_adjust(hspace=0.65)   # room for two-line x-labels above the next row's titles (the left annotations defeat tight_layout's h_pad)
        if annotated and any(stateful for _, _, stateful, _ in layout):
            add_fixed_point_key(fig)
        save_figure(fig, output_path if annotated else f'{output_path}_clean')
    codes = [row['code'] for row in rows]
    out = pd.DataFrame(table)
    if out.empty:
        return out
    if out['group'].isna().all():
        out = out.drop(columns='group')
    return out.sort_values('code', key=lambda c: c.map(codes.index), kind='stable', ignore_index=True)


def plot_mechanism_dynamics(matrices_per_seed, cores, codes, votes, output_path, levels=None, fixed=None,
                            clean=False):
    """One row per mechanism (`cores` in figure order, labelled `codes`): return maps per input level (stateful
    modules) or input -> h curves (stateless) of its carriers. Returns the CSV table."""
    rows = [{'code': code, 'module': core['module'], 'groups': [('typical', sorted(core['core']))]}
            for core, code in zip(cores, codes)]
    return plot_dynamics(matrices_per_seed, rows, votes, output_path, levels, fixed, clean)
