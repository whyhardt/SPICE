"""Dynamics of one tree of the mechanism forest (core 1): what each module does under its core and under the changes of
every top-level row.

One line of panels per module, one panel per input level. A module whose own state h is among its terms adds its
equation to the state: h(t+1) = h(t) + sum of terms. Its panels are return maps, h(t+1) against h(t) at fixed inputs; where
a curve crosses the diagonal the state stays put (filled dot: it returns there, open dot: it moves away). Any other module
outputs the sum of its terms, drawn against one input or per condition.

    dashed        the core
    coloured      top-level rows of the tree that change this module: their complete equation (core + changes)
    grey, thin    every participant's own equation

`levels` {module: setting} says at which inputs the panels are drawn; inputs not named are 0:
    module with a state      [({input: value}, label), ...]                                      one panel each
    module without a state   dict(input=, range=(low, high), xlabel=, series=[(inputs, label)])  one panel per series
                             dict(conditions=[({input: value}, label), ...])                     one panel, one point each
    default                  all inputs 0 / output against the first input in [0, 1]
"""

from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spice.utils.analysis.mechanism_tree import Row, Tree, mean_coefficient, row_equation
from spice.utils.plotting import EMPTY_COLOR, palette_colors, save_figure

PANEL = (2.5, 2.9)      # inches per panel: square axes plus the labels
MAX_STATE = 10.         # the model clips states and outputs to [-10, 10]
INK = '#1f3b47'


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------

def factors(term: str) -> list[tuple[str, int]]:
    """Split a term into its factors: 'a^2*b' -> [('a', 2), ('b', 1)]; '1' -> [].

    Args:
        term (str): Term name.

    Returns:
        pairs (list[tuple[str, int]]): (name, power) of every factor.
    """
    if term == '1':
        return []
    pairs = []
    for factor in term.split('*'):
        name, _, power = factor.partition('^')
        # without '^' the power is 1
        pairs.append((name, int(power or 1)))
    return pairs


def module_inputs(module: str, library: list[str]) -> list[str]:
    """List the inputs of a module (every factor that is not its state).

    Args:
        module (str): Module, also the name of its state.
        library (list[str]): Names of its terms.

    Returns:
        inputs (list[str]): Input names in library order.
    """
    inputs = []
    for term in library:
        for name, _ in factors(term):
            if name != module and name not in inputs:
                inputs.append(name)
    return inputs


def has_state(module: str, library: list[str]) -> bool:
    """Check whether the module's own state is among its terms.

    Args:
        module (str): Module, also the name of its state.
        library (list[str]): Names of its terms.

    Returns:
        found (bool): True if one of the terms contains the state.
    """
    for term in library:
        if module in dict(factors(term)):
            return True
    return False


def split_state(term: str, module: str) -> tuple[int, str]:
    """Separate the state from the other factors of a term: 'h^2*a' -> (2, 'a^1').

    Args:
        term (str): Term name.
        module (str): Module, also the name of its state.

    Returns:
        state_power (int): Power of the state, 0 if the term does not contain it.
        others (str): The other factors as a term, '1' if there are none.
    """
    state_power, others = 0, []
    for name, power in factors(term):
        if name == module:
            state_power = power
        else:
            others.append(f'{name}^{power}')
    return state_power, '*'.join(others) or '1'


def evaluate(equation: dict[str, float], inputs: dict) -> float | np.ndarray:
    """Compute the sum of the terms of an equation.

    Args:
        equation (dict[str, float]): {term name: coefficient}.
        inputs (dict): {name: number or array (X,)}; inputs not named are 0.

    Returns:
        total (float | np.ndarray, scalar or (X,)): The sum; an array if an input that the equation uses is one.
    """
    total = 0.
    for term, value in equation.items():
        for name, power in factors(term):
            value = value * np.asarray(inputs.get(name, 0.), dtype=float) ** power
        total = total + value
    return total


def fixed_points(equation: dict[str, float], module: str, inputs: dict[str, float]) -> list[tuple[float, bool, float]]:
    """Find the fixed points of h(t+1) = h(t) + equation at fixed inputs.

    Args:
        equation (dict[str, float]): {term name: coefficient}.
        module (str): Module, also the name of the state h.
        inputs (dict[str, float]): {name: number}; inputs not named are 0.

    Returns:
        points (list[tuple[float, bool, float]]): (h, stable, half-life in updates) of every fixed point within the
            clipping range; empty if there is none.
    """
    # collect the terms by their power of h: g(h) = sum_k polynomial[k] * h^k
    by_power = {0: 0.}
    for term, coefficient in equation.items():
        state_power, others = split_state(term, module)
        by_power[state_power] = by_power.get(state_power, 0.) + evaluate({others: coefficient}, inputs)
    polynomial = np.zeros(1 + max(by_power))
    for state_power, value in by_power.items():
        polynomial[state_power] = value
    # g does not depend on h: the state drifts or stays anywhere
    if not polynomial[1:].any():
        return []
    points = []
    for root in np.roots(polynomial[::-1]):
        if abs(root.imag) < 1e-9 and abs(root.real) <= MAX_STATE:
            # slope of the return map there: below 1 in size, the state comes back
            slope = 1 + np.polyval(np.polyder(polynomial[::-1]), root.real)
            half_life = np.log(.5) / np.log(abs(slope)) if 0 < abs(slope) < 1 else np.nan
            points.append((float(root.real), bool(abs(slope) < 1), float(half_life)))
    return points


def equation_text(equation: dict[str, float], module: str) -> str:
    """Write an equation as text: '0.67 reward[t] - 0.15 h' (h: the module's state).

    Args:
        equation (dict[str, float]): {term name: coefficient}.
        module (str): Module, also the name of its state.

    Returns:
        text (str): The equation, '0' if it has no terms.
    """
    parts = []
    for term, value in equation.items():
        sign = '-' if value < 0 else '+'
        # the constant has no name
        name = '' if term == '1' else ' ' + term.replace(module, 'h')
        parts.append(f'{sign} {abs(value):.2f}{name}')
    return ' '.join(parts).removeprefix('+ ') or '0'


def top_rows(tree: Tree) -> list[Row]:
    """Select the top-level rows of the tree.

    Args:
        tree (Tree): The tree.

    Returns:
        rows (list[Row]): Rows with depth 0.
    """
    rows = []
    for row in tree.rows:
        if row.depth == 0:
            rows.append(row)
    return rows


def curve_equations(tree: Tree, terms: list[tuple[str, str]], signs: np.ndarray, coefficients: np.ndarray) -> dict:
    """Average the equations of the core and of every top-level row.

    Args:
        tree (Tree): The tree.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients.

    Returns:
        equations (dict): {'core' or row code: {module: {term name: mean coefficient}}}.
    """
    # the core: means over its members; a row: means over its own people (as in the tree figure)
    shown = {'core': (tree.members, tree.core)}
    for row in top_rows(tree):
        shown[row.code] = (row.people, row_equation(row, tree.core))
    equations = {}
    for code, (people, equation) in shown.items():
        equations[code] = {}
        for term, sign in sorted(equation.items()):
            mean = mean_coefficient(coefficients, signs, people, term, sign)
            # NaN: the row dropped this core term, or happens to have nobody with it
            if np.isfinite(mean):
                module, name = terms[term]
                equations[code].setdefault(module, {})[name] = mean
    return equations


def participant_equations(module: str, terms: list[tuple[str, str]], signs: np.ndarray,
                          coefficients: np.ndarray) -> list[dict]:
    """Read every participant's own equation of one module.

    Args:
        module (str): The module.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients.

    Returns:
        equations (list[dict], length P): {term name: coefficient} of every participant.
    """
    equations = []
    for person_signs, person_coefficients in zip(signs, coefficients):
        equation = {}
        for column, (name, term) in enumerate(terms):
            # terms of this module that the participant has
            if name == module and person_signs[column] != 0:
                equation[term] = person_coefficients[column]
        equations.append(equation)
    return equations


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def module_panels(module: str, library: list[str], setting: list | dict | None) -> list[dict]:
    """Set up the panels of a module.

    Args:
        module (str): The module.
        library (list[str]): Names of its terms.
        setting (list | dict | None): The module's entry of `levels` (top of this file); None: the default.

    Returns:
        panels (list[dict]): Each with inputs and label; plus input, range and xlabel (output against an input), or
            conditions (one point each), or neither (return map).

    Raises:
        ValueError: If the setting names an input that the module does not have.
    """
    inputs = module_inputs(module, library)
    panels = []
    if has_state(module, library):
        # return maps: one panel per level
        for level, label in setting or [({}, 'inputs = 0')]:
            panels.append(dict(inputs=level, label=label))
    elif setting is None and not inputs:
        # nothing to vary: a single point
        panels.append(dict(inputs={}, label='', conditions=[({}, '')]))
    else:
        setting = setting or dict(input=inputs[0], range=(0., 1.))
        if 'conditions' in setting:
            # one panel with a point per condition
            panels.append(dict(inputs={}, label='', **setting))
        else:
            # output against one input: one panel per series
            axis = dict(input=setting['input'], range=setting['range'], xlabel=setting.get('xlabel', setting['input']))
            for level, label in setting.get('series', [({}, '')]):
                panels.append(dict(inputs=level, label=label, **axis))

    # every input that the panels name: a misspelled one would silently count as 0
    named = set()
    for panel in panels:
        named.update(panel['inputs'])
        for level, _ in panel.get('conditions', []):
            named.update(level)
        if 'input' in panel:
            named.add(panel['input'])
    unknown = named - set(inputs)
    if unknown:
        raise ValueError(f'{module} has no input {sorted(unknown)}; its inputs are {inputs}')
    return panels


def state_limit(module: str, equations: Iterable[dict], panels: list[dict]) -> float:
    """Find the axis limit of the return maps: the states the curves reach from 0 in 5 updates, and their fixed points.

    Args:
        module (str): The module.
        equations (Iterable[dict]): {term name: coefficient} of every curve.
        panels (list[dict]): Its panels (``module_panels``).

    Returns:
        limit (float): Largest absolute state to show, between 1 and the clipping range.
    """
    reached = [1.]
    for equation in equations:
        for panel in panels:
            state = 0.
            for _ in range(5):
                state = float(np.clip(state + evaluate(equation, {**panel['inputs'], module: state}), -MAX_STATE, MAX_STATE))
                reached.append(1.15 * abs(state))
            for h, _, _ in fixed_points(equation, module, panel['inputs']):
                reached.append(1.15 * abs(h))
    return min(max(reached), MAX_STATE)


def panel_curve(module: str, panel: dict, limit: float) -> tuple[np.ndarray, Callable]:
    """Prepare the curves of a panel.

    Args:
        module (str): The module.
        panel (dict): The panel (``module_panels``).
        limit (float): Axis limit of a return map.

    Returns:
        x (np.ndarray, (X,)): x values.
        outputs (Callable): Function {term name: coefficient} -> y values, float (X,).
    """
    if 'conditions' in panel:
        def condition_outputs(equation: dict[str, float]) -> np.ndarray:
            """Compute the output of an equation at every condition.

            Args:
                equation (dict[str, float]): {term name: coefficient}.

            Returns:
                outputs (np.ndarray, float, (number of conditions,)): One output per condition.
            """
            outputs = []
            for level, _ in panel['conditions']:
                outputs.append(float(evaluate(equation, level)))
            return np.array(outputs)
        return np.arange(len(panel['conditions'])), condition_outputs
    if 'input' in panel:
        x = np.linspace(*panel['range'], 100)
        output = lambda equation: evaluate(equation, {**panel['inputs'], panel['input']: x})
    else:
        x = np.linspace(-limit, limit, 200)
        output = lambda equation: x + evaluate(equation, {**panel['inputs'], module: x})
    # broadcast: an equation without the x input is a single number
    return x, lambda equation: np.clip(np.broadcast_to(output(equation), x.shape), -MAX_STATE, MAX_STATE)


def draw_panel(ax: plt.Axes, module: str, panel: dict, limit: float, curves: list[tuple], own_equations: list[dict],
               clean: bool):
    """Draw one panel.

    Args:
        ax (plt.Axes): Axes of the panel.
        module (str): The module.
        panel (dict): The panel (``module_panels``).
        limit (float): Axis limit of a return map.
        curves (list[tuple]): (row code, colour, {term name: coefficient}) of every curve, the core first.
        own_equations (list[dict], length P): Every participant's own equation.
        clean (bool): Without title and labels.
    """
    x, y = panel_curve(module, panel, limit)
    marker = 'o' if 'conditions' in panel else None
    # all participants at once: one column per person
    own_curves = np.empty((len(x), len(own_equations)))
    for person, equation in enumerate(own_equations):
        own_curves[:, person] = y(equation)
    ax.plot(x, own_curves, color=EMPTY_COLOR, linewidth=.5, alpha=.5, zorder=1, rasterized=True)
    return_map = 'input' not in panel and 'conditions' not in panel
    if return_map:
        # on the diagonal the state does not change
        ax.plot(x, x, color='0.5', linewidth=.8, linestyle=':', zorder=2)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    for label, color, equation in curves:
        core = label == 'core'
        # the core on top, so that rows which keep it do not hide it
        ax.plot(x, y(equation), color=color, linewidth=1.6 if core else 2.2, linestyle='--' if core else '-', marker=marker,
                markersize=4, zorder=4 if core else 3)
        if return_map:
            for h, stable, _ in fixed_points(equation, module, panel['inputs']):
                ax.plot(h, h, 'o', markersize=5.5, markeredgecolor=color, markerfacecolor=color if stable else 'white', zorder=5)
    if 'conditions' in panel:
        _, labels = zip(*panel['conditions'])
        ax.set_xticks(x, labels, fontsize=7, rotation=25, ha='right')
        ax.set_xlim(-.4, len(x) - .6)
    # square, so that the diagonal of a return map has slope 1
    ax.set_box_aspect(1)
    ax.tick_params(labelsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    if not clean:
        ax.set_title(panel['label'], fontsize=8)
        ax.set_xlabel('h(t)' if return_map else panel.get('xlabel', ''), fontsize=8)
        ax.set_ylabel('h(t+1)' if return_map else 'output', fontsize=8)


# ---------------------------------------------------------------------------
# Table and figure
# ---------------------------------------------------------------------------

def dynamics_table(module: str, panel: dict, curves: list[tuple], counts: dict[str, int]) -> list[dict]:
    """List the numbers behind the curves of one panel.

    Args:
        module (str): The module.
        panel (dict): The panel (``module_panels``).
        curves (list[tuple]): (row code, colour, {term name: coefficient}) of every curve.
        counts (dict[str, int]): {row code: number of people}.

    Returns:
        lines (list[dict]): One line per curve and fixed point (return map), condition, or end of the input range.
    """
    lines = []
    for code, _, equation in curves:
        base = dict(row=code, people=counts[code], module=module, level=panel['label'], equation=equation_text(equation, module))
        if 'conditions' in panel:
            for level, label in panel['conditions']:
                lines.append({**base, 'level': label, 'output': float(evaluate(equation, level))})
        elif 'input' in panel:
            for value in panel['range']:
                output = float(evaluate(equation, {**panel['inputs'], panel['input']: value}))
                lines.append({**base, 'input': panel['input'], 'input_value': value, 'output': output})
        else:
            points = fixed_points(equation, module, panel['inputs'])
            for h, stable, half_life in points:
                lines.append({**base, 'fixed_point': h, 'stable': stable, 'half_life': half_life})
            # without a fixed point the equation still gets its line
            if not points:
                lines.append(base)
    return lines


def module_curves(module: str, terms: list[tuple[str, str]], rows: list[Row], equations: dict,
                  colors: dict) -> list[tuple]:
    """Select the curves of one module: the core, then the rows whose changes touch the module.

    Args:
        module (str): The module.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        rows (list[Row]): Top-level rows.
        equations (dict): Mean equations (``curve_equations``).
        colors (dict): {row code: colour}.

    Returns:
        curves (list[tuple]): (row code, colour, {term name: coefficient}) of every curve.
    """
    # the other rows behave like the core here
    codes = ['core']
    for row in rows:
        changed_modules = set()
        for term, _ in row.changes:
            changed_modules.add(terms[term][0])
        if module in changed_modules:
            codes.append(row.code)
    curves = []
    for code in codes:
        curves.append((code, colors[code], equations[code].get(module, {})))
    return curves


def plot_dynamics(tree: Tree, terms: list[tuple[str, str]], signs: np.ndarray, coefficients: np.ndarray,
                  output_path: str, levels: dict | None = None, title: str = '', clean: bool = False) -> pd.DataFrame:
    """Draw the dynamics of all modules and save them as <output_path>.pdf and .png.

    Args:
        tree (Tree): The tree.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients; NaN where the term is absent.
        output_path (str): Path without extension.
        levels (dict | None): {module: setting} (top of this file).
        title (str): Title.
        clean (bool): Without titles and labels.

    Returns:
        table (pd.DataFrame): The numbers of all panels (``dynamics_table``).

    Raises:
        ValueError: If `levels` names a module that the model does not have.
    """
    levels = levels or {}
    # {module: its terms}, both in library order
    libraries = {}
    for module, term in terms:
        libraries.setdefault(module, []).append(term)
    # settings of a module that the model does not have would be ignored silently
    unknown = set(levels) - set(libraries)
    if unknown:
        raise ValueError(f'levels for unknown modules: {sorted(unknown)}')
    equations = curve_equations(tree, terms, signs, coefficients)
    rows = top_rows(tree)
    # one colour per top-level row, the same in every panel; without the light yellow end
    colors, counts = {'core': INK}, {'core': int(tree.members.sum())}
    for row, color in zip(rows, palette_colors(len(rows), stop=.85)):
        colors[row.code] = color
        counts[row.code] = int(row.people.sum())

    # what to draw for each module, and the largest number of panels in a line
    layout, n_columns = [], 1
    for module, library in libraries.items():
        curves = module_curves(module, terms, rows, equations, colors)
        _, _, shown_equations = zip(*curves)
        # nobody in the core or a row uses the module: nothing to show
        if not any(shown_equations):
            continue
        panels = module_panels(module, library, levels.get(module))
        limit = state_limit(module, shown_equations, panels)
        layout.append((module, panels, curves, limit))
        n_columns = max(n_columns, len(panels))

    fig, axes = plt.subplots(len(layout), n_columns, figsize=(PANEL[0] * n_columns, PANEL[1] * len(layout)), squeeze=False,
                             layout='constrained')
    table = []
    for ax_row, (module, panels, curves, limit) in zip(axes, layout):
        own_equations = participant_equations(module, terms, signs, coefficients)
        for ax, panel in zip(ax_row, panels):
            draw_panel(ax, module, panel, limit, curves, own_equations, clean)
            table += dynamics_table(module, panel, curves, counts)
        for ax in ax_row[len(panels):]:
            ax.axis('off')
        if not clean:
            ax_row[0].annotate(module, (0, 1), xytext=(-30, 20), xycoords='axes fraction', textcoords='offset points',
                               fontsize=9, fontweight='bold')
    if not clean:
        handles = [plt.Line2D([], [], color=INK, linestyle='--', linewidth=2, label='core')]
        for row in rows:
            handles.append(plt.Line2D([], [], color=colors[row.code], linewidth=2, label=f'{row.code} (n = {counts[row.code]})'))
        handles.append(plt.Line2D([], [], color=EMPTY_COLOR, linewidth=1, label='single participants'))
        fig.legend(handles=handles, loc='outside lower center', ncol=min(len(handles), 2 * n_columns), frameon=False, fontsize=8)
        fig.suptitle(title, fontsize=11)
    save_figure(fig, output_path)
    return pd.DataFrame(table)
