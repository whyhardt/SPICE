"""Figure of a mechanism forest (``mechanism_forest``): every core with its tree below it, rows as in a folder view,
one column per term, beta effects.

    dark grey band  a core; lighter bands: the rows of its tree, the deeper the lighter
    tile colour     mean coefficient of the row's people, relative to the largest row mean of that term
    black frame     new in this row (all terms of a core)
    circle          a term of an earlier core that all members of a later core lack
    people          members of the core or the row
    q               the core or the row against its parts shuffled independently (``chance_table``; carriers, chance
                    level and q are in tree.csv): * q < .05, ** q < .01, *** q < .001
    beta            carriers of the core or of the row's full path vs everyone else (``forest_betas``); hatched:
                    q >= .05; empty: too few people to estimate; !: too strong to estimate
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, ListedColormap, Normalize
from matplotlib.patches import Rectangle

from spice.utils.analysis.mechanism_tree import Tree, mean_coefficient, row_equation
from spice.utils.plotting import correlation_cmap, save_figure

INCH = 0.36             # size of one tile
LABEL_WIDTH = 9         # tiles reserved for the people, the stars and the row names
PEOPLE_X, STARS_X, NAME_X = -7.9, -7.6, -6.1   # right end of the people, left ends of the stars and of the names
CORE_GREY, ROW_GREY = '0.68', .8   # band of a core; band of a top-level row, lighter with every level below
BETA_LIMIT = 2.


def coefficient_cmap() -> ListedColormap:
    """Build the colour map of the coefficients: the middle of the diverging scale, without its dark ends.

    Returns:
        cmap (ListedColormap): Pink (negative), white (0), green (positive).
    """
    return ListedColormap(correlation_cmap()(np.linspace(0.1875, 0.8125, 256)), name='coefficient')


def short_term(module: str, term: str) -> str:
    """Shorten a term name: the module's own state as h, inputs without their time index.

    Args:
        module (str): Module of the term.
        term (str): Term name.

    Returns:
        name (str): Short name.
    """
    factors = []
    for factor in term.split('*'):
        # only a whole factor is the module's own state, not a name that starts with it ('move_continue' of 'move')
        name, _, power = factor.partition('^')
        name = 'h' if name == module else name.replace('[t]', '')
        factors.append(name + ('²' if power == '2' else ''))
    return '·'.join(factors)


def row_tiles(people: np.ndarray, equation: dict, new: list[tuple[int, int]], signs: np.ndarray,
              coefficients: np.ndarray) -> dict:
    """Collect what each tile of one row shows.

    Args:
        people (np.ndarray, bool, (P,)): Participants of the row; all of them have every term of `equation`.
        equation (dict): Complete equation of the row, {term index: sign}.
        new (list[tuple[int, int]]): (term index, sign) of the terms new in this row.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients.

    Returns:
        tiles (dict): {term index: (sign, mean coefficient, is new)}.
    """
    tiles = {}
    for term, sign in equation.items():
        tiles[term] = (sign, mean_coefficient(coefficients, signs, people, term, sign), (term, sign) in new)
    return tiles


def column_scales(tiles: dict, columns: np.ndarray) -> dict:
    """Find the scale of the colours of every column.

    Args:
        tiles (dict): {row code: tiles of the row (``row_tiles``)}.
        columns (np.ndarray, int, (number of columns,)): Term indices.

    Returns:
        largest (dict): {term index: largest absolute row mean}.
    """
    largest = {}
    for term in columns:
        # 1e-12: avoid dividing by 0 where no row has the term
        largest[term] = 1e-12
        for row in tiles.values():
            # absences (sign 0) have no coefficient
            if term in row and row[term][0] != 0:
                largest[term] = max(largest[term], abs(row[term][1]))
    return largest


def draw_tiles(ax: plt.Axes, y: float, tiles: dict, positions: dict, largest: dict, clean: bool):
    """Draw the tiles of one row.

    Args:
        ax (plt.Axes): Axes of the figure.
        y (float): Position of the row.
        tiles (dict): Tiles of the row (``row_tiles``).
        positions (dict): {term index: x position}.
        largest (dict): {term index: scale of the colours} (``column_scales``).
        clean (bool): Without signs (circles of absences stay).
    """
    for term, (sign, mean, new) in tiles.items():
        # absent (sign 0): white; else relative to the largest mean of the column
        colour = 'white' if sign == 0 else coefficient_cmap()((mean / largest[term] + 1) / 2)
        # the tile; black frame if the term is new in this row, a thin grey one for an inherited absence
        ax.add_patch(Rectangle((positions[term] - .45, y - .43), .9, .86, facecolor=colour, zorder=3 if new else 2,
                               edgecolor='black' if new else ('0.75' if sign == 0 else 'none'),
                               linewidth=1.5 if new else .6))
        # the circle of an absence stays in the clean figure: a white tile says nothing
        if sign == 0:
            ax.text(positions[term], y, '○', ha='center', va='center', fontsize=7, color='0.35', zorder=4)
        elif not clean:
            ax.text(positions[term], y, '+' if sign > 0 else '−', ha='center', va='center', fontsize=8, zorder=4,
                    fontweight='bold' if new else 'normal')


def draw_betas(ax: plt.Axes, rows_y: dict, betas: pd.DataFrame, start: float) -> int:
    """Draw one column of beta effects per criterion.

    Args:
        ax (plt.Axes): Axes of the figure.
        rows_y (dict): {row key, as in the column 'row' of `betas`: y position}.
        betas (pd.DataFrame, one line per core or row and criterion): Effects (``forest_betas``).
        start (float): x position of the first column.

    Returns:
        n_columns (int): Number of columns drawn.
    """
    # one column per criterion, in the given order
    criteria = list(dict.fromkeys(betas['criterion']))
    for effect in betas.itertuples():
        # position of this beta
        x, y = start + criteria.index(effect.criterion), rows_y[effect.row]
        # no estimate: the tile stays white
        known = np.isfinite(effect.beta)
        # betas beyond the limit get the end colour
        colour = correlation_cmap()((np.clip(effect.beta / BETA_LIMIT, -1, 1) + 1) / 2) if known else 'white'
        # pale and hatched when not significant
        ax.add_patch(Rectangle((x - .45, y - .43), .9, .86, facecolor=colour, edgecolor='0.6', linewidth=.4,
                               hatch='////' if known and not effect.significant else None,
                               alpha=1 if effect.significant or not known else .45))
        # too strong to estimate: marked with !
        if effect.status == 'too strong to estimate':
            ax.text(x, y, '!', ha='center', va='center', fontsize=8)
    for index, name in enumerate(criteria):
        ax.text(start + index, -.8, name, rotation=90, ha='center', va='bottom', fontsize=8)
    return len(criteria)


def stars(q: float) -> str:
    """Mark a q value by the usual stars.

    Args:
        q (float): q value; NaN: not tested.

    Returns:
        text (str): '***' (q < .001), '**' (q < .01), '*' (q < .05), else ''.
    """
    for limit, mark in ((.001, '***'), (.01, '**'), (.05, '*')):
        if q < limit:
            return mark
    return ''


def colourbar(fig: plt.Figure, ax: plt.Axes, x: float, cmap: Colormap, limit: float, label: str | None):
    """Draw a horizontal colour bar below the tree.

    Args:
        fig (plt.Figure): The figure.
        ax (plt.Axes): Its main axes.
        x (float): Left end in data coordinates.
        cmap (Colormap): Colour map.
        limit (float): The scale runs from -limit to limit.
        label (str | None): Label below the bar.
    """
    # data position -> figure position
    left, bottom = fig.transFigure.inverted().transform(ax.transData.transform((x, ax.get_ylim()[0])))
    width, height = fig.get_size_inches()
    # size and distance in inches, so that they do not change with the figure
    axis = fig.add_axes([left, bottom - .45 / height, 1.8 / width, .1 / height])
    # a colour bar for a symmetric scale around 0
    bar = fig.colorbar(ScalarMappable(Normalize(-limit, limit), cmap), cax=axis, orientation='horizontal')
    bar.outline.set_visible(False)
    axis.tick_params(labelsize=7, length=2)
    if label:
        axis.set_xlabel(label, fontsize=8)


def forest_lines(forest: list[Tree], signs: np.ndarray, coefficients: np.ndarray) -> tuple[list[tuple], dict]:
    """List the lines of the figure from top to bottom: every core, then the rows of its tree.

    Args:
        forest (list[Tree]): The trees.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients.

    Returns:
        lines (list[tuple]): (key (core number, 'core' or row code), name, depth (0: core, 1: top-level row, ...),
            people) of every line.
        tiles (dict): {key: tiles of the line (``row_tiles``)}.
    """
    lines, tiles = [], {}
    for tree in forest:
        key = (tree.number, 'core')
        # means over the members; every core term is new here
        tiles[key] = row_tiles(tree.members, tree.core, list(tree.core.items()), signs, coefficients)
        lines.append((key, f'Core {tree.number}', 0, tree.members.sum()))
        for row in tree.rows:
            key = (tree.number, row.code)
            tiles[key] = row_tiles(row.people, row_equation(row, tree.core), row.changes, signs, coefficients)
            lines.append((key, row.code, row.depth + 1, row.people.sum()))
    return lines, tiles


def plot_forest(forest: list[Tree], terms: list[tuple[str, str]], signs: np.ndarray, coefficients: np.ndarray,
                betas: pd.DataFrame, chance: pd.DataFrame, available: np.ndarray, output_path: str, title: str = '',
                clean: bool = False):
    """Draw all cores and their trees in one figure and save it as <output_path>.pdf and .png.

    Args:
        forest (list[Tree]): The trees.
        terms (list[tuple[str, str]], length T): (module, term name) of every column.
        signs (np.ndarray, int, (P, T)): Consensus signs in {-1, 0, +1}.
        coefficients (np.ndarray, float, (P, T)): Consensus coefficients; NaN where the term is absent.
        betas (pd.DataFrame, one line per core or row and criterion): Effects (``forest_betas``); may be empty.
        chance (pd.DataFrame, one line per core and row): Tests against chance (``chance_table``).
        available (np.ndarray, bool, (T,)): Terms the model could use: the columns of the figure.
        output_path (str): Path without extension.
        title (str): Title.
        clean (bool): Without numbers and titles.
    """
    # one column per term the model could use
    columns = np.flatnonzero(available)
    # term index -> x position
    positions = {}
    # x positions where a new module starts
    module_starts, previous_module = [], None
    for x, term in enumerate(columns):
        positions[term] = x
        module, _ = terms[term]
        if module != previous_module:
            module_starts.append(x)
        previous_module = module

    lines, tiles = forest_lines(forest, signs, coefficients)
    # scale of each column: its largest row mean over all cores
    largest = column_scales(tiles, columns)
    # y position of every line: one apart, a small gap before every core but the first
    rows_y, y = {}, 0
    for index, (key, _, depth, _) in enumerate(lines):
        if index:
            y += 1.3 if depth == 0 else 1
        rows_y[key] = y
    # the betas start to the right of the terms
    start = len(columns) + .5
    n_criteria = betas['criterion'].nunique() if len(betas) else 0
    x_limits, y_limits = (-LABEL_WIDTH, start + n_criteria), (y + 1, -9)
    # the figure grows with the number of terms and lines
    fig = plt.figure(figsize=((x_limits[1] - x_limits[0]) * INCH, (y_limits[0] - y_limits[1]) * INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=x_limits, ylim=y_limits)
    ax.axis('off')

    # test against chance of every core and row
    tests = {}
    for _, test in chance.iterrows():
        tests[test['core'], test['row']] = test
    for key, name, depth, people in lines:
        row_y = rows_y[key]
        # grey band: darkest for a core, lighter with every level below it
        grey = CORE_GREY if depth == 0 else str(min(ROW_GREY + .045 * (depth - 1), .97))
        ax.add_patch(Rectangle((x_limits[0], row_y - .48), x_limits[1] - x_limits[0], .96, zorder=0, facecolor=grey,
                               linewidth=0))
        ax.text(NAME_X + .5 * max(depth - 1, 0), row_y, name, va='center', fontsize=8,
                fontweight='bold' if depth <= 1 else 'normal')
        if not clean:
            ax.text(PEOPLE_X, row_y, int(people), ha='right', va='center', fontsize=8)
        # stars stay in the clean figure (NaN q: not tested, no stars)
        ax.text(STARS_X, row_y, stars(tests[key]['q']), ha='left', va='center', fontsize=8)
        draw_tiles(ax, row_y, tiles[key], positions, largest, clean)
    if not clean:
        # over the numbers and over the stars
        ax.text(PEOPLE_X, -.8, 'people', ha='right', va='bottom', fontsize=7.5, style='italic')
        ax.text(STARS_X, -.8, 'q', ha='left', va='bottom', fontsize=7.5, style='italic')
        ax.set_title(title, fontsize=11, loc='left', y=1.)

    for term, x in positions.items():
        # term names above the columns, grey if nobody has the term
        ax.text(x, -.8, short_term(*terms[term]), rotation=90, ha='center', va='bottom', fontsize=8,
                color='black' if (signs[:, term] != 0).any() else '0.6')
    for x in module_starts:
        # module names above their first column
        ax.text(x - .3, -6.6, terms[columns[x]][0], rotation=30, ha='left', va='bottom', fontsize=8, fontweight='bold')
        if x:
            # line between two modules, reaching up into the term names
            ax.plot([x - .5] * 2, [-4, y + .5], color='0.15', linewidth=2, zorder=1)
    if n_criteria:
        # draw_betas looks rows up by key
        keyed = betas.assign(row=list(zip(betas['core'], betas['row'])))
        draw_betas(ax, rows_y, keyed, start)
    colourbar(fig, ax, 0, coefficient_cmap(), 1, None if clean else 'mean coefficient / largest in column')
    if n_criteria:
        colourbar(fig, ax, start - .5, correlation_cmap(), BETA_LIMIT, None if clean else 'β (log odds)')
    save_figure(fig, output_path)
