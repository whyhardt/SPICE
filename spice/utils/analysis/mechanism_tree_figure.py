"""Figure of a mechanism tree (``mechanism_tree``): rows as in a folder view, one column per term, beta effects.

    tile colour     mean coefficient of the row's people who have the term, relative to the largest row mean of that term
    black frame     new in this row; x: core term dropped
    number in tile  only that many of the row's people have the (core or inherited) term
    beta            people in the row vs everyone else; hatched: q >= .05; empty: too few people to estimate
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle

from spice.utils.analysis.mechanism_tree import mean_coefficient
from spice.utils.plotting import correlation_cmap

INCH = 0.36             # size of one tile
LABEL_WIDTH = 13        # tiles reserved for row names and counts
COUNT_COLUMNS = {'people': -4.2, 'ends here': -2.5, 'full core': -0.8}
BETA_LIMIT = 2.


def coefficient_cmap():
    """The middle of the diverging scale: pink (negative), white (0), green (positive), without its dark ends."""
    return ListedColormap(correlation_cmap()(np.linspace(0.1875, 0.8125, 256)), name='coefficient')


def short_term(module, term):
    """The module's own state as h; inputs without their time index."""
    return term.replace(module, 'h').replace('[t]', '').replace('*', '·').replace('^2', '²')


def row_tiles(people, new, inherited, core, signs, coefficients):
    """{term: (sign, mean coefficient, number of people with it, is new)} of one row."""
    # later entries win: a change replaces the core's sign of the same term
    shown = {**core, **dict(inherited), **dict(new)}
    # what each tile of the row shows
    return {term: (sign, mean_coefficient(coefficients, signs, people, term, sign),
                   int((signs[people, term] == sign).sum()), (term, sign) in new) for term, sign in shown.items()}


def draw_tiles(ax, y, tiles, n_people, positions, largest, clean):
    for term, (sign, mean, count, new) in tiles.items():
        # white: dropped, or nobody in the row has it; else relative to the largest mean of the column
        colour = 'white' if sign == 0 or count == 0 else coefficient_cmap()((mean / largest[term] + 1) / 2)
        # the tile; black frame if the change is new in this row
        ax.add_patch(Rectangle((positions[term] - .45, y - .43), .9, .86, facecolor=colour, zorder=3 if new else 2,
                               edgecolor='black' if new else ('0.7' if sign == 0 else 'none'), linewidth=1.5 if new else .8))
        # x: dropped; a number: not everyone in the row has it; else the sign
        text = '×' if sign == 0 else str(count) if count < n_people and not new else '+' if sign > 0 else '−'
        # the clean figure keeps only the x, because a white tile says nothing
        if not clean or sign == 0:
            ax.text(positions[term], y, text, ha='center', va='center', fontsize=8, zorder=4,
                    fontweight='bold' if new else 'normal')


def draw_betas(ax, rows_y, betas, start):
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


def colourbar(fig, ax, x, cmap, limit, label):
    """Horizontal colour bar below the tree, starting at data position x."""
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


def plot_tree(tree, terms, signs, coefficients, betas, available, output_path, title='', clean=False):
    """Save the figure to <output_path>.pdf/.png. `available`: (T,) bool, the terms the model could use (columns)."""
    # one column per term the model could use
    columns = np.flatnonzero(available)
    # columns where a new module starts
    boundaries = [i for i in range(1, len(columns)) if terms[columns[i]][0] != terms[columns[i - 1]][0]]
    # term index -> x position
    positions = {term: i for i, term in enumerate(columns)}
    everyone = np.ones(len(signs), bool)

    # the core row shows means over everyone who has the term
    tiles = {'core': row_tiles(everyone, list(tree.core.items()), [], tree.core, signs, coefficients)}
    for row in tree.rows:
        # the same for every row of the tree
        tiles[row.code] = row_tiles(row.people, row.changes, row.inherited, tree.core, signs, coefficients)
    # scale of each column: its largest row mean (1e-12: avoid dividing by 0)
    largest = {term: np.nanmax([abs(t[term][1]) if term in t else np.nan for t in tiles.values()] + [1e-12])
               for term in positions}

    # y position of every row
    rows_y, y = {'all': 0, 'core': 1}, 1
    for row in tree.rows:
        # a gap before every top-level branch
        y += 1.4 if row.depth == 0 else 1
        rows_y[row.code] = y
    # the betas start to the right of the terms
    start = len(columns) + .5
    n_criteria = betas['criterion'].nunique() if len(betas) else 0
    x_limits, y_limits = (-LABEL_WIDTH, start + n_criteria), (y + 1, -9)
    # the figure grows with the number of terms and rows
    fig = plt.figure(figsize=((x_limits[1] - x_limits[0]) * INCH, (y_limits[0] - y_limits[1]) * INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=x_limits, ylim=y_limits)
    ax.axis('off')

    # (people, people who end here) of every row
    counts = {'all': (everyone, tree.ends_at_root & ~tree.has_core), 'core': (tree.has_core, tree.ends_at_root & tree.has_core)}
    counts.update({row.code: (row.people, row.ends_here) for row in tree.rows})
    # indentation of the names and grey level of the rows
    depths = {'all': 0, 'core': 0, **{row.code: row.depth for row in tree.rows}}
    for code, row_y in rows_y.items():
        # grey band: the deeper the row, the lighter
        ax.add_patch(Rectangle((x_limits[0], row_y - .48), x_limits[1] - x_limits[0], .96, zorder=0,
                               facecolor=str(min(.8 + .045 * depths[code], .97)), linewidth=0))
        # rows of the tree are named by their code
        name = {'all': 'All participants', 'core': 'Shared core'}.get(code, code)
        ax.text(x_limits[0] + .3 + .5 * depths[code], row_y, name, va='center', fontsize=8,
                fontweight='bold' if depths[code] == 0 else 'normal')
        if not clean:
            people, ends = counts[code]
            # people, ends here, people with the full core
            for x, number in zip(COUNT_COLUMNS.values(), (people.sum(), ends.sum(), (people & tree.has_core).sum())):
                ax.text(x, row_y, int(number), ha='right', va='center', fontsize=8)
        if code in tiles:
            # a count is shown in a tile when it is below this number
            n_people = len(signs) if code == 'core' else counts[code][0].sum()
            draw_tiles(ax, row_y, tiles[code], n_people, positions, largest, clean)
    if not clean:
        for name, x in COUNT_COLUMNS.items():
            ax.text(x, -.8, name, ha='right', va='bottom', fontsize=7.5, style='italic', rotation=30)
        ax.set_title(title, fontsize=11, loc='left', y=1.)

    for term, x in positions.items():
        # term names above the columns, grey if nobody has the term
        ax.text(x, -.8, short_term(*terms[term]), rotation=90, ha='center', va='bottom', fontsize=8,
                color='black' if (signs[:, term] != 0).any() else '0.6')
    for x in [0] + boundaries:
        # module names above their first column
        ax.text(x - .3, -6.6, terms[columns[x]][0], rotation=30, ha='left', va='bottom', fontsize=8, fontweight='bold')
        if x:
            # line between two modules
            ax.plot([x - .5] * 2, [.5, y + .5], color='0.45', linewidth=2, zorder=1)
    if n_criteria:
        draw_betas(ax, rows_y, betas, start)
    colourbar(fig, ax, 0, coefficient_cmap(), 1, None if clean else 'mean coefficient / largest in column')
    if n_criteria:
        colourbar(fig, ax, start - .5, correlation_cmap(), BETA_LIMIT, None if clean else 'β (log odds)')
    for extension in ('pdf', 'png'):
        fig.savefig(f'{output_path}.{extension}', bbox_inches='tight', dpi=200)
    plt.close(fig)
