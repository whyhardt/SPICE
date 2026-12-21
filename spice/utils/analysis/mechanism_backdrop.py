"""Backdrop of a study with few mechanisms: the mechanisms together with every single signed term outside them that
enough participants carry, in the layout of the mechanism figures, and the dynamics of what is shared or split.

Rows, per module (model order): its mechanisms (M1, M2, ...; figure order), then its single terms (S1, S2, ...): every
signed term that >= `min_carriers` participants carry by consensus (>= `votes` seeds) and that is not part of a
mechanism of the module, by carriers, then degree, then + before −.

Columns of figure_backdrop:
  carriers  participants carrying all terms of the row by consensus;
  cells     the full equation of the row's carriers (``equation_discovery.full_equation``): colour = inclusion
            probability, value = median coefficient, the row's own terms framed; one term axis per module, as in the
            equation matrix: the rows' own terms plus every term with an inclusion probability >= `min_inclusion`;
  phi       per pair of rows (lower triangle): the participants carrying both (value) and the correlation of the rows'
            presence across participants (colour, phi). Fisher exact tests, BH-corrected per module (pairs within one
            module) and once over all pairs across modules; * = q < .05, struck-through value = not significant. Pairs
            that hold one term with opposite signs exclude each other by construction: grey, not tested; a row that
            every participant carries has no phi: blank cell, count only;
  betas     per contrast of the structural beta analysis (``coefficient_betas.analysis_mechanism_betas``, whose top
            nodes are exactly the mechanisms and the single terms; one FDR family per contrast): log-odds of
            presence, * = significant (cell coloured by tanh(beta) on the correlation scale), struck through when
            not, '–' when not estimable.

figure_backdrop_dynamics (``mechanism_dynamics.plot_dynamics``): one row per mechanism, the shared equation of every
module without a mechanism (all participants), and per term that both signs carry (>= `min_carriers` each) the two
groups of carriers side by side.

Written: figure_backdrop[_clean], backdrop.csv (rows, carriers, betas), backdrop_correlations.csv (pairs),
figure_backdrop_dynamics[_clean], backdrop_dynamics.csv ('backdrop' replaced by `name` if given; equation discovery
writes 'backdrop_bare' for the modules without a mechanism).
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import fisher_exact, false_discovery_control

from spice.utils.analysis.coefficient_betas import consensus_presence
from spice.utils.analysis.equation_discovery import (
    CELL, BLOCK_GAP, INCLUSION_CMAP, INCLUSION_NORM, MECHANISM_EDGE, MODULE_LABELS, PHI_CMAP, PHI_NORM,
    add_horizontal_colorbar, format_coefficient, full_equation, generic_term, module_family, save_figure,
    term_label, text_color,
)
from spice.utils.analysis.mechanism_dynamics import plot_dynamics
from spice.utils.plotting import EMPTY_COLOR

COUNT_WIDTH = 1.4    # cells
BETA_WIDTH = 1.6     # cells per contrast
REGION_GAP = 0.8     # cells between the column groups


def split_key(key):
    """'reward[t] (+)' -> ('reward[t]', '+')."""
    term, sign = key.rsplit(' (', 1)
    return term, sign[0]


def plain_term(term, module):
    """'learning_rate*|prediction_error|' of module learning_rate -> 'h·|prediction_error|'."""
    names = []
    for factor in term.split('*'):
        name, _, power = factor.partition('^')
        names.append(('h' if name == module else name) + ('²' if power == '2' else f'^{power}' if power else ''))
    return '·'.join(names)


def degree(term):
    """Polynomial degree: '1' -> 0, 'x*y^2' -> 3."""
    if term == '1':
        return 0
    return sum(int(factor.partition('^')[2] or 1) for factor in term.split('*'))


def signed_label(key, module):
    term, sign = split_key(key)
    return term_label(generic_term(term, module), module_family(module)) + ('+' if sign == '+' else '−')


# ── Rows ────────────────────────────────────────────────────────────

def backdrop_rows(matrices_per_seed, cores, codes, votes, min_carriers=5):
    """Mechanisms and single signed terms per module, each with its carriers (boolean mask over participants)."""
    consensus = consensus_presence(matrices_per_seed, votes)
    rows, n_single = [], 0
    for module in matrices_per_seed[0]:
        data = consensus[module]
        held = lambda keys: data['presence'][:, [data['terms'].index(k) for k in keys]].all(axis=1)
        in_mechanism = set()
        for core, code in zip(cores, codes):
            if core['module'] == module:
                keys = sorted(core['core'])
                in_mechanism |= set(keys)
                rows.append({'code': code, 'kind': 'mechanism', 'module': module, 'keys': keys, 'carriers': held(keys)})
        singles = [(key, data['presence'][:, i] > 0) for i, key in enumerate(data['terms']) if key not in in_mechanism]
        singles = sorted([s for s in singles if s[1].sum() >= min_carriers],
                         key=lambda s: (-s[1].sum(), degree(split_key(s[0])[0]), split_key(s[0])[1] != '+'))
        for key, carriers in singles:
            n_single += 1
            rows.append({'code': f'S{n_single}', 'kind': 'single term', 'module': module, 'keys': [key],
                         'carriers': carriers})
    return rows


def exclusive_by_construction(a, b):
    """Both rows in one module, and one term in both with opposite signs."""
    if a['module'] != b['module']:
        return False
    signs = {}
    for key in a['keys']:
        term, sign = split_key(key)
        signs[term] = sign
    return any(term in signs and signs[term] != sign for term, sign in map(split_key, b['keys']))


def backdrop_correlations(rows):
    """Per pair (a below b in the figure): phi, counts, Fisher p and q (BH per module; once across modules)."""
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[:i]:
            x, y = a['carriers'], b['carriers']
            with np.errstate(invalid='ignore', divide='ignore'):
                phi = np.corrcoef(x, y)[0, 1]
            construction = exclusive_by_construction(a, b)
            table = [[(x & y).sum(), (x & ~y).sum()], [(~x & y).sum(), (~x & ~y).sum()]]
            pairs.append({'row_a': a['code'], 'row_b': b['code'], 'module_a': a['module'], 'module_b': b['module'],
                          'n_a': int(x.sum()), 'n_b': int(y.sum()), 'n_both': int((x & y).sum()),
                          'phi': float(phi) if np.isfinite(phi) else np.nan, 'by_construction': construction,
                          'family': a['module'] if a['module'] == b['module'] else 'across modules',
                          'p_fisher': np.nan if construction or not np.isfinite(phi) else fisher_exact(table)[1]})
    table = pd.DataFrame(pairs, columns=['row_a', 'row_b', 'module_a', 'module_b', 'n_a', 'n_b', 'n_both', 'phi',
                                         'by_construction', 'family', 'p_fisher'])
    table['q_fisher_bh'] = np.nan
    for _, family in table[table['p_fisher'].notna()].groupby('family'):
        table.loc[family.index, 'q_fisher_bh'] = false_discovery_control(family['p_fisher'].to_numpy())
    return table


def row_betas(rows, beta_tables):
    """Per row and contrast the top node of the mechanism beta analysis (mechanism or single term) with its key."""
    out = {}
    for beta_table in beta_tables:
        top = beta_table[beta_table['parent'] == -1]
        for contrast, contrast_table in top.groupby('contrast', sort=False):
            for row in rows:
                leaf = row['keys'][0] if len(row['keys']) == 1 else '{' + ', '.join(sorted(row['keys'])) + '}'
                match = contrast_table[(contrast_table['module'] == row['module']) & (contrast_table['leaf'] == leaf)]
                if len(match):
                    out.setdefault(contrast, {})[row['code']] = match.iloc[0]
    return out


# ── Figure ──────────────────────────────────────────────────────────

def term_columns(module, library, rows, equations, min_inclusion):
    """The module's columns in row order (a diagonal): each row's own terms where they first appear (a term held
    with both signs at its first row; within a row library order), then every other term reaching `min_inclusion`
    in one row, library order."""
    ordered = list(dict.fromkeys(generic_term(t, module) for t in library[module]))
    rank = {t: i for i, t in enumerate(ordered)}
    own = [generic_term(split_key(k)[0], module) for r in rows if r['module'] == module
           for k in sorted(r['keys'], key=lambda k: rank[generic_term(split_key(k)[0], module)])]
    included = {term for r, eq in zip(rows, equations) if r['module'] == module
                for term, (inclusion, _) in eq.items() if inclusion >= min_inclusion}
    return list(dict.fromkeys(own)) + [t for t in ordered if t in included and t not in own]


def strike(ax, x, y, color, width=0.55):
    ax.plot([x - width / 2, x + width / 2], [y, y], color=color, linewidth=0.7, zorder=4)


def plot_backdrop(matrices_per_seed, rows, correlations, betas, votes, output_path, clean=False, min_inclusion=0.5):
    modules = [m for m in matrices_per_seed[0] if any(r['module'] == m for r in rows)]
    library = {m: matrices_per_seed[0][m]['terms'] for m in modules}
    equations = [full_equation(r['module'], r['carriers'], matrices_per_seed, votes) for r in rows]
    columns = {m: term_columns(m, library, rows, equations, min_inclusion) for m in modules}
    n_cells = max(len(c) for c in columns.values())
    n = len(rows)
    contrasts = list(betas)
    labels = [f"{r['code']}  " + ', '.join(signed_label(k, r['module']) for k in r['keys']) for r in rows]
    label_x = -(0.13 * max(len(l) for l in labels) + 0.8)
    # the module headings (left-aligned at label_x) must end before the carrier counts
    module_labels = {m: MODULE_LABELS.get(m, m.replace('_', ' ')) for m in modules}
    label_x = min(label_x, -(0.19 * max(len(l) for l in module_labels.values()) + 0.3))
    x_cells = COUNT_WIDTH
    x_phi = x_cells + n_cells + REGION_GAP
    x_beta = x_phi + max(n - 1, 0) + REGION_GAP
    width = x_beta + BETA_WIDTH * len(contrasts)
    # vertical term labels: each module's header as tall as its longest label (cells; ~0.13 per character)
    visible = lambda term: sum(len(name) + (power > 1) + 1 for name, power in term)
    header = {m: max([1.0] + [0.125 * visible(t) + 0.6 for t in columns[m]]) for m in modules}
    height = sum(header.values()) + n + BLOCK_GAP * (len(modules) - 1)
    phi_of = {(p.row_a, p.row_b): p for p in correlations.itertuples()}
    index = {r['code']: i for i, r in enumerate(rows)}

    for annotated in ((True, False) if clean else (True,)):
        fig, ax = plt.subplots(figsize=(CELL * (width - label_x) + 0.4, CELL * height + 1.6))
        y, row_y = 0., {}
        for module in modules:
            module_rows = [(i, r) for i, r in enumerate(rows) if r['module'] == module]
            family = module_family(module)
            ax.text(label_x, y + header[module] - 0.15, module_labels[module], fontsize=8.5,
                    fontweight='bold', color='#555555', va='bottom')
            for j, term in enumerate(columns[module]):
                ax.text(x_cells + j + 0.5, y + header[module] - 0.15, term_label(term, family), ha='left',
                        va='center', fontsize=8.5, rotation=90, rotation_mode='anchor')
            y += header[module]
            previous_kind = None
            for i, row in module_rows:
                row_y[i] = y
                if previous_kind == 'mechanism' and row['kind'] != 'mechanism':   # line between mechanisms and terms
                    ax.plot([label_x, x_cells + n_cells], [y, y], color='#9a9a9a', linewidth=0.8)
                previous_kind = row['kind']
                ax.text(-0.2, y + 0.5, labels[i], ha='right', va='center', fontsize=8.5,
                        fontweight='bold' if row['kind'] == 'mechanism' else 'normal')
                if annotated:
                    ax.text(COUNT_WIDTH / 2 - 0.1, y + 0.5, str(int(row['carriers'].sum())), ha='center',
                            va='center', fontsize=8.5)
                own = {generic_term(split_key(k)[0], module) for k in row['keys']}
                for j, term in enumerate(columns[module]):
                    inclusion, coefficient = equations[i][term]
                    color = INCLUSION_CMAP(INCLUSION_NORM(1.0 if term in own else inclusion))
                    ax.add_patch(Rectangle((x_cells + j, y), 1, 1, facecolor=color, edgecolor='white', linewidth=1.5))
                    if term in own:
                        ax.add_patch(Rectangle((x_cells + j + 0.06, y + 0.06), 0.88, 0.88, facecolor='none',
                                               edgecolor=MECHANISM_EDGE, linewidth=1.8, zorder=3))
                    if annotated and inclusion > 0 and np.isfinite(coefficient):
                        ax.text(x_cells + j + 0.5, y + 0.5, format_coefficient(coefficient), ha='center',
                                va='center', fontsize=7.5, color=text_color(color))
                y += 1
            y += BLOCK_GAP
        bottom = y - BLOCK_GAP

        # phi: row a (its y), column b < a
        for i, row in enumerate(rows):
            for b in range(i):
                pair = phi_of[(row['code'], rows[b]['code'])]
                x = x_phi + b
                if pair.by_construction:
                    ax.add_patch(Rectangle((x, row_y[i]), 1, 1, facecolor=EMPTY_COLOR, edgecolor='white',
                                           linewidth=1.5))
                    continue
                defined = np.isfinite(pair.phi)   # undefined: a row carried by everyone
                color = PHI_CMAP(PHI_NORM(pair.phi)) if defined else (1., 1., 1., 1.)
                ax.add_patch(Rectangle((x, row_y[i]), 1, 1, facecolor=color, edgecolor='white' if defined else '#d5dcde',
                                       linewidth=1.5 if defined else 0.6))
                if annotated:
                    significant = pair.q_fisher_bh < .05
                    ax.text(x + 0.5, row_y[i] + 0.5, f'{pair.n_both}' + ('*' if significant else ''),
                            ha='center', va='center', fontsize=7, color=text_color(color),
                            fontweight='bold' if significant else 'normal')
                    if defined and not significant:
                        strike(ax, x + 0.5, row_y[i] + 0.5, text_color(color), width=0.45)
        for b in range(n - 1):
            ax.text(x_phi + b + 0.5, -0.15, rows[b]['code'], ha='center', va='bottom', fontsize=8, rotation=90)

        # betas
        for k, contrast in enumerate(contrasts):
            x = x_beta + BETA_WIDTH * k
            ax.text(x + BETA_WIDTH / 2, -0.15, contrast.replace('_', ' '), ha='center', va='bottom', fontsize=8,
                    rotation=90)
            for i, row in enumerate(rows):
                node = betas[contrast].get(row['code'])
                estimable = node is not None and bool(node['estimable']) and np.isfinite(node['beta'])
                significant = estimable and bool(node['significant'])
                color = PHI_CMAP(PHI_NORM(np.tanh(node['beta']))) if significant else \
                    ('white' if estimable else EMPTY_COLOR)
                ax.add_patch(Rectangle((x + 0.1, row_y[i]), BETA_WIDTH - 0.2, 1, facecolor=color, edgecolor='#d5dcde',
                                       linewidth=0.6))
                if annotated:
                    text = (format_coefficient(node['beta']) + ('*' if significant else '')) if estimable else '–'
                    ink = text_color(color) if significant else '#5f6b70'
                    ax.text(x + BETA_WIDTH / 2, row_y[i] + 0.5, text, ha='center', va='center', fontsize=7.5,
                            color=ink)
                    if estimable and not significant:
                        strike(ax, x + BETA_WIDTH / 2, row_y[i] + 0.5, ink, width=0.8)

        # column titles: above the vertical labels of their region (staggered where the equation region is narrow)
        beta_y = -0.15 - 0.17 * max([len(c) for c in contrasts] or [0]) - 0.4
        # a narrow equation region: its title above the carriers' title, ending at the region's right edge
        narrow = n_cells < 5
        titles = ((COUNT_WIDTH / 2 - 0.1, -0.15, 'carriers', 'center'),
                  (x_cells + n_cells if narrow else x_cells + n_cells / 2, -0.9 if narrow else -0.15,
                   'full equation of the carriers', 'right' if narrow else 'center'),
                  (x_phi + (n - 1) / 2, -1.9, 'carriers of both (colour: φ)', 'center'),
                  (x_beta + BETA_WIDTH * len(contrasts) / 2, beta_y, 'β (log-odds)', 'center'))
        if annotated:
            for x, title_y, text, align in titles:
                if text.startswith('carriers of both') and n < 2 or text.startswith('β') and not contrasts:
                    continue
                ax.text(x, title_y, text, ha=align, va='bottom', fontsize=8.5, color='#555555', fontweight='bold')
        ax.set_xlim(label_x, width)
        ax.set_ylim(bottom, min(-2.4, beta_y - 0.6))
        ax.set_aspect('equal')
        ax.axis('off')
        add_horizontal_colorbar(fig, ax, x_cells, x_cells + n_cells, INCLUSION_CMAP, INCLUSION_NORM,
                                f'inclusion probability (share of carriers, >= {votes} seeds)' if annotated else None)
        if n > 1:
            add_horizontal_colorbar(fig, ax, x_phi, x_phi + n - 1, PHI_CMAP, PHI_NORM,
                                    'φ; β: tanh(log-odds), significant only' if annotated else None)
        save_figure(fig, output_path if annotated else f'{output_path}_clean')


def dynamics_rows(rows, modules, min_carriers):
    """Mechanisms; the shared equation of every module without one; per term carried with both signs, both groups."""
    out = [{'code': r['code'], 'module': r['module'], 'groups': [('typical', r['keys'])]}
           for r in rows if r['kind'] == 'mechanism']
    with_mechanism = {r['module'] for r in rows if r['kind'] == 'mechanism'}
    for module in modules:
        if module not in with_mechanism:
            out.append({'code': 'all', 'module': module, 'title': f'{module}: all participants',
                        'groups': [('typical', [])]})
        singles = {r['keys'][0]: r for r in rows if r['module'] == module and r['kind'] == 'single term'}
        for key, row in singles.items():
            term, sign = split_key(key)
            mirror = f'{term} (-)'
            if sign == '+' and mirror in singles and min(row['carriers'].sum(), singles[mirror]['carriers'].sum()) >= min_carriers:
                name = plain_term(term, module)
                out.append({'code': f"{row['code']}/{singles[mirror]['code']}", 'module': module,
                            'title': f'{module}: by sign of {name}',
                            'groups': [(f'{name}+', [key]), (f'{name}−', [mirror])]})
    order = {m: i for i, m in enumerate(modules)}
    return sorted(out, key=lambda r: order[r['module']])


def mechanism_backdrop(matrices_per_seed, cores, codes, votes, output_dir, beta_tables=(), levels=None, fixed=None,
                       clean=False, min_carriers=5, name='backdrop'):
    """The backdrop figures and tables (module docstring) in `output_dir`, their file names starting with `name`
    instead of 'backdrop'; `beta_tables`: the tables returned by ``analysis_mechanism_betas`` (one per criterion)."""
    rows = backdrop_rows(matrices_per_seed, cores, codes, votes, min_carriers)
    if not rows:
        print('No mechanisms and no single terms with enough carriers; skipped the backdrop')
        return
    correlations = backdrop_correlations(rows)
    betas = row_betas(rows, beta_tables)
    plot_backdrop(matrices_per_seed, rows, correlations, betas, votes, os.path.join(output_dir, f'figure_{name}'),
                  clean)
    table = pd.DataFrame([{'code': r['code'], 'kind': r['kind'], 'module': r['module'], 'terms': ', '.join(r['keys']),
                           'n_carriers': int(r['carriers'].sum()),
                           **{f'{key}_{contrast}': betas[contrast][r['code']][key] if r['code'] in betas[contrast] else np.nan
                              for contrast in betas for key in ('beta', 'q', 'significant')}} for r in rows])
    table.to_csv(os.path.join(output_dir, f'{name}.csv'), index=False)
    correlations.to_csv(os.path.join(output_dir, f'{name}_correlations.csv'), index=False)
    modules = list(matrices_per_seed[0])
    plot_dynamics(matrices_per_seed, dynamics_rows(rows, modules, min_carriers), votes,
                  os.path.join(output_dir, f'figure_{name}_dynamics'), levels, fixed,
                  clean).to_csv(os.path.join(output_dir, f'{name}_dynamics.csv'), index=False)
