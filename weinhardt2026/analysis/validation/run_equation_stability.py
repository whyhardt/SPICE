"""
Equation stability: how reproducibly the final SPICE seeds identify the same equations.

Per study, all final SPICE seeds (weinhardt2026/utils/final_models.py); within a seed a participant carries a
term if the majority of its ensemble members do (spice.utils.analysis.coefficient_dendrogram.get_module_matrices).
Per module:
  - agreement (heatmap): per term, the mean over participants of max(f, 1 - f), with f the share of seeds in
    which the participant carries the term; 1 = all seeds agree, 0.5 = maximal disagreement
  - coefficients (right): per seed, mean ± SD across participants of the term's coefficient (0 where absent)
Terms that no seed gives to any participant (e.g. prior-excluded ones) are left out of the figure; they are
in the CSV (agreement 1, presence 0).

Trade-offs between seeds, per pair of terms (A, B) ever selected over the full library (all modules):
  - swap rate (CSV only): over participants and pairs of seeds in which the participant's (A, B) presence pattern
    differs, the share in which one seed carries only A and the other only B; 1 = every disagreement about A and B
    is an exchange of one for the other
  - observed correlation (upper triangle): over (participant, seed) cells carrying both A and B, the coefficients
    minus the participant's mean over those seeds, pooled over participants (participants with >= 2 such seeds,
    >= 8 cells in all); negative = the seeds trade one magnitude off against the other. p from permuting B's
    deviations across seeds within participants; q = Benjamini-Hochberg over all pairs of the study, stars from q.
  - predicted correlation (lower triangle): the correlation the behavioral data alone predict, from the collinearity
    of the terms' effects on the per-trial likelihood over the full library
    (spice.utils.analysis.coefficient_identifiability), per seed, ensemble member and participant (conditioned on
    the terms some seed gives the participant), averaged
  - uniqueness (bars, per term): 1 - R^2 of the term's effect on the likelihood on those of all other terms, averaged
  - calibration (scatter): observed against predicted, within and across modules
Category per pair (|predicted| >= COLLINEAR = collinear; observed significant = q < .05):
    shared mechanism      collinear, observed trade-off significant: the data only constrain the combination
    beyond collinearity   not collinear, observed trade-off significant: the seeds' solutions differ beyond what
                          the data predict (the RNN's regularization, local optima, or a ridge that bends)
    collinear, stable     collinear, no observed trade-off: the fit settles on the same point of the ridge
    independent           neither
Pairs with the constant term '1' are gauge-dependent (the per-state offset is free), read them with care.

Written to weinhardt2026/studies/<study>/results/equation_stability/:
    equation_stability[_clean].pdf/.png
    equation_stability.csv   per (module, term): agreement, presence rate (over seeds and participants),
                             mean and SD over seeds of the per-seed mean coefficient, uniqueness
    trade_offs[_clean].pdf/.png
    trade_offs.csv           per term pair (module_a, term_a, module_b, term_b): swap rate (with its counts),
                             observed correlation, p, q, number of cells and participants behind it, predicted
                             correlation, category

The per-seed matrices come from utils/final_models.seed_matrices (cached in the same folder, matrices.pkl), the
per-seed predictions likewise (collinearity.pkl).

Usage:
    python weinhardt2026/analysis/validation/run_equation_stability.py all
    python weinhardt2026/analysis/validation/run_equation_stability.py dezfouli2019 kolff2025
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from statsmodels.stats.multitest import multipletests
from spice.utils.plotting import palette_colors, rate_cmap, correlation_cmap, text_color, EMPTY_COLOR
from spice.utils.analysis.coefficient_dendrogram import significance_stars
from spice.utils.analysis.coefficient_identifiability import score_information, predicted_correlations

from weinhardt2026.utils import studies
from weinhardt2026.utils.final_models import seed_matrices, final_checkpoints, model_setup

MODULES_PER_ROW = 3
CMAP_AGREEMENT = rate_cmap()  # the shared rate colormap over 0-1, so that a rate has the same colour in every figure
NORM_AGREEMENT = Normalize(vmin=0., vmax=1.)
CMAP_CORRELATION = correlation_cmap()
NORM_CORRELATION = Normalize(vmin=-1., vmax=1.)
N_PERMUTATIONS = 2000
MIN_CELLS = 8  # cells (of participants with >= 2 seeds carrying both terms) below which no correlation is computed
COLLINEAR = 0.5  # |predicted correlation| from which a pair counts as collinear
SIGNIFICANCE = 0.05


def stability_table(matrices):
    """Per (module, term): agreement over seeds and the per-seed coefficient summaries."""
    seeds = sorted(matrices)
    rows = []
    for module in matrices[seeds[0]]:
        terms = matrices[seeds[0]][module]['terms']
        presence = np.stack([matrices[seed][module]['presence'] for seed in seeds])                          # (S, P, T)
        values = np.stack([matrices[seed][module]['values'] * matrices[seed][module]['presence'] for seed in seeds])
        share = presence.mean(axis=0)                                                                         # (P, T)
        agreement = np.maximum(share, 1 - share).mean(axis=0)
        seed_means, seed_sds = values.mean(axis=1), values.std(axis=1)                                       # (S, T)
        for index, term in enumerate(terms):
            rows.append(dict(module=module, term=term, agreement=agreement[index],
                             presence_rate=presence[:, :, index].mean(),
                             coefficient_mean=seed_means[:, index].mean(), coefficient_sd_over_seeds=seed_means[:, index].std(),
                             seed_means=seed_means[:, index], seed_sds=seed_sds[:, index]))
    return pd.DataFrame(rows)


def plot_stability(table, study, output_path, clean=False):
    """Per module: agreement across seeds per term and the per-seed coefficients. With `clean`, also without values,
    titles and labels (<output_path>_clean)."""
    table = table[table['presence_rate'] > 0]
    modules = list(dict.fromkeys(table['module']))
    rows = [modules[i:i + MODULES_PER_ROW] for i in range(0, len(modules), MODULES_PER_ROW)]
    heights = [0.28 * max((table['module'] == m).sum() for m in row) + 1.2 for row in rows]
    for annotated in ((True, False) if clean else (True,)):
        fig = plt.figure(figsize=(5.2 * MODULES_PER_ROW + 0.6, sum(heights) + 0.6))
        subfigures = np.atleast_1d(fig.subfigures(len(rows), 1, height_ratios=heights))

        for subfigure, row in zip(subfigures, rows):
            # per module: [blank column for the term labels, agreement, coefficients]
            axes = subfigure.subplots(1, 3 * MODULES_PER_ROW, gridspec_kw={'width_ratios': [1.3, 0.45, 3.2] * MODULES_PER_ROW,
                                                                            'wspace': 0.05})
            for slot in range(MODULES_PER_ROW):
                axes[3 * slot].set_visible(False)
                ax_agreement, ax_coefficients = axes[3 * slot + 1], axes[3 * slot + 2]
                if slot >= len(row):
                    ax_agreement.set_visible(False)
                    ax_coefficients.set_visible(False)
                    continue
                module_table = table[table['module'] == row[slot]]
                n_terms, y = len(module_table), np.arange(len(module_table))

                ax_agreement.imshow(module_table['agreement'].to_numpy()[:, None], aspect='auto', cmap=CMAP_AGREEMENT,
                                    norm=NORM_AGREEMENT, interpolation='nearest')
                for i, value in enumerate(module_table['agreement'] if annotated else []):
                    ax_agreement.text(0, i, f'{value:.2f}', ha='center', va='center', fontsize=6,
                                      color=text_color(CMAP_AGREEMENT, value))
                ax_agreement.set_yticks(y)
                ax_agreement.set_yticklabels(module_table['term'], fontsize=6.5)
                ax_agreement.set_xticks([])
                if annotated:
                    ax_agreement.set_title(row[slot], fontsize=8, fontweight='bold', loc='left')

                seed_means = np.stack(module_table['seed_means'].to_numpy())   # (T, S)
                seed_sds = np.stack(module_table['seed_sds'].to_numpy())
                n_seeds = seed_means.shape[1]
                for seed in range(n_seeds):
                    offset = (seed - (n_seeds - 1) / 2) * 0.6 / n_seeds
                    color = palette_colors(n_seeds)[seed]
                    ax_coefficients.errorbar(seed_means[:, seed], y + offset, xerr=seed_sds[:, seed], fmt='o', markersize=2.5,
                                             color=color, elinewidth=0.6, capsize=1, alpha=0.75, zorder=3)
                ax_coefficients.axvline(0, color='#404040', linestyle='--', linewidth=0.8, zorder=1)
                ax_coefficients.set_yticks(y)
                ax_coefficients.set_yticklabels([])
                for ax in (ax_agreement, ax_coefficients):
                    ax.set_ylim(n_terms - 0.5, -0.5)
                ax_coefficients.tick_params(axis='x', labelsize=6.5)
                ax_coefficients.grid(axis='x', alpha=0.15)
                if annotated:
                    ax_coefficients.set_xlabel('coefficient (per seed: mean ± SD over participants)', fontsize=6.5)
                for side in ('top', 'right'):
                    ax_coefficients.spines[side].set_visible(False)

        colorbar = fig.colorbar(ScalarMappable(norm=NORM_AGREEMENT, cmap=CMAP_AGREEMENT), cax=fig.add_axes([0.995, 0.3, 0.008, 0.4]))
        colorbar.ax.tick_params(labelsize=7)
        if annotated:
            colorbar.set_label('agreement across seeds', fontsize=8)
            fig.suptitle(f'{studies.LABELS[study].replace(chr(10), " ")}: equation stability across seeds', fontsize=10, y=1.03)
        path = output_path if annotated else f'{output_path}_clean'
        for extension in ('pdf', 'png'):
            fig.savefig(f'{path}.{extension}', bbox_inches='tight', dpi=200)
        plt.close(fig)
        print(f'Saved {path}.pdf/.png')



def swap_counts(presence_a, presence_b):
    """(number of seed pairs whose (A, B) presence pattern differs, number of those that exchange A for B), summed over
    participants. presence_*: (S, P) bool."""
    pattern = presence_a.astype(int) + 2 * presence_b.astype(int)                                 # 1 = only A, 2 = only B
    first, second = np.triu_indices(pattern.shape[0], k=1)
    differ = pattern[first] != pattern[second]                                                    # (seed pairs, P)
    exchange = ((pattern[first] == 1) & (pattern[second] == 2)) | ((pattern[first] == 2) & (pattern[second] == 1))
    return int(differ.sum()), int(exchange.sum())


def centered_correlation(values_a, values_b, both, rng, n_permutations=N_PERMUTATIONS):
    """Correlation of the within-participant deviations from the mean over seeds, over the (seed, participant) cells
    in `both`, pooled over participants with >= 2 such seeds; p from permuting B's deviations across seeds within
    participants. values_*, both: (S, P). Returns (r, p, n_cells, n_participants)."""
    keep = both.sum(axis=0) >= 2
    if both[:, keep].sum() < MIN_CELLS:
        return np.nan, np.nan, int(both[:, keep].sum()), int(keep.sum())
    valid = both[:, keep].T                                                                        # (P, S)
    deviations = []
    for values in (values_a[:, keep].T, values_b[:, keep].T):
        mean = np.where(valid, values, 0.).sum(axis=1, keepdims=True) / valid.sum(axis=1, keepdims=True)
        deviations.append(np.where(valid, values - mean, 0.))
    # move each participant's valid cells to the front, so that a permutation of the first k cells permutes the valid ones
    order = np.argsort(~valid, axis=1, kind='stable')
    deviation_a, deviation_b = (np.take_along_axis(d, order, axis=1) for d in deviations)
    valid = np.take_along_axis(valid, order, axis=1)
    norm = np.sqrt((deviation_a ** 2).sum() * (deviation_b ** 2).sum())
    if norm == 0:
        return np.nan, np.nan, int(valid.sum()), int(keep.sum())
    r = (deviation_a * deviation_b).sum() / norm
    keys = np.where(valid, rng.random((n_permutations,) + valid.shape), np.inf)
    permuted_b = np.take_along_axis(np.broadcast_to(deviation_b, keys.shape), np.argsort(keys, axis=2), axis=2)
    r_null = (deviation_a * permuted_b).sum(axis=(1, 2)) / norm
    p = (1 + (np.abs(r_null) >= abs(r) - 1e-12).sum()) / (n_permutations + 1)
    return r, p, int(valid.sum()), int(keep.sum())


def library(matrices):
    """The full library of terms ever selected: [(module, term)] and the stacked presence and values (S, P, K)."""
    seeds = sorted(matrices)
    term_list, presence, values = [], [], []
    for module in matrices[seeds[0]]:
        module_presence = np.stack([matrices[s][module]['presence'] for s in seeds]).astype(bool)   # (S, P, T)
        module_values = np.stack([matrices[s][module]['values'] for s in seeds])
        for index, term in enumerate(matrices[seeds[0]][module]['terms']):
            if module_presence[:, :, index].any():
                term_list.append((module, term))
                presence.append(module_presence[:, :, index])
                values.append(module_values[:, :, index])
    return term_list, np.stack(presence, axis=-1), np.stack(values, axis=-1)


def trade_off_table(matrices, seed=0):
    """Per pair of terms ever selected (full library): swap rate and observed (centered) correlation across seeds."""
    rng = np.random.default_rng(seed)
    term_list, presence, values = library(matrices)
    rows = []
    for i in range(len(term_list)):
        for j in range(i + 1, len(term_list)):
            n_disagreements, n_swaps = swap_counts(presence[:, :, i], presence[:, :, j])
            r, p, n_cells, n_participants = centered_correlation(values[:, :, i], values[:, :, j],
                                                                 presence[:, :, i] & presence[:, :, j], rng)
            rows.append(dict(module_a=term_list[i][0], term_a=term_list[i][1], module_b=term_list[j][0],
                             term_b=term_list[j][1], swap_rate=n_swaps / n_disagreements if n_disagreements else np.nan,
                             n_swaps=n_swaps, n_disagreements=n_disagreements,
                             correlation=r, p=p, n_cells=n_cells, n_participants=n_participants))
    table = pd.DataFrame(rows)
    table['q'] = np.nan
    tested = table['p'].notna()
    if tested.any():
        table.loc[tested, 'q'] = multipletests(table.loc[tested, 'p'], method='fdr_bh')[1]
    return table


def study_log_likelihood_fn(study):
    """The study's per-trial log-likelihood for score_information (None = softmax over the actions)."""
    if study == 'kolff2025':
        return None
    return studies.study_log_likelihood(study)


def seed_collinearity(study, matrices):
    """Per final seed (checkpoint name): predicted correlations (E, P, K, K) and uniqueness (E, P, K) over the full
    library of `matrices`, each participant conditioned on the terms some seed gives it. Cached in collinearity.pkl
    next to matrices.pkl (recomputed when the seeds or the library change)."""
    import pickle
    term_list, presence, _ = library(matrices)
    include = presence.any(axis=0)                                                       # (P, K)
    cache = studies.results_path(study, 'equation_stability', 'collinearity.pkl')
    checkpoints = final_checkpoints(study, 'spice')
    names = sorted(map(os.path.basename, checkpoints))
    if os.path.exists(cache):
        with open(cache, 'rb') as file:
            cached = pickle.load(file)
        if cached['seeds'] == names and cached['terms'] == term_list:
            return cached
    load, dataset = model_setup(study, 'spice')
    terms = {}
    for module, term in term_list:
        terms.setdefault(module, []).append(term)
    predicted, uniqueness = [], []
    for path in checkpoints:
        information, order = score_information(load(path), dataset, terms, study_log_likelihood_fn(study))
        assert order == term_list
        seed_predicted, seed_uniqueness = predicted_correlations(information, include)
        predicted.append(seed_predicted.astype(np.float32))
        uniqueness.append(seed_uniqueness.astype(np.float32))
        print(f'  collinearity: {os.path.basename(path)}')
    cached = dict(seeds=names, terms=term_list, predicted=np.stack(predicted), uniqueness=np.stack(uniqueness))
    with open(cache, 'wb') as file:
        pickle.dump(cached, file)
    return cached


def add_prediction(table, collinearity):
    """Mean predicted correlation per pair (over seeds, members and participants) and the pair's category."""
    index = {term: k for k, term in enumerate(collinearity['terms'])}
    mean_predicted = np.nanmean(collinearity['predicted'], axis=(0, 1, 2))               # (K, K)
    table['predicted'] = [mean_predicted[index[(row.module_a, row.term_a)], index[(row.module_b, row.term_b)]]
                          for row in table.itertuples()]
    collinear = table['predicted'].abs() >= COLLINEAR
    significant = table['q'] < SIGNIFICANCE
    table['category'] = np.select(
        [collinear & significant, ~collinear & significant, collinear & ~significant],
        ['shared mechanism', 'beyond collinearity', 'collinear, stable'], default='independent')
    table.loc[table['correlation'].isna() | table['predicted'].isna(), 'category'] = 'not tested'
    return table


def term_uniqueness(collinearity):
    """Mean uniqueness per term (over seeds, members and participants): {(module, term): value}."""
    mean = np.nanmean(collinearity['uniqueness'], axis=(0, 1, 2))
    return dict(zip(collinearity['terms'], mean))


def plot_trade_offs(table, uniqueness, study, output_path, clean=False):
    """Full-library term x term matrix (observed correlation above the diagonal, predicted below; module blocks
    outlined), uniqueness per term (bars, aligned with the rows) and observed against predicted (scatter). With
    `clean`, also without values, stars, titles and labels (<output_path>_clean)."""
    terms = list(uniqueness)
    index = {term: k for k, term in enumerate(terms)}
    K = len(terms)
    modules = list(dict.fromkeys(module for module, _ in terms))
    boundaries = [k for k in range(1, K) if terms[k][0] != terms[k - 1][0]]
    empty = np.array(plt.matplotlib.colors.to_rgba(EMPTY_COLOR))
    image = np.ones((K, K, 4))
    texts = []
    for row in table.itertuples():
        i, j = sorted((index[(row.module_a, row.term_a)], index[(row.module_b, row.term_b)]))
        for (y, x), value, text in (((i, j), row.correlation,
                                     f"{row.correlation:.2f}\n{significance_stars(row.q).replace('ns', '')}"),
                                    ((j, i), row.predicted, f'{row.predicted:.2f}')):
            if np.isfinite(value):
                image[y, x] = CMAP_CORRELATION(NORM_CORRELATION(value))
                texts.append((x, y, text.strip(), text_color(CMAP_CORRELATION, value, -1., 1.)))
            else:
                image[y, x] = empty
    font = max(2.5, min(6., 90. / K))
    side = 0.3 * K + 1.5
    tested = table.dropna(subset=['correlation', 'predicted'])
    within = tested['module_a'] == tested['module_b']
    colors = palette_colors(2)

    for annotated in ((True, False) if clean else (True,)):
        fig = plt.figure(figsize=(side + 1.6 + 0.45 * side + 1.5, side + 1.5))
        grid = fig.add_gridspec(1, 3, width_ratios=[side, 1.2, 0.45 * side], wspace=0.08)
        ax_matrix, ax_unique = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        ax_scatter = fig.add_subplot(grid[2].subgridspec(3, 1, height_ratios=[0.25, 0.5, 0.25])[1])

        ax_matrix.imshow(image, interpolation='nearest')
        for x, y, text, color in (texts if annotated else []):
            ax_matrix.text(x, y, text, ha='center', va='center', fontsize=font * 0.75, color=color, linespacing=0.85)
        for boundary in boundaries:
            ax_matrix.axhline(boundary - 0.5, color='#1f1f1f', linewidth=1.)
            ax_matrix.axvline(boundary - 0.5, color='#1f1f1f', linewidth=1.)
        labels = [term for _, term in terms]
        ax_matrix.set_xticks(range(K))
        ax_matrix.set_xticklabels(labels, rotation=90, fontsize=font)
        ax_matrix.set_yticks(range(K))
        ax_matrix.set_yticklabels(labels, fontsize=font)
        if annotated:
            starts = [0] + boundaries
            ends = boundaries + [K]
            for module, start, end in zip(modules, starts, ends):
                ax_matrix.text((start + end - 1) / 2, -0.8, module, ha='center', va='bottom', fontsize=font + 1,
                               fontweight='bold')
            ax_matrix.set_title('above: observed correlation across seeds   below: predicted from collinearity',
                                fontsize=8, pad=18, loc='left')

        values = np.array([uniqueness[term] for term in terms])
        ax_unique.barh(range(K), values, color=[CMAP_AGREEMENT(NORM_AGREEMENT(v)) if np.isfinite(v) else EMPTY_COLOR
                                                 for v in values], edgecolor='#404040', linewidth=0.4)
        ax_unique.set_ylim(K - 0.5, -0.5)
        ax_unique.set_xlim(0, 1)
        ax_unique.set_yticks([])
        ax_unique.tick_params(axis='x', labelsize=6)
        for boundary in boundaries:
            ax_unique.axhline(boundary - 0.5, color='#1f1f1f', linewidth=1.)
        for side_name in ('top', 'right'):
            ax_unique.spines[side_name].set_visible(False)
        if annotated:
            ax_unique.set_xlabel('uniqueness\n(1 - R²)', fontsize=7)

        for flag, color, label in ((True, colors[0], 'within module'), (False, colors[1], 'across modules')):
            subset = tested[within == flag]
            significant = subset['q'] < SIGNIFICANCE
            ax_scatter.scatter(subset['predicted'], subset['correlation'], s=10, color=color, alpha=0.8,
                               edgecolors=np.where(significant, '#1f1f1f', 'none'), linewidths=0.5, label=label)
        ax_scatter.plot([-1, 1], [-1, 1], color='#404040', linestyle='--', linewidth=0.8)
        for threshold in (-COLLINEAR, COLLINEAR):
            ax_scatter.axvline(threshold, color='#a0a0a0', linewidth=0.6, linestyle=':')
        ax_scatter.set_xlim(-1.05, 1.05)
        ax_scatter.set_ylim(-1.05, 1.05)
        ax_scatter.set_aspect('equal')
        ax_scatter.tick_params(labelsize=6)
        for side_name in ('top', 'right'):
            ax_scatter.spines[side_name].set_visible(False)
        if annotated:
            r = np.corrcoef(tested['predicted'], tested['correlation'])[0, 1] if len(tested) > 2 else np.nan
            ax_scatter.set_xlabel('predicted correlation (collinearity)', fontsize=7)
            ax_scatter.set_ylabel('observed correlation (seeds)', fontsize=7)
            ax_scatter.set_title(f'r = {r:.2f} over {len(tested)} pairs\n(outlined: q < .05)', fontsize=7)
            ax_scatter.legend(fontsize=6, frameon=False, loc='upper left')

        colorbar = fig.colorbar(ScalarMappable(norm=NORM_CORRELATION, cmap=CMAP_CORRELATION),
                                cax=fig.add_axes([0.99, 0.3, 0.008, 0.4]))
        colorbar.ax.tick_params(labelsize=7)
        if annotated:
            colorbar.set_label('correlation', fontsize=8)
            fig.suptitle(f'{studies.LABELS[study].replace(chr(10), " ")}: coefficient trade-offs across seeds '
                         f'against the collinearity of the full library', fontsize=10, y=1.0)
        path = output_path if annotated else f'{output_path}_clean'
        for extension in ('pdf', 'png'):
            fig.savefig(f'{path}.{extension}', bbox_inches='tight', dpi=200)
        plt.close(fig)
        print(f'Saved {path}.pdf/.png')


def run_equation_stability(study):
    output_dir = studies.results_path(study, 'equation_stability')
    os.makedirs(output_dir, exist_ok=True)
    matrices = seed_matrices(study)
    table = stability_table(matrices)

    collinearity = seed_collinearity(study, matrices)
    uniqueness = term_uniqueness(collinearity)
    table['uniqueness'] = [uniqueness.get((row.module, row.term), np.nan) for row in table.itertuples()]
    table.drop(columns=['seed_means', 'seed_sds']).to_csv(os.path.join(output_dir, 'equation_stability.csv'), index=False)
    plot_stability(table, study, os.path.join(output_dir, 'equation_stability'), clean=True)
    active = table[table['presence_rate'] > 0]
    print(f'{study}: mean agreement {active["agreement"].mean():.3f} over {len(active)} terms ever selected')

    trade_offs = add_prediction(trade_off_table(matrices), collinearity)
    trade_offs.to_csv(os.path.join(output_dir, 'trade_offs.csv'), index=False)
    plot_trade_offs(trade_offs, uniqueness, study, os.path.join(output_dir, 'trade_offs'), clean=True)
    tested = trade_offs.dropna(subset=['correlation', 'predicted'])
    r = np.corrcoef(tested['predicted'], tested['correlation'])[0, 1] if len(tested) > 2 else np.nan
    counts = trade_offs['category'].value_counts().to_dict()
    print(f'{study}: observed vs predicted r = {r:.2f} over {len(tested)} pairs; ' +
          ', '.join(f'{category} {counts.get(category, 0)}' for category in
                    ('shared mechanism', 'beyond collinearity', 'collinear, stable', 'independent')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('studies', nargs='+', help=f"study names or 'all' ({', '.join(studies.ALL_STUDIES)})")
    args = parser.parse_args()
    for study in (studies.ALL_STUDIES if args.studies == ['all'] else args.studies):
        run_equation_stability(study)
