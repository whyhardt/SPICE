"""
Held-out prediction in the task's own units, for the studies scored by their own likelihood:

  - bruckner2025:              mean absolute error (pixels) of the predicted next bucket position: the bucket stays
                               if P(perseveration) > .5, else it moves by the predicted update
  - foucault2026_<environment>: mean absolute circular error (degrees) of the predicted next paddle position: the
                               paddle stays if P(move) < .5, else it moves to the predicted target
  - weber2024:                 choice likelihood per 100 ms step (the model's time step of 2 frames): exp(mean log
                               likelihood per scored step) of the next move [-1, stay, +1]; and per held-out beam the
                               probability of the participant's decision (beam_decisions): a beam without a move
                               Π P(stay) over its steps, a beam with a move 1 − Π P(stay) over the steps up to its
                               first move; per participant, model and |shield − laser| bin at the beam's onset
                               (beam_decisions.csv, figure beam_decisions: rows stay / move beams, columns bins)

Same models, seeds, best SPICE member and test blocks as run_model_evaluation.py. Per study, the per-seed values are
written to studies/<study>/results/model_evaluation/[<environment>/]task_units.csv, with one figure
(task_units.pdf/.png; bars = mean over seeds, dots = seeds).

Usage:
    python weinhardt2026/analysis/evaluation/run_task_unit_evaluation.py [--studies bruckner2025 ...] [--clean]
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from spice.utils.plotting import MODEL_COLORS
from weinhardt2026.analysis.evaluation.run_model_evaluation import MODEL_ORDER
from weinhardt2026.utils.final_models import checkpoint_seed, final_checkpoints
from weinhardt2026.utils.study_models import best_member
from weinhardt2026.utils.studies import STUDIES, load_spice, load_study, predict, results_path, valid_trials

STUDIES_IN_TASK_UNITS = ['bruckner2025', 'foucault2026_changepoint', 'foucault2026_randomwalk', 'weber2024']


# ── Metrics ─────────────────────────────────────────────────────────

def bucket_error(outputs, dataset):
    """Mean absolute error (pixels) of the predicted next bucket position; outputs [b_t + a_hat, epsilon, lambda]."""
    from weinhardt2026.studies.bruckner2025.spice_bruckner2025 import POSITION_SCALE
    valid = valid_trials(dataset)
    targets = dataset.ys[:, :, 0]
    outputs = outputs[:, :, 0]
    predicted = torch.where(outputs[..., 2] > .5, targets[..., 1], outputs[..., 0])
    return ((predicted - targets[..., 0]).abs() * POSITION_SCALE)[valid].mean().item()


def paddle_error(outputs, dataset):
    """Mean absolute circular error (degrees) of the predicted next paddle position; outputs [sin, cos, P(move), kappa]."""
    from weinhardt2026.utils.circular_response import sincos_to_degrees
    valid = valid_trials(dataset)
    targets = dataset.ys[:, :, 0]
    outputs = outputs[:, :, 0]
    current, next_response = sincos_to_degrees(targets[..., 2:4]), sincos_to_degrees(targets[..., 0:2])
    predicted = torch.where(outputs[..., 2] > .5, sincos_to_degrees(outputs[..., 0:2]), current)
    error = (predicted - next_response + 180.) % 360. - 180.
    return error.abs()[valid].mean().item()


def frame_likelihood(outputs, dataset):
    """exp(mean log likelihood per scored step) of the next move."""
    from weinhardt2026.studies.weber2024.spice_weber2024 import log_likelihood
    targets = dataset.ys.clone()
    targets[~valid_trials(dataset)] = float('nan')
    log_likelihood_per_frame = log_likelihood(outputs, targets)
    return float(np.exp(log_likelihood_per_frame.nanmean().item()))


METRICS = {
    'bruckner2025': (bucket_error, 'Held-out error of the predicted bucket position (px) ↓'),
    'foucault2026_changepoint': (paddle_error, 'Held-out error of the predicted paddle position (°) ↓'),
    'foucault2026_randomwalk': (paddle_error, 'Held-out error of the predicted paddle position (°) ↓'),
    'weber2024': (frame_likelihood, 'Held-out choice likelihood per 100 ms step ↑'),
}

# |shield − laser| at the beam's onset (degrees): caught (< 10), near misses, large misses
DISTANCE_BINS = [0., 10., 20., 40., 80., 180.01]
DISTANCE_LABELS = ['0–10° (caught)', '10–20°', '20–40°', '40–80°', '80–180°']


def beam_decisions(outputs, dataset):
    """Per held-out beam: the model's probability of the participant's decision (stay for the whole beam, or move),
    the outcome, the |shield − laser| bin at the onset and the participant (one row per beam)."""
    from weinhardt2026.studies.weber2024.spice_weber2024 import AI, STAY
    from weinhardt2026.utils.circular_response import wrap_degrees
    targets = dataset.ys                                                         # (B, T, W, 3) one-hot next move
    scored = ~torch.isnan(targets).any(dim=-1)                                   # (B, T, W)
    p_stay = torch.softmax(outputs, dim=-1)[..., STAY]
    moved = (targets.nan_to_num(0.).argmax(dim=-1) != STAY) & scored
    any_move = moved.any(dim=-1)
    first_move = torch.where(any_move, moved.float().argmax(dim=-1), torch.full_like(any_move, targets.shape[2], dtype=torch.long))
    steps = torch.arange(targets.shape[2]).view(1, 1, -1)
    until_first = scored & (steps <= first_move.unsqueeze(-1))                   # every scored step of a stay beam
    log_stay = torch.where(until_first, torch.log(p_stay.clamp_min(1e-12)), torch.zeros_like(p_stay)).sum(dim=-1)
    likelihood = torch.where(any_move, 1 - torch.exp(log_stay), torch.exp(log_stay))
    onset = dataset.xs[:, :, 0]
    distance = wrap_degrees(onset[..., AI['shield']] - onset[..., AI['laser']]).abs()
    beams = valid_trials(dataset) & scored.any(dim=-1)
    participant = dataset.xs[:, :1, 0, -1].expand(-1, targets.shape[1])
    df = pd.DataFrame({'participant': participant[beams].numpy().astype(int), 'likelihood': likelihood[beams].numpy(),
                       'outcome': np.where(any_move[beams].numpy(), 'move', 'stay'),
                       'distance': distance[beams].numpy()})
    df['bin'] = pd.cut(df['distance'], DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
    return df


EXTRA = {'weber2024': beam_decisions}


def evaluate_study(study):
    metric, _ = METRICS[study]
    extra = EXTRA.get(study)
    extras = []

    def score(model, seed, outputs):
        if extra is not None:
            extras.append(extra(outputs, dataset_test).assign(model=model, seed=seed))
        return dict(model=model, seed=seed, value=metric(outputs, dataset_test))

    config = STUDIES[study]
    spice_module, dataset_train, dataset_test = load_study(study)
    n_participants = len(dataset_train.xs[..., -1].unique())
    rows = []
    for path in [] if config['benchmark'] is None else final_checkpoints(study, 'benchmark'):
        benchmark = config['benchmark'](path, n_participants, dataset_train.n_actions)
        rows.append(score('Benchmark', checkpoint_seed(path), predict(benchmark, dataset_test)))
    for path in final_checkpoints(study, 'gru'):
        gru = config['gru'](path, n_participants, dataset_train.n_actions)
        rows.append(score('GRU', checkpoint_seed(path), predict(gru, dataset_test)))
    for path in final_checkpoints(study, 'spice'):
        print(f'  {os.path.basename(path)}', flush=True)
        estimator = best_member(study, load_spice(path, spice_module, dataset_train), dataset_train)
        for model, use_sindy in (('SPICE-RNN', False), ('SPICE-EQ', True)):
            rows.append(score(model, checkpoint_seed(path), predict(estimator, dataset_test, use_sindy=use_sindy)))
        del estimator
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.insert(0, 'study', study)
    return df, (pd.concat(extras, ignore_index=True) if extras else None)


# ── Plot ────────────────────────────────────────────────────────────

def plot(df, study, output_path, clean=False):
    _, ylabel = METRICS[study]
    models = [model for model in MODEL_ORDER if model in set(df['model'])]
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    for index, model in enumerate(models):
        values = df.loc[df['model'] == model, 'value'].to_numpy()
        ax.bar(index, values.mean(), color=MODEL_COLORS[model], width=.7)
        ax.scatter(np.full(len(values), index) + np.random.default_rng(0).uniform(-.15, .15, len(values)), values,
                   s=8, color='black', zorder=3, linewidths=0)
        if not clean:
            ax.text(index, values.mean(), f'{values.mean():.3g}', ha='center', va='bottom', fontsize=8)
    lo, hi = df['value'].min(), df['value'].max()
    ax.set_ylim(lo - .5 * (hi - lo), hi + .25 * (hi - lo))
    ax.set_xticks(range(len(models)), models if not clean else [''] * len(models), rotation=30, ha='right')
    ax.spines[['top', 'right']].set_visible(False)
    if not clean:
        ax.set_ylabel(ylabel)
        ax.set_title(study, fontsize=10)
    fig.tight_layout()
    for extension in ('pdf', 'png'):
        fig.savefig(f'{output_path}.{extension}', dpi=200)
    plt.close(fig)


def plot_beam_decisions(per_participant, output_path, clean=False):
    """Violins per model of the participants' mean probability of their decision: rows stay / move beams, columns
    |shield − laser| bins at the onset."""
    models = [model for model in MODEL_ORDER if model in set(per_participant['model'])]
    fig, axes = plt.subplots(2, len(DISTANCE_LABELS), figsize=(2.6 * len(DISTANCE_LABELS), 6.2), sharey=True, squeeze=False)
    for row, outcome in enumerate(('stay', 'move')):
        for column, label in enumerate(DISTANCE_LABELS):
            ax = axes[row, column]
            cell = per_participant[(per_participant['outcome'] == outcome) & (per_participant['bin'] == label)]
            for index, model in enumerate(models):
                values = cell.loc[cell['model'] == model, 'likelihood'].dropna().to_numpy()
                if len(values) < 2:
                    continue
                parts = ax.violinplot(values, positions=[index], widths=.8, showextrema=False)
                for body in parts['bodies']:
                    body.set_facecolor(MODEL_COLORS[model]); body.set_alpha(.8); body.set_edgecolor('none')
                ax.plot([index - .25, index + .25], [values.mean()] * 2, color='black', lw=1.2)
                if not clean:
                    ax.text(index, 1.02, f'{values.mean():.2f}', ha='center', va='bottom', fontsize=7)
            ax.set_ylim(0, 1.1)
            ax.set_xticks(range(len(models)), [] if clean or row == 0 else models, rotation=45, ha='right', fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
            if not clean:
                n = cell.loc[cell['model'] == models[0], 'participant'].nunique() if models else 0
                ax.set_title(f'{label} (n = {n})' if row == 0 else f'n = {n}', fontsize=9)
                if column == 0:
                    ax.set_ylabel(f'{outcome} beams: P(decision)', fontsize=9)
    if not clean:
        fig.suptitle('Held-out beams: model probability of the participant staying (top) or moving (bottom), by |shield − laser| at the onset', fontsize=10)
    fig.tight_layout()
    for extension in ('pdf', 'png'):
        fig.savefig(f'{output_path}.{extension}', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--studies', nargs='+', default=STUDIES_IN_TASK_UNITS, choices=STUDIES_IN_TASK_UNITS)
    parser.add_argument('--clean', action='store_true')
    args = parser.parse_args()
    for study in args.studies:
        print(study, flush=True)
        df, beams = evaluate_study(study)
        output_dir = os.path.dirname(results_path(study, 'model_evaluation', 'task_units.csv'))
        os.makedirs(output_dir, exist_ok=True)
        if beams is not None:   # per participant: mean over beams per seed, then over seeds
            per_participant = (beams.groupby(['model', 'seed', 'participant', 'outcome', 'bin'], observed=True)['likelihood'].mean()
                               .groupby(['model', 'participant', 'outcome', 'bin'], observed=True).mean().reset_index())
            per_participant.to_csv(os.path.join(output_dir, 'beam_decisions.csv'), index=False)
            plot_beam_decisions(per_participant, os.path.join(output_dir, 'beam_decisions'))
            if args.clean:
                plot_beam_decisions(per_participant, os.path.join(output_dir, 'beam_decisions_clean'), clean=True)
        df.to_csv(os.path.join(output_dir, 'task_units.csv'), index=False)
        print(df.groupby('model')['value'].agg(['mean', 'std']).round(4).to_string(), flush=True)
        plot(df, study, os.path.join(output_dir, 'task_units'))
        if args.clean:
            plot(df, study, os.path.join(output_dir, 'task_units_clean'), clean=True)


if __name__ == '__main__':
    main()
