"""
weber2024, per held-out beam: the models' probability of the participant's decision. A beam without a move: Π P(stay)
over its steps; a beam with a move: 1 − Π P(stay) over the steps up to its first move. Averaged per participant, model
and |shield − laser| bin at the beam's onset (same models, seeds and test blocks as run_model_evaluation.py).

Output: studies/weber2024/results/model_evaluation/beam_decisions.csv and figure (annotated and clean; rows stay / move
beams, columns bins).

Usage:
    python weinhardt2026/studies/weber2024/beam_decisions_weber2024.py
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from spice import SpiceDataset
from spice.utils.plotting import save_figure
from weinhardt2026.analysis.evaluation.run_model_evaluation import MODEL_ORDER
from weinhardt2026.studies.weber2024.data_weber2024 import AI, STAY
from weinhardt2026.utils.circular_response import wrap_degrees
from weinhardt2026.utils.figures import MODEL_COLORS
from weinhardt2026.utils.models import final_fits
from weinhardt2026.utils.scoring import valid_trials
from weinhardt2026.utils.studies import load_study, results_path

# |shield − laser| at the beam's onset (degrees): caught (< 10), near misses, large misses
DISTANCE_BINS = [0., 10., 20., 40., 80., 180.01]
DISTANCE_LABELS = ['0–10° (caught)', '10–20°', '20–40°', '40–80°', '80–180°']


def beam_decisions(outputs: torch.Tensor, dataset: SpiceDataset) -> pd.DataFrame:
    """The model's probability of the participant's decision for every held-out beam: to stay for the whole beam, or to
    move.

    Args:
        outputs (torch.Tensor, float, (B, T, W, 3)): Logits of the moves [-1, stay, +1].
        dataset (SpiceDataset, xs: (B, T, W, F)): Held-out data.

    Returns:
        df (pd.DataFrame, one row per beam): 'participant', 'likelihood', 'outcome' ('stay' or 'move'), 'distance'
            (|shield − laser| at the onset, degrees) and its 'bin'.
    """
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


def plot(per_participant: pd.DataFrame, output_path: str, clean: bool = False):
    """Violins per model of the participants' mean probability of their decision and save the figure: rows stay / move
    beams, columns |shield − laser| bins at the onset.

    Args:
        per_participant (pd.DataFrame, one row per model, participant, outcome and bin): Mean 'likelihood'.
        output_path (str): Figure without extension.
        clean (bool): Without titles, labels and values.
    """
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
    save_figure(fig, output_path)


if __name__ == '__main__':
    dataset_train, dataset_test = load_study('weber2024')
    beams = pd.concat([beam_decisions(fit.predict(dataset_test), dataset_test).assign(model=fit.name, seed=fit.seed)
                       for fit in final_fits('weber2024', dataset_train)], ignore_index=True)
    # per participant: mean over beams per seed, then over seeds
    cell = ['participant', 'outcome', 'bin']
    per_participant = (beams.groupby(['model', 'seed'] + cell, observed=True)['likelihood'].mean()
                       .groupby(['model'] + cell, observed=True).mean().reset_index())
    output_dir = results_path('weber2024', 'model_evaluation')
    os.makedirs(output_dir, exist_ok=True)
    per_participant.to_csv(os.path.join(output_dir, 'beam_decisions.csv'), index=False)
    plot(per_participant, os.path.join(output_dir, 'beam_decisions'))
    plot(per_participant, os.path.join(output_dir, 'beam_decisions_clean'), clean=True)
