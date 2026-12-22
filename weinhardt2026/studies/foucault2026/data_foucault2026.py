"""foucault2026 (Foucault, Weber & Hunt, eLife 2026): from the raw files to the data the models see, one CSV per environment.

Raw data: ``data_raw/change-point-env/`` (Experiment 1) and ``data_raw/random-walk-env/`` (Experiment 2),
copied unchanged from the ``data/`` folder of the authors' repository ``infer-pred`` (CC BY 4.0, see
``data_raw/LICENSE`` and ``data_raw/README.md``). 30 participants per environment (different people), 15 blocks
of 100 trials each. On every trial the participant sets the paddle (``betloc``, ``betwid``), then a beam lands
(``obs``).

The benchmark's learners are deterministic given the beam sequence (the paper fits only the response model), so
their ideal responses are computed here once, with the authors' own code: for every trial the location and
width that maximize the expected reward after observing the trial's beam, under the change-point and the
random-walk learner with their normative settings (``config/model/main/*.yaml``). These columns are used only by
the benchmark (``benchmarking_foucault2026.py``), never as SPICE inputs.

Output columns (one row per trial):
    participant, experiment (0), block (1-15), trial (0-99)
    betloc, betwid           paddle location (degrees, [0, 360)) and width (60 or 120), set before the beam
    obs                      beam location (degrees)
    hmean, hsd               generative mean and s.d. of the beam (hidden from participants; diagnostics only)
    ideal_loc_<learner>, ideal_wid_<learner>   the learner's ideal paddle after this trial's beam,
                             <learner> in {change_point, random_walk}

Usage (from the SPICE root; needs the authors' code, i.e. the unpacked infer-pred-main.zip, and its
dependencies numpy, scipy, pandas, PyYAML, lazy-loader):
    python weinhardt2026/studies/foucault2026/data_foucault2026.py --repo path/to/infer-pred-main
"""

import argparse
import contextlib
import json
import math
import os
import sys

import pandas as pd
import torch

from spice import SpiceDataset


STUDY_DIR = os.path.dirname(os.path.abspath(__file__))

# environment name in this study -> folder of the raw data (= dataset id in the authors' configs)
ENVIRONMENTS = {
    'changepoint': 'change-point-env',
    'randomwalk': 'random-walk-env',
}
LEARNERS = ('change_point', 'random_walk')
FIT_SPEC = 'config/model_fitting/main_comparison_fits.yaml'   # defines the fit targets '<learner>_on_<dataset>'

# Paddle and beam positions enter as (sin, cos) of the angle
N_ACTIONS = 2               # paddle: sin, cos
N_REWARDS = 2               # beam: sin, cos

ADDITIONAL_INPUTS = (
    'wide',                         # the paddle is wide (120 degrees) on trial t: 1, else (60 degrees) 0
    'wide_next',                    # ... on trial t+1 (packed into ys by prepare_dataset; not scored)
    'ideal_wide_change_point',      # the change-point learner's ideal width after this beam is wide: benchmark only
    'ideal_wide_random_walk',       # the random-walk learner's ideal width after this beam is wide: benchmark only
    'hmean',                        # generative mean (hidden from participants): diagnostics only
    'hsd',                          # generative s.d. (hidden from participants): diagnostics only
    'ideal_loc_change_point',       # the change-point learner's ideal paddle after this beam: benchmark only
    'ideal_loc_random_walk',        # the random-walk learner's ideal paddle after this beam: benchmark only
)
AI_START = N_ACTIONS + N_REWARDS    # column of the first additional input in xs
AI = {name: AI_START + index for index, name in enumerate(ADDITIONAL_INPUTS)}

NARROW, WIDE = 60., 120.    # paddle widths (degrees)


# -------------------------------------------------------------------------------------------
# RAW FILES -> CSV
# -------------------------------------------------------------------------------------------

@contextlib.contextmanager
def authors_code(repo: str):
    """Context manager to import the authors' analysis code, which resolves its config paths relative to the repository
    root. The working directory and the import path are restored at the end, also after an error.

    Args:
        repo (str): The authors' repository.

    Yields:
        context (Iterator[None]): Context in which their modules can be imported.
    """
    repo = os.path.abspath(repo)
    cwd, path = os.getcwd(), list(sys.path)
    os.chdir(repo)
    sys.path[:0] = [os.path.join(repo, 'analysis'), os.path.join(repo, 'modeling_framework')]
    try:
        yield
    finally:
        os.chdir(cwd)
        sys.path[:] = path


def load_learners(repo: str, dataset_id: str) -> dict:
    """Load the authors' learners for one environment.

    Args:
        repo (str): The authors' repository.
        dataset_id (str): Environment, as in their configs ('change-point-env' or 'random-walk-env').

    Returns:
        learners (dict, {learner: model}): The change-point and the random-walk learner.
    """
    with authors_code(repo):
        import infer_pred_model
        import model_fitting_specs
        spec = model_fitting_specs.load_model_fitting_spec(FIT_SPEC)
        targets = {target.id: target for target in spec.fit_targets}
        dataset_name = dataset_id.replace('-env', '').replace('-', '_')   # change-point-env -> change_point
        return {
            learner: infer_pred_model.get_model(model_fitting_specs.build_joint_config(targets[f'{learner}_on_{dataset_name}']))
            for learner in LEARNERS
        }


def load_blocks(env_dir: str) -> list:
    """Read all block files of one environment.

    Args:
        env_dir (str): Folder of the environment in data_raw/.

    Returns:
        blocks (list, one entry per block): (participant, content of the block file), in the order of subjects.csv.
    """
    subjects = pd.read_csv(os.path.join(env_dir, 'subjects.csv'))
    blocks = []
    for sub_id, data_file in zip(subjects['sub_id'], subjects['data_file']):
        sub_dir = os.path.join(env_dir, f'sub-{sub_id}')
        main = json.load(open(os.path.join(sub_dir, os.path.basename(data_file))))
        for block_file in main['blockDataFiles']:
            blocks.append((str(sub_id), json.load(open(os.path.join(sub_dir, block_file)))))
    return blocks


def block_rows(participant: str, block: dict, learners: dict, repo: str) -> pd.DataFrame:
    """Build the table of one block with the ideal responses of the learners.

    Args:
        participant (str): Participant.
        block (dict): Content of the block file.
        learners (dict, {learner: model}): Learners of ``load_learners``.
        repo (str): The authors' repository.

    Returns:
        df (pd.DataFrame, (n_trials, 9 + 2 per learner)): Columns of the CSV.

    Raises:
        AssertionError: If the block does not have the number of trials it states.
    """
    n_trials = block['nTrials']
    df = pd.DataFrame({
        'participant': participant,
        'experiment': 0,
        'block': block['blockIdx'] + 1,
        'trial': block['trialIdx'],
        'betloc': [location % 360. for location in block['betloc']],
        'betwid': [round(width) for width in block['betwid']],
        'obs': [location % 360. for location in block['obs']],
        'hmean': block['hmean'],
        'hsd': block['hsd'],
    })
    assert len(df) == n_trials, f'{participant}, block {block["blockIdx"]}: {len(df)} rows, {n_trials} trials'
    with authors_code(repo):
        for learner, model in learners.items():
            ideal = model.compute_ideal_bet_given_obs(df['obs'].to_numpy())   # (n_trials, 2): location, width
            df[f'ideal_loc_{learner}'] = ideal[:, 0] % 360.
            df[f'ideal_wid_{learner}'] = ideal[:, 1]
    return df


def main(repo: str):
    """Write one CSV per environment from the raw files.

    Args:
        repo (str): The authors' repository.
    """
    for environment, dataset_id in ENVIRONMENTS.items():
        learners = load_learners(repo, dataset_id)
        blocks = load_blocks(os.path.join(STUDY_DIR, 'data_raw', dataset_id))
        df = pd.concat([block_rows(participant, block, learners, repo) for participant, block in blocks], ignore_index=True)
        path = os.path.join(STUDY_DIR, 'data', f'foucault2026_{environment}.csv')
        df.to_csv(path, index=False)
        print(f'{environment}: {df["participant"].nunique()} participants, {len(df)} trials -> {path}')

# -------------------------------------------------------------------------------------------
# LOADING (weinhardt2026/utils/studies.load_dataset)
# -------------------------------------------------------------------------------------------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Express the paddle (action) and beam (outcome) positions as sine and cosine, and the widths as indicators of the
    wide paddle (current, next, the learners' ideal).

    Args:
        df (pd.DataFrame, one row per trial): Columns of the CSV; not changed.

    Returns:
        df (pd.DataFrame, one row per trial): The data with the new columns.
    """
    df = df.copy()
    df['wide'] = (df['betwid'] == WIDE).astype(float)
    df['wide_next'] = df.groupby(['participant', 'block'])['wide'].shift(-1)
    for learner in ('change_point', 'random_walk'):
        df[f'ideal_wide_{learner}'] = (df[f'ideal_wid_{learner}'] == WIDE).astype(float)
    for column, name in (('betloc', 'paddle'), ('obs', 'beam')):
        radians = df[column] * (math.pi / 180.)
        df[f'{name}_sin'] = radians.apply(math.sin)
        df[f'{name}_cos'] = radians.apply(math.cos)
    return df


def prepare_dataset(dataset: SpiceDataset) -> SpiceDataset:
    """Pack the current paddle (where it stays without a move) and the next width (not scored) into ys.

    Args:
        dataset (SpiceDataset, xs: (B, T, 1, F), ys: (B, T, 1, 2)): Data from ``csv_to_dataset``.

    Returns:
        dataset (SpiceDataset, ys: (B, T, 1, 5)): The data with ys = [sin(paddle_t+1), cos(paddle_t+1), sin(paddle_t),
            cos(paddle_t), wide_t+1].
    """
    ys = torch.cat([dataset.ys, dataset.xs[..., :N_ACTIONS], dataset.xs[..., AI['wide_next']:AI['wide_next'] + 1]],
                   dim=-1)
    return SpiceDataset(dataset.xs, ys, n_reward_features=N_REWARDS, continuous_action=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', required=True, help="the authors' repository (unpacked infer-pred-main.zip)")
    main(parser.parse_args().repo)
