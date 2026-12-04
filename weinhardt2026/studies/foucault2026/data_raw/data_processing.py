"""Convert the raw foucault2026 data (Foucault, Weber & Hunt, eLife 2026) into one CSV per environment.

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
    python weinhardt2026/studies/foucault2026/data_raw/data_processing.py --repo path/to/infer-pred-main
"""

import argparse
import contextlib
import json
import os
import sys

import pandas as pd


STUDY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# environment name in this study -> folder of the raw data (= dataset id in the authors' configs)
ENVIRONMENTS = {
    'changepoint': 'change-point-env',
    'randomwalk': 'random-walk-env',
}
LEARNERS = ('change_point', 'random_walk')
FIT_SPEC = 'config/model_fitting/main_comparison_fits.yaml'   # defines the fit targets '<learner>_on_<dataset>'


@contextlib.contextmanager
def authors_code(repo: str):
    """Import the authors' analysis code; it resolves its config paths relative to the repository root."""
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
    """The authors' change-point and random-walk learners for one environment, {learner: model}."""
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
    """All block files of one environment, in the order of subjects.csv, as (participant, block dict)."""
    subjects = pd.read_csv(os.path.join(env_dir, 'subjects.csv'))
    blocks = []
    for sub_id, data_file in zip(subjects['sub_id'], subjects['data_file']):
        sub_dir = os.path.join(env_dir, f'sub-{sub_id}')
        main = json.load(open(os.path.join(sub_dir, os.path.basename(data_file))))
        for block_file in main['blockDataFiles']:
            blocks.append((str(sub_id), json.load(open(os.path.join(sub_dir, block_file)))))
    return blocks


def block_rows(participant: str, block: dict, learners: dict, repo: str) -> pd.DataFrame:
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
    for environment, dataset_id in ENVIRONMENTS.items():
        learners = load_learners(repo, dataset_id)
        blocks = load_blocks(os.path.join(STUDY_DIR, 'data_raw', dataset_id))
        df = pd.concat([block_rows(participant, block, learners, repo) for participant, block in blocks], ignore_index=True)
        path = os.path.join(STUDY_DIR, 'data', f'foucault2026_{environment}.csv')
        df.to_csv(path, index=False)
        print(f'{environment}: {df["participant"].nunique()} participants, {len(df)} trials -> {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', required=True, help="the authors' repository (unpacked infer-pred-main.zip)")
    main(parser.parse_args().repo)
