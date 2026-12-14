Saved-model evaluation
======================

Each architecture has 15 checkpoints: five datasets times three seeds. Each .pt
file has a matching metadata directory containing config.json, reference.json,
test_and_normalization.npz, and reference_predictions.npz. manifest.json records
relative paths and SHA-256 checksums. No historical experiment directory is needed.
Bundles contain labels, predictions, test trial IDs and channel statistics, not EEG
signals. The SQLite databases remain private and must be supplied separately in
datasets/<dataset>_trials.sqlite, preserving the original trial IDs and preprocessing.
Rebuilding a database with different trial numbering will not reproduce these splits.

Launch the normal UI using the project's original environment and open
"Evaluate saved model". It uses .venv/Scripts/python.exe for the proposed model,
EEGConformer and ShallowFBCSPNet (Braindecode 0.8.1), and
.venv-ctnet/Scripts/python.exe for CTNet (Braindecode 1.2.0). Both environments
must be installed locally; environment directories are not committed.

To recreate the CTNet dependency-sharing environment in PowerShell, after setting
up the main .venv using the project's pyproject.toml:

    .\.venv\Scripts\python.exe -m venv .venv-ctnet
    .\.venv-ctnet\Scripts\python.exe -c "from pathlib import Path; Path('.venv-ctnet/Lib/site-packages/existing_dependencies.pth').write_text(str(Path('.venv/Lib/site-packages').resolve())+'\n')"
    .\.venv-ctnet\Scripts\python.exe -m pip install --ignore-installed --no-deps -r "trained models/requirements-ctnet-overlay.txt" --extra-index-url https://download.pytorch.org/whl/cu124
    .\.venv-ctnet\Scripts\python.exe -m pip check

The overlay requirements are the installed extra packages; they do not upgrade
the original environment. Keep the original .venv at its current project path.
CTNet uses the installed MIT-licensed Braindecode implementation with upstream
attribution; no third-party source is copied into this repository.

Evaluation performs no training. It loads saved test trials and applies saved
training-derived normalization, verifies channels and labels, and loads weights
strictly. New reports, predictions and normalization copies go to unique folders
under experiment_runs_sampling_rate_v2/saved_model_evaluations. Original results
and packaged artifacts are not overwritten. Reports flag prediction differences
from the original evaluation; device/numerical differences may affect inference.
