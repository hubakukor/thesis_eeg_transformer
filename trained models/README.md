Saved-model evaluation
======================

The UI and src.training.evaluate_saved support only the proposed Transformer:
15 checkpoints covering five datasets and seeds 42/43/44. Baseline checkpoints
remain archived here, but are not offered by this evaluation feature.

Each checkpoint has a metadata folder with configuration, reference architecture,
channel/class order, exact test trial IDs, saved training normalization, and
reference predictions. manifest.json records paths and checksums. Historical
experiment folders are not required. No EEG signals are included.

Install the normal project environment using pyproject.toml and uv.lock and launch
the Streamlit UI. Evaluation uses the same interpreter as the UI; it does not
require Braindecode imports or a separate CTNet environment. The main project
may retain Braindecode for its other functionality. Private SQLite databases
must be supplied in datasets/<dataset>_trials.sqlite with original IDs and
preprocessing. Rebuilding with different trial numbering is not equivalent.

Select Evaluate saved model, choose a proposed Transformer checkpoint, and run
inference. No training occurs. New results go into unique directories under
experiment_runs_sampling_rate_v2/saved_model_evaluations. Checkpoint bundles and
original results remain unchanged. Prediction mismatches are flagged in the UI.

The archived requirements-ctnet-overlay.txt is for historical baseline tooling
only, and is not required for this UI feature.
