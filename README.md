# EEG classification experiments

A Streamlit interface for the time-series EEG Transformer and whole-trial spatial
Vision Transformer. Training, cancellation, logs, metrics, and local result history
work without downloading previous experiments or running historical sweeps.

## Setup

The locked environment targets Windows x64, Python 3.12.3, and PyTorch 2.6.0 with
CUDA 12.4. Run these installation commands from the repository root:

```powershell
winget install --id astral-sh.uv --exact
uv python install 3.12.3
uv sync --locked
```

Start the UI from `demo.ipynb`, or launch it directly from the repository root:

```powershell
uv run --locked streamlit run src/ui/dashboard.py --server.address 127.0.0.1
```

CUDA is used when available; otherwise training uses the CPU.

## Private datasets

Download the SQLite databases from the separately supplied university/private
Drive link and place them in `datasets/` at the repository root. Download only the
datasets you intend to use:

- `bci_trials.sqlite`
- `physionet_trials.sqlite`
- `par2024_inv_trials.sqlite`
- `par2024_two_cmd_b_global_trials.sqlite`
- `par2024_two_cmd_c_global_trials.sqlite`

Use the supplied databases unchanged, preserving their recording metadata and
preprocessing tables. Source FIF/GDF files are not needed to train from these caches.
The private download link is supplied separately and is not embedded in this repository.

## Running experiments

Select the dataset and model in the sidebar. Set the architecture, epochs, batch
size, learning rate, weight decay, dropout, and seed to the values of the experiment
you wish to reproduce. The embedding dimension must be divisible by the number of
attention heads. Time-series controls also include positional embeddings,
convolution type, and feed-forward dimension. Multiscale temporal kernels are
selected automatically from the input sampling rate; the fixed block uses 25 samples.
Whole Trial Spatial ViT supports the 63-channel PAR2024 datasets and has its own
learned spatial positions and feed-forward width of four times the embedding dimension.
Its pretraining option must be None. The UI also supports optional shared-class
pretraining for the time-series model.

The time-series defaults are the selected B Global recipe, not independently tuned
settings for every dataset. Choose the split protocol explicitly; recording-wise,
trial-wise, and subject-wise evaluations answer different questions. Check each
saved result for its actual protocol and partitions. The historical thesis sweeps
used additional validation/checkpoint protocols that are not implied by defaults.

New runs create their own history database and output folders beneath
`experiment_runs_sampling_rate_v2/`. They appear automatically in Live experiment
and Compare saved results. No historical results are required. The UI provides
cancellation, saved configurations, metrics, confusion matrices, and CSV/JSON export.
Databases, checkpoints, and generated results are excluded from Git.

Reusable Gaussian augmentation and streaming crop/splice operations are included
as library code. The current UI does not offer augmentation controls; historical
sweep/queue scripts and the thesis reproducibility notebook are not prerequisites
for using the UI.
