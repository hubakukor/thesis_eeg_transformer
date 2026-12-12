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

Start the UI from `demo.ipynb`

CUDA is used when available; otherwise training uses the CPU.

## Datasets

Place the SQLite databases in `datasets/` at the repository root.
