# EEG classification experiments
A custom model for EEG signal classification.


## Setup

The environment was tested using Windows x64, Python 3.12.3, and PyTorch 2.6.0 with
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
