# EEG Transformer – Thesis Project

Transformer-based neural network for EEG motor imagery classification.

Install uv, then sync the locked Windows x64 environment (Python 3.12.3
and PyTorch 2.6.0 with CUDA 12.4) and launch the dashboard.

```powershell
uv sync --locked
uv run --locked streamlit run src/ui/dashboard.py --server.address 127.0.0.1
```
