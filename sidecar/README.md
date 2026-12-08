# Local AI Sidecar

Lightweight Python FastAPI service for joint image+text embeddings (CLIP / SigLIP), Mode C vector clustering, and optional local VLM cluster naming (Ollama).

**No AI model weights are bundled in this repository.** Models are downloaded into the local cache directory **only** after explicit user consent in the UI.

## Setup (Recommended: `sidecar/.venv`)

The Go application automatically checks `sidecar/.venv` first before falling back to system `python` / `python3`.

### Windows (PowerShell)
```powershell
cd sidecar
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For NVIDIA CUDA on Windows, install the CUDA-enabled PyTorch wheel from https://pytorch.org/get-started/locally/ before or after `requirements.txt`.)*

### macOS (Apple Silicon) / Linux
```bash
cd sidecar
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(PyTorch on Apple Silicon automatically uses Metal `mps` acceleration when available.)*
