# Environment Specification

## Policy

1. Local development and Colab GPU execution use **separate, documented
   environments**.
2. Local CPU validation never runs CLIP fine-tuning.
3. Exact dependency versions are pinned and recorded before any official run.
4. The Colab lock file is regenerated from the actual probed runtime
   (Stage 3); Colab's preinstalled PyTorch/CUDA stack is used, not replaced,
   to avoid CUDA incompatibilities.

## Local CPU environment

* Python 3.12 (system installation used; no new system installs required)
* Isolated venv outside the repository: `%USERPROFILE%\.wb_adapt\venv`
* Dependencies: see `local-cpu-requirements.txt` (pinned)

Setup:

```bash
python -m venv "%USERPROFILE%\.wb_adapt\venv"
%USERPROFILE%\.wb_adapt\venv\Scripts\python -m pip install -r environment/local-cpu-requirements.txt
%USERPROFILE%\.wb_adapt\venv\Scripts\python -m pip install -e ..
```

## Colab GPU environment

* Target: Google Colab free tier, NVIDIA T4-class GPU (16 GB).
* Baseline packages: see `colab-requirements.txt` (template; versions marked
  `# probe` are recorded from the actual runtime by the Stage 3 probe).
* PyTorch, CUDA, and the GPU driver come from the Colab runtime image.
* Every run manifest records the actual GPU model, CUDA version, Python
  version, and package versions measured at execution time.

## Version recording

The environment probe writes `colab-runtime.json` to Drive with the exact
versions used. Official runs refuse to start when the recorded environment
differs from the frozen environment without a documented protocol note.
