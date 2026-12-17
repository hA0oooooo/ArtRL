#!/bin/bash
# Check the upstream DPPO loss on real 9B weights using a fixed two-action control.
set -euo pipefail
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export UV_HTTP_TIMEOUT=180
export UV_CACHE_DIR=/tmp/artrl-uv
export PATH="$PWD:$PATH" UV_PROJECT_ENVIRONMENT="$PWD/recipe/.venv"
chmod +x ./uv
timeout 1500 bash install_recipe.sh "$PWD/recipe"
export PATH="$PWD/recipe/.venv/bin:$PATH" PYTHONPATH="$PWD:$PWD/backbone/torchtitan/core" ART_DPPO_CHECK=1
python -Bu - <<'PY'
import torch
print("LOCK_TORCH", torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
from backbone.torchtitan.rl.losses.dppo import DPPOLoss
print("DPPO_IMPORT_OK")
PY
timeout 950 python -Bu probe_worker.py gpu 4090 1
python -Bu -c 'import torchstore, vllm, monarch; print("LOCK_IMPORT_OK", vllm.__version__)'
