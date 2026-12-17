#!/usr/bin/env bash
# Linux preflight by default. Training requires a long-lived ROCK socket.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a
. "${1:?provide the node-local environment file}"
set +a
: "${ART_ARCHIVE:?mounted paper-inputs.tar.gz}"
: "${TRL_VENV:?prebuilt training venv}" "${ART_SCRATCH:?private node-local scratch}"
export PATH="$TRL_VENV/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export ART_DATA_DIR="$ART_SCRATCH/inputs"
export ART_DATA="$ART_DATA_DIR"
export ART_MODEL_DIR="${ART_MODEL_DIR:-${ART_MOUNT:-/data/oss_bucket_0}/${ART_MODEL_KEY:?Qwen model key}}"
python - <<'PY'
import os, sys, torch, vllm, torchstore, monarch, tomllib
from importlib.metadata import version
from pathlib import Path
assert sys.version_info[:2] == (3, 12)
pins = tomllib.loads(Path("tmax/runbook/uv.lock").read_text())["package"]
for p in pins:
    if p["name"] in ("torch", "vllm", "transformers", "torchmonarch", "flash-linear-attention"):
        if version(p["name"]) != p["version"]:
            raise RuntimeError(f"paper lock mismatch: {p['name']}")
assert "4090" in torch.cuda.get_device_name(0) and torch.cuda.get_device_properties(0).total_memory > 44 * 2**30
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and not torch.version.hip
assert len(os.environ.get("RL_GPUS","0,1,2,3,4,5,6,7").split(",")) <= torch.cuda.device_count()
assert (Path(os.environ["ART_MODEL_DIR"]) / "model.safetensors.index.json").is_file()
print("CUDA", torch.version.cuda, "PyTorch", torch.__version__, "vLLM", vllm.__version__)
PY
python nebula/storage.py restore "$ART_ARCHIVE" "$ART_DATA_DIR"
python nebula/check.py
if [[ "${2:-}" == --run ]]; then
    : "${TT_ROCK_DOCKER_HOST:?long-lived private ROCK socket required}"
    exec bash nebula/plan.sh "${ART_EVOLVE_ARM:-qwen27b}" --run
fi
: "${ART_RSI_HOME:?Harbor-RSI checkout}"
# Keep the forwarded socket alive across all three previews. No credentials in the task containers.
python nebula/rock_host.py --rsi "$ART_RSI_HOME" -- bash -ec '
    bash nebula/plan.sh fixed --prepare
    bash nebula/plan.sh "${ART_EVOLVE_ARM:-qwen27b}" --prepare
    bash nebula/plan.sh eval
    SWE_BOOT_RETRIES=1 python nebula/rock_check.py
'
