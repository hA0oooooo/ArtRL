#!/bin/bash
# Both upstream NCCL wheels write nvidia/nccl/lib/libnccl.so.2. Install the
# CUDA 13 wheel last, using the exact URL and checksum from the paper lock.
set -euo pipefail
recipe=${1:?recipe directory}
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-"$recipe/.venv"}
uv sync --project "$recipe" --no-install-project --frozen --python 3.12
python="$UV_PROJECT_ENVIRONMENT/bin/python"
wheel=$("$python" - "$recipe/uv.lock" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as lock:
    packages = tomllib.load(lock)["package"]
wheel, = next(p["wheels"] for p in packages if p["name"] == "nvidia-nccl-cu13")
print(wheel["url"] + "#" + wheel["hash"].replace(":", "="))
PY
)
uv pip install --python "$python" --reinstall --no-deps "$wheel"
