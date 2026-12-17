"""Run a short hardware check using an isolated local weight directory."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from urllib.parse import urlsplit

from inputs import download


def main():
    mode, family, tp = sys.argv[1:]
    root = Path(__file__).resolve().parent
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "model"
        if mode == "draft":
            deps = Path(tmp) / "deps"
            pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                   "--target", str(deps), "transformers==5.14.1", "--quiet"]
            if (root / "mirror.txt").exists():
                url = (root / "mirror.txt").read_text().strip().rstrip("/")
                pip.extend(["--index-url", url + "/simple/"])
                if urlsplit(url).scheme == "http":
                    pip.extend(["--trusted-host", urlsplit(url).hostname])
            subprocess.run(pip, check=True, timeout=240)
            env["PYTHONPATH"] = str(deps)
        download(root / "model.read.json", model)
        cwd = root
        if (root / "rocm_build.py").is_file():
            from rocm_build import prepare_environment
            cwd, runtime = prepare_environment(Path(tmp))
            for key in ("PYTHONPATH", "PYTORCH_ROCM_ARCH", "VLLM_TARGET_DEVICE"):
                env[key] = runtime[key]
            env.update(VLLM_ROCM_USE_AITER="0", VLLM_USE_RUST_FRONTEND="0")
        script = "gpu_probe.py" if mode == "gpu" else "author_probe.py"
        cmd = [sys.executable, "-Bu", str(root / script), str(model), family]
        if mode == "draft":
            cmd += ["--draft"]
        if mode == "author":
            cmd += ["--tp", tp]
        subprocess.run(cmd, cwd=cwd, env=env, check=True)


if __name__ == "__main__":
    main()
