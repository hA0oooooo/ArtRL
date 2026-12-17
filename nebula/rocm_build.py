"""Build vLLM on a gfx942 ROCm image, retaining the image's Torch and Triton."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit
import urllib.request

SOURCE = "packages/d5/df/5471312c76e335eaa2b8333e87ea39f0d37bfe24f10a582620e34ff12e33/vllm-0.32.0.tar.gz"
SMI = ("https://wheels.vllm.ai/rocm/4ba787ec9959e566d3b587a796dff07673324da5/rocm100-wheels/"
       "amdsmi-27.0.0%2B6b0e43f3-py3-none-any.whl")


def fetch(url, path, digest):
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {path.name}")
    path.write_bytes(data)


def prepare_environment(root):
    index_file = Path(__file__).with_name("mirror.txt")
    mirror = index_file.read_text().strip().rstrip("/") if index_file.exists() else ""
    base = mirror or "https://files.pythonhosted.org"
    archive = root / "vllm.tar.gz"
    fetch(f"{base}/{SOURCE}", archive, "d2c957d5eee3d0985012151315ddc62cbe0cd368fc96a5fc3510438d9dddf2ad")
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    source = root / "vllm-0.32.0"
    smi = root / "amdsmi-27.0.0+6b0e43f3-py3-none-any.whl"
    fetch(SMI, smi, "63b472c651a74d5e31af5c675b9cf46331c6f133df4715dd6ca5212c190c5bc9")
    deps = root / "deps"
    pip = [sys.executable, "-m", "pip", "install", "--no-deps", "--disable-pip-version-check",
           "--target", str(deps), "-r", str(source / "requirements/common.txt")]
    if mirror:
        pip.extend(["--index-url", mirror + "/simple/"])
        if urlsplit(mirror).scheme == "http":
            pip.extend(["--trusted-host", urlsplit(mirror).hostname])
    subprocess.run(pip + [str(smi), "transformers==5.19.0", "tokenizers==0.23.3", "huggingface-hub==2.7.0",
                          "pydantic==2.14.4", "pydantic-core==2.50.5", "setuptools-rust==1.12.1",
                          "setuptools-scm>=8", "pybind11", "annotated-types>=0.6.0", "typing-inspection>=0.4.4",
                          "annotated-doc>=0.0.2", "click>=8.4.2,<9", "httpx2>=2.10,<3", "mcp-types==2.3.0",
                          "sse-starlette>=3", "python-multipart>=0.0.9", "semantic_version>=2.8.2,<3",
                          "httpcore2==2.10.0", "truststore>=0.10", "idna>=3.18", "apache-tvm-ffi==0.1.11"],
                   check=True, timeout=300)
    env = dict(os.environ, PYTHONPATH=str(deps), PYTORCH_ROCM_ARCH="gfx942",
               VLLM_TARGET_DEVICE="rocm", SETUPTOOLS_SCM_PRETEND_VERSION="0.32.0", MAX_JOBS="8")
    subprocess.run([sys.executable, "-c", "import pydantic, pydantic_core, transformers"], env=env, check=True)
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                   cwd=source, env=env, check=True, timeout=1200)
    env["PYTHONPATH"] = os.pathsep.join([str(source), str(deps)])
    return source, env
