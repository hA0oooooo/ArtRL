"""Package a GPU check or a Figure 7d run and print its submission command."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from urllib.parse import urlsplit

from check import paper_inputs, ROOT, settings
from resources import select
from inputs import manifest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="new, disposable directory outside the checkout")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--dppo", action="store_true", help="one 9B DPPO kernel check on a CUDA worker")
mode.add_argument("--draft", action="store_true", help="single MI308X 27B text-only rewrite control")
mode.add_argument("--author", action="store_true", help="27B local Responses and tools preflight")
parser.add_argument("--gpu", choices=("4090", "mi308x"), default="4090")
parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), help="number of devices for --author")
parser.add_argument("--signed-inputs", action="store_true", help="include two-hour read-only model links in the private probe package")
parser.add_argument("--run", action="store_true", help="generate a foreground training entry for --recipe")
parser.add_argument("--queue", help="optional queue from the monitor allowlist")
mode.add_argument("--recipe", action="store_true", help="build Linux 9B preflight instead of the one-GPU probe")
args = parser.parse_args()
out = args.out.resolve()
if out.is_relative_to(ROOT):
    parser.error("choose a location outside the checkout")
cfg = settings()
if args.run and not args.recipe:
    parser.error("--run requires --recipe")
if args.recipe and args.signed_inputs:
    parser.error("the full recipe requires node-provided storage")
if (args.recipe or args.dppo) and args.gpu != "4090":
    parser.error("the paper CUDA training stack cannot run on ROCm")
if args.draft and args.gpu != "mi308x":
    parser.error("--draft needs one MI308X")
if args.tp and (not args.author or (args.gpu == "4090" and args.tp < 2)):
    parser.error("--tp requires --author and at least two 4090 cards or one MI308X")
train, _ = paper_inputs((ROOT / cfg["ART_DATA"]).resolve())
image = cfg.get("ART_ROCM_IMAGE" if args.gpu == "mi308x" else "ART_TRAIN_IMAGE")
if not args.recipe and not args.author and args.gpu == "4090":
    image = cfg.get("ART_PROBE_IMAGE") or image
profile = cfg.get("ART_NODE_ENV")
work = out / "worker"
out.mkdir(mode=0o700)
work.mkdir()
if args.recipe:
    # The worker sees neither Git metadata nor local .env or virtual environments.
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "art_rl", "backbone/torchtitan",
        "evolve", "harness", "tmax", "LICENSE", "pyproject.toml"], cwd=ROOT, text=True)
    paths = {Path(x) for x in tracked.split("\0") if x and "tests" not in Path(x).parts}
    paths.update(Path("nebula") / name for name in ("node.sh", "plan.sh", "rock_host.py",
                 "rock_check.py", "check.py", "storage.py", "inband.py"))
    paths.update(map(Path, (".env.example", "harness/sandbox/rock.py")))
    fingerprint = hashlib.sha256()
    for rel in sorted(paths):
        src = ROOT / rel
        if src.is_symlink() or rel.name == ".env" or rel.suffix in (".pem", ".key"):
            raise ValueError(f"unsafe worker input: {rel}")
        (work / rel.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy(src, work / rel)
        fingerprint.update(str(rel).encode() + b"\0" + hashlib.sha256(src.read_bytes()).digest())
    (work / "source.sha256").write_text(fingerprint.hexdigest() + "\n")
    node = ["bash", "nebula/node.sh", profile or ""]
    entry = shlex.join(node + ["--run"] if args.run else ["timeout", "1800"] + node)
    name, gpus, cpus, memory = ("artrl-9b-dppo" if args.run else "artrl-9b-preflight"), "8", "32", "262144"
else:
    for script in ("inputs", "probe_worker", "author_probe" if args.author or args.draft else "gpu_probe"):
        shutil.copyfile(ROOT / f"nebula/{script}.py", work / f"{script}.py")
    if args.author or args.draft:
        count = 1 if args.draft else args.tp or (4 if args.gpu == "mi308x" else 2)
        with train.open() as f:
            seed = next(row["metadata"] for row in map(json.loads, f)
                        if row["metadata"]["instance_id"] == "mathematics_20260604_193356_003")
        (work / "sample.json").write_text(json.dumps({
            "id": seed["instance_id"], "prompt": seed["problem_statement"]
        }))
        name, gpus, cpus, memory = "artrl-27b-tools", str(count), str(14 * count), str(96000 * count)
        key, mode, limit = "ART_AUTHOR_MODEL_KEY", "author", "2800"
        if args.draft:
            name, mode, limit = "artrl-27b-draft", "draft", "1300"
        if args.draft or (args.gpu == "mi308x" and cfg.get("ART_ROCM_BUILD") == "1"):
            if not args.draft:
                shutil.copyfile(ROOT / "nebula/rocm_build.py", work / "rocm_build.py")
            if mirror := cfg.get("ART_ROCM_MIRROR"):
                url = urlsplit(mirror)
                if url.username or url.password or url.query or url.fragment:
                    parser.error("use a mirror URL without credentials")
                (work / "mirror.txt").write_text(mirror)
        if args.author and cfg.get("ART_CODEX_BIN"):
            binary = Path(cfg["ART_CODEX_BIN"])
            (work / "bin").mkdir()
            shutil.copy(binary, work / "bin/codex")
            for companion in ("bin/codex-code-mode-host", "codex-resources/bwrap", "codex-path/rg"):
                tool = binary.parent.parent / companion
                if tool.is_file():
                    (work / companion).parent.mkdir(exist_ok=True)
                    shutil.copy(tool, work / companion)
    else:
        with train.open() as f:
            seed = json.loads(next(f))["metadata"]
        (work / "sample.json").write_text(json.dumps({
            "id": seed["instance_id"], "prompt": seed["problem_statement"]
        }))
        name, gpus, cpus, memory = "artrl-9b-step", "1", "8", "64000"
        key, mode, limit = "ART_MODEL_KEY", "gpu", "950"
        if args.dppo:
            name = "artrl-9b-dppo"
            for filename in ("dppo_check.sh", "install_recipe.sh"):
                shutil.copyfile(ROOT / "nebula" / filename, work / filename)
            subprocess.run(["uv", "pip", "install", "--target", str(out / "tools"),
                            "--python-version", "3.12", "--python-platform", "x86_64-manylinux_2_28",
                            "--only-binary=:all:", "--no-deps", "uv==0.11.29"], check=True)
            shutil.copyfile(out / "tools/bin/uv", work / "uv")
            (work / "recipe").mkdir()
            for filename in ("uv.lock", "pyproject.toml"):
                shutil.copyfile(ROOT / "tmax/runbook" / filename, work / "recipe" / filename)
            for src in (ROOT / "backbone/torchtitan").rglob("*.py"):
                if "tests" not in src.parts:
                    dest = work / src.relative_to(ROOT)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
        elif cfg.get("ART_PROBE_PY310") == "1":
            subprocess.run(["uv", "pip", "install", "--target", str(work / "deps"),
                            "--python-version", "3.10", "--python-platform", "x86_64-manylinux_2_28",
                            "--only-binary=:all:", "transformers==5.14.1", "numpy<2",
                            "tokenizers==0.23.0rc0", "--prerelease", "allow"], check=True)
    python = "python3"
    if mode == "gpu" and args.gpu == "4090" and cfg.get("ART_PROBE_PYTHON"):
        python = cfg["ART_PROBE_PYTHON"]
    entry = shlex.join(["timeout", limit, python, "-Bu", "probe_worker.py", mode, args.gpu, gpus])
if args.dppo:
    entry = "timeout 2600 bash dppo_check.sh"
(work / "cluster.json").write_text(json.dumps({"worker": {
    "gpu": int(gpus)*100, "cpu": int(cpus)*100, "memory": int(memory)}}))
(work / "start.sh").write_text(
    '#!/bin/bash\nset -eu\ncd /checkpoint/binary/train_package\n'
    'export PATH="$PWD/bin:$PWD:$PWD/codex-path:$PATH" PYTHONPATH="$PWD/deps:${PYTHONPATH:-}"\n'
    'for f in bin/codex bin/codex-code-mode-host codex-resources/bwrap codex-path/rg; do if test -f "$f"; then chmod +x "$f"; fi; done\nexec ' + entry + '\n')
if not image or (args.recipe and not profile) or (not args.recipe and not args.signed_inputs):
    print("Packaged", name, "without submission. Set image and node profile or --signed-inputs.")
    raise SystemExit(0)
if args.gpu == "4090" and cfg.get("ART_CUDA_GPUS_PER_HOST"):
    if int(gpus) > int(cfg["ART_CUDA_GPUS_PER_HOST"]):
        parser.error(f"{name} requires {gpus} GPUs on one host, exceeding ART_CUDA_GPUS_PER_HOST")
project, queue = select(cfg, args.gpu, int(gpus), queue=args.queue)
if args.signed_inputs:
    manifest(f"oss://{cfg['ART_OSS_BUCKET']}/{cfg[key]}", work / "model.read.json")
cmd = [
    "nebula-cli", "-j", project, "run", "mdl", f"--queue={queue}", "--worker_count=1",
    f"--worker_gpu={gpus}", f"--worker_cpu={cpus}", f"--worker_memory={memory}",
    "--algo_name=" + ("pytorch2100" if args.gpu == "mi308x" else "pytorch280"),
    f"--docker_image={image}", f"--custom_docker_image={image}", "--entry=bash start.sh",
    f"--job_name={name}", "--file.cluster_file=cluster.json", "--is_need_scheduler=true",
    "--ai_scheduler_version=release", "--max_failover_times=0",
]
print("(cd " + shlex.quote(str(work)) + " && " + shlex.join(cmd) + ")")
