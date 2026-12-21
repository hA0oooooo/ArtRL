"""Submit a bounded MI308X compatibility check or a reviewed 9B job."""
import argparse
import hashlib
import io
from contextlib import ExitStack
from datetime import timedelta
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from scripts import ROOT
from check import settings
from launch import Channel, configure_pip, oss, submit_package
from scripts.paper.baseline import LEASE_SECONDS, verify
from resources import select
from scripts.paper.prepare import selected, training_schedule
from scripts.paper.checkpoints import signed

HERE = Path(__file__).parent


def docker_client():
    """Cache the pinned Linux CLI on the Mac. Never ship the local Docker configuration."""
    cli = ROOT / ".venv/linux-docker-cli"
    if not cli.exists():
        url = ("https://download.docker.com/linux/debian/dists/bookworm/pool/stable/amd64/"
               "docker-ce-cli_27.5.1-1~debian.12~bookworm_amd64.deb")
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "docker.deb"
            with urlopen(url, timeout=120) as response:
                package.write_bytes(response.read())
            if hashlib.sha256(package.read_bytes()).hexdigest() != "4ddc7a54df16f80edb14e422ac875cff7ad505acca733564b8363d668bf691e0":
                raise ValueError("Docker package checksum mismatch")
            data = subprocess.check_output(["ar", "-p", package, "data.tar.xz"])
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as archive:
                cli.write_bytes(archive.extractfile("./usr/bin/docker").read())
            cli.chmod(0o700)
    return cli


def stage_trainer(work):
    paths = subprocess.check_output(
        ["git", "ls-files", "--", "backbone", "harness", "tmax", "evolve", "art_rl"],
        cwd=ROOT, text=True)
    for path in paths.splitlines():
        if Path(path).suffix not in (".py", ".sh", ".jinja", ".toml", ".txt"):
            continue
        target = work / path
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / path, target)


def stage_dependencies(work):
    lock = (ROOT / "tmax/runbook/requirements.lock.txt").read_text().splitlines()
    for module in ("renderers", "torchstore"):
        pin = next(row for row in lock if row.startswith(module + " @ git+"))
        repo, commit = pin.split("github.com/")[1].split(".git@")
        with tempfile.TemporaryDirectory() as temp:
            with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=100) as response:
                with tarfile.open(fileobj=response, mode="r|gz") as archive:
                    archive.extractall(temp, filter="data")
            shutil.copytree(Path(temp) / f"{module}-{commit}" / module, work / module)
    names = set("""opentelemetry-api absl-py aiofiles aiohttp-retry blinker clusterscope datasets Deprecated dill
        dirhash docstring_parser fastuuid fla-core flash-linear-attention Flask harbor itsdangerous lark
        litellm Markdown markdown-it-py multiprocess mypy_extensions nvidia-ml-py openai-harmony pandas
        pathspec prime-pydantic-config py-spy pyarrow pydantic-settings pyre-extensions safetensors
        scantree sentry-sdk shortuuid spmd_types tabulate tensorboard tensorboard-data-server tiktoken
        toml torchdata torchmonarch typeguard typing-inspect tyro wandb Werkzeug wrapt xxhash
        pygtrie portpicker tenacity python-dotenv PyJWT deprecation h2 hpack hyperframe StrEnum
        postgrest realtime storage3 supabase supabase-auth supabase-functions""".split())
    pins = [line for line in lock if line.split("==")[0] in names]
    if len(pins) != len(names):
        raise ValueError("dependency lock changed")
    (work / "pins.txt").write_text("\n".join(pins) + "\n")
    return """export PIP_CONFIG_FILE=$PWD/pip.conf
python3 -m pip install --no-cache-dir --only-binary=:all: --no-deps --target deps -r pins.txt
export PYTHONPATH="$PWD/deps:$PYTHONPATH"
"""


def refresh(path):
    job = json.loads(path.read_text())
    if job.get("outcome"):
        return job
    cli = ["nebula-cli", "-j", job["project"], "task"]
    meta = subprocess.check_output(cli + ["get", job["job"], "--output", "json"], timeout=45)
    state = job["state"] = json.loads(meta)["task"]["status"]
    if state in ("failed", "killed", "success"):
        job["outcome"] = state
        if state == "success":
            log = subprocess.check_output(cli + ["logs", job["job"], "--container_id", "worker-0", "--tail", "2048"],
                                          text=True, timeout=60)
            stage = path.stem.split("-")[0].rstrip("0123456789")
            marker = {"fixed": "ART_FIXED", "base": "ART_BASE", "author": "ART_AUTHOR", "setup": "ART_SETUP", "platform": "ART_PLATFORM", "transport": "ART_TRANSPORT", "rock": "ART_ROCK"}.get(stage, "ART_IMPORTS")
            match = re.search(r"^" + marker + r" (.+)$", log, re.MULTILINE)
            if not match:
                job.update(outcome="failed", error=f"missing {marker}")
            else:
                job["evidence"] = match[1] if stage == "platform" else json.loads(match[1])
    path.write_text(json.dumps(job, indent=2) + "\n")
    return job


def collect(out, receipt, channel, stage):
    result = channel.spec(f"{stage}.tar.gz")
    job = refresh(receipt)
    if not channel.client.is_object_exist(**result):
        if job.get("outcome") == "success":
            job.update(outcome="failed", error="no result artifact")
            receipt.write_text(json.dumps(job, indent=2) + "\n")
        raise RuntimeError(f"No returned artifact for {job['job']}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        archive = Path(tmp) / f"{stage}.tar.gz"
        channel.client.get_object_to_file(oss.GetObjectRequest(**result), str(archive))
        with tarfile.open(archive) as tar:
            for item in tar:
                if not item.isfile() or not item.name.startswith(stage + "/"):
                    raise ValueError("unexpected result file")
                tar.extract(item, path=tmp, filter="data")
        folder = Path(tmp) / stage
        if stage == "fixed":
            dest = out / stage / "runs" / job["name"]
        elif job["outcome"] == "success":
            if verify(folder, selected(out / "inputs/eval.jsonl", "eval")) != job["evidence"]:
                raise ValueError("worker and local reports differ")
            dest = out / "base"
        else:
            dest = receipt.with_suffix(".diagnostics")
        folder.rename(dest)
    channel.client.delete_object(oss.DeleteObjectRequest(**result))
    print("Returned", dest)


def training_files(work, cfg, out, name, previous):
    # Keep the native DCP (no conversion to HF). Two slots protect the last complete copy.
    channel = Channel(cfg, name)
    channel.prefix = f"{cfg['ART_OUTPUT_KEY']}/paper/{out.name}/fixed/{name}/"
    urls = {str(i): signed(channel, str(i), 192, write=True) for i in (0, 1)}
    if previous:
        source = Channel(cfg, previous["name"])
        source.prefix = f"{cfg['ART_OUTPUT_KEY']}/paper/{out.name}/fixed/{previous['name']}/"
        complete = []
        for slot in ("0", "1"):
            spec = source.spec(f"{slot}/manifest.json")
            if source.client.is_object_exist(**spec):
                info = json.loads(source.client.get_object(oss.GetObjectRequest(**spec)).body.read())
                complete.append((info["step"], slot, len(info["parts"])))
        if not complete:
            raise ValueError("selected run has no complete checkpoint")
        _, slot, count = max(complete)
        urls["resume"] = signed(source, slot, count, write=False)
    (work / "dcp.urls").write_text(json.dumps(urls))
    for file in ("fixed.py", "checkpoints.py"):
        shutil.copyfile(HERE / file, work / file)
    profile = work / "tmax/runbook/profiles/nebula.env"
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text("TRL_PROFILE=nebula\n")
    version = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    schedule = training_schedule(out)
    if previous and previous.get("schedule", {}) != schedule:
        raise ValueError("resume would change the training schedule")
    exports = "".join(f"export {key}={value}\n" for key, value in schedule.items())
    return exports + f"export ART_PACKAGE_VERSION={version}-local\nexec python3 -Bu fixed.py"


def submit(out, queue, stage, tp, resume=None):
    if stage == "fixed":
        verify(out / "base", selected(out / "inputs/eval.jsonl", "eval"))
    if stage == "base" and (out / "base").exists():
        raise FileExistsError(out / "base")
    attempt = 1
    checks = out / "checks"
    checks.mkdir(exist_ok=True)
    receipt = checks / f"{stage}-job.json"
    while receipt.exists():
        prev = refresh(receipt)
        if prev.get("outcome", prev.get("state")) not in ("failed", "killed"):
            raise SystemExit(f"Check existing job {prev['job']}")
        attempt += 1
        receipt = checks / f"{stage}{attempt}-job.json"
    previous = None
    if resume:
        if stage != "fixed" or not re.fullmatch("fixed[0-9]*-job", resume):
            raise ValueError("resume must be a fixed-job receipt stem in the same batch")
        previous = refresh(checks / f"{resume}.json")
        if previous.get("outcome") not in ("failed", "killed"):
            raise ValueError("selected run has not stopped")
    cfg = settings()
    cards = tp if stage == "author" else 8
    project, queue = select(cfg, cards, queue=queue)
    name = "paper-" + stage + "-" + secrets.token_hex(5)
    cpu, memory = 12 * cards, 90000 * cards
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        work = Path(temp)
        if stage in ("author", "setup", "base", "fixed"):
            role, key = ("author", "ART_AUTHOR_MODEL_KEY") if stage == "author" else ("solver", "ART_MODEL_KEY")
            manifest = Channel(cfg, name).model_files(cfg[key])
            path = work / f"{role}.read.json"
            path.touch(mode=0o600)
            path.write_text(json.dumps(manifest))
            shutil.copyfile(ROOT / "nebula/inputs.py", work / "inputs.py")
        shutil.copyfile(HERE / "runtime.py", work / "runtime.py")
        if stage in ("rock", "base", "fixed"):
            from scripts.paper.rock_bridge import provision
            channel = Channel(cfg, name)
            shutil.copyfile(ROOT / "nebula/rock_host.py", work / "rock_host.py")
            shutil.copyfile(ROOT.parent / "Harbor-RSI/scripts/rock/ssh_transport.py", work / "ssh_transport.py")
            shutil.copyfile(HERE / "rock_bridge.py", work / "rock_bridge.py")
            shutil.copyfile(docker_client(), work / "docker")
            (work / "lease.url").write_text(channel.links()["read"])
        if stage == "rock":
            task = selected(out / "inputs/eval.jsonl", "eval")["log-summary-date-ranges"]
            (work / "task.image").write_text(json.loads(task)["metadata"]["image"])
            command = "chmod 700 docker\nexport PATH=$PWD:$PATH\nexec python3 -Bu rock_bridge.py"
        elif stage == "platform":
            command = "python3 -m vllm.entrypoints.openai.api_server --help >/dev/null"
        elif stage == "author":
            shutil.copyfile(HERE / "author.py", work / "author.py")
            command = f"python3 -Bu inputs.py\nexec python3 -Bu author.py author --probe --tp {tp}"
        else:
            stage_trainer(work)
            command = "exec python3 -Bu runtime.py --imports"
            if stage in ("setup", "base", "fixed"):
                for split in (("train", "eval") if stage != "base" else ("eval",)):
                    rows = selected(out / "inputs" / f"{split}.jsonl", split)
                    (work / f"{split}.jsonl").write_bytes(b"\n".join(rows.values()) + b"\n")
                for env in ("rltrain.env", "recipes/qwen35_9b.env"):
                    shutil.copyfile(ROOT / "tmax/runbook" / env, work / Path(env).name)
                command = """python3 -Bu runtime.py --platform --imports
python3 -Bu inputs.py
set -a
. ./rltrain.env
. ./qwen35_9b.env
set +a
export TRL_TT="$PWD" TRL_MODEL="$PWD/solver" TRL_BASE="$PWD" TRL_RUN_DIR="$PWD/run"
export SWE_PROMPT_DATA="$PWD/train.jsonl" SWE_TB2_VAL_DATA="$PWD/eval.jsonl"
export SWE_VAL_SAMPLES=$(wc -l < eval.jsonl) SWE_TRAIN_STEPS=300 WANDB_MODE=offline
export SWE_CKPT_FOLDER="$PWD/checkpoints" TT_SANDBOX_BACKEND=rock SWE_RETUNE_AGENT=codex
export SWE_GEN_BACKEND=vllm_native LITELLM_LOCAL_MODEL_COST_MAP=True
"""
                if stage in ("base", "fixed"):
                    shutil.copyfile(HERE / "baseline.py", work / "baseline.py")
                    put = oss.PutObjectRequest(**channel.spec(f"{stage}.tar.gz"), content_type="application/gzip")
                    url = channel.client.presign(put, expires=timedelta(hours=40)).url
                    (work / "result.url").write_text(url)
                    command += """chmod 700 docker
export PATH="$PWD:$PATH" ART_ROCM_OVERLAY="$PWD/deps:$PWD/rocm:$PWD/evolve"
export TRL_VENV=$(python3 -c 'import sys; print(sys.prefix)')
"$TRL_VENV/bin/python" -c 'import opentelemetry.metrics, torch, vllm, monarch.actor; print("ART_PYTHON_OK", flush=True)'
"""
                    if stage == "fixed":
                        command += training_files(work, cfg, out, name, previous)
                    else:
                        command += "exec python3 -Bu baseline.py"
                else:
                    command += """mkdir -p "$TRL_RUN_DIR"
exec python3 -Bu runtime.py --setup --module backbone.torchtitan.tmax --config rl_grpo_qwen3_5_9b_tmax --num-generators "$SWE_NUM_GENERATORS" --dump_folder "$TRL_RUN_DIR/trainer" --hf_assets_path "$TRL_MODEL"
"""
            if stage in ("supplement", "setup", "base", "fixed"):
                command = stage_dependencies(work) + command
        configure_pip(cfg, work)
        if stage in ("setup", "author", "platform", "base", "fixed"):
            shutil.copyfile(HERE / "rocm_overlay.py", work / "rocm_overlay.py")
            command = """export PIP_CONFIG_FILE=$PWD/pip.conf
python3 -m pip install --no-cache-dir --no-deps --only-binary=:all: --target rocm amdsmi==27.2.0
python3 -B rocm_overlay.py
export PYTHONPATH="$PWD/rocm:$PYTHONPATH"
python3 -Bu runtime.py --platform
""" + command
        (work / "cluster.json").write_text(json.dumps(
            {"worker": {"gpu": cards * 100, "cpu": cpu * 100, "memory": memory}}))
        (work / "start.sh").write_text("""set -eu
cd /checkpoint/binary/train_package
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export PYTHONPATH="$PWD:$PWD/backbone/torchtitan/core:$PWD/evolve"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
""" + command + "\n")
        timeout = 1200 if stage in ("author", "setup", "rock") else 300
        if stage in ("base", "fixed"):
            timeout = LEASE_SECONDS + 1800
        if stage in ("rock", "base", "fixed"):
            from rock_host import allocate
            seconds = 600 if stage == "rock" else LEASE_SECONDS
            attach = stack.enter_context(allocate(seconds))
        job = submit_package(work, name, project, queue, cfg["ART_ROCM_IMAGE"],
                             cards, 1, cpu, memory, timeout=timeout)
        info = dict(job=job, queue=queue, project=project, name=name)
        if stage == "fixed":
            info["schedule"] = training_schedule(out)
            info["resume"] = resume
        receipt.write_text(json.dumps(info, indent=2) + "\n")
        print(job, flush=True)
        if stage in ("rock", "base", "fixed"):
            channel.put({})
            provision(receipt, channel, seconds, attach)
            stack.close()
            if stage in ("base", "fixed"):
                collect(out, receipt, channel, stage)
            print(refresh(receipt)["outcome"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--queue")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stage", choices=("author", "imports", "supplement", "setup", "platform", "rock", "base", "fixed"), default="imports")
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--resume", help="previous fixed-job receipt stem in the batch")
    args = parser.parse_args()
    if args.status:
        for receipt in sorted((args.batch / "checks").glob("*-job.json")):
            job = refresh(receipt)
            print(receipt.stem, job["job"], job.get("outcome") or job["state"])
    else:
        submit(args.batch, args.queue, args.stage, args.tp, args.resume)
