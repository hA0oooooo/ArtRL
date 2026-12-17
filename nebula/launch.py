"""Launch a two-GPU job using the selected MI308X queue. Keep all long-lived keys local."""

import argparse
import configparser
import json
from datetime import datetime, timedelta
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

import alibabacloud_oss_v2 as oss
from check import ROOT, settings
from inputs import manifest
from resources import select


class Channel:
    def __init__(self, cfg, run):
        private = configparser.ConfigParser(interpolation=None)
        private.read(Path.home() / ".ossutilconfig")
        p = private["default"]
        config = oss.config.load_default()
        config.credentials_provider = oss.credentials.StaticCredentialsProvider(
            p["accesskeyid"], p["accesskeysecret"]
        )
        config.region = p["region"]
        self.client = oss.Client(config)
        self.bucket = cfg["ART_OSS_BUCKET"]
        self.prefix = cfg["ART_OUTPUT_KEY"] + "/.tmp-" + run + "/"

    def spec(self, name):
        return dict(bucket=self.bucket, key=self.prefix + name)

    def links(self):
        req = oss.GetObjectRequest(**self.spec("request"))
        resp = oss.PutObjectRequest(**self.spec("response"), content_type="application/json")
        return {
            k: self.client.presign(r, expires=timedelta(hours=3)).url for k, r in [("read", req), ("write", resp)]
        }

    def put(self, value, name="request"):
        self.client.put_object(oss.PutObjectRequest(**self.spec(name), body=json.dumps(value).encode()))

    def get(self):
        return json.loads(self.client.get_object(oss.GetObjectRequest(**self.spec("response"))).body.read())

    def clean(self):
        for name in ("request", "response"):
            self.client.delete_object(oss.DeleteObjectRequest(**self.spec(name)))


def package(cfg, channel, work, fixed):
    for src in ("amd.py", "inputs.py"):
        shutil.copyfile(ROOT / "nebula" / src, work / src)
    for part in ("rl/losses", "core/torchtitan"):
        for p in (ROOT / "backbone/torchtitan" / part).rglob("*.py"):
            if "tests" in p.parts:
                continue
            dest = work / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    shutil.copyfile(ROOT / "backbone/torchtitan/rl/__init__.py", work / "backbone/torchtitan/rl/__init__.py")
    for role, key in (("solver", "ART_MODEL_KEY"), ("author", "ART_AUTHOR_MODEL_KEY")):
        if fixed and role == "author":
            continue
        manifest(f"oss://{cfg['ART_OSS_BUCKET']}/{cfg[key]}", work / (role + ".read.json"), "3h")
    (work / "channel.read.json").write_text(json.dumps(channel.links()))
    (work / "cluster.json").write_text(json.dumps({"worker": {"gpu": 200, "cpu": 2800, "memory": 192000}}))
    mirror = cfg.get("ART_ROCM_MIRROR", "").rstrip("/")
    url = urlsplit(mirror)
    if mirror and (
        url.username or url.password or url.query or url.fragment or url.scheme not in ("http", "https")
    ):
        raise ValueError("expected a Python mirror without credentials")
    if mirror:
        (work / "pip.conf").write_text(f"[global]\nindex-url = {mirror}/simple/\ntrusted-host = {url.hostname}\n")
    (work / "start.sh").write_text("""#!/bin/bash
set -eu
cd /checkpoint/binary/train_package
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export PIP_CONFIG_FILE=$PWD/pip.conf PYTHONDONTWRITEBYTECODE=1
python3 -m pip install --quiet --no-cache-dir --target deps transformers==5.14.1 tyro==1.0.15 "numpy<2.5"
python3 -m pip install --quiet --no-cache-dir --target deps --no-deps spmd_types==0.2.1
export PYTHONPATH="$PWD/deps:$PWD:$PWD/backbone/torchtitan/core"
export GLOO_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
python3 -Bu -c 'import amd; print("IMPORT_OK")'
python3 -Bu - <<'PYTHON'
from inputs import download, Path
for role in ("solver","author"):
    if Path(role+".read.json").exists():
        download(Path(role+".read.json"),Path(role))
PYTHON
exec python3 -Bu -m torch.distributed.run --standalone --nproc-per-node=2 amd.py
""")


def launch(queue, run, fixed=False):
    cfg = settings()
    project, queue = select(cfg, 2, queue=queue)
    channel = Channel(cfg, run)
    image = cfg["ART_ROCM_IMAGE"]
    with tempfile.TemporaryDirectory(prefix="artrl-mi308x-") as temp:
        work = Path(temp)
        package(cfg, channel, work, fixed)
        channel.put({"id": 0})
        channel.put({"id": -1}, "response")
        cmd = [
            "nebula-cli",
            "-j",
            project,
            "run",
            "mdl",
            "--queue=" + queue,
            "--worker_count=1",
            "--worker_gpu=2",
            "--worker_cpu=28",
            "--worker_memory=192000",
            "--algo_name=pytorch2100",
            "--docker_image=" + image,
            "--custom_docker_image=" + image,
            "--entry=timeout 6000 bash start.sh",
            "--job_name=artrl-amd-" + run,
            "--file.cluster_file=cluster.json",
            "--is_need_scheduler=true",
            "--ai_scheduler_version=release",
            "--max_failover_times=0",
        ]
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=300)
        match = re.search(r"Instance started:\s*([a-f0-9]{32})", r.stdout + r.stderr)
        if not match:
            raise RuntimeError(f"submission unconfirmed; check artrl-amd-{run} before retrying")
        return match[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue")
    parser.add_argument("--fixed", action="store_true", help="only load the 9B solver")
    args = parser.parse_args()
    run = datetime.now().strftime("%m%d%H%M%S") + "-" + secrets.token_hex(4)
    print("run", run, flush=True)
    print("job", launch(args.queue, run, args.fixed), flush=True)
