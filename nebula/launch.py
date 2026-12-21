"""Launch single-node or distributed jobs on the selected MI308X queue. Keep all long-lived keys local."""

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

    def sign(self, request):
        return self.client.presign(request, expires=timedelta(hours=3)).url

    def model_files(self, prefix):
        prefix = prefix.rstrip("/") + "/"
        listing = oss.ListObjectsV2Request(bucket=self.bucket, prefix=prefix, delimiter="/")
        files = {}
        for page in self.client.list_objects_v2_paginator().iter_page(listing):
            for item in page.contents or []:
                name = item.key.removeprefix(prefix)
                if not name.endswith((".json", ".safetensors", ".jinja", "merges.txt")):
                    continue
                url = self.sign(oss.GetObjectRequest(bucket=self.bucket, key=item.key))
                files[name] = dict(size=item.size, etag=item.etag.strip('"'), url=url)
        if not {"config.json", "tokenizer.json", "model.safetensors.index.json"} <= files.keys():
            raise ValueError("incomplete model directory")
        return files

    def links(self):
        req = oss.GetObjectRequest(**self.spec("request"))
        resp = oss.PutObjectRequest(**self.spec("response"), content_type="application/json")
        return {"read": self.sign(req), "write": self.sign(resp)}

    def put(self, value, name="request"):
        self.client.put_object(oss.PutObjectRequest(**self.spec(name), body=json.dumps(value).encode()))

    def get(self):
        return json.loads(self.client.get_object(oss.GetObjectRequest(**self.spec("response"))).body.read())

    def clean(self):
        for name in ("request", "response"):
            self.client.delete_object(oss.DeleteObjectRequest(**self.spec(name)))


def configure_pip(cfg, work):
    mirror = cfg.get("ART_ROCM_MIRROR", "").rstrip("/")
    url = urlsplit(mirror)
    if mirror and (
        url.username or url.password or url.query or url.fragment or url.scheme not in ("http", "https")
    ):
        raise ValueError("expected a Python mirror without credentials")
    if mirror:
        (work / "pip.conf").write_text(
            f"[global]\nindex-url = {mirror}/simple/\ntrusted-host = {url.hostname}\n"
        )


def package(cfg, channel, work, fixed, cards=2, panel=False, training=None):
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
    model = training["prefix"] if training and training.get("evaluate") else cfg["ART_MODEL_KEY"]
    manifests = {"channel": channel.links(), "solver": channel.model_files(model)}
    if training and training.get("author_role"):
        manifests[training["author_role"]] = manifests.pop("solver")
    if training:
        shutil.copyfile(ROOT / "nebula/batch.py", work / "batch.py")
        (work / "training.json").write_text(json.dumps(training))
        parts = []
        size = training["cards"]
        for i in range(size):
            name = f"model-{i + 1:05d}-of-{size:05d}.safetensors"
            spec = dict(bucket=channel.bucket, key=training["prefix"] + name)
            part = {
                "trace": channel.sign(
                    oss.PutObjectRequest(
                        bucket=channel.bucket,
                        key=channel.prefix + f"rollout-{i:03d}.json",
                        content_type="application/json",
                    )
                )
            }
            if not training.get("evaluate"):
                part["put"] = channel.sign(
                    oss.PutObjectRequest(**spec, content_type="application/octet-stream")
                )
                part["get"] = channel.sign(oss.GetObjectRequest(**spec))
            parts.append(part)
        manifests["channel"]["parts"] = parts
    if not fixed and not training:
        manifests["author"] = channel.model_files(cfg["ART_AUTHOR_MODEL_KEY"])
    if panel:
        manifests["small"] = channel.model_files(cfg["ART_SMALL_MODEL_KEY"])
    for name, data in manifests.items():
        path = work / f"{name}.read.json"
        path.touch(mode=0o600, exist_ok=False)
        path.write_text(json.dumps(data))
    cpu, memory = (96, 720000) if training else (cards * 14, cards * 96000)
    (work / "cluster.json").write_text(
        json.dumps({"worker": {"gpu": cards * 100, "cpu": cpu * 100, "memory": memory}})
    )
    configure_pip(cfg, work)
    if training:
        setup = "NODE=$RANK; HOST=$MASTER_ADDR; PORT=$MASTER_PORT; NODES=$WORLD_SIZE"
        mode = '--nnodes="$NODES" --node-rank="$NODE" --master-addr="$HOST" --master-port="$PORT"'
    else:
        setup = "export GLOO_SOCKET_IFNAME=lo"
        mode = "--standalone"
    (work / "start.sh").write_text(
        """#!/bin/bash
set -eu
cd /checkpoint/binary/train_package
SETUP
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export PIP_CONFIG_FILE=$PWD/pip.conf PYTHONDONTWRITEBYTECODE=1
python3 -m pip install --quiet --no-cache-dir --target deps transformers==5.14.1 tyro==1.0.15 "numpy<2.5"
python3 -m pip install --quiet --no-cache-dir --target deps --no-deps spmd_types==0.2.1
export PYTHONPATH="$PWD/deps:$PWD:$PWD/backbone/torchtitan/core"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
python3 -Bu inputs.py
exec python3 -Bu -m torch.distributed.run MODE --nproc-per-node=NUM_CARDS WORKER
""".replace("NUM_CARDS", str(cards))
        .replace("MODE", mode)
        .replace("SETUP", setup)
        .replace("WORKER", "batch.py" if training else "amd.py")
    )
    return cpu, memory


def launch(queue, run, fixed=False, panel=False, training=None):
    cfg = settings()
    cards = 8 if training else 4 if panel else 2
    nodes = training["cards"] // 8 if training else 1
    project, queue = select(cfg, cards * nodes, queue=queue)
    channel = Channel(cfg, run)
    image = cfg["ART_ROCM_IMAGE"]
    with tempfile.TemporaryDirectory(prefix="artrl-mi308x-") as temp:
        work = Path(temp)
        cpu, memory = package(cfg, channel, work, fixed, cards, panel, training)
        channel.put({"id": 0})
        channel.put({"id": -1}, "response")
        return submit_package(work, run, project, queue, image, cards, nodes, cpu, memory)


def submit_package(work, run, project, queue, image, cards, nodes, cpu, memory, *, timeout=6000):
    cmd = [
        "nebula-cli",
        "-j",
        project,
        "run",
        "mdl",
        "--queue=" + queue,
        f"--worker_count={nodes}",
        f"--worker_gpu={cards}",
        f"--worker_cpu={cpu}",
        f"--worker_memory={memory}",
        "--algo_name=pytorch2100",
        "--docker_image=" + image,
        "--custom_docker_image=" + image,
        f"--entry=timeout {timeout} bash start.sh",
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--panel", action="store_true", help="frozen 9B with 27B and 4B authors")
    modes.add_argument("--fixed", action="store_true", help="only load the 9B solver")
    args = parser.parse_args()
    run = datetime.now().strftime("%m%d%H%M%S") + "-" + secrets.token_hex(4)
    print("run", run, flush=True)
    print("job", launch(args.queue, run, args.fixed, args.panel), flush=True)
