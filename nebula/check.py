"""Check the paper inputs without launching training or constructing sandboxes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evolve"), str(ROOT / "backbone/torchtitan/core")]


def settings():
    config = {}
    path = ROOT / ".env"
    if not path.exists():
        path = ROOT / ".env.example"
    for line in path.read_text().splitlines():
        if line.startswith("ART_"):
            key, value = line.split("=", 1)
            config[key] = os.getenv(key, value)
    return config


def paper_inputs(data):
    import preprocessing
    from tmax.reaudit_snapshot import training_content_sha256

    (prepared,) = (data / "prepared/mixes").glob("*/mix.jsonl")
    evaluation = data / "tb2_1_eval.jsonl"
    preprocessing.verify(prepared.parent)
    script = (ROOT / "tmax/runbook/repro_9b.sh").read_text()
    expected = dict(re.findall(r"^(\w+_SHA)=([0-9a-f]{64})$", script, re.M))
    if training_content_sha256(prepared) != expected["SCREENED_CONTENT_SHA"]:
        raise ValueError("training rows differ from the 9B reference")
    with evaluation.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest not in (expected["PAPER_9B_TB21_SHA"], expected["PATCHED_TB21_SHA"]):
        raise ValueError("unexpected TB2.1 digest")
    return prepared, evaluation


def check_reader(paths):
    from backbone.torchtitan.tmax.data import TMaxDataset

    seen = set()
    for path, count in zip(paths, (1235, 89), strict=True):
        ds = TMaxDataset(TMaxDataset.Config(data_path=str(path), shuffle=False))
        ids = {next(ds).instance_id for _ in range(count)}
        if len(ids) != count or ids & seen:
            raise ValueError(f"missing, duplicate or overlapping IDs in {path}")
        seen.update(ids)
        print(f"{path.name}: digest OK, {count} unique TMaxDataset samples")


def check_oss(uri, *, author=False):
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    def read(name, *options):
        return subprocess.check_output(["ossutil", "cat", "-q", f"{uri}/{name}", *options])

    config = json.loads(read("config.json"))
    text = config["text_config"]
    model_name, layers, hidden = ("Qwen3.8-27B", 64, 5120) if author else ("Qwen3.5-9B", 32, 4096)
    if (config["model_type"], text["num_hidden_layers"], text["hidden_size"]) != ("qwen3_5", layers, hidden):
        raise ValueError(f"expected {model_name}")
    index = json.loads(read("model.safetensors.index.json"))
    actual, shapes, total = {}, {}, 0
    for shard in sorted(set(index["weight_map"].values())):
        head = read(shard, "--head", "131072")
        size = int.from_bytes(head[:8], "little")
        tensors = json.loads(head[8:8+size])
        tensors.pop("__metadata__", None)
        end = 0
        for name, tensor in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"]):
            start, stop = tensor["data_offsets"]
            if name in actual or start != end or stop < start:
                raise ValueError(f"invalid offsets or duplicate tensor: {name}")
            actual[name], end = shard, stop
            shapes[name] = tuple(tensor["shape"])
        if len(read(shard, "--offset", str(8 + size + end - 1), "--count", "1")) != 1:
            raise ValueError(f"truncated shard: {shard}")
        total += end
    if actual != index["weight_map"] or total != index["metadata"]["total_size"]:
        raise ValueError("model shard headers differ from weight index")
    # Construct only the tensor shapes. The upstream HF loader omits the MTP head.
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(Qwen3_5Config.from_dict(config))
    expected = {name: tuple(param.shape) for name, param in model.state_dict().items()}
    if expected != {k: v for k, v in shapes.items() if not k.startswith("mtp.")}:
        raise ValueError("checkpoint shape or parameter name mismatch")
    print(f"{model_name}: {len(actual)} tensors, {len(expected)} model shapes, {total} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oss", action="store_true", help="also inspect model headers via ossutil")
    args = parser.parse_args()
    cfg = settings()
    check_reader(paper_inputs((ROOT / cfg["ART_DATA"]).resolve()))
    if args.oss:
        check_oss(f"oss://{cfg['ART_OSS_BUCKET']}/{cfg['ART_MODEL_KEY']}")
        check_oss(f"oss://{cfg['ART_OSS_BUCKET']}/{cfg['ART_AUTHOR_MODEL_KEY']}", author=True)
