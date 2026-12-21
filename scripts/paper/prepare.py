"""Build the reviewed control from original task rows. Preserve order and task bytes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts import ROOT
from check import paper_inputs, settings

REVIEW = Path(__file__).with_name("reviewed.tsv")
ARMS = ("fixed", "codex", "qwen27b")


def selected(path, split, *, source=False):
    with REVIEW.open() as f:
        approved = {r["id"]: r["sha256"] for r in csv.DictReader(f, delimiter="\t") if r["split"] == split}
    rows = {}
    for line in path.read_bytes().splitlines():
        name = json.loads(line)["metadata"]["instance_id"]
        if source and name not in approved:
            continue
        if name not in approved:
            raise ValueError(f"unreviewed {split} task: {name}")
        if name in rows or hashlib.sha256(line).hexdigest() != approved[name]:
            raise ValueError(f"changed or duplicate task: {name}")
        rows[name] = line
    if not rows or list(rows) != list(approved):
        raise ValueError(f"missing or reordered {split} inputs")
    if not source and path.read_bytes() != b"\n".join(rows.values()) + b"\n":
        raise ValueError(f"unexpected {split} file format")
    return rows


def training_schedule(batch):
    path = batch / "concurrency.json"
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text())
    train, evaluation = cfg["train"], cfg["eval"]
    if type(train) is not int or type(evaluation) is not int or not (1 <= train <= 89 and 1 <= evaluation <= 14):
        raise ValueError("invalid training or eval concurrency")
    return dict(SWE_ROLLOUT_CONCURRENCY=train, SWE_EVAL_ROLLOUT_CONCURRENCY=evaluation,
                SWE_NUM_ROLLOUT_WORKERS=min(16, train), SWE_NUM_EVAL_ROLLOUT_WORKERS=evaluation)


def prepare(out):
    train, evaluation = paper_inputs(ROOT / settings()["ART_DATA"])
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for split, path in (("train", train), ("eval", evaluation)):
        rows = selected(path, split, source=True)
        dest = inputs / f"{split}.jsonl"
        data = b"\n".join(rows.values()) + b"\n"
        if not dest.exists():
            dest.write_bytes(data)
        if dest.read_bytes() != data:
            raise ValueError(f"input conflict: {dest}")
        print(split, len(rows), "of", len(path.read_bytes().splitlines()))
    # Only link the reviewed source packages. The original mix is never the live dataset.
    source = train.parent / "sources/calibforge-partial"
    corpus = inputs / source.name
    (corpus / "tasks").mkdir(parents=True, exist_ok=True)
    for line in (inputs / "train.jsonl").read_text().splitlines():
        name = json.loads(line)["metadata"]["instance_id"]
        dst = corpus / "tasks" / name
        src = source / "tasks" / name
        if not dst.exists():
            dst.symlink_to(src)
        if not src.is_dir() or dst.resolve() != src.resolve():
            raise ValueError(name)
    tools = inputs / "bin"
    tools.mkdir(exist_ok=True)
    linux = ROOT / ".venv/linux-tools"
    for name in ("codex", "jq"):
        if not (tools / name).exists():
            executable = linux / name if sys.platform == "linux" and (linux / name).exists() else shutil.which(name)
            (tools / name).symlink_to(executable)
    for arm in ARMS:
        base = out / arm
        if not (base / "experiment.json").exists():
            subprocess.run([sys.executable, "-B", str(ROOT / "tmax/new_root.py"), "--base", str(base),
                            "--mix", str(inputs / "train.jsonl"), "--sources", str(corpus),
                            "--bin", str(tools), "--purpose", "Reviewed CalibForge control: " + arm],
                           cwd=ROOT, check=True)
        if json.loads((base / "experiment.json").read_text())["seed_mix"]["sha256"] != hashlib.sha256(
            (inputs / "train.jsonl").read_bytes()
        ).hexdigest():
            raise ValueError(f"mismatched seed mix in {base}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    prepare(parser.parse_args().batch.resolve())
