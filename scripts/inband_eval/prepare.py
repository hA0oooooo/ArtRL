"""Recreate the original six manifests locally from public CalibForge inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict

from check import ROOT, settings
from scripts.paths import INDEX, PANEL, require_new_batch

SEEDS = {"screen": 12601, "extra": 16601}


def source():
    (mix,) = (ROOT / settings()["ART_DATA"] / "prepared/mixes").glob("*/mix.jsonl")
    return mix.parent / "sources/calibforge-partial/tasks"


def task_catalog():
    with (ROOT / "scripts/inband_eval/tasks.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def public_task(base, row):
    pkg = base / row["id"]
    filename = row["file"]
    instruction = (pkg / "instruction.md").read_text()
    if filename not in instruction:
        raise ValueError(f"{pkg.name}: missing target filename")
    return {
        "name": Path(filename).stem,
        "code": (pkg / "environment/files" / filename).read_text(),
        "instruction": instruction,
    }


def solve_prompt(t):
    return (
        "You are fixing a Python file in an isolated terminal. The single available action overwrites "
        f"/app/{t['name']}.py. Submit the entire replacement file including imports in a single python "
        "code block, no prose. Keep all public functions and omit demonstrations. Be concise.\n"
        f"Task:\n{t['instruction']}\n\nExisting file:\n{t['code']}"
    )


def manifests():
    base = source()
    banks = {name: {"seed": seed, "tasks": []} for name, seed in SEEDS.items()}
    cohorts = defaultdict(list)
    for row in task_catalog():
        prompt = solve_prompt(public_task(base, row))
        item = dict(id=row["id"], file=row["file"], prompt=prompt)
        if row["interface"] == "execute":
            item["execute"] = True
        elif row["interface"] == "exclude":
            item["exclude"] = "No validated single-file control pair"
        banks[row["bank"]]["tasks"].append(item)
        if row["cohort"] != "-":
            cohorts[row["cohort"]].append((int(row["position"]), row["id"]))
    for name, plan in banks.items():
        yield PANEL / name / "inputs.json", plan
    for name, pairs in cohorts.items():
        yield PANEL / name / "ids.json", [key for _, key in sorted(pairs)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public", action="store_true", help="compare against published digests only")
    mode.add_argument("--write", action="store_true", help="initialize a new batch")
    args = parser.parse_args()
    if args.write:
        require_new_batch()
    hashes = {}
    for path, plan in manifests():
        raw = json.dumps(plan, ensure_ascii=False, indent=2).encode()
        if args.public:
            hashes[str(path.relative_to(PANEL))] = hashlib.sha256(raw).hexdigest()
            continue
        if args.write and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(raw)
        if path.read_bytes() != raw:
            raise ValueError(f"manifest mismatch: {path}")
        print(path.relative_to(PANEL), "OK")
    if args.public:
        if hashes != json.loads(INDEX.read_text())["inputs_sha256"]:
            raise ValueError("reconstructed inputs differ from published digests")
        print(f"{len(hashes)} public input digests OK")
