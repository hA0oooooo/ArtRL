"""Control a synchronized multi-node DPPO update with original ROCK test packages."""

import argparse
import asyncio
import json
import os
import secrets
import shlex
import time
from datetime import datetime
from pathlib import Path

import alibabacloud_oss_v2 as oss
from check import ROOT, settings
from compare import parent, parse_grade, read, replay, sandbox, verifier_timeout
from experiment import Grader, block, save, solve_prompt
from launch import Channel, launch
from rock_host import host


def source():
    (mix,) = (ROOT / settings()["ART_DATA"] / "prepared/mixes").glob("*/mix.jsonl")
    return mix.parent / "sources/calibforge-partial/tasks"


async def prepare(data):
    """Rebuild from the seed packages and check controls before using any rewards."""
    slots = asyncio.Semaphore(5)
    base = source()

    async def one(row):
        async with slots:
            pkg = base / row["id"]
            image = await Grader().image({"name": pkg.name, "pkg": pkg})
            if row.get("image", image) != image:
                raise RuntimeError(f"task build context changed: {pkg.name}")
            row["image"] = image
            if data["config"].get("evaluate"):
                return
            task = parent(pkg)
            if "tests" in row:
                initial = (pkg / "environment/files" / row["file"]).read_text()
                grades = await grade_group(
                    row, [{"text": initial}, {"text": row["solution"]}], asyncio.Semaphore(2)
                )
                scores = [g["reward"] for g in grades]
            else:
                outcomes = await asyncio.gather(
                    replay(image, pkg, task, []), replay(image, pkg, task, task["solution"])
                )
                scores = [o["grade"]["reward"] for o in outcomes]
            if scores != [0, 1]:
                raise ValueError(f"{pkg.name}: expected the initial file to fail and reference to pass")

    await asyncio.gather(*(one(row) for row in data["tasks"]))


def batch_tasks(size, revision=None):
    """Preserve task order: each prompt's seed depends on its position."""
    base = source()
    pairs = Path(__file__).with_name("tasks.tsv").read_text().splitlines()[:size]
    child = read(revision) if revision else None
    tasks = []
    for line in pairs:
        name, filename = line.split("\t")
        pkg = base / name
        task = {
            "name": Path(filename).stem,
            "code": (pkg / "environment/files" / filename).read_text(),
            "instruction": (pkg / "instruction.md").read_text(),
        }
        if filename not in task["instruction"]:
            raise ValueError(f"{name}: missing target filename")
        row = {"id": name, "file": filename}
        if child and task["name"] == child["name"] and task["code"] == child["code"]:
            task["instruction"] = child["instruction"]
            row.update(tests=child["tests"], solution=child["reference"])
        row["prompt"] = solve_prompt(task)
        tasks.append(row)
    if len({t["id"] for t in tasks}) != size:
        raise ValueError("expected distinct tasks")
    if child and sum("tests" in row for row in tasks) != 1:
        raise ValueError("revision must match exactly one initial file")
    return tasks


def submit(args):
    cfg = settings()
    base = ROOT / cfg["ART_DATA"] / "results"
    run = datetime.now().strftime("%m%d%H%M%S") + "-" + secrets.token_hex(4)
    if args.evaluate:
        src = base / args.evaluate
        data = read(src / "batch.json")
        config = data["config"]
        if not (src / "update.json").exists():
            raise ValueError("evaluation requires a verified training run")
        if len(data["tasks"]) < max(config["cards"], args.cards):
            raise ValueError("paired evaluation requires complete groups per GPU")
        config.update(evaluate=args.evaluate, cards=args.cards)
    else:
        tasks = batch_tasks(args.batch_size, args.revision)
        if args.batch_size < args.cards and 12 % (args.cards // args.batch_size):
            raise ValueError("each group must divide evenly across ranks")
        config = {
            "cards": args.cards,
            "seed": args.seed if args.seed is not None else (9601 if args.batch_size == 4 else 12601),
            "limit": args.limit,
            "prompts": [t["prompt"] for t in tasks],
            "prefix": cfg["ART_OUTPUT_KEY"].rstrip("/") + "/checkpoints/" + run + "/step-0001/",
        }
        data = {"config": config, "tasks": tasks}
    output = base / run
    output.mkdir(mode=0o700, parents=True)
    save(output / "batch.json", data)
    print("run", run, flush=True)
    print("job", launch(args.queue, run, training=config), flush=True)


async def grade_group(task, rows, slots):
    pkg = source() / task["id"]
    timeout = verifier_timeout(pkg)
    # Send inputs and collect both verifier files in one remote exec per answer.
    tests = {str(p.relative_to(pkg)): p.read_text() for p in (pkg / "tests").rglob("*") if p.is_file()}
    if "tests" in task:
        tests["tests/test_outputs.py"] = task["tests"]

    async def grade(candidate):
        files = {**tests, "app/" + task["file"]: block(candidate["text"])}
        writes = [
            f"printf '%s' {shlex.quote(text)} > {shlex.quote('/' + name)}" for name, text in files.items()
        ]
        cmd = "\n".join(
            [
                "set -e",
                "mkdir -p /tests",
                *writes,
                "cd /app",
                "bash /tests/test.sh",
                "printf '\\nART_RESULT\\n'",
                "cat /logs/verifier/reward.txt",
                "echo",
                "cat /logs/verifier/ctrf.json",
            ]
        )
        async with slots, sandbox(task["image"]) as sb:
            rc, out, err = await sb.exec(cmd, timeout=timeout)
        log, sep, data = out.rpartition("\nART_RESULT\n")
        if rc or not sep:
            raise RuntimeError(f"verifier failed {rc}")
        score, report = data.split("\n", 1)
        reward = int(score)
        results = json.loads(report)["results"]
        if (
            not results["summary"]["tests"]
            and reward == 0
            and (
                ("ERROR collecting" in log and task["file"] + ":" in log)
                or any(
                    x in log + err
                    for x in (
                        "SyntaxError",
                        "ImportError",
                        "IndentationError",
                        "NameError",
                        "ModuleNotFoundError",
                    )
                )
            )
        ):
            return {
                "reward": 0,
                "passed": 0,
                "total": 0,
                "failed": ["submission_import"],
            }
        return parse_grade(results, reward)

    results = await asyncio.gather(*(grade(row) for row in rows), return_exceptions=True)
    for index, result in enumerate(results):
        if isinstance(result, Exception):
            result.add_note(f"grading {task['id']} sample {index} failed")
            raise result
    return results


async def evaluate(data, rows, output):
    slots = asyncio.Semaphore(12)

    async def one(i, task, answers):
        path = output / f"grade-{i:02d}.json"
        if not path.exists():
            grades = await grade_group(task, answers, slots)
            save(path, grades)
        grades = read(path)
        assert len(grades) == len(answers) == 12
        scores = [g["reward"] for g in grades]
        print(
            "graded",
            i,
            sum(scores),
            sum(not row["complete"] for row in answers),
            flush=True,
        )
        return scores

    results = await asyncio.gather(
        *(one(i, t, a) for i, (t, a) in enumerate(zip(data["tasks"], rows, strict=True))),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, Exception):
            raise result
    return results


def finalize(cfg, channel, data, output, results):
    prefix = data["config"]["prefix"]
    size = data["config"]["cards"]
    assert len(results) == size
    index = {}
    total = 0
    for i, record in enumerate(results):
        m = record["metrics"]
        assert m["rank"] == i and m["norm"] > 0 and m["delta"] > 0
        part = record["shard"]
        check = channel.client.head_object(
            oss.HeadObjectRequest(bucket=channel.bucket, key=prefix + part["file"])
        )
        assert check.content_length == part["bytes"]
        total += part["tensor_bytes"]
        for name in part["names"]:
            assert name not in index
            index[name] = part["file"]

    def upload(name, raw):
        spec = {"bucket": channel.bucket, "key": prefix + name}
        channel.client.put_object(oss.PutObjectRequest(**spec, body=raw))
        assert channel.client.get_object(oss.GetObjectRequest(**spec)).body.read() == raw

    original = channel.model_files(cfg["ART_MODEL_KEY"])
    for name in original:
        if name.startswith("_hf_internal") or name.endswith((".safetensors", "index.json")):
            continue
        obj = channel.client.get_object(
            oss.GetObjectRequest(bucket=channel.bucket, key=cfg["ART_MODEL_KEY"].rstrip("/") + "/" + name)
        )
        upload(name, obj.body.read())
    manifest = {"metadata": {"total_size": total}, "weight_map": index}
    save(output / "model.safetensors.index.json", manifest)
    upload("model.safetensors.index.json", json.dumps(manifest).encode())
    save(output / "update.json", results)
    cleanup(channel, size)
    print("verified", size, len(index), total, results[0]["metrics"], flush=True)


def cleanup(channel, size):
    for rank in range(size):
        channel.client.delete_object(oss.DeleteObjectRequest(**channel.spec(f"rollout-{rank:03d}.json")))
    channel.clean()


def drive(run):
    cfg = settings()
    output = ROOT / cfg["ART_DATA"] / "results" / run
    data = read(output / "batch.json")
    asyncio.run(prepare(data))
    save(output / "batch.json", data)
    channel = Channel(cfg, run)
    deadline = time.monotonic() + 6500
    sent = False
    while time.monotonic() < deadline:
        reply = channel.get()
        if reply["id"] == 2:
            finalize(cfg, channel, data, output, reply["rows"])
            return
        if reply["id"] == 1 and not sent:
            rows = reply["rows"]
            save(output / "rollouts.json", rows)
            print("grading", len(rows), flush=True)
            scores = asyncio.run(evaluate(data, rows, output))
            save(output / "rewards.json", scores)
            if data["config"].get("evaluate"):
                cleanup(channel, data["config"]["cards"])
                print("evaluated", len(scores), sum(map(sum, scores)), flush=True)
                return
            if not any(0 < sum(row) < 12 for row in scores):
                channel.put({"id": -2})
                raise RuntimeError("no mixed groups")
            channel.put({"id": 2, "rewards": scores})
            print("training", sum(0 < sum(row) < 12 for row in scores), flush=True)
            sent = True
        time.sleep(8)
    raise TimeoutError("worker deadline exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", metavar="RUN")
    mode.add_argument("--evaluate", metavar="RUN", help="replay a verified checkpoint on its original batch")
    mode.add_argument("--batch-size", type=int, choices=[4, 32])
    parser.add_argument("--cards", type=int, choices=[16, 32, 64], default=16)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--revision", type=Path)
    args = parser.parse_args()
    if args.drive:
        with host() as endpoint:
            os.environ["TT_ROCK_DOCKER_HOST"] = endpoint
            drive(args.drive)
    else:
        submit(args)
