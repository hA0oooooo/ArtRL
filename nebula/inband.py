"""Offline ArtRL Appendix F evaluation on frozen-policy TMax rollouts."""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evolve")]
from bench_audit import AUDIT_LABELS
import publish_weak_audit
from tmax.layout import safe, Root, stamp, write_json_atomic
from tmax.rollout_record import read_header


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path, records):
    with path.open("x") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)


def screen(mix, checkpoint, n, seed):
    seeds = [row["metadata"] for row in rows(mix)]
    if n < 1 or len({s["instance_id"] for s in seeds}) != len(seeds):
        raise ValueError("expected positive count and unique seed tasks")
    return [dict(task=s["instance_id"], rev=int(s["rev"]), checkpoint=checkpoint)
            for s in random.Random(seed).sample(seeds, n)]


def subset(mix, manifest):
    records = {r["metadata"]["instance_id"]: r for r in rows(mix)}
    selected = [records[r["task"]] for r in manifest]
    if not selected or len({r["task"] for r in manifest}) != len(selected):
        raise ValueError("expected nonempty, unique tasks")
    for r, task in zip(selected, manifest, strict=True):
        if int(r["metadata"].get("rev", 0)) != task["rev"]:
            raise ValueError(f'{task["task"]}: wrong mix revision')
    return selected


def tally(item):
    # One directory per frozen run, one 12-attempt group per task revision.
    paths = sorted((Path(item["rollouts"]) / safe(item["task"])).glob("g*-r*.jsonl"))
    headers = [read_header(p) for p in paths]
    if (len(headers) != 12 or {h["rollout"] for h in headers} != set(range(12))
            or len({(h["run"], h["group"], h.get("version")) for h in headers}) != 1):
        raise ValueError(f'{item["task"]}: expected a single complete group of 12')
    for h in headers:
        if (h["task"] != item["task"] or h["rev"] != item["rev"] or h["infra_failed"]
                or h["status"] != "completed" or h["reward"] not in (0, 1)):
            raise ValueError(f'{item["task"]}: mismatched or unscored attempt, repair before scoring')
    return int(sum(h["reward"] for h in headers))


def select(seeds, rollouts, per_direction):
    buckets = {"harder": [], "easier": []}
    for item in seeds:
        group = dict(item, rollouts=str(rollouts.resolve()))
        passed = tally(group)
        if passed in (0, 12):
            direction = "harder" if passed == 12 else "easier"
            buckets[direction].append(dict(group, direction=direction, passed=passed))
    sizes = {k: len(v) for k, v in buckets.items()}
    if per_direction < 1 or min(sizes.values()) < per_direction:
        raise ValueError(f"insufficient starts: {sizes}")
    return [item for group in buckets.values() for item in group[:per_direction]]


def signals(starts, root):
    """Bridge isolated validation records into a fresh offline Evolve run only."""
    run = Root(root).run("inband-starts")
    run.path.mkdir(parents=True)
    for s in starts:
        passed = tally(s)
        if passed != s["passed"] or passed != {"harder": 12, "easier": 0}[s["direction"]]:
            raise ValueError("start no longer matches source records")
        paths = list((Path(s["rollouts"]) / safe(s["task"])).glob("g*-r*.jsonl"))
        header = read_header(paths[0])
        attempts = []
        for path in sorted(paths, key=lambda p: read_header(p)["rollout"]):
            dest = run.path / "validation_rollouts" / safe(s["task"]) / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            attempts.append(str(dest.relative_to(run.path)))
        write_json_atomic(run.signal(s["task"], header["group"]), dict(
            task=s["task"], rev=s["rev"], version=header.get("version"), run=run.name,
            group=header["group"], direction=s["direction"], solved=passed, total=12,
            created=stamp(), attempts=attempts, source_run=header["run"], checkpoint=s["checkpoint"]))


def blind(original, revision, direction, out):
    # Only the task contract goes to the reviewer. No run metadata, traces or scores.
    import tempfile

    out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory() as tmp:
        clean = []
        for name, task in (("original", original), ("revision", revision)):
            root = Path(tmp) / name
            root.mkdir()
            for part in publish_weak_audit.PARTS:
                src = task / part
                if src.is_symlink() or any(p.is_symlink() for p in src.rglob("*")):
                    raise ValueError("audit inputs must be self-contained")
                if src.is_dir():
                    shutil.copytree(src, root / part)
                else:
                    shutil.copyfile(src, root / part)
            clean.append(root)
        return publish_weak_audit.bundle(original=clean[0], parent=clean[0], package=clean[1],
                                         job=direction, out=out)


def score(starts, results, control=False):
    by_id = {row["task"]: row for row in results}
    if (not starts or len(starts) != len(by_id) or len(results) != len(by_id)
            or set(by_id) != {s["task"] for s in starts} or len({s["checkpoint"] for s in starts}) != 1):
        raise ValueError("need exactly one result per start and one frozen checkpoint")
    details = []
    for s in starts:
        r = by_id[s["task"]]
        d = s["direction"]
        if r["checkpoint"] != s["checkpoint"] or s["passed"] != {"harder": 12, "easier": 0}[d]:
            raise ValueError(f'{s["task"]}: mismatched checkpoint or start direction')
        if not control and r["status"] == "rejected":
            passed, label = 0, "REJECTED"
        else:
            if r["status"] != "accepted" or r["rev"] != s["rev"] + (0 if control else 1):
                raise ValueError(f'{s["task"]}: pending result or wrong revision')
            if Path(r["rollouts"]).resolve() == Path(s["rollouts"]).resolve():
                raise ValueError("rescore in a fresh run")
            passed = tally(r)
            label = None if control else r["audit"]
            if not control and (label not in AUDIT_LABELS or
                    (d == "easier" and label in ("WEAK", "GRADER-TIGHTENING-ONLY"))):
                raise ValueError(f"invalid {d} audit: {label}")
        mixed = 0 < passed < 12
        row = dict(task=s["task"], direction=d, passed=passed, mixed=mixed)
        if not control:
            row.update(audit=label, inband=mixed and label == "EFFECTIVE")
        details.append(row)
    summary = {}
    for direction in ("harder", "easier", "all"):
        group = [r for r in details if direction == "all" or r["direction"] == direction]
        if not group:
            continue
        n = len(group)
        stats = dict(n=n, mixed=sum(r["mixed"] for r in group) / n)
        if not control:
            stats.update(inband=sum(r["inband"] for r in group) / n,
                         rejected=sum(r["audit"] == "REJECTED" for r in group))
        summary[direction] = stats
    return dict(checkpoint=starts[0]["checkpoint"], summary=summary, details=details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("screen")
    p.add_argument("mix", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("subset")
    p.add_argument("mix", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("select")
    p.add_argument("seeds", type=Path)
    p.add_argument("rollouts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-direction", type=int, default=8)
    p = sub.add_parser("signals")
    p.add_argument("starts", type=Path)
    p.add_argument("root", type=Path)
    p = sub.add_parser("blind")
    p.add_argument("original", type=Path)
    p.add_argument("revision", type=Path)
    p.add_argument("direction", choices=("harder", "easier"))
    p.add_argument("out", type=Path)
    p = sub.add_parser("score")
    p.add_argument("starts", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--control", action="store_true")
    args = cli.parse_args()
    if args.mode == "screen":
        write(args.out, screen(args.mix, args.checkpoint, args.count, args.seed))
    elif args.mode == "subset":
        write(args.out, subset(args.mix, rows(args.manifest)))
    elif args.mode == "signals":
        signals(rows(args.starts), args.root)
    elif args.mode == "blind":
        print(blind(args.original, args.revision, args.direction, args.out))
    elif args.mode == "select":
        write(args.out, select(rows(args.seeds), args.rollouts, args.per_direction))
    else:
        print(json.dumps(score(rows(args.starts), rows(args.results), args.control), indent=2))
