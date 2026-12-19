"""Recompute both experiments offline. Compare frozen reports without writing to them."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json

from scripts.paths import BATCH, INDEX, OUTPUT, PANEL as panel, TRAIN as train, require_new_batch


def read(p):
    return json.loads(p.read_text())


def table(path, rows, write):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    content = out.getvalue().encode()
    if write:
        path.write_bytes(content)
    elif path.read_bytes() != content:
        raise ValueError(f"report mismatch: {path}")
    print(path.name, len(rows), "rows")


def reason(txt):
    if "expected a complete instruction" in txt:
        return "format"
    if "reference.py" in txt or "test_outputs.py" in txt:
        return "syntax"
    if txt in ("failed controls", "inconsistent verifier report"):
        return "execution"
    return txt


def panel_metrics(write=False):
    screens = []
    for name in ["screen", "extra"]:
        folder = panel / name
        plan = read(folder / "inputs.json")
        for i, (task, answers) in enumerate(
            zip(plan["tasks"], read(folder / "rollouts.json"), strict=True)
        ):
            control = folder / f"control-{i:02d}.json"
            grade = folder / f"grade-{i:02d}.json"
            partial = folder / f"unscored-{i:02d}.json"
            state = task.get("exclude", "")
            scores = []
            if control.exists():
                assert [g["reward"] for g in read(control)["grades"]] == [0, 1]
                scores = read(grade if grade.exists() else partial)
                state = "; ".join(
                    x for g in scores if g["reward"] is None for x in g["failed"]
                )
            if not control.exists() and not state:
                state = "No validated single-file control pair"
            assert len(answers) == 12
            screens.append(
                dict(
                    bank=name,
                    index=i,
                    id=task["id"],
                    seed=plan["seed"] + i,
                    interface="unverified"
                    if not control.exists()
                    else "execute"
                    if task.get("execute")
                    else "file",
                    passes=sum(t["reward"] for t in scores) if grade.exists() else "",
                    scored=sum(t["reward"] is not None for t in scores),
                    samples=len(answers),
                    truncated=sum(not a["complete"] for a in answers),
                    excluded=state,
                )
            )
    assert len({r["id"] for r in screens}) == len(screens)
    table(panel / "screen.csv", screens, write)
    rows = []
    ids = set()
    for p in sorted(panel.glob("*/ids.json")):
        cohort = read(p)
        assert len(cohort) == len(set(cohort)) and not ids.intersection(cohort)
        ids.update(cohort)
        for n in [1, 2]:
            d = p.parent / f"round-{n}"
            scores = read(d / "scores.json")
            assert len(scores) == 3 * len(cohort)
            for s in scores:
                s.setdefault("scored", 12)
                folder = d / s["arm"] / s["id"]
                triggered = s["before"] in [0, 12]
                accepted = s["decision"] == "accepted"
                assert triggered == (folder / "decision.json").exists()
                if triggered:
                    assert accepted == (folder / "accepted.json").exists()
                    assert s["inband"] == (accepted and 0 < s["after"] < 12)
                review = folder / "audit.json"
                rows.append(
                    dict(
                        cohort=p.parent.name,
                        round=n,
                        **s,
                        triggered=triggered,
                        category=reason(s["decision"]),
                        audit=read(review).get("reason", "") if review.exists() else "",
                    )
                )
    table(panel / "decisions.csv", rows, write)
    summary = []
    for n in [1, 2]:
        for arm in "ABC":
            attempts = [
                r
                for r in rows
                if r["arm"] == arm and r["round"] == n and r["triggered"]
            ]
            counts = Counter(r["category"] for r in attempts)
            total = len(attempts)
            success = sum(r["inband"] for r in attempts)
            summary.append(
                dict(
                    round=n,
                    arm=arm,
                    attempts=total,
                    all_wrong=sum(r["before"] == 0 for r in attempts),
                    accepted=counts["accepted"],
                    inband=success,
                    rate=success / total if total else None,
                    format=counts["format"],
                    syntax=counts["syntax"],
                    execution=counts["execution"],
                    other_rejection=total
                    - sum(
                        counts[k] for k in ["format", "syntax", "execution", "accepted"]
                    ),
                    unchanged_mixed=sum(
                        r["decision"] != "accepted" and 0 < r["after"] < r["scored"]
                        for r in attempts
                    ),
                )
            )
    table(panel / "summary.csv", summary, write)
    return summary


def training_metrics(write=False):
    updates = []
    arms = ["fixed", "evolve-27b"]
    base = read(train / "fixed/batch.json")["tasks"]
    evaluations = []
    for arm in arms:
        folder = train / arm
        for n in [1, 2]:
            d = folder / f"step-{n:04d}"
            scores = read(d / "rewards.json")
            metrics = read(d / "update.json")
            assert len(metrics) == 8 and all(
                x["optimizer_step"] == n and x["delta"] > 0 for x in metrics
            )
            changed = [
                i
                for i, (x, y) in enumerate(
                    zip(base, read(d / "tasks.json"), strict=True)
                )
                if x["prompt"] != y["prompt"]
            ]
            mixed = [i for i, g in enumerate(scores) if 0 < sum(g) < 12]
            m = metrics[0]
            updates.append(
                dict(
                    arm=arm,
                    step=n,
                    groups=len(scores),
                    passes=sum(map(sum, scores)),
                    attempts=sum(map(len, scores)),
                    mixed=len(mixed),
                    changed=len(changed),
                    changed_mixed=len(set(changed) & set(mixed)),
                    adamw_step=m["optimizer_step"],
                    tokens=m["tokens"],
                    gradient_norm=m["norm"],
                    layer0_delta=m["delta"],
                    peak_gib=max(x["peak_gib"] for x in metrics),
                )
            )
        d = folder / "evaluation"
        evaluations.append((read(d / "batch.json")["tasks"], read(d / "rewards.json")))
    table(train / "updates.csv", updates, write)
    tasks = evaluations[0][0]
    assert tasks == evaluations[1][0]
    paired = []
    for t, x, y in zip(tasks, evaluations[0][1], evaluations[1][1], strict=True):
        initial = read(panel / "screen" / f"grade-{t['sample_id']:02d}.json")
        z = [
            (r["reward"], a, b)
            for r, a, b in zip(initial, x, y, strict=True)
            if None not in (r["reward"], a, b)
        ]
        paired.append(
            dict(
                id=t["id"],
                split=t["split"],
                scored=len(z),
                base=sum(r[0] for r in z),
                fixed=sum(r[1] for r in z),
                evolve=sum(r[2] for r in z),
            )
        )
    table(train / "paired.csv", paired, write)
    return {
        split: {
            key: sum(row[key] for row in paired if row["split"] == split)
            for key in ("scored", "base", "fixed", "evolve")
        }
        for split in ("train", "held")
    }


def batch_index(write=False):
    """Only relative input names, digests and aggregate counts may leave the archive."""
    rounds = panel_metrics(write)
    paired = training_metrics(write)
    plans = sorted([*panel.glob("*/inputs.json"), *panel.glob("*/ids.json")])
    return {
        "batch": BATCH,
        "inputs_sha256": {
            str(p.relative_to(panel)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in plans
        },
        "inband_eval": [
            {k: row[k] for k in ("round", "arm", "attempts", "all_wrong", "accepted", "inband")}
            for row in rounds
        ],
        "solver_rl": paired,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write reports for a new batch")
    args = parser.parse_args()
    if args.write:
        require_new_batch()
    index = batch_index(args.write)
    if args.write:
        path = OUTPUT / "archive" / BATCH / "index.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(index, indent=2) + "\n")
    else:
        if INDEX.is_file() and index != read(INDEX):
            raise ValueError("published batch index differs from the local results")
    print(index["solver_rl"])
