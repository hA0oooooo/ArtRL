"""Restricted 27B curriculum for the paired Solver run. Never change the grader or reference."""

import argparse
import asyncio
import json

from compare import cached, read
from experiment import block, count, save
from scripts.inband_eval.prepare import solve_prompt
from launch import Channel
from online import evaluate, finalize
from study import CFG, audit, collect, submit, wait
from scripts.paths import PANEL, TRAIN, require_new_batch
from scripts.inband_eval.run import cohort


def train_arm(folder, batches, cards, queue):
    """Continue in one process, keeping FP32 masters and AdamW moments across all batches."""
    assert all(callable(batch) or len(batch) == len(batches[0]) for batch in batches)
    run = submit(folder, batches[0], cards, 23601, queue, steps=len(batches))
    data = read(folder / "batch.json")
    channel = Channel(CFG, run)
    for step, tasks in enumerate(batches):
        dest = folder / f"step-{step + 1:04d}"
        dest.mkdir(exist_ok=True)
        if (dest / "update.json").exists():
            continue
        if callable(tasks):
            tasks = tasks(folder / f"step-{step:04d}")
            if len(tasks) != len(batches[0]):
                raise ValueError("curriculum changed batch size")
        phase = 2 * step + 1
        save(dest / "tasks.json", tasks)
        if step and not (dest / "rollouts.json").exists():
            channel.put(
                dict(
                    id=phase,
                    prompts=[t["prompt"] for t in tasks],
                    seed=23601 + 1000 * step,
                )
            )
        rows = cached(dest / "rollouts.json", lambda: wait(channel, phase)["rows"])
        scores = asyncio.run(evaluate(dict(tasks=tasks), rows, dest))
        save(dest / "rewards.json", scores)
        if not any(0 < sum(g) < 12 for g in scores):
            channel.put({"id": -2})
            raise RuntimeError("no mixed groups")
        channel.put(dict(id=phase + 1, rewards=scores))
        result = wait(channel, phase + 1)
        if step + 1 == len(batches):
            finalize(CFG, channel, data, folder, result["rows"])
            metrics = [row["metrics"] for row in result["rows"]]
        else:
            metrics = result["metrics"]
        assert len(metrics) == cards and all(
            r["optimizer_step"] == step + 1 and r["delta"] > 0 for r in metrics
        )
        save(dest / "update.json", metrics)
        print("step", step + 1, metrics[0], flush=True)


def paired_eval(root, folder, cards, queue):
    """Use identical group-index seeds for the original training items and untouched tasks."""
    screen = PANEL / "screen"
    original = read(screen / "batch.json")["tasks"]
    selected = read(root / "ids.json")
    pool = [read(p)["task"] for p in sorted(screen.glob("control-*.json"))]
    held = [r["id"] for r in pool if r["id"] not in selected and not r.get("execute")][
        :8
    ]
    tasks = [
        dict(row, sample_id=i, split="train" if row["id"] in selected else "held")
        for i, base in enumerate(original)
        for row in pool
        if row["id"] == base["id"] and row["id"] in selected + held
    ]
    assert len(tasks) == len(selected) + 8
    dest = folder / "evaluation"
    if not (folder / "update.json").exists():
        raise ValueError("training checkpoint not verified")
    submit(
        dest,
        tasks,
        cards,
        12601,
        queue,
        checkpoint=read(folder / "batch.json")["config"]["prefix"],
    )
    rows = collect(dest)
    scores = asyncio.run(evaluate(dict(tasks=tasks), rows, dest, allow_unscored=True))
    save(dest / "rewards.json", scores)
    comparison = []
    for task, group in zip(tasks, scores, strict=True):
        initial = read(screen / f"grade-{task['sample_id']:02d}.json")
        comparison.append(
            dict(
                id=task["id"],
                split=task["split"],
                before=sum(
                    g["reward"]
                    for g, score in zip(initial, group, strict=True)
                    if score is not None
                ),
                after=sum(x for x in group if x is not None),
                scored=sum(x is not None for x in group),
            )
        )
    save(dest / "comparison.json", comparison)


def draft(group):
    task, rows, grades = group
    failures = [
        dict(submission=block(row["text"])[:1500], outcome=grade)
        for row, grade in zip(rows, grades, strict=True)
    ]
    return (
        "You are revising the instruction of a Python task. The student failed all 12 attempts. "
        "Preserve every original requirement, path, API, environment, and deliverable. "
        "Add useful, specific clarification or a conceptual hint based on the common mistakes. "
        "Do not leak solutions, pseudocode, literal test answers, the hidden tests or reference. "
        "Only the student instruction will change. Return only the full new instruction in plain "
        "text, with no preamble or analysis. Keep the statement self-contained.\n"
        f"Task:\n{task['instruction']}\nStarting file:\n{task['code']}\n"
        f"Reference:\n{task['reference']}\nTests:\n{task['tests']}\n"
        f"Prior attempts (excerpts):\n{json.dumps(failures)}\n"
        "Return the entire revised problem statement now. No discussion of the student or tests."
    )


async def select(folder, groups, answers, append=False):
    slots = asyncio.Semaphore(2)

    async def one(group, row):
        task = group[0]
        dest = folder / task["id"]
        dest.mkdir(exist_ok=True)
        if not row["complete"] or not row["text"].strip():
            save(dest / "decision.json", dict(decision="incomplete"))
            return task
        text = row["text"].strip()
        child = dict(
            task,
            instruction=task["instruction"] + "\n\nHint: " + text if append else text,
        )
        child["prompt"] = solve_prompt(child)
        assert all(
            child[k] == task[k] for k in ("code", "reference", "tests", "file", "id")
        )
        async with slots:
            verdict = await asyncio.to_thread(
                cached, dest / "audit.json", audit, task, child, False
            )
        label = verdict["label"]
        if label == "EFFECTIVE" and child["instruction"] != task["instruction"]:
            save(dest / "accepted.json", child)
            label = "accepted"
        save(dest / "decision.json", dict(decision=label))
        print(task["id"], label, flush=True)
        return child if label == "accepted" else task

    jobs = [one(g, a[0]) for g, a in zip(groups, answers, strict=True)]
    return await asyncio.gather(*jobs)


def revise(groups, number, queue):
    folder = TRAIN / "instruction-only" / f"round-{number}"
    folder.mkdir(parents=True, exist_ok=True)
    targets = [g for g in groups if count(g[2]) == 0]
    selected = {}
    if targets:
        tasks = [dict(id=g[0]["id"], prompt=draft(g)) for g in targets]
        submit(folder, tasks, 8, 701 + number, queue, author="B")
        assert read(folder / "batch.json")["tasks"] == tasks
        chosen = asyncio.run(select(folder, targets, collect(folder)))
        selected = {t["id"]: t for t in chosen}
        rejected = [
            g
            for g, child in zip(targets, chosen, strict=True)
            if g[0]["prompt"] == child["prompt"]
        ]
        if rejected:
            retry = folder / "repair"
            hints = []
            for group in rejected:
                task = group[0]
                audit_file = folder / task["id"] / "audit.json"
                reason = (
                    read(audit_file)["reason"]
                    if audit_file.exists()
                    else "incomplete answer"
                )
                prompt = draft(group).split(
                    "Return the entire revised problem statement now."
                )[0]
                prompt += (
                    "An earlier revision failed review: "
                    + reason
                    + "\nCorrection: the original task is retained verbatim. Return ONLY one helpful "
                    "hint of at most 60 words to append. Identify a conceptual pitfall evidenced by "
                    "failures, not the algorithm. No formula, code, answer, heading or reasoning. "
                    "Do not add requirements. Do not mention tests or earlier versions."
                )
                hints.append(dict(id=task["id"], prompt=prompt))
            submit(retry, hints, 8, 801 + number, queue, author="B")
            assert read(retry / "batch.json")["tasks"] == hints
            fixed = asyncio.run(select(retry, rejected, collect(retry), append=True))
            selected.update({t["id"]: t for t in fixed})
            if number == 1 and all(
                selected[g[0]["id"]]["prompt"] == g[0]["prompt"] for g in targets
            ):
                diagnostic = folder / "diagnostic"
                questions = []
                for task, rows, grades in targets:
                    examples = [
                        dict(attempt=block(row["text"])[:900], result=grade)
                        for row, grade in zip(rows, grades, strict=True)
                    ]
                    prompt = (
                        "Write ONE short diagnostic question to append to the original problem, "
                        "based on a recurring mistake in these attempts. Point to a specific "
                        "small input, boundary or observable behavior the student could check "
                        "to isolate a failure. Do not state the expected result, algorithm, "
                        "decisive step, formula, code or fix. Do not change requirements. "
                        "The student will see the original problem plus your question only. "
                        "Return just the question, under 50 words, no preamble.\n"
                        f"Original problem:\n{task['instruction']}\nStarting file:\n{task['code']}\n"
                        f"Examples of failures:\n{json.dumps(examples)}"
                    )
                    questions.append(dict(id=task["id"], prompt=prompt))
                submit(diagnostic, questions, 8, 902, queue, author="B")
                changes = asyncio.run(
                    select(diagnostic, targets, collect(diagnostic), append=True)
                )
                selected.update({t["id"]: t for t in changes})
    tasks = [selected.get(t["id"], t) for t, _, _ in groups]
    save(folder / "selected.json", tasks)
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fixed", "revise", "train", "evaluate"])
    parser.add_argument("--queue")
    parser.add_argument("--arm", choices=["fixed", "evolve-27b"])
    args = parser.parse_args()
    require_new_batch()
    root = PANEL / "pilot"
    if args.action == "evaluate":
        if not args.arm:
            parser.error("evaluate needs --arm fixed or evolve-27b")
        paired_eval(root, TRAIN / args.arm, 8, args.queue)
        raise SystemExit
    groups = cohort(root)
    if args.action == "fixed":
        tasks = [g[0] for g in groups]
        train_arm(TRAIN / "fixed", [tasks, tasks], 8, args.queue)
    elif args.action == "revise":
        revise(groups, 1, args.queue)
    else:
        first = read(TRAIN / "instruction-only" / "round-1" / "selected.json")
        if not any(
            t["prompt"] != g[0]["prompt"] for t, g in zip(first, groups, strict=True)
        ):
            raise SystemExit("no accepted instruction change")

        def next_batch(previous):
            tasks = read(previous / "tasks.json")
            rows = read(previous / "rollouts.json")
            actual = [
                (t, r, read(previous / f"grade-{i:02d}.json"))
                for i, (t, r) in enumerate(zip(tasks, rows, strict=True))
            ]
            return revise(actual, 2, args.queue)

        train_arm(TRAIN / "evolve-27b", [first, next_batch], 8, args.queue)
