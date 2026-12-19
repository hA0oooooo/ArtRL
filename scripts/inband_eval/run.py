"""Two rounds of gated rewrites and matched frozen-solver retests."""
import argparse
import asyncio
from pathlib import Path

from compare import api, cached, read, user
from experiment import (
    Grader, reference, author_prompt, count, revision, save, write_tests,
)
from online import evaluate, grade_group
from scripts.inband_eval.prepare import solve_prompt, source
from study import audit, collect, submit
from scripts.paths import PANEL, require_new_batch


def task_info(row):
    pkg = source() / row["id"]
    return dict(
        row,
        name=Path(row["file"]).stem,
        instruction=row.get("instruction", (pkg / "instruction.md").read_text()),
        code=(pkg / "environment/files" / row["file"]).read_text(),
        tests=row.get("tests", (pkg / "tests/test_outputs.py").read_text()),
    )


async def screen_tasks(folder, rows, concurrency):
    """Require the initial file to fail and reference replacement to pass on the same interface."""
    slots = asyncio.Semaphore(concurrency)

    async def one(i, row):
        path = folder / f"control-{i:02d}.json"
        grades = folder / f"grade-{i:02d}.json"
        if (
            grades.exists()
            or row.get("exclude")
            or (folder / f"unscored-{i:02d}.json").exists()
        ):
            return
        if not path.exists():
            pkg = source() / row["id"]
            task = dict(pkg=pkg, name=Path(row["file"]).stem)
            async with slots:
                grader = Grader()
                row["image"] = await grader.image(task)
                ref = await reference(grader, task)
            initial = (pkg / "environment/files" / row["file"]).read_text()
            controls = await grade_group(row, [{"text": initial}, {"text": ref}], slots)
            if [r["reward"] for r in controls] != [0, 1]:
                save(
                    folder / f"excluded-{i:02d}.json",
                    dict(id=row["id"], controls=controls),
                )
                return
            save(path, dict(task=row, reference=ref, grades=controls))
        result = await grade_group(read(path)["task"], rows[i], slots)
        if any(row["reward"] is None for row in result):
            grades = folder / f"unscored-{i:02d}.json"
        save(grades, result)

    tasks = read(folder / "inputs.json")["tasks"]
    await asyncio.gather(*(one(i, row) for i, row in enumerate(tasks)))


def parents(screen):
    rows = read(screen / "rollouts.json")
    groups = []
    for path in sorted(screen.glob("grade-*.json")):
        index = int(path.stem.split("-")[1])
        control = read(screen / f"control-{index:02d}.json")
        task = task_info(dict(control["task"], reference=control["reference"]))
        groups.append((task, rows[index], read(path)))
    return groups


def prompts(groups):
    result = []
    for task, rows, grades in groups:
        if count(grades) not in (0, 12):
            continue
        prompt = author_prompt(task, rows, grades, [])
        if "sample_id" in task:
            prompt += (
                "\nReturn only these two Markdown blocks with the exact opening fences. "
                "No reasoning outside the blocks. Use the original filenames and API.\n"
                "```instruction\nComplete revised task text here.\n```\n"
                "```python\n# Complete reference implementation here.\n```"
            )
        result.append(dict(id=task["id"], prompt=prompt))
    return result


async def check_child(path, group, answer, slots):
    task, rows, grades = group
    harder = count(grades) == 12
    child = revision(task, answer)
    if child["instruction"].strip() == task["instruction"].strip():
        raise ValueError("unchanged")
    compile(child["reference"], "reference.py", "exec")
    tests = await asyncio.to_thread(cached, path / "tests.json", write_tests, child)
    compile(tests, "test_outputs.py", "exec")
    child.update(tests=tests, prompt=solve_prompt(child))
    cases = [{"text": t} for t in (task["code"], child["reference"], task["reference"])]
    controls = await grade_group(child, cases + (rows if harder else []), slots)
    save(path / "controls.json", controls)
    if any(g["reward"] is None for g in controls):
        raise RuntimeError(f"missing verifier result at {path}")
    if [g["reward"] for g in controls[:2]] != [0, 1] or (
        harder and count(controls[2:])
    ):
        raise ValueError("failed controls")
    if harder and not count(await grade_group(task, [cases[1]], slots)):
        raise ValueError("lost old requirements")
    label = await asyncio.to_thread(
        cached, path / "audit.json", audit, task, child, harder
    )
    if label["label"] != "EFFECTIVE":
        raise ValueError(label["label"])
    save(path / "accepted.json", child)
    return child


async def verify(folder, groups, arm):
    pool = {g[0]["id"]: g for g in groups}
    drafts = prompts(groups)
    if arm != "A" and drafts:
        rows = await asyncio.to_thread(collect, folder)
        assert read(folder / "batch.json")["tasks"] == drafts
    slots = asyncio.Semaphore(2)
    workers = asyncio.Semaphore(2)

    async def one(i, draft):
        path = folder / draft["id"]
        path.mkdir(exist_ok=True)
        if (path / "decision.json").exists():
            return
        async with workers:
            try:
                if arm == "A":
                    answer = await asyncio.to_thread(
                        cached, path / "author.json", api, [user(draft["prompt"])]
                    )
                else:
                    answer = rows[i][0]
                await check_child(path, pool[draft["id"]], answer, slots)
                decision = "accepted"
            except (ValueError, SyntaxError) as error:
                decision = str(error)[:240]
            save(path / "decision.json", dict(decision=decision))
            print(arm, draft["id"], decision, flush=True)

    results = await asyncio.gather(
        *(one(i, d) for i, d in enumerate(drafts)), return_exceptions=True
    )
    for result in results:
        if isinstance(result, Exception):
            raise result


def next_tasks(groups, folder):
    tasks = []
    for task, _, grades in groups:
        path = folder / task["id"]
        if count(grades) in (0, 12) and not (path / "decision.json").exists():
            raise ValueError(f"incomplete verification for {task['id']}")
        tasks.append(
            read(path / "accepted.json") if (path / "accepted.json").exists() else task
        )
    return tasks


def cohort(root):
    wanted = read(root / "ids.json")
    records = {
        g[0]["id"]: g
        for s in ("screen", "extra")
        if (PANEL / s / "rollouts.json").exists()
        for g in parents(PANEL / s)
    }
    return [records[k] for k in wanted]


def check_arm(root, groups, arm):
    folder = root / arm
    folder.mkdir(exist_ok=True, parents=True)
    if arm == "A":
        save(folder / "prompts.json", prompts(groups))
    asyncio.run(verify(folder, groups, arm))
    tasks = next_tasks(groups, folder)
    save(folder / "selected.json", tasks)
    print("accepted", arm, len(list(folder.glob("*/accepted.json"))), flush=True)


def retest(root, number, groups, queue, cards=8):
    """Reuse identical, unchanged task versions across arms; pair seeds by source task."""
    folder = root / f"round-{number}"
    tasks, order = [], {}
    for arm in "ABC":
        selected = read(folder / arm / "selected.json")
        order[arm] = []
        for i, task in enumerate(selected):
            row = dict(task, sample_id=i)
            if row not in tasks:
                tasks.append(row)
            order[arm].append(tasks.index(row))
    dest = folder / "retest"
    submit(dest, tasks, cards, 30601 + 1000 * number, queue)
    rows = collect(dest)
    grades = asyncio.run(
        evaluate(dict(tasks=tasks), rows, dest, allow_unscored=number == 2)
    )
    save(dest / "rewards.json", grades)
    save(dest / "order.json", order)
    results = []
    for arm in "ABC":
        for (task, _, prev), index in zip(groups[arm], order[arm], strict=True):
            assert task["id"] == tasks[index]["id"]
            decision = folder / arm / task["id"] / "decision.json"
            verdict = read(decision)["decision"] if decision.exists() else "retest"
            scored = [r for r in grades[index] if r is not None]
            before, after = count(prev), sum(scored)
            if verdict == "accepted" and len(scored) < 12:
                raise RuntimeError(f"missing accepted rewrite scores for {task['id']}")
            results.append(
                dict(
                    arm=arm,
                    id=task["id"],
                    before=before,
                    after=after,
                    scored=len(scored),
                    decision=verdict,
                    inband=(verdict == "accepted" and 0 < after < 12)
                    if before in (0, 12)
                    else None,
                )
            )
    save(folder / "scores.json", results)


def from_retest(root, number, arm):
    dest = root / f"round-{number}" / "retest"
    order = read(dest / "order.json")[arm]
    rows = read(dest / "rollouts.json")
    tasks = read(dest / "batch.json")["tasks"]
    return [(tasks[i], rows[i], read(dest / f"grade-{i:02d}.json")) for i in order]


def second_round(root, queue, cards):
    from concurrent.futures import ThreadPoolExecutor

    groups = {a: from_retest(root, 1, a) for a in "ABC"}
    folder = root / "round-2"
    for arm in "BC":
        drafts = prompts(groups[arm])
        if drafts:
            submit(folder / arm, drafts, 8, 509, queue, author=arm)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(check_arm, folder, groups[a], a) for a in "ABC"]
        for job in jobs:
            job.result()
    retest(root, 2, groups, queue, cards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["screen", "authors", "verify", "retest", "second"])
    parser.add_argument("--cohort", default="pilot", choices=["screen", "extra", "pilot", "panel-02", "panel-03", "panel-04"])
    parser.add_argument("--queue")
    parser.add_argument("--cards", type=int, default=8)
    parser.add_argument("--arm", choices=["A", "B", "C"])
    args = parser.parse_args()
    require_new_batch()
    if (args.action == "screen") != (args.cohort in ("screen", "extra")):
        parser.error("screen uses screen/extra. Other actions use pilot or panel-02 to panel-04.")
    if args.action == "verify" and not args.arm:
        parser.error("verify needs --arm A, B or C")
    root = PANEL / args.cohort
    if args.action == "screen":
        plan = read(root / "inputs.json")
        submit(root, plan["tasks"], args.cards, plan["seed"], args.queue)
        asyncio.run(screen_tasks(root, collect(root), 2))
        raise SystemExit
    groups = cohort(root)
    first = root / "round-1"
    if args.action == "authors":
        for arm in "BC":
            submit(
                first / arm, prompts(groups), args.cards, 507, args.queue, author=arm
            )
    elif args.action == "verify":
        check_arm(first, groups, args.arm)
    elif args.action == "retest":
        retest(root, 1, {a: groups for a in "ABC"}, args.queue, args.cards)
    elif args.action == "second":
        second_round(root, args.queue, args.cards)
