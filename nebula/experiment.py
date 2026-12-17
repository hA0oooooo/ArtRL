"""Small online ArtRL experiment for single-file CalibForge problems."""

import json
import os
from pathlib import Path
import re
import time

from check import ROOT, settings
from launch import Channel

SEEDS = {"polynomial": "mathematics_20260606_172606_003", "pagerank": "mathematics_20260604_193356_003"}


def task(name):
    data = ROOT / settings()["ART_DATA"]
    (mix,) = (data / "prepared/mixes").glob("*/mix.jsonl")
    pkg = mix.parent / "sources/calibforge-partial/tasks" / SEEDS[name]
    return dict(
        name=name,
        pkg=pkg,
        instruction=(pkg / "instruction.md").read_text(),
        code=(pkg / f"environment/files/{name}.py").read_text(),
        tests=(pkg / "tests/test_outputs.py").read_text(),
    )


def solve_prompt(t):
    return (
        f"You are fixing a Python file in an isolated terminal. The single available action overwrites "
        f"/app/{t['name']}.py. Submit the entire replacement file including imports in a single python "
        "code block, no prose. Keep all public functions and omit demonstrations. Be concise.\n"
        f"Task:\n{t['instruction']}\n\nExisting file:\n{t['code']}"
    )


def block(text, tag="python"):
    m = re.search(r"```" + tag + r"[ \t]*\n(.*?)\n\s*```", text, re.S | re.I)
    if not m and tag == "python":
        m = re.search(r"```(?:py)?[ \t]*\n(.*?)\n\s*```", text, re.S | re.I)
    return m.group(1).strip() + "\n" if m else text.strip() + "\n"


class Policy:
    def __init__(self, run, output):
        self.channel = Channel(settings(), run)
        self.output = Path(output)
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)

    def call(self, step, op, prompt=None, **kw):
        path = self.output / f"{step:02d}-{op}.json"
        req = dict(id=step, op=op, **kw)
        if prompt:
            req["messages"] = [dict(role="user", content=prompt)]
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["request"] != req:
                raise ValueError(f"changed request for {step}")
            return saved["rows"]
        self.channel.put(req)
        deadline = time.monotonic() + 1800
        from alibabacloud_oss_v2.exceptions import OperationError

        while time.monotonic() < deadline:
            try:
                reply = self.channel.get()
            except OperationError:
                time.sleep(5)
                continue
            if reply["id"] == step:
                rows = reply["rows"]
                path.write_text(json.dumps(dict(request=req, rows=rows), ensure_ascii=False))
                return rows
            time.sleep(4)
        raise TimeoutError(f"no response to {op} step {step}")

    def close(self):
        self.channel.put(dict(id=-2, op="stop"))
        for _ in range(30):
            if self.channel.get().get("stopped"):
                self.channel.clean()
                return
            time.sleep(2)
        raise TimeoutError("stop not acknowledged; check the worker before removing temporary objects")

    def solve(self, step, t, seed=3407):
        return self.call(step, "solve", solve_prompt(t), seed=seed, count=12, limit=3072)


class Grader:
    """Build the original task environment once, run each submission in a fresh offline container."""

    def __init__(self):
        self.images = {}

    async def prepare(self, t):
        from harness.sandbox.rock import RockSandbox
        import base64

        env = t["pkg"] / "environment"
        context = {
            str(p.relative_to(env)): base64.b64encode(p.read_bytes()).decode()
            for p in env.rglob("*")
            if p.is_file() and p.name != "Dockerfile"
        }
        async with RockSandbox(
            "", dockerfile=(env / "Dockerfile").read_text(), build_context=context, network_block_all=True
        ) as sb:
            self.images[t["name"]] = sb.image

    async def grade(self, t, candidates):
        import asyncio
        from harness.sandbox.rock import RockSandbox

        if t["name"] not in self.images:
            await self.prepare(t)
        slots = asyncio.Semaphore(4)

        async def one(source):
            async with slots, RockSandbox(self.images[t["name"]], network_block_all=True, cpu=1, memory=2) as sb:
                await sb.write_file("/app/" + t["name"] + ".py", source)
                await sb.write_file("/tests/test_outputs.py", t["tests"])
                await sb.write_file("/tests/pytest.ini", (t["pkg"] / "tests/pytest.ini").read_text())
                await sb.write_file("/tests/test.sh", (t["pkg"] / "tests/test.sh").read_text())
                rc, out, err = await sb.exec("cd /app && bash /tests/test.sh", timeout=120)
                if rc:
                    raise RuntimeError(f"verifier infrastructure failure: {rc}")
                report = json.loads(await sb.read_file("/logs/verifier/ctrf.json"))
                reward = int((await sb.read_file("/logs/verifier/reward.txt")).strip())
                summary = report["results"]["summary"]
                if not summary["tests"] or reward != int(summary["passed"] == summary["tests"]):
                    raise ValueError("reward and test report disagree")
                return dict(
                    reward=reward,
                    passed=summary["passed"],
                    total=summary["tests"],
                    failed=[r["name"] for r in report["results"]["tests"] if r["status"] == "failed"],
                )

        return await asyncio.gather(*(one(c) for c in candidates))


def author_prompt(t, attempts, grades, peers, lineage):
    scores = [r["reward"] for r in grades]
    assert len(scores) == 12 and sum(scores) in (0, 12)
    harder = all(scores)
    traces = [dict(code=block(a["text"]), result=g) for a, g in zip(attempts, grades, strict=True)]
    repair = t["reference"]
    goal = (
        "All solutions pass. Add one substantive, realistic, unambiguous requirement that breaks "
        "their common strategy. Preserve the old requirements and old API. Do not disclose an algorithm."
        if harder
        else "All solutions fail. Target the shared failure. Give precise guidance or reduce one burden "
        "while retaining the core task. Do not give the answer or a complete algorithm."
    )
    return (
        f"You are the task author for an adaptive RL curriculum. {goal} The goal is some but not all "
        "of twelve fresh attempts passing. Keep the environment and single-file interface fixed. "
        "Output exactly two fenced blocks: an instruction block labelled instruction with the complete "
        "new problem (under 230 words), then a python block with the entire working reference module "
        "(under 650 tokens). Do not write tests or include hidden tests in the instruction.\n"
        f"Parent instruction:\n{t['instruction']}\nInitial file:\n{t['code']}\n"
        f"Verified parent solution:\n{repair}\nParent tests:\n{t['tests']}\n"
        f"Prior versions: {json.dumps(lineage)}\nOther mixed task examples: {json.dumps(peers)}\n"
        f"Student file-write trajectories and test results: {json.dumps(traces)}"
    )


def revision(t, answer):
    if not answer["complete"] or not all("```" + s in answer["text"] for s in ("instruction", "python")):
        raise ValueError("expected a complete instruction and reference module")
    return dict(t, instruction=block(answer["text"], "instruction"), reference=block(answer["text"]))


def write_tests(t):
    """A new API call. Only the revised task, public workspace and previous tests are visible."""
    cfg = settings()
    os.environ.update(
        SYNTH_MODEL=cfg["ART_REWRITER_MODEL"],
        SYNTH_API_BASE=cfg["ART_API_BASE"],
        SYNTH_KEY_FILE=cfg["ART_KEY_FILE"],
        SYNTH_EFFORT=cfg["ART_EFFORT"],
        SYNTH_WIRE_API="responses",
    )
    import llm_client

    prompt = (
        "Write a complete standalone pytest file for this Python task. Return one python code block "
        "only. Cover every explicit requirement including boundary cases, independently compute "
        "expected values, avoid source-string checks, allow any valid algorithm unless constrained. "
        "Retain all compatible previous tests. The old verifier is included. Use the same import and "
        "working directory convention. No network or shell calls.\n"
        f"Task:\n{t['instruction']}\nPublic starting file:\n{t['code']}\nPrior verifier:\n{t['tests']}"
    )
    result = llm_client.chat_response([dict(role="user", content=prompt)], retries=2)
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete verifier")
    return block(choice["message"]["content"])


async def reference(grader, t):
    """Read back the final source after the package's recorded actions, including follow-up fixes."""
    from harness.sandbox.rock import RockSandbox

    if t["name"] not in grader.images:
        await grader.prepare(t)
    async with RockSandbox(grader.images[t["name"]], network_block_all=True) as sb:
        actions = json.loads((t["pkg"] / "solution/gpt6_actions.json").read_text())
        for a in actions:
            if a["kind"] == "terminal_action" and a["keystrokes"].strip():
                await sb.exec("cd /app\n" + a["keystrokes"])
        return await sb.read_file(f"/app/{t['name']}.py")


def peer_memory(parents):
    examples = []
    for t, rows, grades in parents:
        passed = [g["reward"] for g in grades]
        if 0 < sum(passed) < len(passed):
            examples.append(
                dict(
                    instruction=t["instruction"],
                    solved=sum(passed),
                    success=rows[passed.index(1)]["text"],
                    failure=rows[passed.index(0)]["text"],
                )
            )
    return examples


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def count(grades):
    return sum(g["reward"] for g in grades)


async def assess(policy, grader, step, t, seed):
    rows = policy.solve(step, t, seed)
    if not all(row["complete"] for row in rows):
        raise RuntimeError("truncated generation; no score or update for this group")
    grades = await grader.grade(t, [block(row["text"]) for row in rows])
    save(policy.output / f"{step:02d}-grades.json", grades)
    print(step, t["name"], count(grades), "/", len(grades), flush=True)
    return t, rows, grades


async def rewrite(policy, grader, step, parent, peers, lineage):
    t, rows, grades = parent
    prompt = author_prompt(t, rows, grades, peers, lineage)
    (answer,) = policy.call(step, "author", prompt, limit=4096, seed=507 + 2 * len(lineage))
    child = revision(t, answer)
    child["tests"] = write_tests(child)
    save(policy.output / f"{step:02d}-revision.json", {k: v for k, v in child.items() if k != "pkg"})
    controls = await grader.grade(child, [t["code"], t["reference"], child["reference"]])
    save(policy.output / f"{step:02d}-controls.json", controls)
    harder = count(grades) == 12
    valid = not controls[0]["reward"] and controls[2]["reward"] and (not harder or not controls[1]["reward"])
    if harder and valid:
        (prior,) = await grader.grade(t, [child["reference"]])
        save(policy.output / f"{step:02d}-compatibility.json", prior)
        valid = prior["reward"]
    if not valid:
        raise ValueError(f"reference or initial-state control failed: {controls}")
    return child


def update(policy, step, group, grades):
    rewards = [g["reward"] for g in grades]
    if len(rewards) != 12 or not 0 < sum(rewards) < 12:
        raise ValueError("an update requires a mixed group of 12 scored attempts")
    result = policy.call(step, "train", group=group, rewards=rewards)
    if len(result) != 2 or result[0]["delta"] != result[1]["delta"] or result[0]["delta"] <= 0:
        raise RuntimeError("unexpected parameter change")
    print("DPPO", group, result, flush=True)
    return result


async def run(policy, grader, fixed=None):
    """Compare the same pair of prompts before and after one update."""
    seed = 3408
    if fixed:
        saved = json.loads(fixed.read_text())
        parent = task(saved["name"])
        child = dict(parent, **saved)
        # The revision is only used in the post-update evaluation for this arm.
        save(policy.output / "fixed.json", dict(source_run=fixed.parent.name, revision=fixed.name))
        _, _, grades = await assess(policy, grader, 1, parent, seed)
        update(policy, 2, 1, grades)
        step = 2
    else:
        groups = []
        for step, name in enumerate(SEEDS, 1):
            t = task(name)
            t["reference"] = await reference(grader, t)
            controls = await grader.grade(t, [t["code"], t["reference"]])
            if [r["reward"] for r in controls] != [0, 1]:
                raise RuntimeError(f"invalid parent controls: {name}")
            (policy.output / f"{name}-reference.py").write_text(t["reference"])
            save(policy.output / f"{name}-controls.json", controls)
            groups.append(await assess(policy, grader, step, t, 3407))

        saturated = next((g for g in groups if count(g[2]) in (0, 12)), None)
        if saturated is None:
            raise RuntimeError("neither seed needs rewriting")
        parent = saturated[0]
        parent_id = next(i for i, g in enumerate(groups, 1) if g is saturated)
        child = await rewrite(policy, grader, step + 1, saturated, peer_memory(groups), [])
        child_id = step + 2
        _, rows, grades = await assess(policy, grader, child_id, child, seed)
        pair_id = child_id + 1
        _, paired, _ = await assess(policy, grader, pair_id, parent, seed)
        for src, answers, dst, target in [
            (parent_id, saturated[1], child_id, child),
            (child_id, rows, parent_id, parent),
            (pair_id, paired, child_id, child),
        ]:
            cross = await grader.grade(target, [block(a["text"]) for a in answers])
            save(policy.output / f"{src:02d}-on-{dst:02d}.json", cross)
        step = pair_id + 1
        update(policy, step, child_id, grades)
    for offset, t in enumerate((child, parent), 1):
        await assess(policy, grader, step + offset, t, seed)


if __name__ == "__main__":
    import argparse
    import asyncio
    from rock_host import host

    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--fixed", type=Path, metavar="REVISION", help="train on the original prompt")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{10}-[0-9a-f]{8}", args.run):
        parser.error("expected the run identifier printed by launch.py")
    cfg = settings()
    policy = Policy(args.run, ROOT / cfg["ART_DATA"] / "results" / args.run)
    if not policy.channel.get().get("ready"):
        parser.error("wait for READY on the new GPU worker before starting")
    try:
        with host(ROOT.parent / "Harbor-RSI") as endpoint:
            os.environ["TT_ROCK_DOCKER_HOST"] = endpoint
            asyncio.run(run(policy, Grader(), args.fixed))
    finally:
        policy.close()
