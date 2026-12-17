"""Exercise the original TB2.1 verifier on a blank and a reference attempt."""
import asyncio
import json
import os

from check import ROOT, settings
from harness.agents.claude_code import boot_agent_sandbox
from tmax.grading import capture_start_state, grade_tmax


async def run():
    data = ROOT / settings()["ART_DATA"]
    task = "cancel-async-tasks"
    with (data / "tb2_1_eval.jsonl").open() as stream:
        md = next(r for r in (json.loads(line)["metadata"] for line in stream)
                  if r["instance_id"] == task)
    solution = (data / "terminal-bench-2.1/tasks" / task / "solution/solve.sh").read_text()
    for expected in (0, 1):
        async with boot_agent_sandbox(md["image"], install_claude=False, cpu=md["daytona_cpu"],
                                      memory=md["daytona_mem_gb"], disk_gb=md["daytona_disk_gb"]) as sb:
            rc, out, _ = await sb.exec("printf probe; exit 17")
            if rc != 17 or out != "probe":
                raise RuntimeError("incorrect command status")
            await sb.write_file("/tmp/probe", "roundtrip")
            if await sb.read_file("/tmp/probe") != "roundtrip":
                raise RuntimeError("file roundtrip failed")
            if expected:
                await sb.exec("cd /app\n" + solution, check=True)
            reward = await grade_tmax(sb, md["tmax"], workdir=md["workdir"], timeout_sec=180)
            report = json.loads(await sb.read_file("/logs/verifier/ctrf.json"))
            counts = report["results"]["summary"]
            print(task, reward, counts["passed"], counts["tests"], flush=True)
            if reward != expected or counts["tests"] != 6 or counts["passed"] != expected * 6:
                raise RuntimeError("unexpected TB2.1 control score")

    if os.getenv("ART_CHECK_SEED") == "1":
        from backbone.torchtitan.tmax.data import bake_tmux_dockerfile
        from terminus_validation import run_reference
        mix, = (data / "prepared/mixes").glob("*/mix.jsonl")
        with mix.open() as stream:
            row = next(row for row in map(json.loads, stream)
                       if row["metadata"]["instance_id"] == "mathematics_20260604_193356_003")
        seed = row["metadata"]
        pkg = mix.parent / "sources/calibforge-partial/tasks" / seed["instance_id"]
        actions = json.loads((pkg / "solution/gpt6_actions.json").read_text())
        for expected in (0, 1):
            async with boot_agent_sandbox(
                seed["image"], dockerfile=bake_tmux_dockerfile(seed["dockerfile"], seed["image"]),
                build_context=seed["build_context"], install_claude=False,
                cpu=seed["daytona_cpu"], memory=seed["daytona_mem_gb"], disk_gb=seed["daytona_disk_gb"],
            ) as sb:
                tree, startup = await capture_start_state(sb, seed["tmax"])
                if expected:
                    replay = await run_reference(sb, "", 180, actions=actions, fast=False)
                    if not replay["submitted"] or replay["solve_exit"] != 0:
                        raise RuntimeError("Terminus did not submit the recorded reference")
                reward = await grade_tmax(sb, seed["tmax"], workdir=seed["workdir"], timeout_sec=180,
                                          verifier_tree_start=tree, startup_start=startup)
                report = json.loads(await sb.read_file("/logs/verifier/ctrf.json"))
                counts = report["results"]["summary"]
                print("PageRank", "replay" if expected else "blank", reward, counts["passed"], counts["tests"], flush=True)
                if reward != expected or not counts["tests"] or (counts["passed"] == counts["tests"]) != bool(expected):
                    raise RuntimeError("unexpected PageRank control score")


if __name__ == "__main__":
    if os.environ.get("TT_SANDBOX_BACKEND") != "rock":
        raise SystemExit("use the ROCK host wrapper")
    asyncio.run(run())
