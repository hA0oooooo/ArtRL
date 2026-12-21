"""Run the released eval recipe on ROCK and return only its output tree."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tarfile
from urllib.request import Request, urlopen

BASE_ENV = dict(SWE_NUM_GENERATORS=4, SWE_NUM_EVAL_GENERATORS=0, SWE_ROLLOUT_CONCURRENCY=14,
                SWE_MAX_CONTEXT_LEN=223232, SWE_TMAX_CONTEXT=225280, TMAX_TERMINUS_MAX_TURNS=300,
                SWE_EVAL_BUDGET_FLOOR_SEC=5400, SWE_EVAL_TIME_BUDGET_SEC=2400)
LEASE_SECONDS = 36 * 3600


def verify(folder, tasks):
    report = folder / "trainer/validation_traces/step-0"
    summary = json.loads((report / "summary.json").read_text())
    trials = json.loads((report / "index.json").read_text())
    if not (summary["valid"] and summary["num_trials"] == 5 * len(tasks)
            and summary["num_tasks"] == len(tasks) and summary["num_unscored"] == 0
            and Counter(t["task"] for t in trials) == {name: 5 for name in tasks}
            and len({t["trial"] for t in trials}) == len(trials)
            and all(t["state"] in ("PASS", "FAIL") and (report / t["path"]).is_file() for t in trials)):
        raise ValueError("incomplete or unscored validation trials")
    return {k: summary[k] for k in ("num_tasks", "num_trials", "num_pass", "avg_at_k", "pass_at_k")}


def upload(folder):
    archive = folder.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz", compresslevel=2) as tar:
        for item in folder.rglob("*"):
            if item.is_file() and not item.is_symlink():
                tar.add(item, arcname=str(item.relative_to(folder.parent)), recursive=False)
    headers = {"Content-Type": "application/gzip", "Content-Length": str(archive.stat().st_size)}
    with archive.open("rb") as stream:
        req = Request(Path("result.url").read_text(), data=stream, method="PUT", headers=headers)
        with urlopen(req, timeout=600) as res:
            print("ART_RETURN", res.status, archive.stat().st_size, flush=True)


def main():
    from rock_bridge import worker_socket

    root = Path.cwd()
    out = root / "base"
    tasks = [json.loads(s)["metadata"]["instance_id"] for s in Path("eval.jsonl").read_text().splitlines()]
    env = {**os.environ, **{k: str(v) for k, v in BASE_ENV.items()}}
    with worker_socket(LEASE_SECONDS) as socket:
        env["TT_ROCK_DOCKER_HOST"] = socket
        print("ART_CONNECTED", flush=True)
        try:
            subprocess.run(["bash", "tmax/runbook/eval.sh", "--out", out, "--data", root / "eval.jsonl"],
                           env=env, check=True)
        finally:
            if out.is_dir():
                upload(out)
        print("ART_BASE", json.dumps(verify(out, tasks)), flush=True)


if __name__ == "__main__":
    main()
