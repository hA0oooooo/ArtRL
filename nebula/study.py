"""GPU submission, collection and blind audit shared by both studies."""
from datetime import datetime
import json
import secrets
import time

from check import settings
from compare import api, audit_input, read, user
from experiment import save
from launch import Channel, launch
from online import cleanup

CFG = settings()
MODELS = {
    "B": ("author", "ART_AUTHOR_MODEL_KEY"),
    "C": ("small", "ART_SMALL_MODEL_KEY"),
}


def submit(folder, tasks, cards, seed, queue, *, author=None, steps=0, checkpoint=None):
    if cards < 8 or cards % 8:
        raise ValueError("use whole 8-GPU nodes")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "job.json").exists():
        prior = read(folder / "batch.json")
        if (
            prior["tasks"] != tasks
            or prior["config"]["seed"] != seed
            or prior["config"]["cards"] != cards
        ):
            raise ValueError(f"inputs changed for existing job in {folder}")
        return read(folder / "job.json")["run"]
    if (folder / "batch.json").exists():
        raise RuntimeError(
            "unconfirmed submission: reconcile the recorded run with Nebula before resuming"
        )
    run = datetime.now().strftime("%m%d%H%M%S") + "-" + secrets.token_hex(4)
    config = dict(
        cards=cards,
        seed=seed,
        limit=4096 if author else 3072,
        prompts=[r["prompt"] for r in tasks],
    )
    if not steps and all("sample_id" in row for row in tasks):
        config["sample_ids"] = [row["sample_id"] for row in tasks]
    if steps:
        config.update(
            steps=steps,
            prefix=f"{CFG['ART_OUTPUT_KEY']}/checkpoints/{run}/step-{steps:04d}/",
        )
    else:
        config.update(evaluate="base", prefix=checkpoint or CFG["ART_MODEL_KEY"])
        if author:
            role, key = MODELS[author]
            config.update(author_role=role, prefix=CFG[key])
    save(folder / "batch.json", dict(run=run, config=config, tasks=tasks))
    print("submitting", folder.name, run, cards, flush=True)
    job = launch(queue, run, training=config)
    save(folder / "job.json", dict(job=job, run=run, cards=cards))
    print("job", job, flush=True)
    return run


def wait(channel, phase):
    for _ in range(660):
        result = channel.get()
        if result["id"] == phase:
            return result
        time.sleep(10)
    raise TimeoutError(f"missing phase {phase}")


def collect(folder):
    path = folder / "rollouts.json"
    if not path.exists():
        data = read(folder / "batch.json")
        channel = Channel(CFG, data["run"])
        rows = wait(channel, 1)["rows"]
        assert len(rows) == len(data["tasks"])
        assert all(
            len(r) == (1 if data["config"].get("author_role") else 12) for r in rows
        )
        save(path, rows)
        cleanup(channel, data["config"]["cards"])
    return read(path)


def audit(task, child, harder):
    request = audit_input(
        task,
        dict(child, solution=[child["reference"]]),
        "harder" if harder else "easier",
    )
    text = api([user(request)])["text"]
    return json.loads(text[text.index("{") : text.rindex("}") + 1])
