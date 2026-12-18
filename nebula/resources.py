"""Read MI308X availability for the private queue:project pairs in .env."""

import argparse
import json
import subprocess

from check import settings


def select(cfg, count, *, queue=None):
    allowed = dict(pair.strip().split(":", 1) for pair in cfg["ART_AMD_QUEUES"].split(",") if pair.strip())
    queue = queue or cfg["ART_AMD_QUEUE"]
    if queue not in allowed:
        raise ValueError("choose an MI308X queue from ART_AMD_QUEUES")
    project = allowed[queue]
    data = json.loads(
        subprocess.check_output(
            ["nebula-cli", "queue", "get", queue, "--project", project, "--output", "json"],
            timeout=30,
        )
    )
    cards = data.get("gpu_card_list") or []
    if not cards or "mi308x" not in cards[0].lower():
        raise ValueError("expected an MI308X queue")
    quota = data["guarantee_queue_detail"]
    free = quota.get("free", {}).get("gpu")
    if free is None:
        free = max(0, quota["quota"]["gpu"] - quota["used"]["gpu"])
    print(queue, cards[0], "free", free, "waiting jobs", data.get("queueing_job_count", 0))
    if free < count:
        raise RuntimeError(f"need {count} cards, only {free} reported free")
    return project, queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue")
    select(settings(), 0, queue=parser.parse_args().queue)
