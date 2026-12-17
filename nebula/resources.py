"""Use the operator's current queue monitor as the only project/queue allowlist."""
import argparse
import importlib.util
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from check import settings


def monitor(cfg):
    path = Path(cfg["ART_QUEUE_MONITOR"]).expanduser()
    if not path.is_file():
        raise ValueError("set ART_QUEUE_MONITOR to nebula_queue_status.py")
    spec = importlib.util.spec_from_file_location("queue_monitor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select(cfg, family, count, *, queue=None):
    m = monitor(cfg)
    queue = queue or cfg["ART_AMD_QUEUE" if family == "mi308x" else "ART_CUDA_QUEUE"]
    project = dict(m.QUEUES).get(queue)
    if not project:
        raise ValueError("queue is absent from the current allowlist")
    _, _, card, _, _, free, pending = m.query(m.nebula_cli(), queue, project)
    if free is None:
        raise RuntimeError(f"queue status unavailable: {pending}")
    if family not in str(card).lower() or (family == "4090" and "48GB" not in card.upper()):
        raise ValueError(f"unexpected card: {card}")
    if free < count:
        raise RuntimeError(f"need {count} cards, only {free} reported free")
    print(datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
          queue, card, "free", free, "waiting jobs", pending)
    return project, queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    monitor(settings()).main()
