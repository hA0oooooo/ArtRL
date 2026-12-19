"""Use one batch identifier for the paired experiments, independent of ART_DATA."""

import os
import re
from scripts import ROOT

OUTPUT = ROOT / "output"
FROZEN = "2026-12-19"
BATCH = os.environ.get("ART_BATCH", FROZEN)
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", BATCH):
    raise ValueError("ART_BATCH must be a single batch name")
INDEX = ROOT / "scripts/batches" / f"{BATCH}.json"
PANEL = OUTPUT / "inband_eval" / BATCH
TRAIN = OUTPUT / "solver_rl" / BATCH


def require_new_batch():
    if INDEX.is_file() or (OUTPUT / "archive" / BATCH / "SHA256SUMS").exists():
        raise SystemExit("Frozen batch. Set ART_BATCH to a separate working batch name.")
