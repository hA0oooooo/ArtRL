"""Launch an independent, reviewed control using the upstream 9B runbook."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from scripts import ROOT
from scripts.paper.baseline import BASE_ENV
from scripts.paper.prepare import ARMS, selected, training_schedule
from check import settings

BOOK = ROOT / "tmax/runbook"


def configure(batch, arm, model, venv, checkpoints, work):
    cfg = settings()
    profile = "nebula-" + hashlib.sha256(str(work).encode()).hexdigest()[:12]
    base = batch / arm
    evaluation = batch / "inputs/eval.jsonl"
    n = len(selected(evaluation, "eval"))
    if arm != "base":
        seed = batch / "inputs/train.jsonl"
        rows = selected(seed, "train")
        live = base / "data/mix/live.jsonl"
        if [json.loads(line) for line in live.read_bytes().splitlines()] != [
            json.loads(line) for line in rows.values()
        ]:
            raise ValueError("live mix is not the reviewed starting state")
        frozen = json.loads((base / "experiment.json").read_text())["seed_mix"]["sha256"]
        if hashlib.sha256(seed.read_bytes()).hexdigest() != frozen:
            raise ValueError("the training input changed")
    dry = work != batch
    if dry and arm != "base":
        original = base
        base = work / arm
        base.mkdir()
        for item in ("bin", "data", "experiment.json"):
            (base / item).symlink_to(original / item)
    profile_path = BOOK / "profiles" / (profile + ".env")
    if arm != "base":
        if dry and profile_path.exists():
            raise FileExistsError(profile_path)
        if not profile_path.exists():
            profile_path.write_text(f"TRL_TT={ROOT}\n")
    # start.sh relaunches the trainer with env -i. Only a socket path crosses that boundary.
    overrides = dict(
        TRL_TT=ROOT, TRL_PROFILE=profile, TRL_BASE=base, TRL_VENV=venv, TRL_MODEL=model,
        TRL_CKPT_ROOT=checkpoints / arm, SWE_TB2_VAL_DATA=evaluation,
        SWE_VAL_SAMPLES=n, SWE_TRAIN_STEPS=300,
        TT_SANDBOX_BACKEND="rock", TT_ROCK_DOCKER_HOST=os.getenv("TT_ROCK_DOCKER_HOST", ""),
        SWE_RETUNE_AGENT="codex", EVOLVE_AGENT="codex", EVOLVE_AUDIT_AGENT="codex", EVOLVE_CLAUDE_USE_API_KEY=0,
        EVOLVE_CLAUDE_REFUSAL_ROUTE=0, EVOLVE_CODEX_WEB_SEARCH="", EVOLVE_CODEX_DRIVER="exec",
        SYNTH_ENV_FILE=ROOT / ".env", SYNTH_API_BASE=cfg["ART_API_BASE"],
        SYNTH_MODEL=cfg["ART_REWRITER_MODEL"], SYNTH_WIRE_API="responses",
        SYNTH_EFFORT=cfg["ART_EFFORT"], EVOLVE_CODEX_MODEL=cfg["ART_REWRITER_MODEL"],
        ART_RL_NO_SYSTEMD=1, WANDB_MODE="offline",
    )
    if os.getenv("ART_ROCM_OVERLAY"):
        overrides["ART_ROCM_OVERLAY"] = os.environ["ART_ROCM_OVERLAY"]
        # The paper's Hopper wrapper requires FlashAttention 3. Use the upstream native path on MI308X.
        overrides["SWE_GEN_BACKEND"] = "vllm_native"
    if arm != "base":
        overrides.update(training_schedule(batch))
    if arm == "base":
        # eval.sh uses one generator pool for validation, no dedicated eval actor.
        overrides.update(BASE_ENV)
    elif arm == "fixed":
        overrides.update(SWE_DATA_HOT_RELOAD=0, SWE_EVOLUTION_SIGNALS=0)
    elif arm == "qwen27b":
        # A local Responses provider serves the frozen author. Blind review stays on Codex.
        overrides.update(EVOLVE_MODEL_BY_KIND="agent=Qwen3.8-27B",
                         EVOLVE_QWEN_AUTHOR_URL=os.getenv("EVOLVE_QWEN_AUTHOR_URL", ""))
        if not dry and not overrides["EVOLVE_QWEN_AUTHOR_URL"]:
            raise SystemExit("Missing frozen Qwen3.8-27B author endpoint")
    runfile = work / (arm + ".run.env")
    with runfile.open("w") as f:
        print(". " + shlex.quote(str(BOOK / "recipes/qwen35_9b.env")), file=f)
        for key, value in overrides.items():
            print(key + "=" + shlex.quote(str(value)), file=f)
    return runfile, profile_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("arm", choices=("base", *ARMS))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    batch, model = a.batch.resolve(), a.model.resolve()
    if a.dry_run:
        with tempfile.TemporaryDirectory(dir=batch) as tmp:
            launch(a, batch, model, Path(tmp))
    else:
        launch(a, batch, model, batch)


def launch(a, batch, model, work):
    run, profile_path = configure(batch, a.arm, model, Path(sys.prefix),
                    (a.checkpoints or work / "checkpoints").resolve(), work)
    if not a.dry_run:
        if not list(model.glob("*.safetensors")):
            raise SystemExit("Model weights missing")
        pythonpath = os.pathsep.join(str(ROOT / d) for d in (".", "backbone/torchtitan/core", "evolve"))
        if os.getenv("ART_ROCM_OVERLAY"):
            pythonpath = os.pathsep.join((os.environ["ART_ROCM_OVERLAY"], pythonpath))
        subprocess.run([sys.executable, str(Path(__file__).with_name("runtime.py")), "--imports"],
                       env={**os.environ, "PYTHONPATH": pythonpath}, check=True)
    if a.arm == "base":
        command = [BOOK / "eval.sh", "--out", work / "base", "--data", batch / "inputs/eval.jsonl"]
    elif a.arm == "fixed":
        command = [BOOK / "launch_9b.sh"]
    else:
        command = [BOOK / "start.sh", run]
    if a.dry_run:
        command.append("--dry-run")
    env = {k: os.environ[k] for k in ("PATH","HOME","USER","LANG","TMPDIR") if k in os.environ}
    try:
        subprocess.run(["bash", "-ec", 'set -a; . "$1"; . "$2"; shift 2; exec bash "$@"',
                        "artrl", BOOK / "rltrain.env", run, *command], env=env, cwd=ROOT, check=True)
    finally:
        if a.dry_run and a.arm != "base":
            profile_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
