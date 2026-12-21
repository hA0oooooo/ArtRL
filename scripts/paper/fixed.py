"""Fixed-seed paper arm. Run upstream DPPO and mirror the latest complete DCP off the worker."""
import json
import os
from pathlib import Path
import subprocess
import time

from baseline import LEASE_SECONDS, upload
from checkpoints import mirror, restore
from rock_bridge import worker_socket


def run():
    root = Path.cwd()
    out = root / "fixed"
    ckpts = root / "checkpoints"
    urls = json.loads(Path("dcp.urls").read_text())
    previous, slot = 0, 0
    if "resume" in urls:
        version = restore(ckpts, urls["resume"])
        previous = int(version.name.split("-")[1])
        print("ART_RESTORED", previous, flush=True)
    env = dict(os.environ, TRL_BASE=str(out), TRL_PROFILE="nebula", SWE_DATA_HOT_RELOAD="0",
               SWE_EVOLUTION_SIGNALS="0", ART_RL_NO_SYSTEMD="1", RL_OBSERVE_REWARDS="0",
               RL_TRACE_ROLLOUTS="0", RL_RECORD_FORENSICS="0", TRL_CKPT_MIRROR="0",
               TRL_CKPT_EXPORT="0")
    with worker_socket(LEASE_SECONDS) as socket:
        env["TT_ROCK_DOCKER_HOST"] = socket
        print("ART_CONNECTED", flush=True)
        with subprocess.Popen(["bash", "tmax/runbook/launch_9b.sh"], env=env) as proc:
            try:
                while True:
                    rc = proc.poll()
                    candidates = [int(p.parent.name[5:]) for p in ckpts.glob("step-*/.metadata")]
                    current = max(candidates, default=0)
                    if current > previous:
                        result = mirror(ckpts / f"step-{current}", urls[str(slot)])
                        print("ART_DCP", json.dumps(dict(step=current, slot=slot,
                              parts=len(result["parts"]))), flush=True)
                        slot, previous = 1 - slot, current
                        upload(out)
                    if rc is not None:
                        break
                    time.sleep(30)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                if out.exists():
                    upload(out)
        if rc != 0 or previous != int(env["SWE_TRAIN_STEPS"]):
            raise RuntimeError(f"training exit={rc}, last mirrored step={previous}")
        print("ART_FIXED", json.dumps(dict(last_step=previous)), flush=True)


if __name__ == "__main__":
    run()
