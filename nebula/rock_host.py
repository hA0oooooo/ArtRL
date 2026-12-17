"""Run one bounded check on a fresh ROCK host using the Harbor-RSI transport."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager


def project_key():
    if os.environ.get("ROCK_API_KEY"):
        return os.environ["ROCK_API_KEY"]
    path = Path(os.environ.get("ART_ROCK_KEY_FILE", "~/.config/art-rl/rock.key")).expanduser()
    return path.read_text().strip()


def rock(*args):
    return subprocess.check_output(["rockcli", "sandbox", *args], text=True, timeout=180,
                                   env={**os.environ, "ROCK_API_KEY": project_key()})


def close_host(sid):
    rock(sid, "stop")
    for _ in range(15):
        result = rock(sid, "status", "--output", "json")
        if json.loads(result)["state"] == "stopped":
            print("ROCK stopped", flush=True)
            return
        time.sleep(2)
    raise RuntimeError(f"check ROCK status for {sid}")


def terminate(p):
    if p.poll() is None:
        p.terminate()
        p.wait(timeout=10)


def wait_for(proc, file):
    for _ in range(150):
        if proc.poll() is not None:
            raise RuntimeError("ROCK tunnel exited during setup")
        if file.exists():
            return
        time.sleep(.2)
    raise TimeoutError("ROCK tunnel did not become ready")


@contextmanager
def host(rsi):
    cfg = json.loads((rsi / "config/exps/rock-harbor-v2.json").read_text())
    transport = rsi / "scripts/rock/ssh_transport.py"
    if not transport.is_file():
        raise FileNotFoundError(transport)
    key = project_key()
    for field in ("cpus", "memory_gib", "disk_gib"):
        cfg[field] = int(os.getenv("ART_ROCK_" + field.upper(), cfg[field]))
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="artrl-") as tmp, ExitStack() as stack:
        folder = Path(tmp)
        identity = folder / "id"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", identity], check=True)
        reply = rock("start", "--cluster", cfg["cluster"], "--image", cfg["image"],
                     "--cpus", str(cfg["cpus"]), "--memory", str(cfg["memory_gib"]),
                     "--disk", str(cfg["disk_gib"]), "--auto-clear", "900", "--output", "json")
        match = re.search(r'"(?:sandboxId|sandbox_id|id)"\s*:\s*"([A-Za-z0-9_-]{16,128})"', reply)
        if not match:
            raise RuntimeError(f"no sandbox ID returned, fields: {list(json.loads(reply))}")
        sid = match.group(1)
        stack.callback(close_host, sid)
        print("ROCK created", sid, flush=True)
        deadline = time.monotonic() + 300
        previous = None
        while time.monotonic() < deadline:
            status = rock(sid, "status", "--output", "json")
            record = json.loads(status)
            if record.get("isAlive"):
                break
            state = record["state"], {k:v.get("status") for k,v in (record.get("stages") or {}).items()}
            if state != previous:
                print(state, flush=True)
                previous = state
            if record["state"] in ("stopping", "stopped"):
                raise RuntimeError("ROCK stopped before reaching alive")
            time.sleep(6)
        else:
            raise TimeoutError("ROCK not alive")
        pub = identity.with_suffix(".pub").read_text().split()[1]
        rock(sid, "exec", f"echo 'ssh-ed25519 {pub}' >/tmp/client.pub && "
                     "RSI_ROCK_PUBLIC_KEY_FILE=/tmp/client.pub sh /opt/harbor-rsi/start_host.sh")
        reply = rock(sid, "exec", "cat /opt/harbor-rsi/run/ssh_host_ed25519_key.pub")
        match = re.search(r"ssh-ed25519 [A-Za-z0-9+/=]{60,}", reply)
        if not match:
            raise RuntimeError("ROCK host key missing")
        ready = folder / "ready"
        bridge = subprocess.Popen([sys.executable, "-B", transport, "--mode", "client",
                                   "--ready-file", ready, "--wall-seconds", "900"],
                                  env={**os.environ, "RSI_ROCK_SANDBOX_ID": sid,
                                       "RSI_ROCK_CLUSTER": cfg["cluster"], "ROCK_API_KEY": key})
        stack.callback(terminate, bridge)
        wait_for(bridge, ready)
        port = str(json.loads(ready.read_text())["port"])
        known = folder / "known_hosts"
        known.write_text(f"[127.0.0.1]:{port} {match.group()}\n")
        socket = folder / "docker.sock"
        ssh = subprocess.Popen(["ssh", "-o", "LogLevel=ERROR", "-F", "/dev/null", "-N", "-i", identity, "-p", port,
                                "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                                "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known}",
                                "-o", "ExitOnForwardFailure=yes", "-L", f"{socket}:127.0.0.1:2375",
                                "harbor@127.0.0.1"])
        stack.callback(terminate, ssh)
        wait_for(ssh, socket)
        endpoint = f"unix://{socket}"
        subprocess.run(["docker", "-H", endpoint, "version", "--format", "{{.Server.Version}}"],
                       check=True, timeout=20)
        yield endpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rsi", type=Path, required=True)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    with host(args.rsi.resolve()) as endpoint:
        env = dict(os.environ, TT_SANDBOX_BACKEND="rock", TT_ROCK_DOCKER_HOST=endpoint)
        env.pop("ROCK_API_KEY", None)
        env.pop("ART_ROCK_KEY_FILE", None)
        subprocess.run(args.command, env=env, check=True, timeout=720)
