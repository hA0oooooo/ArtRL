"""Provide a private Docker client over the Harbor-RSI ROCK transport."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager


def project_key():
    from check import settings

    key = os.environ.get("ROCK_API_KEY") or settings().get("ART_ROCK_API_KEY")
    if key:
        return key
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


def identity_file(folder):
    identity = folder / "id"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", identity], check=True)
    return identity, identity.with_suffix(".pub").read_text().split()[1]


def bootstrap(pub, seconds):
    """Use the image's Docker/sshd initialization and bind long jobs to the ROCK lease."""
    command = f"echo 'ssh-ed25519 {pub}' >/tmp/client.pub && export RSI_ROCK_PUBLIC_KEY_FILE=/tmp/client.pub && "
    if seconds <= 3600:
        return command + "sh /opt/harbor-rsi/start_host.sh"
    # The shared CLI is for one-hour probes. Use its authenticated gateway as a library.
    gateway = "from ssh_transport import web,gateway_app; web.run_app(gateway_app(2233),host='0.0.0.0',port=8080)"
    return (command + "cd /opt/harbor-rsi && "
            "sed '/^nohup python3 /,$d' start_host.sh > /tmp/init-docker.sh && "
            "sh /tmp/init-docker.sh && "
            f"(nohup timeout {seconds} python3 -B -c {shlex.quote(gateway)} "
            ">run/gateway.log 2>&1 </dev/null & echo $! >run/gateway.pid)")


def client_command(transport, ready, seconds):
    if seconds <= 3600:
        return [sys.executable, "-B", transport, "--mode", "client", "--ready-file", ready,
                "--wall-seconds", str(seconds)]
    client = """import asyncio, signal, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from ssh_transport import serve_client
signal.alarm(int(sys.argv[3]))
asyncio.run(serve_client(SimpleNamespace(port=0, ready_file=Path(sys.argv[2]))))
"""
    return [sys.executable, "-B", "-c", client, transport.resolve().parent, ready, str(seconds)]


@contextmanager
def allocate(seconds, rsi=None):
    if not 0 < seconds <= 36 * 3600:
        raise ValueError("ROCK lease must be between 1 second and 36 hours")
    rsi = rsi or Path(__file__).resolve().parents[2] / "Harbor-RSI"
    cfg = json.loads((rsi / "config/exps/rock-harbor-v2.json").read_text())
    transport = rsi / "scripts/rock/ssh_transport.py"
    if not transport.is_file():
        raise FileNotFoundError(transport)
    for field in ("cpus", "memory_gib", "disk_gib"):
        cfg[field] = int(os.getenv("ART_ROCK_" + field.upper(), cfg[field]))
    with ExitStack() as stack:
        reply = rock("start", "--cluster", cfg["cluster"], "--image", cfg["image"],
                     "--cpus", str(cfg["cpus"]), "--memory", str(cfg["memory_gib"]),
                     "--disk", str(cfg["disk_gib"]), "--auto-clear", str(seconds), "--output", "json")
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

        def attach(pub):
            if not re.fullmatch(r"[A-Za-z0-9+/=]{60,120}", pub):
                raise ValueError("invalid ephemeral SSH public key")
            rock(sid, "exec", bootstrap(pub, seconds))
            reply = rock(sid, "exec", "cat /opt/harbor-rsi/run/ssh_host_ed25519_key.pub")
            match = re.search(r"ssh-ed25519 [A-Za-z0-9+/=]{60,}", reply)
            if not match:
                raise RuntimeError("ROCK host key missing")
            return dict(sid=sid, cluster=cfg["cluster"], host_key=match.group())

        yield attach


@contextmanager
def connect(identity, transport, key, seconds, *, sid, cluster, host_key):
    folder = identity.parent
    with ExitStack() as stack:
        ready = folder / "ready"
        bridge = subprocess.Popen(client_command(transport, ready, seconds),
                                   env={**os.environ, "RSI_ROCK_SANDBOX_ID": sid,
                                       "RSI_ROCK_CLUSTER": cluster, "ROCK_API_KEY": key})
        stack.callback(terminate, bridge)
        wait_for(bridge, ready)
        port = str(json.loads(ready.read_text())["port"])
        known = folder / "known_hosts"
        known.write_text(f"[127.0.0.1]:{port} {host_key}\n")
        socket = folder / "docker.sock"
        ssh = subprocess.Popen(["ssh", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=20", "-F", "/dev/null", "-N", "-i", identity, "-p", port,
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



@contextmanager
def host(rsi=None, seconds=3600):
    endpoint = os.getenv("TT_ROCK_DOCKER_HOST")
    if endpoint:
        yield endpoint
        return
    rsi = rsi or Path(__file__).resolve().parents[2] / "Harbor-RSI"
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="artrl-") as tmp:
        identity, pub = identity_file(Path(tmp))
        with allocate(seconds, rsi) as attach:
            with connect(identity, rsi / "scripts/rock/ssh_transport.py", project_key(), seconds, **attach(pub)) as uri:
                yield uri
