"""Open a private ROCK socket on an allocated worker. No key in the job bundle or logs."""
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.request import urlopen

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from rock_host import connect, identity_file, project_key

OAEP = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=b"art-rock")


@contextmanager
def worker_socket(seconds):
    """The private key lives only in this process. Only the bridge receives the ROCK token."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="art-worker-") as folder:
        identity, pub = identity_file(Path(folder))
        key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        der = key.public_key().public_bytes(serialization.Encoding.DER,
                                            serialization.PublicFormat.SubjectPublicKeyInfo)
        print("ART_LEASE", pub, base64.b64encode(der).decode(), flush=True)
        link = Path("lease.url").read_text()
        for _ in range(100):
            with urlopen(link, timeout=20) as reply:
                packet = json.load(reply)
            if packet:
                break
            time.sleep(5)
        else:
            raise TimeoutError("controller did not return the lease")
        token = key.decrypt(base64.b64decode(packet.pop("sealed")), OAEP).decode()
        del key
        with connect(identity, Path("ssh_transport.py"), token, seconds, **packet) as endpoint:
            del token
            yield endpoint


def provision(receipt, channel, seconds, attach):
    """Controller reads ephemeral public keys via the authenticated scheduler log."""
    job = json.loads(receipt.read_text())
    cli = ["nebula-cli", "-j", job["project"], "task"]

    def status():
        info = subprocess.check_output(cli + ["get", job["job"], "--output", "json"], timeout=45)
        return json.loads(info)["task"]["status"]

    try:
        for _ in range(150):
            state = status()
            if state in ("failed", "killed", "success"):
                raise RuntimeError(f"job ended before requesting ROCK: {state}")
            if state == "running":
                log = subprocess.run(cli + ["logs", job["job"], "--container_id", "worker-0"],
                                     capture_output=True, text=True, timeout=45).stdout
                m = re.search(r"^ART_LEASE ([A-Za-z0-9+/=]+) ([A-Za-z0-9+/=]+)$", log, re.M)
                if m:
                    break
            time.sleep(6)
        else:
            raise TimeoutError("no worker public key")
        public = serialization.load_der_public_key(base64.b64decode(m[2]))
        lease = attach(m[1])
        sealed = public.encrypt(project_key().encode(), OAEP)
        channel.put({**lease, "sealed": base64.b64encode(sealed).decode()})
        transferred = False
        while True:
            try:
                if status() in ("failed", "killed", "success"):
                    break
                if not transferred and seconds > 600:
                    log = subprocess.run(cli + ["logs", job["job"], "--container_id", "worker-0", "--tail", "2000"],
                                         capture_output=True, text=True, timeout=45).stdout
                    if "ART_CONNECTED" in log:
                        channel.clean()
                        transferred = True
            except (subprocess.SubprocessError, json.JSONDecodeError):
                # A transient CLI outage must not close the live sandbox.
                pass
            time.sleep(30 if seconds > 600 else 8)
    finally:
        channel.clean()


if __name__ == "__main__":
    with worker_socket(600) as socket:
        image = Path("task.image").read_text()
        output = subprocess.check_output(["docker", "-H", socket, "run", "--rm", "--network", "none",
                                          "--entrypoint", "/bin/sh", image, "-c",
                                          "test -d /app/logs && echo READY"], text=True, timeout=180)
        if output.strip() != "READY":
            raise RuntimeError("TB2.1 image has no task inputs")
        print("ART_ROCK", json.dumps(dict(connected=True, task="log-summary-date-ranges")), flush=True)
