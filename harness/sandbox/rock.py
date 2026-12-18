"""ArtRL sandbox on a ROCK Docker host, via a private SSH-forwarded socket."""
import asyncio
import base64
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import shlex
import tarfile
import uuid

from harness.sandbox.base import SandboxIssueTracker


def build_archive(dockerfile, context):
    """Send only the declared build inputs. Never include the controller's cwd."""
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        add("Dockerfile", dockerfile.encode())
        for name, data in sorted((context or {}).items()):
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or str(path) in (".", "Dockerfile"):
                raise ValueError(f"invalid build input: {name}")
            add(str(path), base64.b64decode(data, validate=True))
    return stream.getvalue()


class RockSandbox:
    def __init__(self, image, *, dockerfile=None, build_context=None, cpu=None, memory=None,
                 disk_gb=None, issue_tracker=None, failure_diagnostics_dir=None, labels=None,
                 network_block_all=False):
        self.host = os.environ["TT_ROCK_DOCKER_HOST"]
        if not self.host.startswith("unix:///"):
            raise ValueError("expected a private forwarded Docker socket")
        self.image = image
        self.dockerfile = dockerfile
        self.context = build_context
        self.cpu = cpu or int(os.getenv("TT_DAYTONA_CPU", "2"))
        self.memory = memory or int(os.getenv("TT_DAYTONA_MEM_GB", "4"))
        self.network = "none" if network_block_all else os.getenv("TT_ROCK_NETWORK", "bridge")
        if self.network not in ("bridge", "none"):
            raise ValueError("expected bridge or none")
        self.issue_tracker = issue_tracker or SandboxIssueTracker()
        self.sandbox_id = "artrl-" + uuid.uuid4().hex
        # Standard overlay2 on ROCK has no per-container disk quota.
        self.allocated_disk_gb = None
        self.requested_disk_gb = disk_gb

    async def _docker(self, *args, data=b"", timeout=120, check=True):
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_CONFIG")}
        proc = await asyncio.create_subprocess_exec(
            "docker", "--host", self.host, *args, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(data), timeout)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        stdout, stderr = out.decode(errors="replace"), err.decode(errors="replace")
        if proc.returncode and (check or proc.returncode == 125 or
                stderr.startswith(("Error response from daemon:", "Cannot connect to the Docker daemon"))):
            raise RuntimeError(f"ROCK docker {args[0]} exited {proc.returncode}: {stderr[-800:]}")
        return proc.returncode, stdout, stderr

    async def build(self):
        archive = build_archive(self.dockerfile, self.context)
        self.image = "artrl-task:" + hashlib.sha256(archive).hexdigest()
        await self._docker("build", "-q", "-t", self.image, "-", data=archive,
                           timeout=int(os.getenv("TT_DAYTONA_CREATE_TIMEOUT", "900")))
        return self.image

    async def __aenter__(self):
        if self.dockerfile:
            await self.build()
        try:
            await self._docker("run", "-d", "--name", self.sandbox_id, "--network", self.network,
                               "--cpus", str(self.cpu), "--memory", f"{self.memory}g",
                               "--entrypoint", "/bin/sh", self.image, "-c", "exec sleep infinity",
                               timeout=300)
        except BaseException:
            await self._docker("rm", "-f", self.sandbox_id, check=False)
            raise
        return self

    async def __aexit__(self, *exc):
        await asyncio.shield(self._docker("rm", "-f", self.sandbox_id))

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        args = ["exec", "-i", "-u", user or "root"]
        for key, value in (env or {}).items():
            args.extend(["-e", f"{key}={value}"])
        # Keep long commands off argv, including the commands that inspect processes.
        return await self._docker(*args, self.sandbox_id, "timeout", "-k", "5",
                                  str(timeout), "bash", "-s", data=cmd.encode(),
                                  timeout=timeout + 15, check=check)

    async def write_file(self, sandbox_path, content, *, user="root"):
        if isinstance(content, Path):
            content = content.read_bytes()
        if isinstance(content, str):
            content = content.encode()
        path = shlex.quote(sandbox_path)
        parent = shlex.quote(str(PurePosixPath(sandbox_path).parent))
        cmd = f"mkdir -p -- {parent} && cat > {path}"
        if user and user != "root":
            cmd += f" && chown {shlex.quote(user)}: {path}"
        await self._docker("exec", "-i", "-u", "root", self.sandbox_id, "sh", "-c", cmd, data=content)

    async def read_file(self, sandbox_path, *, user="root"):
        rc, out, _ = await self._docker("exec", "-u", "root", self.sandbox_id,
                                         "cat", "--", sandbox_path, check=False)
        return out if rc == 0 else ""
