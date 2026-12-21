"""Mirror complete native DCP files, including optimizer and controller state, to scoped OSS objects."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

CHUNK = 1024**3


def signed(channel, slot, count, *, write):
    """The controller signs only the files in this run's selected slot."""
    from launch import oss

    def link(name):
        obj = channel.spec(f"{slot}/{name}")
        req = (oss.PutObjectRequest(**obj, content_type="application/octet-stream") if write
               else oss.GetObjectRequest(**obj))
        return channel.client.presign(req, expires=timedelta(hours=40)).url

    return dict(manifest=link("manifest.json"), parts=[link(f"{i:03d}") for i in range(count)])


def put(url, data):
    request = Request(url, method="PUT", data=data, headers={"Content-Type": "application/octet-stream"})
    with urlopen(request, timeout=600) as response:
        if response.status != 200:
            raise OSError(f"OSS upload failed with {response.status}")


def mirror(step, urls):
    """Write the inactive slot. Its manifest is the commit record, written last."""
    if not (step / ".metadata").is_file() or any(step.rglob("*.tmp")):
        raise ValueError("incomplete DCP")
    manifest = dict(step=int(step.name.removeprefix("step-")), files=[], parts=[])
    for path in sorted(step.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        entry = dict(name=path.relative_to(step).as_posix(), size=path.stat().st_size, parts=[])
        with path.open("rb") as src:
            while chunk := src.read(CHUNK):
                index = len(manifest["parts"])
                put(urls["parts"][index], chunk)
                entry["parts"].append(index)
                manifest["parts"].append(hashlib.sha256(chunk).hexdigest())
        manifest["files"].append(entry)
    put(urls["manifest"], json.dumps(manifest).encode())
    return manifest


def restore(folder, urls):
    with urlopen(urls["manifest"], timeout=60) as response:
        manifest = json.load(response)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"step-{int(manifest['step'])}"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        for entry in manifest["files"]:
            path = root / entry["name"]
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("invalid checkpoint path")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as dest:
                for index in entry["parts"]:
                    with urlopen(urls["parts"][index], timeout=600) as response:
                        data = response.read()
                    if hashlib.sha256(data).hexdigest() != manifest["parts"][index]:
                        raise ValueError("checkpoint part mismatch")
                    dest.write(data)
                if dest.tell() != entry["size"]:
                    raise ValueError("incomplete checkpoint")
        if not (root / ".metadata").is_file():
            raise ValueError("missing DCP metadata")
        os.rename(root, target)
    return target
