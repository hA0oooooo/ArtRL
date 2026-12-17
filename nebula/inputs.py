"""Stage read-only, expiring OSS model inputs without passing OSS keys to the scheduler."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import hashlib


def manifest(uri, out, lifetime="2h"):
    prefix = uri.rstrip("/") + "/"
    listing = subprocess.check_output(["ossutil", "ls", prefix], text=True)
    entries = {}
    for line in listing.splitlines():
        left, sep, name = line.partition(prefix)
        if not sep or "/" in name or not name.endswith((".json", ".safetensors", ".jinja", "merges.txt")):
            continue
        fields = left.split()
        entries[name] = dict(size=int(fields[-3]), etag=fields[-1])
    if not {"config.json", "tokenizer.json", "model.safetensors.index.json"} <= entries.keys():
        raise ValueError("incomplete model directory")
    for name, entry in entries.items():
        output = subprocess.check_output(["ossutil", "presign", prefix + name,
                                          "--expires-duration", lifetime], text=True)
        entry["url"] = next(line.strip() for line in output.splitlines() if line.startswith("https://"))
    with os.fdopen(os.open(out, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600), "w") as stream:
        json.dump(entries, stream)


def download(path, dest):
    entries = json.loads(path.read_text())
    dest.mkdir(mode=0o700, parents=True)

    def copy(name):
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("unexpected model filename")
        item = entries[name]
        req = urllib.request.Request(item["url"], headers={"If-Match": '"' + item["etag"] + '"'})
        for attempt in range(3):
            try:
                checksum = hashlib.md5(usedforsecurity=False) if "-" not in item["etag"] else None
                with urllib.request.urlopen(req, timeout=120) as response, (dest / name).open("wb") as f:
                    while data := response.read(8 * 1024 * 1024):
                        f.write(data)
                        if checksum is not None:
                            checksum.update(data)
                    if (f.tell() != item["size"] or response.headers["ETag"].strip('"') != item["etag"]
                            or (checksum is not None and checksum.hexdigest().upper() != item["etag"])):
                        raise ValueError("unexpected object length or checksum")
                if name.endswith(".safetensors"):
                    print("SHARD_OK", name, item["size"], flush=True)
                return
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"download {name}: {type(exc).__name__} {getattr(exc, 'code', '')}") from None
                time.sleep(2 + attempt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(copy, entries))
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if shards != {n for n in entries if n.endswith(".safetensors")}:
        raise ValueError("shard set differs from index")
    print("MODEL_DOWNLOAD_OK", len(shards), sum(v["size"] for v in entries.values()), flush=True)
