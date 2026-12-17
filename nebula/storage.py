"""Stage verified paper inputs and completed exports via the mounted OSS bucket."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from check import ROOT, paper_inputs, settings


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(src, dst):
    # A failed copy is never marked complete. Reuse matching files only.
    dst.parent.mkdir(parents=True, exist_ok=True)
    sha = digest(src)
    if not dst.exists():
        shutil.copyfile(src, dst)
    if digest(dst) != sha:
        raise ValueError(f"incomplete or conflicting object: {dst}")
    return sha


def stage(data, prefix):
    train, evalset = paper_inputs(data)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "paper-inputs.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=2) as tar:
            control = data / "terminal-bench-2.1/tasks/cancel-async-tasks/solution/solve.sh"
            for path in (train.parent, evalset, control):
                tar.add(path, arcname=path.relative_to(data))
        dst = prefix / train.parent.name / digest(evalset) / digest(control) / archive.name
        # Recompression may change timestamps. Validate existing objects by digest.
        marker = dst.with_suffix(".sha256")
        if marker.exists():
            if digest(dst) != marker.read_text().strip():
                raise ValueError("existing OSS archive is corrupt")
        else:
            sha = publish(archive, dst)
            marker.write_text(sha + "\n")
        print(dst)


def restore(archive, data):
    if digest(archive) != archive.with_suffix(".sha256").read_text().strip():
        raise ValueError("OSS archive digest mismatch")
    data.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as tar:
        tar.extractall(data, filter="data")
    paper_inputs(data)
    print(data)


def checkpoint(src, dst):
    if not (src / ".metadata").is_file() or not list(src.glob("*.distcp")) or list(src.rglob("*.tmp")):
        raise ValueError("expected a complete native DCP step")
    if (dst / "checksums.json").exists():
        raise FileExistsError(dst)
    files = sorted(p for p in src.iterdir() if p.suffix == ".distcp") + [src / ".metadata"]
    checksums = {p.name: publish(p, dst / p.name) for p in files}
    (dst / "checksums.json").write_text(json.dumps(checksums, sort_keys=True) + "\n")
    print(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("stage")
    get = sub.add_parser("restore")
    get.add_argument("archive", type=Path)
    get.add_argument("data", type=Path)
    save = sub.add_parser("checkpoint")
    save.add_argument("arm", choices=["fixed", "evolve", "qwen27b"])
    save.add_argument("step", type=Path, help="complete, quiescent DCP step directory")
    args = parser.parse_args()
    cfg = settings()
    mount = Path(os.environ.get("ART_MOUNT", "/data/oss_bucket_0"))
    if not mount.is_dir():
        parser.error("mount the OSS bucket first")
    if args.action == "stage":
        if not cfg["ART_DATA_KEY"]:
            parser.error("set ART_DATA_KEY")
        stage((ROOT / cfg["ART_DATA"]).resolve(), mount / cfg["ART_DATA_KEY"])
    elif args.action == "restore":
        restore(args.archive, args.data)
    else:
        if not cfg["ART_OUTPUT_KEY"]:
            parser.error("set ART_OUTPUT_KEY")
        checkpoint(args.step, mount / cfg["ART_OUTPUT_KEY"] / args.arm / args.step.resolve().parent.name / args.step.name)
