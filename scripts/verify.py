"""Read a local SHA256SUMS without rewriting historical files or following external links."""

import argparse
import hashlib
from pathlib import Path

from scripts.paths import BATCH, OUTPUT


def verify(root):
    root = root.resolve()
    # The frozen manifest keeps two relative links to sibling experiment directories.
    scope = OUTPUT.resolve() if root.parent == (OUTPUT / "archive").resolve() else root
    manifest = root / "SHA256SUMS"
    records = manifest.read_text().splitlines()
    for line in records:
        expected, name = line.split("  ", 1)
        path = root / name
        if not path.resolve().is_relative_to(scope):
            raise ValueError(f"file outside archive: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
    print(f"{root.name}: {len(records)} files OK, manifest SHA-256 {hashlib.sha256(manifest.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=OUTPUT / "archive" / BATCH)
    verify(parser.parse_args().root)
