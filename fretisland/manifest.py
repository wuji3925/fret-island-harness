"""Record a read-only run manifest for comparison after blind inference."""

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from .session import canonical, load


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _snapshot(folder, manifest):
    base = Path(folder).resolve()
    if not base.is_dir() or Path(manifest).resolve().is_relative_to(base):
        raise ValueError("Choose a run folder and a manifest outside it")
    paths = {}
    for path in sorted(base.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(base):
            raise ValueError("Use a self-contained run without links")
        if path.is_file():
            paths[path.relative_to(base).as_posix()] = fingerprint(path)
    if not paths:
        raise ValueError("Nothing to seal")
    return paths


def seal(folder, manifest):
    paths = _snapshot(folder, manifest)
    info = dict(utc=datetime.now(timezone.utc).isoformat(), sha256=paths)
    with Path(manifest).open("x", encoding="utf8", newline="\n") as f:
        f.write(canonical(info) + "\n")
    return dict(files=len(paths), sha256=fingerprint(Path(manifest)))


def verify(folder, manifest):
    current = _snapshot(folder, manifest)
    record = load(manifest)
    if current != record["sha256"]:
        changed = sorted(
            k
            for k in set(current) | set(record["sha256"])
            if current.get(k) != record["sha256"].get(k)
        )
        raise ValueError("File set or content changed: " + ", ".join(changed[:5]))
    return dict(files=len(current), sha256=fingerprint(Path(manifest)))
