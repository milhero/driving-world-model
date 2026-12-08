"""Run records: one JSON file per run with everything needed to trace a number.

Every measurement that appears in a text of this project points to one of
these files. A record names the code version, the data it ran on, the machine
and the configuration next to the measured values.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy

SCHEMA_VERSION = 1
_REPO_DIR = Path(__file__).resolve().parent


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=_REPO_DIR, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def write_run_record(
    out_dir: Path,
    kind: str,
    config: dict,
    seed: int | None,
    metrics: dict,
    data_manifest_sha256: str | None,
    started_at: float,
) -> Path:
    """Writes a run record into ``out_dir`` and returns its path.

    ``started_at`` is the value of ``time.time()`` when the run began. The file
    name is ``<kind>-<UTC timestamp>-<commit7>.json``. An existing file is
    never overwritten.
    """
    now = time.time()
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    record = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "created_utc": datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": round(now - started_at, 3),
        "git_commit": commit,
        "git_dirty": bool(status) if status is not None else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "config": config,
        "seed": seed,
        "metrics": metrics,
        "data_manifest_sha256": data_manifest_sha256,
    }
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    stamp = datetime.fromtimestamp(now, UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{kind}-{stamp}-{commit[:7] if commit else 'nogit'}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.json"
    counter = 2
    while True:
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return path
        except FileExistsError:
            path = out_dir / f"{stem}-{counter}.json"
            counter += 1


def read_run_record(path: Path) -> dict:
    """Reads a run record and checks its schema version."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported run record schema {record.get('schema_version')!r}")
    return record
