"""Run records: one JSON file per run with everything needed to trace a number.

Every measurement that appears in a text of this project points to one of
these files. A record names the code version, the data it ran on, the machine
and the configuration next to the measured values.
"""

from __future__ import annotations

import json
import math
import platform
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy

SCHEMA_VERSION = 1
# Folders of the checkout that hold results. A file there is not a change of the code.
OUTPUT_FOLDERS = ("results/", "data_cards/")
_SOURCE_FILE = Path(__file__).resolve()
_KIND = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _git(*args: str) -> str | None:
    """Output of a git command in the checkout this code is tracked in, else None."""
    try:
        # Only a repository that tracks this very file describes the code that runs. An
        # installed copy inside some other checkout must not borrow that checkout's commit.
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", _SOURCE_FILE.name],
            cwd=_SOURCE_FILE.parent, check=True, capture_output=True,
        )
        out = subprocess.run(
            ["git", *args], cwd=_SOURCE_FILE.parent, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def source_state() -> dict:
    """Commit of the checkout this code runs from, and whether the package differs from it.

    ``dirty`` is True when a file of the package has uncommitted changes or is
    not tracked. Both values are None when the code does not run from a git
    checkout.
    """
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", ".")  # the folder of this package
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _checkout_dirty() -> bool | None:
    """Whether the checkout has an uncommitted change or an untracked file outside of
    the output folders. None when the code does not run from a git checkout."""
    status = _git("status", "--porcelain")
    if status is None:
        return None
    for line in status.splitlines():
        path = line.strip().split(maxsplit=1)[-1].strip('"')
        if not path.startswith(OUTPUT_FOLDERS):
            return True
    return False


def _strict(value):
    """``value`` with every number that is not finite replaced by "nan", "inf" or "-inf".

    JSON has no such numbers, and a file with ``NaN`` in it cannot be read
    by a strict parser.
    """
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_strict(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def shown_path(path: Path | str, home: Path | None = None) -> str:
    """``path`` as a record names it: below the home folder as ``~/...``.

    Records are published, and the home folder carries the name of the person
    whose machine ran the work.
    """
    path = Path(path)
    home = Path.home() if home is None else Path(home)
    try:
        inside = path.relative_to(home)
    except ValueError:
        return str(path)
    return f"~/{inside.as_posix()}" if inside.parts else "~"


def write_run_record(
    out_dir: Path,
    kind: str,
    config: dict,
    seed: int | None,
    metrics: dict,
    data_manifest_sha256: str | None,
    started_at: float,
    *,
    environment: dict | None = None,
) -> Path:
    """Writes a run record into ``out_dir`` and returns its path.

    ``git_dirty`` says whether the checkout differed from its commit, not
    counting files in the output folders ``results/`` and ``data_cards/``.

    ``started_at`` is the value of ``time.time()`` when the run began. The file
    name is ``<kind>-<UTC timestamp>-<commit7>.json``. An existing file is
    never overwritten. ``kind`` consists of lower-case letters, digits and
    single hyphens. Numbers that are not finite are written as text.
    ``environment`` names what else the numbers depend on, such as the version
    of a library or the device a model ran on; it is left out when not given.
    """
    if not _KIND.fullmatch(kind):
        raise ValueError(f"kind must look like 'baseline-copy-last-frame', got {kind!r}")
    now = time.time()
    commit = _git("rev-parse", "HEAD")
    record = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "created_utc": datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": round(now - started_at, 3),
        "git_commit": commit,
        "git_dirty": _checkout_dirty(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "config": _strict(config),
        "seed": seed,
        "metrics": _strict(metrics),
        "data_manifest_sha256": data_manifest_sha256,
    }
    if environment is not None:
        record["environment"] = _strict(environment)
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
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
