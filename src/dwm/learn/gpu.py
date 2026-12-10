"""The check before a training run takes the GPU.

    python -m dwm.learn.gpu --until 2026-12-11T07:00+01:00

One card is shared by the trainings of several projects, and two processes
that use CUDA at the same time can bring each other down. A run therefore
starts on the GPU only inside ``claim``, which refuses, with every reason at
once, when

- ``nvidia-smi`` cannot be read,
- another process is listed as using the GPU,
- more memory is in use than an idle card shows (``IDLE_MEMORY_MIB``, or
  the value of ``DWM_GPU_IDLE_MEMORY_MIB`` on a machine whose idle card
  shows more or less), or the card is busy (``BUSY_UTILIZATION_PCT``), which
  also catches a process that ``nvidia-smi`` does not list,
- a running process matches a pattern of the local list
  ``~/.config/dwm/gpu-blockers`` (or the file named by ``DWM_GPU_BLOCKERS``):
  one regular expression per line, matched against the command line, for
  trainings of other projects on this machine that also run between their
  GPU phases; if patterns are set but the processes cannot be listed, the
  start is refused as well,
- less than ``min_seconds`` are left until the deadline, or
- another training of this project holds the lock file.

The deadline is when the GPU has to be free again. The training loop pauses
in time for it (``dwm.learn.loop``).

Under WSL2 a process that has loaded CUDA keeps ``/dev/dxg`` open even when
it computes on the CPU only, so open device files are not used as a sign.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

IDLE_MEMORY_MIB = 1024.0  # default, with room above an idle card; see the module
BUSY_UTILIZATION_PCT = 20.0
MIN_SECONDS = 600.0
DEFAULT_LOCK = Path.home() / ".cache" / "dwm" / "gpu.lock"
DEFAULT_PATTERNS = Path(
    os.environ.get("DWM_GPU_BLOCKERS", Path.home() / ".config" / "dwm" / "gpu-blockers")
)
_QUERY_GPU = ["--query-gpu=memory.used,memory.total,utilization.gpu"]
_QUERY_APPS = ["--query-compute-apps=pid,process_name,used_memory"]
_FORMAT = ["--format=csv,noheader,nounits"]


class GpuBusyError(RuntimeError):
    """The GPU must not be used now. The message names every reason."""


class GpuReading(NamedTuple):
    memory_used_mib: float
    utilization_pct: float
    processes: tuple[tuple[int, str], ...]  # processes listed as using the GPU


def parse_nvidia_smi(gpu_text: str, apps_text: str) -> GpuReading:
    """A reading from the two queries of ``read_nvidia_smi``; with several cards, the busiest."""
    rows = [line.split(",") for line in gpu_text.splitlines() if line.strip()]
    if not rows:
        raise ValueError("nvidia-smi listed no GPU")
    memory = max(float(row[0]) for row in rows)
    utilization = max(float(row[2]) for row in rows)
    processes = []
    for line in apps_text.splitlines():
        if line.strip():
            fields = [field.strip() for field in line.split(",")]
            processes.append((int(fields[0]), fields[1]))
    return GpuReading(memory, utilization, tuple(processes))


def read_nvidia_smi() -> GpuReading | None:
    """The state of the GPU, or None if ``nvidia-smi`` is missing or fails."""
    try:
        texts = [
            subprocess.run(
                ["nvidia-smi", *query, *_FORMAT],
                check=True, capture_output=True, text=True, timeout=20,
            ).stdout
            for query in (_QUERY_GPU, _QUERY_APPS)
        ]
        return parse_nvidia_smi(*texts)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def parse_process_list(text: str) -> list[tuple[int, str]]:
    """Pairs of process id and command line from ``ps -eo pid=,args=``."""
    found = []
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            found.append((int(parts[0]), parts[1]))
    return found


def process_list() -> list[tuple[int, str]] | None:
    """Every running process with its command line; None if ``ps`` is missing or fails."""
    try:
        out = subprocess.run(
            ["ps", "-eo", "pid=,args="], check=True, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_process_list(out.stdout)


def idle_threshold_mib() -> float:
    """The most memory an idle card of this machine shows, read when called."""
    return float(os.environ.get("DWM_GPU_IDLE_MEMORY_MIB", IDLE_MEMORY_MIB))


def read_patterns(path: Path) -> list[re.Pattern]:
    """The local list of patterns; none if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    patterns = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if line and not line.startswith("#"):
            try:
                patterns.append(re.compile(line))
            except re.error as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
    return patterns


def reasons_not_to_start(
    reading: GpuReading | None,
    processes: list[tuple[int, str]] | None,
    patterns: list[re.Pattern],
    *,
    own_pid: int,
    deadline: float,
    now: float,
    min_seconds: float = MIN_SECONDS,
    idle_memory_mib: float = IDLE_MEMORY_MIB,
) -> list[str]:
    """Every reason why a run must not take the GPU now; empty if it may."""
    reasons = []
    if reading is None:
        reasons.append("nvidia-smi cannot be read, so the GPU cannot be checked")
    else:
        others = [(pid, name) for pid, name in reading.processes if pid != own_pid]
        if others:
            listed = ", ".join(f"{pid} ({name})" for pid, name in others)
            reasons.append(f"processes on the GPU: {listed}")
        if reading.memory_used_mib > idle_memory_mib:
            reasons.append(
                f"{reading.memory_used_mib:.0f} MiB of GPU memory in use "
                f"(idle is below {idle_memory_mib:.0f})"
            )
        if reading.utilization_pct >= BUSY_UTILIZATION_PCT:
            reasons.append(f"the GPU is {reading.utilization_pct:.0f} % busy")
    if processes is None:
        if patterns:
            reasons.append("the process list cannot be read, so the local list cannot be checked")
    else:
        for pid, args in processes:
            if pid != own_pid and any(p.search(args) for p in patterns):
                reasons.append(f"process {pid} is on the local list: {args}")
    left = deadline - now
    if left < min_seconds:
        reasons.append(
            f"the deadline leaves {max(left, 0.0) / 60:.0f} min, at least "
            f"{min_seconds / 60:.0f} min are needed"
        )
    return reasons


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """Holds the lock of this project's trainings; the system frees it when the process ends."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as handle:
        try:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise GpuBusyError(f"another training of this project holds the lock {path}") from error
        yield


@contextmanager
def claim(
    deadline: float,
    *,
    min_seconds: float = MIN_SECONDS,
    lock_path: Path | None = None,
    patterns_path: Path | None = None,
    idle_memory_mib: float | None = None,
    reader: Callable[[], GpuReading | None] | None = None,
    lister: Callable[[], list[tuple[int, str]] | None] | None = None,
    now: Callable[[], float] = time.time,
) -> Iterator[None]:
    """Holds the GPU for this process, or raises ``GpuBusyError`` with every reason."""
    if idle_memory_mib is None:
        idle_memory_mib = idle_threshold_mib()
    with _exclusive(lock_path or DEFAULT_LOCK):
        reasons = reasons_not_to_start(
            (reader or read_nvidia_smi)(),
            (lister or process_list)(),
            read_patterns(patterns_path or DEFAULT_PATTERNS),
            own_pid=os.getpid(),
            deadline=deadline,
            now=now(),
            min_seconds=min_seconds,
            idle_memory_mib=idle_memory_mib,
        )
        if reasons:
            raise GpuBusyError("; ".join(reasons))
        yield


def _aware_time(text: str) -> datetime:
    when = datetime.fromisoformat(text)
    if when.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{text!r} has no time zone, such as +01:00")
    return when


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="May a training take the GPU now?")
    parser.add_argument("--until", required=True, type=_aware_time, help="ISO time with zone")
    parser.add_argument("--min-minutes", type=float, default=MIN_SECONDS / 60)
    args = parser.parse_args(argv)
    try:
        with claim(args.until.timestamp(), min_seconds=args.min_minutes * 60):
            pass
    except GpuBusyError as error:
        print("GPU not free:")
        for reason in str(error).split("; "):
            print(f"  {reason}")
        return 1
    print(f"GPU free until {args.until.isoformat()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
