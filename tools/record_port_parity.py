"""Records how closely the TypeScript port agrees with the Python reference.

    python tools/record_port_parity.py --out <dir>

The tests of the port (``web/sim/test/parity.test.ts``) replay the golden
rollouts and probes of ``tests/golden/`` and hold the port to the tolerances
of ``tools/export_golden.py``. A passing test run says that the port is within
the tolerances. It does not say by how much. This tool runs the tests, takes
the differences they measured and writes them as a run record of kind
``port-parity``, together with the runtime that executed the port and a
checksum of the golden files.

The record is written only if the tests pass. It describes the runtime it ran
on and no other: a record from Node says nothing about the engine of a
browser.

The command needs Node and the installed packages of ``web/sim`` (``npm ci``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from dwm.runs import write_run_record
from tools import export_golden as golden

ROOT = Path(__file__).resolve().parents[1]
PORT_DIR = ROOT / "web" / "sim"
MEASURED_ENV = "DWM_PARITY_OUT"  # the tests of the port write what they measured to this file


def golden_sha256(folder: Path = golden.GOLDEN_DIR) -> str:
    """One checksum for the golden files: the SHA-256 of one line per file, in the order
    of the names, holding the name and the SHA-256 of the file."""
    lines = "".join(
        f"{path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
        for path in sorted(Path(folder).glob("*.json"))
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def run_port_tests(measured_path: Path) -> int:
    """Runs the tests of the port and returns their exit status."""
    npm = shutil.which("npm")
    if npm is None:
        print("npm was not found", file=sys.stderr)
        return 1
    env = {**os.environ, MEASURED_ENV: str(measured_path)}
    return subprocess.run([npm, "test"], cwd=PORT_DIR, env=env, check=False).returncode


def main(
    argv: list[str] | None = None, run_tests: Callable[[Path], int] = run_port_tests
) -> int:
    parser = argparse.ArgumentParser(description="Record the parity of the TypeScript port.")
    parser.add_argument("--out", required=True, type=Path, help="folder for the run record")
    args = parser.parse_args(argv)
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        measured_path = Path(tmp) / "measured.json"
        status = run_tests(measured_path)
        if status != 0:
            print(f"the tests of the port failed with status {status}", file=sys.stderr)
            return 1
        if not measured_path.exists():
            print("the tests of the port passed but measured nothing", file=sys.stderr)
            return 1
        measured = json.loads(measured_path.read_text(encoding="utf-8"))
    config = {
        "runtime": measured["runtime"],
        "golden_sha256": golden_sha256(),
        "tolerances": {
            "state": golden.STATE_TOLERANCE,
            "pixel_step": golden.PIXEL_STEP,
            "pixels_allowed": golden.PIXELS_ALLOWED,
            "pixels_touched_share": golden.PIXELS_TOUCHED_SHARE,
            "images_touched": golden.IMAGES_TOUCHED,
        },
    }
    metrics = {"rollouts": measured["rollouts"], "probes": measured["probes"]}
    record = write_run_record(args.out, "port-parity", config, None, metrics, None, started)
    for name, values in metrics["rollouts"].items():
        print(
            f"{name}: largest difference of a state {values['largest_state_difference']:.3g}, "
            f"{values['images_differing']} of {values['images']} images differ"
        )
    print(f"run record: {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
