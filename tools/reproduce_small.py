"""Reruns the data path of this repository in small, from nothing.

    python tools/reproduce_small.py [--episodes N] [--out <dir>]
                                    [--expected <file>] [--write-expected]

The run builds the first episodes of every split, checks the result with the
guard and computes both baselines on the validation split. It then trains a
small state reader on the CPU for ``READER_STEPS`` steps on ``train`` and
measures it on ``val``. Without ``--out`` the data goes to a temporary folder
that is removed afterwards. Without PyTorch the state reader is left out.

The run then compares what it measured with the values stored in
``tools/reproduce_small.expected.json``: per split the number of frames, the
shares of frames beside the road and of takeover steps and the mean speed,
per horizon both baselines on ``val``, and the measures of the state reader
with the outcome of its two probes. The small reader trains too briefly to
learn motion: it reads speed mostly from single frames, so both probes fail
here. The comparison checks that the path gives the same numbers, not that
the reader is good. The stored values were written on one machine, with the
version of PyTorch they name. Another operating system gives numbers that differ in the last
digit, so the comparison allows the small tolerances named below. The exit
status is 0 only if every step goes through and every value agrees.

The stored values belong to one state of the simulator, named by its version
hash, and to the default number of episodes. A run with another number of
episodes compares nothing and says so. After a deliberate change of the
simulator, ``--write-expected`` writes the values anew.

The numbers printed here come from a few episodes and are not results. The
results of the full dataset are in the run records under ``results/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from dwm.bench.baselines import DEFAULT_HORIZONS, copy_last_frame, mean_frame
from dwm.data import build, splits
from dwm.data.guard import run_guard, write_summary

EXPECTED = Path(__file__).with_name("reproduce_small.expected.json")
DEFAULT_EPISODES = 8  # per split; the stored expected values are for this number
TOLERANCE_DB = 0.01  # PSNR of a baseline at one horizon
TOLERANCE_SHARE = 0.002  # share of frames beside the road, share of takeover steps
TOLERANCE_SPEED = 0.01  # mean speed of a split, in metres per second
# The small state reader: its size, its training and the share by which a measure
# may differ from the stored one. Training on another processor ends a little apart.
READER = {"width": 8, "hidden": 32, "batch": 32}
READER_STEPS = 300
TOLERANCE_READER = 0.1
TOLERANCE_BRIER = 0.002  # absolute: a few frames near 0.5 move a small Brier score by a large share
TOLERANCE_KEPT = 0.05  # absolute, for the information a probe keeps
READER_VALUES = ("d_mae", "heading_error_mae", "speed_mae", "speed_baseline_mae", "off_road_brier")
KEPT_VALUES = ("still_kept_information", "shuffled_kept_information")

# Values of the guard summary that are compared per split, with their tolerance.
SPLIT_VALUES = {
    "frames": 0,
    "off_road_share": TOLERANCE_SHARE,
    "takeover_share": TOLERANCE_SHARE,
    "speed_mean": TOLERANCE_SPEED,
}


def _differences(got: dict, want: dict) -> list[str]:
    """Every value of ``got`` that is not the one of ``want`` within its tolerance."""
    found = []

    def compare(where: str, a, b, tolerance: float) -> None:
        both = a is not None and b is not None
        if (abs(a - b) > tolerance) if both else (a is not b):
            found.append(
                f"{where}: {a} differs from the expected value {b} (tolerance {tolerance})"
            )

    for split in sorted(set(got["splits"]) | set(want["splits"])):
        for name, tolerance in SPLIT_VALUES.items():
            a = got["splits"].get(split, {}).get(name)
            b = want["splits"].get(split, {}).get(name)
            compare(f"{split} {name}", a, b, tolerance)
    for h in sorted(set(got["val"]) | set(want["val"]), key=int):
        a, b = got["val"].get(h, {}), want["val"].get(h, {})
        compare(f"val h={h} n_changed", a.get("n_changed"), b.get("n_changed"), 0)
        for name in ("copy_last_frame", "mean_frame"):
            compare(f"val h={h} {name}", a.get(name), b.get(name), TOLERANCE_DB)
    a, b = got.get("state_reader"), want.get("state_reader")
    if a is not None and b is None:
        found.append("state reader: measured, but the expected values hold none")
    elif a is not None:
        for name in READER_VALUES:
            if name == "off_road_brier":
                tolerance = TOLERANCE_BRIER
            else:
                tolerance = TOLERANCE_READER * abs(b[name]) if b[name] is not None else 0.0
            compare(f"state reader {name}", a[name], b[name], tolerance)
        for name in KEPT_VALUES:
            compare(f"state reader {name}", a[name], b[name], TOLERANCE_KEPT)
        for name in ("still_passed", "shuffled_passed"):
            if a[name] != b[name]:
                found.append(f"state reader {name}: {a[name]} differs from the expected value")
    return found


def _state_reader(out: Path, summary: Path) -> dict | None:
    """Trains the small state reader and returns its measures; None without PyTorch."""
    try:
        import torch

        from dwm.learn import state_reader
        from dwm.learn.data import load_split
        from dwm.learn.loop import LoopConfig, train
    except ImportError:
        print("PyTorch is not installed, the state reader is left out")
        return None
    shutil.rmtree(out / "state-reader", ignore_errors=True)  # a run of an earlier call
    task = state_reader.ReaderTask(
        load_split(out, "train", summary),
        load_split(out, "val", summary),
        state_reader.ReaderConfig(**READER),
    )
    loop = LoopConfig(
        steps=READER_STEPS,
        lr=state_reader.LR,
        warmup_steps=READER_STEPS // 10,
        weight_decay=state_reader.WEIGHT_DECAY,
        checkpoint_every=READER_STEPS,
        log_every=max(READER_STEPS // 10, 1),
        precision="fp32",
    )
    train(task, loop, out / "state-reader", out / "records")
    model, _ = state_reader.load_reader(out / "state-reader")
    found = state_reader.measure(model, task.val, torch.device("cpu"), loop.seed)
    return {
        "d_mae": found["d"]["mae"],
        "heading_error_mae": found["heading_error"]["mae"],
        "speed_mae": found["speed"]["mae"],
        "speed_baseline_mae": found["speed"]["baseline_mae"],
        "off_road_brier": found["off_road"]["brier"],
        "still_passed": found["probes"]["still"]["passed"],
        "shuffled_passed": found["probes"]["shuffled"]["passed"],
        "still_kept_information": found["probes"]["still"]["kept_information"],
        "shuffled_kept_information": found["probes"]["shuffled"]["kept_information"],
        "torch": torch.__version__,
    }


def _run(out: Path, episodes: int, expected: Path, write_expected: bool) -> int:
    started = time.perf_counter()
    for split, spec in splits.SPLITS.items():
        build.build_split(split, out, episodes=min(episodes, spec.n_episodes))
        print(f"built {split}")
    # A few episodes from any state of the code: this run checks the path, not a dataset.
    report = run_guard(out, allow_partial=True, allow_uncommitted=True)
    for note in report.notes:
        print(f"note: {note}")
    for finding in report.findings:
        print(f"finding: {finding}")
    if not report.ok:
        print(f"guard failed with {len(report.findings)} finding(s)")
        return 1
    print("guard passed")
    summary = out / "guard-summary.json"
    write_summary(report, summary)
    horizons = tuple(h for h in DEFAULT_HORIZONS if h <= splits.EPISODE_STEPS)
    copy = copy_last_frame(out, "val", horizons)
    mean = mean_frame(out, "val", horizons)
    measured = {
        "episodes": episodes,
        "episode_steps": splits.EPISODE_STEPS,
        "sim_version_hash": build.sim_version_hash(),
        "splits": {
            split: {name: part[name] for name in SPLIT_VALUES}
            for split, part in report.summary.items()
        },
        "val": {},
    }
    for h in horizons:
        values = copy[h]
        changed, fixed = values["psnr_mean_changed"], mean[h]["psnr_mean_changed"]
        measured["val"][str(h)] = {
            "copy_last_frame": changed,
            "mean_frame": fixed,
            "n_changed": values["n_changed"],
        }
        print(
            f"val h={h}: PSNR {'none' if changed is None else f'{changed:.2f} dB'} over "
            f"{values['n_changed']} changed pairs, {values['psnr_mean']:.2f} dB over all "
            f"{values['n']} pairs, mean frame "
            f"{'none' if fixed is None else f'{fixed:.2f} dB'}"
        )
    reader = _state_reader(out, summary)
    if reader is not None:
        measured["torch"] = reader.pop("torch")
        measured["state_reader"] = reader
        print(
            f"state reader: speed MAE {reader['speed_mae']:.3f} m/s (baseline "
            f"{reader['speed_baseline_mae']:.3f}), offset MAE {reader['d_mae']:.3f} m, "
            f"probes still {reader['still_passed']}, shuffled {reader['shuffled_passed']}"
        )
    print(f"small run complete in {time.perf_counter() - started:.0f} s")
    if write_expected:
        expected.write_text(
            json.dumps(measured, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"expected values written to {expected}")
        return 0
    return _compare(measured, expected)


def _compare(measured: dict, expected: Path) -> int:
    if not expected.exists():
        print(f"no expected values at {expected}, nothing is compared")
        return 0
    stored = json.loads(expected.read_text(encoding="utf-8"))
    size = ("episodes", "episode_steps")
    if any(stored.get(key) != measured[key] for key in size):
        print(
            f"the expected values are for {stored.get('episodes')} episodes of "
            f"{stored.get('episode_steps')} steps, nothing is compared"
        )
        return 0
    if stored.get("sim_version_hash") != measured["sim_version_hash"]:
        print(
            "the expected values belong to other code than the simulator of this run; "
            "after a deliberate change write them anew with --write-expected"
        )
        return 1
    if "torch" in measured and stored.get("torch") not in (None, measured["torch"]):
        print(
            f"note: the expected values were written with PyTorch {stored['torch']}, "
            f"this run uses {measured['torch']}"
        )
    found = _differences(measured, stored)
    for line in found:
        print(line)
    if found:
        return 1
    print("the small run agrees with the expected values")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Small end-to-end run of the data path.")
    parser.add_argument(
        "--episodes", type=int, default=DEFAULT_EPISODES, help="episodes per split"
    )
    parser.add_argument("--out", type=Path, help="keep the data in this folder")
    parser.add_argument(
        "--expected", type=Path, default=EXPECTED, help="file of the expected values"
    )
    parser.add_argument(
        "--write-expected", action="store_true", help="write the expected values anew"
    )
    args = parser.parse_args(argv)
    if args.out is not None:
        return _run(args.out, args.episodes, args.expected, args.write_expected)
    with tempfile.TemporaryDirectory() as tmp:
        return _run(Path(tmp), args.episodes, args.expected, args.write_expected)


if __name__ == "__main__":
    sys.exit(main())
