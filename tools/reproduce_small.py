"""Reruns the data path of this repository in small, from nothing.

    python tools/reproduce_small.py [--episodes N] [--out <dir>]

The run builds the first episodes of every split, checks the result with the
guard and computes the copy-last-frame baseline on the validation split. The
exit status is 0 only if every step goes through. Without ``--out`` the data
goes to a temporary folder that is removed afterwards.

The numbers printed here come from a few episodes and are not results. The
results of the full dataset are in the run records under ``results/``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from dwm.bench.baselines import DEFAULT_HORIZONS, copy_last_frame
from dwm.data import build, splits
from dwm.data.guard import run_guard


def _run(out: Path, episodes: int) -> int:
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
    horizons = tuple(h for h in DEFAULT_HORIZONS if h <= splits.EPISODE_STEPS)
    for h, values in copy_last_frame(out, "val", horizons).items():
        changed = values["psnr_mean_changed"]
        print(
            f"val h={h}: PSNR {'none' if changed is None else f'{changed:.2f} dB'} over "
            f"{values['n_changed']} changed pairs, {values['psnr_mean']:.2f} dB over all "
            f"{values['n']} pairs"
        )
    print(f"small run complete in {time.perf_counter() - started:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Small end-to-end run of the data path.")
    parser.add_argument("--episodes", type=int, default=8, help="episodes per split")
    parser.add_argument("--out", type=Path, help="keep the data in this folder")
    args = parser.parse_args(argv)
    if args.out is not None:
        return _run(args.out, args.episodes)
    with tempfile.TemporaryDirectory() as tmp:
        return _run(Path(tmp), args.episodes)


if __name__ == "__main__":
    sys.exit(main())
