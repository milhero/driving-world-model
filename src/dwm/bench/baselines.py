"""Baselines that every result of the world model is compared against.

    python -m dwm.bench.baselines --data <dir> --split <name> --out <dir>

``copy_last_frame`` predicts that the view does not change: the frame at step
``t`` is taken as the prediction for step ``t + h``. A world model that does
not beat this line at a horizon has learned nothing about motion there.

The command writes a run record of kind ``baseline-copy-last-frame`` that
names the manifest of the split it ran on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dwm.bench.metrics import PSNR_CAP, psnr_per_image
from dwm.data import build
from dwm.runs import write_run_record

DEFAULT_HORIZONS = (1, 2, 5, 10, 20, 50)


def _manifest(data_dir: Path, split: str) -> tuple[Path, dict]:
    path = Path(data_dir) / split / build.MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"no finished split at {path.parent}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def copy_last_frame(
    data_dir: Path, split: str, horizons: tuple[int, ...] = DEFAULT_HORIZONS
) -> dict[int, dict]:
    """PSNR between frame ``t`` and frame ``t + h`` for every horizon ``h``.

    All episodes of the split and every ``t`` for which ``t + h`` exists are
    used. Per horizon the result holds ``psnr_mean``, ``psnr_std``,
    ``psnr_median``, ``identical_share`` (pairs of equal frames, for example
    while the vehicle stands) and the number of pairs ``n``.
    """
    path, manifest = _manifest(data_dir, split)
    steps = manifest["episode_steps"]
    horizons = tuple(int(h) for h in horizons)
    for h in horizons:
        if not 1 <= h <= steps:
            raise ValueError(f"horizon {h} is outside of 1..{steps} for this dataset")
    values: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    for entry in manifest["shards"]:
        with np.load(path.parent / entry["name"]) as z:
            images = z["images"]
        for episode in images:  # one episode at a time keeps the memory small
            for h in horizons:
                values[h].append(psnr_per_image(episode[:-h], episode[h:]))
    result = {}
    for h in horizons:
        v = np.concatenate(values[h])
        result[h] = {
            "psnr_mean": float(v.mean()),
            "psnr_std": float(v.std()),
            "psnr_median": float(np.median(v)),
            "identical_share": float((v == PSNR_CAP).mean()),
            "n": int(v.size),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy-last-frame baseline on one split.")
    parser.add_argument("--data", required=True, type=Path, help="dataset folder")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path, help="folder for the run record")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    args = parser.parse_args(argv)
    started = time.time()
    manifest_path, manifest = _manifest(args.data, args.split)
    result = copy_last_frame(args.data, args.split, tuple(args.horizons))
    config = {
        "split": args.split,
        "horizons": list(args.horizons),
        "dataset_version": manifest["dataset_version"],
        "sim_version_hash": manifest["sim_version_hash"],
        "episodes": manifest["episodes"],
    }
    record = write_run_record(
        args.out,
        "baseline-copy-last-frame",
        config,
        None,
        {str(h): values for h, values in result.items()},
        build.file_sha256(manifest_path),
        started,
    )
    for h, values in result.items():
        print(
            f"{args.split} h={h}: PSNR {values['psnr_mean']:.2f} dB "
            f"(std {values['psnr_std']:.2f}, median {values['psnr_median']:.2f}, n {values['n']})"
        )
    print(f"run record: {record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
