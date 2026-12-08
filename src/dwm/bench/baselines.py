"""Baselines that every result of the world model is compared against.

    python -m dwm.bench.baselines --data <dir> --split <name> --summary <file> --out <dir>

``copy_last_frame`` predicts that the view does not change: the frame at step
``t`` is taken as the prediction for step ``t + h``. A world model that does
not beat this line at a horizon has learned nothing about motion there.

The line to beat is ``psnr_mean_changed``, the mean over the pairs whose two
frames differ. Pairs of equal frames, for example while the vehicle stands,
score the cap of 100 dB for this baseline. No learned model reaches the cap,
so ``psnr_mean`` over all pairs flatters the baseline by the share of such
pairs. A model is compared on the same pairs, overall, per kind of driver and
per range of the track: a pair belongs to the novel range when the frame that
is predicted lies on a stretch tighter than the tracks of the known range.

The command only runs on data that the guard has passed: ``--summary`` names
the summary written by ``python -m dwm.data.guard``, and the manifest of the
part must be the one that summary describes. It writes a run record of kind
``baseline-copy-last-frame`` that names the manifest and the summary.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from dwm.bench.metrics import psnr_per_image
from dwm.data import build, splits
from dwm.runs import write_run_record

DEFAULT_HORIZONS = (1, 2, 5, 10, 20, 50)


def _line(values: np.ndarray, equal: np.ndarray) -> dict:
    """Mean over all pairs and over the pairs whose frames differ."""
    changed = values[~equal]
    return {
        "psnr_mean": float(values.mean()) if values.size else None,
        "psnr_mean_changed": float(changed.mean()) if changed.size else None,
        "identical_share": float(equal.mean()) if values.size else None,
        "n": int(values.size),
        "n_changed": int(changed.size),
    }


def copy_last_frame(
    data_dir: Path, split: str, horizons: tuple[int, ...] = DEFAULT_HORIZONS
) -> dict[int, dict]:
    """PSNR between frame ``t`` and frame ``t + h`` for every horizon ``h``.

    All episodes of the part and every ``t`` for which ``t + h`` exists are
    used. Per horizon the result holds ``psnr_mean``, ``psnr_std`` and
    ``psnr_median`` over all ``n`` pairs, ``identical_share`` (pairs of equal
    frames), ``psnr_mean_changed`` over the ``n_changed`` other pairs (``None``
    if there is none), under ``by_driver`` the same means and counts for the
    episodes of each kind of driver, and under ``by_range`` for the pairs whose
    predicted frame lies in the ``novel`` range (radius of the track there
    below ``splits.KNOWN_RMIN``, position known) and for all ``known`` others.

    The files of the part are checked against its manifest first
    (``build.open_split``).
    """
    path, manifest = build.open_split(data_dir, split)
    steps = manifest["episode_steps"]
    horizons = tuple(int(h) for h in horizons)
    for h in horizons:
        if not 1 <= h <= steps:
            raise ValueError(f"horizon {h} is outside of 1..{steps} for this dataset")
        if horizons.count(h) > 1:
            raise ValueError(f"horizon {h} is given twice")
    values: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    equal: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    novel: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    kinds: list[str] = []
    for entry in manifest["shards"]:
        with np.load(path.parent / entry["name"]) as z:
            images = z["images"]
            tight = z["valid"] & (np.abs(z["curvature"]) > 1.0 / splits.KNOWN_RMIN[0])
            kinds.extend(str(kind) for kind in z["driver_kind"])
        for episode, tight_frames in zip(images, tight, strict=True):
            for h in horizons:  # one episode at a time keeps the memory small
                before, after = episode[:-h], episode[h:]
                values[h].append(psnr_per_image(before, after))
                equal[h].append((before == after).all(axis=(1, 2, 3)))
                novel[h].append(tight_frames[h:])
    result = {}
    for h in horizons:
        v, same, tight = (np.concatenate(x[h]) for x in (values, equal, novel))
        result[h] = {
            **_line(v, same),
            "psnr_std": float(v.std()),
            "psnr_median": float(np.median(v)),
            "by_driver": {
                kind: _line(
                    np.concatenate([a for a, k in zip(values[h], kinds, strict=True) if k == kind]),
                    np.concatenate([a for a, k in zip(equal[h], kinds, strict=True) if k == kind]),
                )
                for kind in sorted(set(kinds))
            },
            "by_range": {
                "known": _line(v[~tight], same[~tight]),
                "novel": _line(v[tight], same[tight]),
            },
        }
    return result


def _passed_by_guard(summary_path: Path, split: str, manifest_path: Path) -> str | None:
    """Why the guard summary does not cover this part, or ``None`` if it does."""
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if summary.get("ok") is not True:
        return f"the guard did not pass on the data described by {summary_path}"
    described = summary.get("splits", {}).get(split, {}).get("manifest_sha256")
    if described != build.file_sha256(manifest_path):
        return f"{manifest_path.parent} is not the data that {summary_path} describes"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy-last-frame baseline on one split.")
    parser.add_argument("--data", required=True, type=Path, help="dataset folder")
    parser.add_argument("--split", required=True)
    parser.add_argument(
        "--summary", required=True, type=Path, help="summary of a guard run that passed"
    )
    parser.add_argument("--out", required=True, type=Path, help="folder for the run record")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    args = parser.parse_args(argv)
    started = time.time()
    manifest_path, manifest = build.open_split(args.data, args.split)
    refusal = _passed_by_guard(args.summary, args.split, manifest_path)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 1
    result = copy_last_frame(args.data, args.split, tuple(args.horizons))
    config = {
        "split": args.split,
        "horizons": list(args.horizons),
        "dataset_version": manifest["dataset_version"],
        "sim_version_hash": manifest["sim_version_hash"],
        "episodes": manifest["episodes"],
        "guard_summary_sha256": build.file_sha256(args.summary),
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
        changed = values["psnr_mean_changed"]
        print(
            f"{args.split} h={h}: PSNR over changed pairs "
            f"{'none' if changed is None else f'{changed:.2f} dB'} (n {values['n_changed']}), "
            f"over all pairs {values['psnr_mean']:.2f} dB (n {values['n']}, "
            f"{100 * values['identical_share']:.1f} % identical)"
        )
        novel = values["by_range"]["novel"]
        if novel["n_changed"] > 0:
            print(
                f"{args.split} h={h}: in the novel range "
                f"{novel['psnr_mean_changed']:.2f} dB (n {novel['n_changed']})"
            )
    print(f"run record: {record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
