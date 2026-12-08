"""Compares two builds of the same part of the dataset, field by field.

    python tools/compare_builds.py --a <dir> --b <dir> --split <name> --out <dir>

Two builds from the same code on the same kind of machine are equal bit for
bit, and their manifests say so through ``content_sha256``. Builds on
different operating systems can differ in the last digit of some numbers.
This tool measures by how much: per field the number of values that differ,
the number of episodes they lie in and the largest difference. For the
images it counts images, not bytes, and also reports the largest number of
pixels that differ in one image and the largest difference of a channel.

The command writes a run record of kind ``build-comparison``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from dwm.data import build
from dwm.runs import write_run_record


def _compare_field(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    """Counts for one field of one shard. Episodes are the first axis."""
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(
            f"{name}: shape or type differs, {a.shape} {a.dtype} and {b.shape} {b.dtype}"
        )
    episodes = a.shape[0]
    if name == "images":
        step = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1)  # per pixel
        pixels = (step > 0).sum(axis=(2, 3))  # per image
        return {
            "differing": int((pixels > 0).sum()),
            "of": int(pixels.size),
            "episodes_touched": int((pixels > 0).any(axis=1).sum()),
            "max_abs_difference": None,
            "max_pixels_per_image": int(pixels.max(initial=0)),
            "max_channel_difference": int(step.max(initial=0)),
        }
    differs = a != b
    if a.dtype.kind == "f":
        differs &= ~(np.isnan(a) & np.isnan(b))
        gap = np.abs(a.astype(np.float64) - b.astype(np.float64))
        largest = float(np.max(gap[differs], initial=0.0))
    else:
        largest = None
    return {
        "differing": int(differs.sum()),
        "of": int(a.size),
        "episodes_touched": int(differs.reshape(episodes, -1).any(axis=1).sum()),
        "max_abs_difference": largest,
    }


def _merge(total: dict | None, part: dict) -> dict:
    if total is None:
        return dict(part)
    merged = {}
    for key, value in part.items():
        if key in ("differing", "of", "episodes_touched"):
            merged[key] = total[key] + value
        else:
            merged[key] = None if value is None else max(total[key], value)
    return merged


def compare_parts(a_dir: Path, b_dir: Path, split: str) -> dict:
    """Differences between the builds of ``split`` below ``a_dir`` and ``b_dir``.

    Both parts are checked against their manifests first. The result holds
    ``same_code`` (equal version hash), the platforms of both builds, the
    number of episodes and, under ``fields``, the counts described at the top
    of this file.
    """
    a_path, a_manifest = build.open_split(a_dir, split)
    b_path, b_manifest = build.open_split(b_dir, split)
    names = [entry["name"] for entry in a_manifest["shards"]]
    if names != [entry["name"] for entry in b_manifest["shards"]]:
        raise ValueError(f"{split}: the two builds do not consist of the same shards")
    fields: dict[str, dict] = {}
    episodes = 0
    for name in names:
        with np.load(a_path.parent / name) as za, np.load(b_path.parent / name) as zb:
            if sorted(za.files) != sorted(zb.files):
                raise ValueError(f"{split}/{name}: the two builds do not hold the same fields")
            for field in za.files:
                counts = _compare_field(field, za[field], zb[field])
                fields[field] = _merge(fields.get(field), counts)
            episodes += len(za["track_seed"])
    return {
        "same_code": a_manifest["sim_version_hash"] == b_manifest["sim_version_hash"],
        "platforms_a": sorted({entry["built"]["platform"] for entry in a_manifest["shards"]}),
        "platforms_b": sorted({entry["built"]["platform"] for entry in b_manifest["shards"]}),
        "episodes": episodes,
        "fields": fields,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two builds of one part of the dataset.")
    parser.add_argument("--a", required=True, type=Path, help="dataset folder of the first build")
    parser.add_argument("--b", required=True, type=Path, help="dataset folder of the second build")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path, help="folder for the run record")
    args = parser.parse_args(argv)
    started = time.time()
    result = compare_parts(args.a, args.b, args.split)
    manifest_a = args.a / args.split / build.MANIFEST
    manifest_b = args.b / args.split / build.MANIFEST
    config = {
        "split": args.split,
        "manifest_sha256_a": build.file_sha256(manifest_a),
        "manifest_sha256_b": build.file_sha256(manifest_b),
    }
    record = write_run_record(
        args.out, "build-comparison", config, None, result, config["manifest_sha256_a"], started
    )
    for name, field in result["fields"].items():
        largest = field["max_abs_difference"]
        print(
            f"{args.split} {name}: {field['differing']} of {field['of']} differ"
            + ("" if largest is None else f", largest difference {largest:.3g}")
        )
    print(f"run record: {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
