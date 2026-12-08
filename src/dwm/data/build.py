"""Builds one part of the dataset as shard files with a manifest.

    python -m dwm.data.build --split train --out <dir> [--episodes N] [--workers K]

Layout: ``<out>/<split>/shard-00000.npz`` and so on, each with the fields

    images       (E, T + 1, 64, 96, 3) uint8
    actions      (E, T, 2) float32    steering and throttle command, as applied
    states       (E, T + 1, 6) float32  s, d, heading_error, speed, steer, off_road
    takeover     (E, T) bool          the command came from the takeover driver
    valid        (E, T + 1) bool      False where s, d and heading_error are held over
    track_seed   (E,) int64
    driver_kind  (E,) str

and ``<out>/<split>/manifest.json``, which names every shard with its
checksum, the version hash of the code that made the data, and all constants.

Every episode is a function of its plan (see ``splits.episode_plan``) and of
the code: its random streams are ``default_rng([*rng_seed, 1])`` for the
driver and the start, and ``default_rng([*rng_seed, 2])`` for the takeover.

A build can be interrupted. Finished shards are listed with their checksum in
``manifest.partial.json``; the next call keeps every shard whose checksum
still matches and builds the rest. ``manifest.json`` only appears once all
shards exist. A folder that holds data from other code or other constants is
never continued: the build stops with an error instead of mixing the two.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import sys
import time
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

import dwm
from dwm.data import splits
from dwm.data.drivers import initial_conditions, make_driver, rollout
from dwm.sim.config import SimConfig, TrackParams, config_to_dict
from dwm.sim.track import generate_track
from dwm.sim.world import World

MANIFEST = "manifest.json"
PARTIAL = "manifest.partial.json"
# Fields of the manifest that must agree before an existing folder is continued.
IDENTITY = (
    "dataset_version", "split", "sim_version_hash", "config", "episodes", "episode_steps", "numpy",
)


class BuildMismatchError(RuntimeError):
    """The output folder holds data that this build must not continue."""


# --- version hash -----------------------------------------------------------------------


def hashed_sources() -> list[str]:
    """The source files that decide what the data looks like, relative to the package."""
    root = Path(dwm.__file__).parent
    sim = sorted(p.relative_to(root).as_posix() for p in (root / "sim").glob("*.py"))
    return [*sim, "data/drivers.py", "data/splits.py", "data/build.py"]


def hash_sources(root: Path, names: Iterable[str]) -> str:
    """SHA-256 over names and contents of source files, the same for LF and CRLF checkouts."""
    digest = hashlib.sha256()
    for name in sorted(names):
        content = (Path(root) / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()


def sim_version_hash() -> str:
    """Identifies the code that turns seeds into data."""
    return hash_sources(Path(dwm.__file__).parent, hashed_sources())


# --- files ------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def content_sha256(arrays: dict[str, np.ndarray]) -> str:
    """SHA-256 over names, types, shapes and raw values, independent of the compression."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}\0{arr.dtype.str}\0{arr.shape}\0".encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """A compressed ``.npz`` whose bytes do not depend on the time of writing."""
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            with archive.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(arr), allow_pickle=False)
    os.replace(tmp, path)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- one shard --------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _track(seed: int, rmin_range: tuple[float, float]):
    return generate_track(seed, rmin_range, TrackParams())


def _build_shard(job) -> dict:
    """Builds one shard. Everything it needs is in ``job``, nothing is read from globals,
    so that a worker process started from scratch produces the same file."""
    path, steps, rmin_range, plans = job
    path = Path(path)
    cam = SimConfig().camera
    count = len(plans)
    arrays = {
        "images": np.empty((count, steps + 1, cam.height, cam.width, 3), dtype=np.uint8),
        "actions": np.empty((count, steps, 2), dtype=np.float32),
        "states": np.empty((count, steps + 1, 6), dtype=np.float32),
        "takeover": np.empty((count, steps), dtype=np.bool_),
        "valid": np.empty((count, steps + 1), dtype=np.bool_),
        "track_seed": np.array([plan.track_seed for plan in plans], dtype=np.int64),
        "driver_kind": np.array([plan.driver_kind for plan in plans], dtype="<U16"),
    }
    for i, plan in enumerate(plans):
        track = _track(plan.track_seed, tuple(rmin_range))
        rng = np.random.default_rng([*plan.rng_seed, 1])
        driver = make_driver(plan.driver_kind, rng)
        init = initial_conditions(plan.driver_kind, rng, track)
        takeover_rng = np.random.default_rng([*plan.rng_seed, 2])
        episode = rollout(World(track), driver, steps, init, takeover_rng)
        for field in ("images", "actions", "states", "takeover", "valid"):
            arrays[field][i] = getattr(episode, field)
    _write_npz(path, arrays)
    return {
        "name": path.name,
        "sha256": file_sha256(path),
        "content_sha256": content_sha256(arrays),
        "episodes": count,
    }


# --- one part ---------------------------------------------------------------------------


def _identity(split: str, episodes: int) -> dict:
    spec = splits.split_spec(split)
    identity = {
        "dataset_version": splits.DATASET_VERSION,
        "split": split,
        "sim_version_hash": sim_version_hash(),
        "config": {
            "driver_mix": dict(splits.DRIVER_MIX),
            "shard_episodes": splits.SHARD_EPISODES,
            "split": spec._asdict(),
            "sim": config_to_dict(SimConfig()),
            "track": asdict(TrackParams()),
        },
        "episodes": episodes,
        "episode_steps": splits.EPISODE_STEPS,
        "numpy": np.__version__,
    }
    return json.loads(json.dumps(identity))  # as it reads back from a manifest


def _kept_shards(folder: Path, identity: dict) -> dict[str, dict]:
    """Shards of an earlier build in ``folder`` that are intact and belong to this build."""
    for name in (MANIFEST, PARTIAL):
        if (folder / name).exists():
            found = json.loads((folder / name).read_text(encoding="utf-8"))
            break
    else:
        return {}
    differing = [key for key in IDENTITY if found.get(key) != identity[key]]
    if differing:
        raise BuildMismatchError(
            f"{folder} holds data that differs from this build in: {', '.join(differing)}. "
            "Parts of two builds are never mixed. Choose another output folder or remove "
            "this one."
        )
    kept = {}
    for entry in found.get("shards", []):
        path = folder / entry["name"]
        if path.exists() and file_sha256(path) == entry["sha256"]:
            kept[entry["name"]] = entry
    return kept


def build_split(
    split: str,
    out_dir: Path,
    episodes: int | None = None,
    workers: int = 1,
    *,
    report: Callable[[str], None] | None = None,
) -> Path:
    """Builds part ``split`` below ``out_dir`` and returns the path of its manifest.

    ``episodes`` builds only the first episodes of the part, for tests and small
    runs. ``workers`` processes build shards side by side; the files do not
    depend on their number.
    """
    spec = splits.split_spec(split)
    total = spec.n_episodes if episodes is None else int(episodes)
    if not 1 <= total <= spec.n_episodes:
        raise ValueError(f"episodes must lie in 1..{spec.n_episodes} for {split}, got {episodes}")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    say = report or (lambda message: None)

    folder = Path(out_dir) / split
    identity = _identity(split, total)
    shards = _kept_shards(folder, identity)  # raises before anything is touched
    folder.mkdir(parents=True, exist_ok=True)

    per_shard, steps = splits.SHARD_EPISODES, splits.EPISODE_STEPS
    n_shards = math.ceil(total / per_shard)
    jobs = []
    for i in range(n_shards):
        name = f"shard-{i:05d}.npz"
        if name not in shards:
            first, last = i * per_shard, min((i + 1) * per_shard, total)
            plans = [splits.episode_plan(split, j) for j in range(first, last)]
            jobs.append((str(folder / name), steps, spec.rmin_range, plans))
    if shards:
        say(f"{split}: keeping {len(shards)} finished shard(s)")

    def manifest() -> dict:
        return {
            **identity,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "shards": [shards[name] for name in sorted(shards)],
        }

    if jobs:
        # While shards are missing, the folder must not look complete.
        if (folder / MANIFEST).exists():
            os.replace(folder / MANIFEST, folder / PARTIAL)

        def finished(entry: dict) -> None:
            shards[entry["name"]] = entry
            _write_json(folder / PARTIAL, manifest())
            say(f"{split}: {entry['name']} done ({len(shards)} of {n_shards})")

        if workers == 1 or len(jobs) == 1:
            for job in jobs:
                finished(_build_shard(job))
        else:
            # Fresh processes on every system, so that no state of this one leaks into them.
            context = multiprocessing.get_context("spawn")
            with context.Pool(min(workers, len(jobs))) as pool:
                for entry in pool.imap_unordered(_build_shard, jobs):
                    finished(entry)

    _write_json(folder / PARTIAL, manifest())
    os.replace(folder / PARTIAL, folder / MANIFEST)
    return folder / MANIFEST


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build one part of the dataset.")
    parser.add_argument("--split", required=True, choices=sorted(splits.SPLITS))
    parser.add_argument("--out", required=True, type=Path, help="dataset folder")
    parser.add_argument("--episodes", type=int, help="build only the first episodes")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        path = build_split(args.split, args.out, args.episodes, args.workers, report=print)
    except BuildMismatchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    size = sum((path.parent / shard["name"]).stat().st_size for shard in data["shards"])
    print(
        f"{args.split}: {data['episodes']} episodes in {len(data['shards'])} shard(s), "
        f"{size / 1e6:.1f} MB, {time.perf_counter() - started:.0f} s, manifest {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
