"""Builds one part of the dataset as shard files with a manifest.

    python -m dwm.data.build --split train --out <dir> [--episodes N] [--workers K]

Layout: ``<out>/<split>/shard-00000.npz`` and so on, each with the fields

    images       (E, T + 1, 64, 96, 3) uint8
    actions      (E, T, 2) float32    steering and throttle command, as applied
    states       (E, T + 1, 6) float32  s, d, heading_error, speed, steer, off_road
    takeover     (E, T) bool          the command came from the takeover driver
    valid        (E, T + 1) bool      False where s, d and heading_error are held over
    curvature    (E, T + 1) float32   of the centre line at s, left turn positive
    track_seed   (E,) int64
    driver_kind  (E,) str

and ``<out>/<split>/manifest.json``, which names every shard with its
checksums and with the machine and commit that built it, the version hash of
the code that made the data, and all constants.

Every episode is a function of its plan (see ``splits.episode_plan``) and of
the code: driver and start draw from ``default_rng(plan.rng_seed)``.

A build can be interrupted. Finished shards are listed with their checksum in
``manifest.partial.json``; the next call keeps every shard whose checksum
still matches and builds the rest. ``manifest.json`` only appears once all
shards exist, and a call that finds nothing to build leaves it untouched. A
folder that holds data from other code or other constants is never continued:
the build stops with an error instead of mixing the two.

``open_split`` is the way to read a part: it hands out the manifest only
after checking every file against it.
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
from dwm.data.drivers import Episode, initial_conditions, make_driver, rollout
from dwm.runs import source_state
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


class DatasetError(RuntimeError):
    """A part of the dataset is not what its manifest names."""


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


# Taken once, when this module is loaded: the hash has to name the code that runs, not
# what the files hold at some later moment.
_LOADED_SOURCE_HASH = hash_sources(Path(dwm.__file__).parent, hashed_sources())


def sim_version_hash() -> str:
    """Identifies the code that turns seeds into data, as loaded by this process."""
    return _LOADED_SOURCE_HASH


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
    tmp = _temporary(path)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            with archive.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(arr), allow_pickle=False)
    os.replace(tmp, path)


def _temporary(path: Path) -> Path:
    """Where a file is written before it takes its name. Two processes never share it."""
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def _write_json(path: Path, data: dict) -> None:
    tmp = _temporary(path)
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- one shard --------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _track(seed: int, rmin_range: tuple[float, float]):
    return generate_track(seed, rmin_range, TrackParams())


def drive_episode(
    plan: splits.EpisodePlan, rmin_range: tuple[float, float], steps: int, images: bool = True
) -> tuple[Episode, dict, World]:
    """Drives the episode of ``plan``. Returns it with its start and the world at its end."""
    track = _track(plan.track_seed, tuple(rmin_range))
    rng = np.random.default_rng(plan.rng_seed)
    driver = make_driver(plan.driver_kind, rng)
    init = initial_conditions(plan.driver_kind, rng, track)
    world = World(track, render_images=images)
    return rollout(world, driver, steps, init), init, world


EPISODE_FIELDS = ("images", "actions", "states", "takeover", "valid", "curvature")


def _build_shard(job) -> dict:
    """Builds one shard. Everything it needs is in ``job``, nothing is read from globals,
    so that a worker process started from scratch produces the same file."""
    path, steps, rmin_range, plans, source_hash, origin = job
    if source_hash != sim_version_hash():
        raise BuildMismatchError(
            "a worker process loaded other code than the process that planned the build; "
            "the source files changed while the build was running"
        )
    path = Path(path)
    cam = SimConfig().camera
    count = len(plans)
    arrays = {
        "images": np.empty((count, steps + 1, cam.height, cam.width, 3), dtype=np.uint8),
        "actions": np.empty((count, steps, 2), dtype=np.float32),
        "states": np.empty((count, steps + 1, 6), dtype=np.float32),
        "takeover": np.empty((count, steps), dtype=np.bool_),
        "valid": np.empty((count, steps + 1), dtype=np.bool_),
        "curvature": np.empty((count, steps + 1), dtype=np.float32),
        "track_seed": np.array([plan.track_seed for plan in plans], dtype=np.int64),
        "driver_kind": np.array([plan.driver_kind for plan in plans], dtype="<U16"),
    }
    for i, plan in enumerate(plans):
        episode, _, _ = drive_episode(plan, rmin_range, steps)
        for field in EPISODE_FIELDS:
            arrays[field][i] = getattr(episode, field)
    _write_npz(path, arrays)
    return {
        "name": path.name,
        "sha256": file_sha256(path),
        "content_sha256": content_sha256(arrays),
        "episodes": count,
        "built": origin,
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
    # Where and from which commit the shards of this call are built.
    origin = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        **source_state(),
    }

    per_shard, steps = splits.SHARD_EPISODES, splits.EPISODE_STEPS
    identity_hash = identity["sim_version_hash"]
    n_shards = math.ceil(total / per_shard)
    jobs = []
    for i in range(n_shards):
        name = f"shard-{i:05d}.npz"
        if name not in shards:
            first, last = i * per_shard, min((i + 1) * per_shard, total)
            plans = [splits.episode_plan(split, j) for j in range(first, last)]
            job = (str(folder / name), steps, spec.rmin_range, plans, identity_hash, origin)
            jobs.append(job)
    if shards:
        say(f"{split}: keeping {len(shards)} finished shard(s)")
    if not jobs and (folder / MANIFEST).exists():
        return folder / MANIFEST  # complete and intact: nothing is rewritten

    def manifest() -> dict:
        return {**identity, "shards": [shards[name] for name in sorted(shards)]}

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


def open_split(data_dir: Path, split: str) -> tuple[Path, dict]:
    """Path and content of the manifest of a finished part, after checking its files.

    Raises ``FileNotFoundError`` if the part is not there or not finished, and
    ``DatasetError`` if the folder holds another part or a file is missing or
    differs from the checksum in the manifest.
    """
    path = Path(data_dir) / split / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"no finished split at {path.parent}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("split") != split:
        raise DatasetError(f"{path.parent} holds the part {manifest.get('split')!r}, not {split!r}")
    for entry in manifest["shards"]:
        shard = path.parent / entry["name"]
        if not shard.exists():
            raise DatasetError(f"{shard} is missing")
        if file_sha256(shard) != entry["sha256"]:
            raise DatasetError(f"{shard} differs from the checksum in the manifest")
    return path, manifest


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
