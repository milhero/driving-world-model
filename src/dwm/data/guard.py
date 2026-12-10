"""Checks a built dataset before anything is trained or measured on it.

    python -m dwm.data.guard --data <dir> [--summary <file>]
                             [--allow-partial] [--allow-uncommitted]

The guard answers one question: is this folder what the code that is checking
it builds from the plan? The exit status is 1 if there is any finding.

    G1  The track seeds stored in the files of different parts do not overlap.
    G2  The stored track seeds and driver kinds are the planned ones, and every
        track, built again from its seed, has its tightest radius in the range
        of its part.
    G3  Outside of the novel part there is no track whose tightest radius lies
        below the range of the known parts, and no frame on a stretch that tight.
    G4  Every part has a finished manifest that names this part, its shards are
        numbered without a gap, every file is there with the right checksum of
        the file and of its content, and the folder holds nothing else.
    G5  The number of episodes of every part and of every shard is the planned
        one. A part with fewer episodes is the finding "partial dataset"; with
        ``allow_partial`` it is only a note.
    G6  All numbers are finite, commands lie within [-1, 1], flags are flags,
        driver kinds are known.
    G7  Every field has the expected shape and type.
    G8  All parts carry the same version hash, the current dataset version and
        the constants of the checking code.
    G9  Every episode, driven again from its plan without the camera, gives the
        stored commands, states, flags and curvature, and its first and its
        last image are what the camera shows there.
    G10 Every shard was built from a commit, with no uncommitted change in the
        package. With ``allow_uncommitted`` this is only a note.

G9 is what ties the content of a file to its part: labels alone could sit on
any data. Numbers are compared with a small tolerance and images with the one
of the golden rollouts, because a build on another kind of machine may differ
in the last digit. The images between the first and the last one of an episode
are covered by the checksums, not by rendering them again; building the part a
second time on the same kind of machine and comparing ``content_sha256`` checks
all of them.

The summary holds, for every part, the numbers that the data card refers to.
Two checksums identify a part. ``manifest_sha256`` is the checksum of the
manifest file, which also names the commit, the platform and the Python
version of the build. ``content_sha256`` covers the stored arrays only: it is
the SHA-256 of one line per shard, the name of the shard and the
``content_sha256`` of its arrays, separated by a space and ended by a line
feed. Two builds with the same content have the same ``content_sha256``,
whatever their manifests say about where they were built. Under ``checked``
the summary names the commit, the platform and the time of the guard run
itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from dwm.data import build, splits
from dwm.sim.camera import render
from dwm.sim.config import SimConfig
from dwm.sim.track import TrackGenerationError
from dwm.sim.world import World

# How close a replayed episode has to be to the stored one.
ACTION_TOLERANCE = 1e-6
STATE_TOLERANCE = (1e-4, 1e-6)  # absolute, and relative to the stored value
CURVATURE_TOLERANCE = 1e-6
PIXEL_STEP = 1  # a channel value may differ by this much without counting
PIXELS_ALLOWED = 6  # pixels per image that may differ by more
PIXELS_TOUCHED_SHARE = 0.01  # share of the pixels of an image that may differ at all


class GuardReport(NamedTuple):
    ok: bool
    findings: list[str]
    summary: dict  # per part, plain data
    notes: list[str]  # worth knowing, not a failure


def _expected_fields(episodes: int, steps: int, height: int, width: int) -> dict:
    return {
        "images": ((episodes, steps + 1, height, width, 3), np.dtype(np.uint8)),
        "actions": ((episodes, steps, 2), np.dtype(np.float32)),
        "states": ((episodes, steps + 1, 6), np.dtype(np.float32)),
        "takeover": ((episodes, steps), np.dtype(np.bool_)),
        "valid": ((episodes, steps + 1), np.dtype(np.bool_)),
        "curvature": ((episodes, steps + 1), np.dtype(np.float32)),
        "track_seed": ((episodes,), np.dtype(np.int64)),
        "driver_kind": ((episodes,), np.dtype("<U16")),
    }


class _PartStats:
    def __init__(self):
        self.episodes = self.frames = self.steps = 0
        self.off_road = self.takeover = self.invalid = 0
        self.novel_frames = self.novel_episodes = 0
        self.speed_sum = 0.0
        self.kinds: dict[str, int] = {}
        self.kind_steps: dict[str, int] = {}
        self.kind_takeover: dict[str, int] = {}
        self.seeds: set[int] = set()

    def add(self, arrays: dict) -> None:
        states = arrays["states"]
        self.episodes += states.shape[0]
        self.frames += states.shape[0] * states.shape[1]
        self.steps += arrays["takeover"].size
        self.off_road += int((states[..., 5] != 0).sum())
        self.takeover += int(arrays["takeover"].sum())
        self.invalid += int((~arrays["valid"]).sum())
        tight = arrays["valid"] & (np.abs(arrays["curvature"]) > 1.0 / splits.KNOWN_RMIN[0])
        self.novel_frames += int(tight.sum())
        self.novel_episodes += int(tight.any(axis=1).sum())
        self.speed_sum += float(states[..., 3].sum(dtype=np.float64))
        for kind, taken in zip(arrays["driver_kind"].tolist(), arrays["takeover"], strict=True):
            self.kinds[kind] = self.kinds.get(kind, 0) + 1
            self.kind_steps[kind] = self.kind_steps.get(kind, 0) + taken.size
            self.kind_takeover[kind] = self.kind_takeover.get(kind, 0) + int(taken.sum())
        self.seeds.update(int(seed) for seed in arrays["track_seed"])


def _share(count: float, total: int) -> float | None:
    return None if total == 0 else round(count / total, 6)


def _images_agree(got: np.ndarray, want: np.ndarray) -> bool:
    off = np.abs(got.astype(np.int16) - want.astype(np.int16)).max(axis=-1)
    return bool(
        (off > PIXEL_STEP).sum() <= PIXELS_ALLOWED and (off > 0).mean() <= PIXELS_TOUCHED_SHARE
    )


def _replay_difference(plan, spec, steps: int, stored: dict, i: int) -> str | None:
    """What differs between episode ``i`` of ``stored`` and the planned episode, if anything."""
    try:
        episode, init, world = build.drive_episode(plan, spec.rmin_range, steps, images=False)
    except TrackGenerationError as error:
        return f"its track cannot be built again ({error})"
    if not np.array_equal(stored["valid"][i], episode.valid):
        return "valid"
    if not np.array_equal(stored["takeover"][i], episode.takeover):
        return "takeover"
    if np.abs(stored["actions"][i] - episode.actions).max(initial=0.0) > ACTION_TOLERANCE:
        return "actions"
    absolute, relative = STATE_TOLERANCE
    allowed = absolute + relative * np.abs(stored["states"][i])
    if (np.abs(stored["states"][i] - episode.states) > allowed).any():
        return "states"
    if np.abs(stored["curvature"][i] - episode.curvature).max() > CURVATURE_TOLERANCE:
        return "curvature"
    config = world.config
    first = World(world.track, config).reset(**init).image
    last = render(world.track, world.state, config.camera, config.scene)
    if not _images_agree(first, stored["images"][i, 0]):
        return "first image"
    if not _images_agree(last, stored["images"][i, -1]):
        return "last image"
    return None


def _check_shard(split, spec, folder, entry, first, findings, stats) -> None:
    """Checks one shard. ``first`` is the index of its first episode within the part."""
    name = entry["name"]
    path = folder / name
    where = f"{split}/{name}"
    if not path.exists():
        findings.append(f"G4 {where}: file is missing")
        return
    if build.file_sha256(path) != entry["sha256"]:
        findings.append(f"G4 {where}: checksum differs from the manifest")
        return
    try:
        with np.load(path) as z:
            arrays = {field: z[field] for field in z.files}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        findings.append(f"G7 {where}: cannot be read ({error})")
        return

    steps = splits.EPISODE_STEPS
    camera = SimConfig().camera
    expected = _expected_fields(entry["episodes"], steps, camera.height, camera.width)
    wrong = False
    for field, (shape, dtype) in expected.items():
        if field not in arrays:
            findings.append(f"G7 {where}: field {field} is missing")
            wrong = True
        elif (arrays[field].shape, arrays[field].dtype) != (shape, dtype):
            got = arrays[field]
            findings.append(
                f"G7 {where}: field {field} is {got.dtype} {got.shape}, expected {dtype} {shape}"
            )
            wrong = True
    for field in sorted(set(arrays) - set(expected)):
        findings.append(f"G7 {where}: unexpected field {field}")
        wrong = True
    if wrong:
        return
    if build.content_sha256(arrays) != entry.get("content_sha256"):
        findings.append(f"G4 {where}: checksum of the content differs from the manifest")

    actions, states = arrays["actions"], arrays["states"]
    numbers = (actions, states, arrays["curvature"])
    if not all(np.isfinite(values).all() for values in numbers):
        findings.append(f"G6 {where}: a number in actions, states or curvature is not finite")
    elif np.abs(actions).max(initial=0.0) > 1.0:
        findings.append(f"G6 {where}: commands outside of [-1, 1]")
    if not np.isin(states[..., 5], (0.0, 1.0)).all():
        findings.append(f"G6 {where}: the off_road column holds other values than 0 and 1")
    unknown = sorted(set(arrays["driver_kind"].tolist()) - set(splits.DRIVER_MIX))
    if unknown:
        findings.append(f"G6 {where}: unknown driver kinds {unknown}")
    stats.add(arrays)

    if first + entry["episodes"] > spec.n_episodes:
        findings.append(f"G5 {where}: holds episodes beyond the plan of {split}")
        return
    plans = [splits.episode_plan(split, first + i) for i in range(entry["episodes"])]
    if arrays["track_seed"].tolist() != [plan.track_seed for plan in plans]:
        findings.append(f"G2 {where}: track seeds do not follow the plan of {split}")
    if arrays["driver_kind"].tolist() != [plan.driver_kind for plan in plans]:
        findings.append(f"G2 {where}: driver kinds do not follow the plan of {split}")
    for i, plan in enumerate(plans):
        differs = _replay_difference(plan, spec, steps, arrays, i)
        if differs is not None:
            findings.append(
                f"G9 {where}: episode {first + i} is not what its plan gives "
                f"(first difference: {differs})"
            )
            break  # one finding per shard is enough to reject it


def part_content_sha256(shards: list[dict]) -> str:
    """One checksum for the stored arrays of a part, from the entries of its manifest.

    The guard has compared the ``content_sha256`` of every entry with the
    arrays of its file before this value is used.
    """
    lines = "".join(f"{entry['name']} {entry.get('content_sha256')}\n" for entry in shards)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _check_part(split, spec, folder, manifest_path, findings, notes, allow) -> dict | None:
    """Checks one part and returns what the cross checks and the summary need."""
    allow_partial, allow_uncommitted = allow
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        shards = list(manifest["shards"])
        names = [entry["name"] for entry in shards]
        counts = [int(entry["episodes"]) for entry in shards]
        for entry in shards:
            entry["sha256"]  # every entry has to carry one
        total = int(manifest["episodes"])
        version_hash = manifest["sim_version_hash"]
    except (ValueError, KeyError, TypeError) as error:
        findings.append(f"G4 {split}: manifest cannot be used ({error!r})")
        return None
    if manifest.get("split") != split:
        findings.append(
            f"G4 {split}: the manifest names the part {manifest.get('split')!r}, not {split!r}"
        )
        return None

    if manifest.get("dataset_version") != splits.DATASET_VERSION:
        findings.append(
            f"G8 {split}: dataset version {manifest.get('dataset_version')!r}, "
            f"expected {splits.DATASET_VERSION!r}"
        )
    if not 1 <= total <= spec.n_episodes:
        findings.append(f"G5 {split}: {total} episodes, the plan has 1 to {spec.n_episodes}")
        return None
    ours = build._identity(split, total)
    if manifest.get("episode_steps") != ours["episode_steps"]:
        findings.append(
            f"G8 {split}: built with {manifest.get('episode_steps')} steps per episode, "
            f"the checking code uses {ours['episode_steps']}"
        )
    theirs = manifest.get("config") or {}
    differing = sorted(key for key in ours["config"] if theirs.get(key) != ours["config"][key])
    if differing or set(theirs) - set(ours["config"]):
        findings.append(
            f"G8 {split}: built with other constants than those of the checking code "
            f"({', '.join(differing) or 'unknown entries'})"
        )
    if total != spec.n_episodes:
        message = f"G5 {split}: partial dataset, {total} of {spec.n_episodes} episodes"
        (notes if allow_partial else findings).append(message)

    per_shard = splits.SHARD_EPISODES
    planned_names = [f"shard-{i:05d}.npz" for i in range(math.ceil(total / per_shard))]
    planned_counts = [min(per_shard, total - i * per_shard) for i in range(len(planned_names))]
    for stray in sorted(p.name for p in folder.iterdir()):
        if stray != build.MANIFEST and stray not in names:
            findings.append(f"G4 {split}/{stray}: file is not named in the manifest")
    if names != planned_names:
        findings.append(
            f"G4 {split}: the manifest names the shards {names}, expected {planned_names}"
        )
        return None
    if counts != planned_counts:
        findings.append(
            f"G5 {split}: the shards hold {counts} episodes, expected {planned_counts}"
        )
        return None

    stats = _PartStats()
    for i, entry in enumerate(shards):
        _check_shard(split, spec, folder, entry, i * per_shard, findings, stats)

    origins = [entry.get("built") or {} for entry in shards]
    loose = [
        entry["name"]
        for entry, origin in zip(shards, origins, strict=True)
        if origin.get("commit") is None or origin.get("dirty") is not False
    ]
    if loose:
        message = (
            f"G10 {split}: {len(loose)} shard(s) were not built from a clean commit, "
            f"first {loose[0]}"
        )
        (notes if allow_uncommitted else findings).append(message)

    radii, lengths = [], []
    low, high = spec.rmin_range
    for seed in sorted(stats.seeds):
        try:
            track = build._track(seed, spec.rmin_range)
        except TrackGenerationError as error:
            findings.append(f"G2 {split}: track {seed} cannot be built again ({error})")
            continue
        radii.append(track.r_min)
        lengths.append(track.length)
        if not low <= track.r_min <= high:
            findings.append(
                f"G2 {split}: track {seed} has r_min {track.r_min:.2f}, "
                f"outside of the range {low} to {high} of its part"
            )
        if split != splits.NOVEL_SPLIT and track.r_min < splits.KNOWN_RMIN[0]:
            findings.append(
                f"G3 {split}: track {seed} has r_min {track.r_min:.2f}, "
                f"below {splits.KNOWN_RMIN[0]} which is reserved for {splits.NOVEL_SPLIT}"
            )
    if split != splits.NOVEL_SPLIT and stats.novel_frames > 0:
        findings.append(
            f"G3 {split}: {stats.novel_frames} frame(s) lie on a stretch tighter than "
            f"{splits.KNOWN_RMIN[0]} m, which is reserved for {splits.NOVEL_SPLIT}"
        )
    if split == splits.NOVEL_SPLIT and stats.frames > 0 and stats.novel_frames == 0:
        notes.append(f"{split}: no frame lies on a stretch of the novel range")

    valid_frames = stats.frames - stats.invalid
    summary = {
        "episodes": stats.episodes,
        "frames": stats.frames,
        "tracks": len(stats.seeds),
        "driver_share": {
            kind: _share(stats.kinds.get(kind, 0), stats.episodes) for kind in splits.DRIVER_MIX
        },
        "off_road_share": _share(stats.off_road, stats.frames),
        "takeover_share": _share(stats.takeover, stats.steps),
        # Of the steps of the episodes of each kind of driver. None without such an episode.
        "takeover_share_by_driver": {
            kind: _share(stats.kind_takeover[kind], stats.kind_steps[kind])
            if stats.kind_steps.get(kind)
            else None
            for kind in splits.DRIVER_MIX
        },
        "invalid_share": _share(stats.invalid, stats.frames),
        "speed_mean": _share(stats.speed_sum, stats.frames),
        # Frames on a stretch whose radius is below the range of the known parts.
        "novel_range_frame_share": _share(stats.novel_frames, valid_frames),
        "episodes_in_novel_range": stats.novel_episodes,
        "r_min_smallest": round(min(radii), 3) if radii else None,
        "r_min_largest": round(max(radii), 3) if radii else None,
        "track_length_shortest": round(min(lengths), 1) if lengths else None,
        "track_length_mean": round(sum(lengths) / len(lengths), 1) if lengths else None,
        "track_length_longest": round(max(lengths), 1) if lengths else None,
        "track_seed_smallest": min(stats.seeds) if stats.seeds else None,
        "track_seed_largest": max(stats.seeds) if stats.seeds else None,
        "shards": len(shards),
        "manifest_sha256": build.file_sha256(manifest_path),
        "content_sha256": part_content_sha256(shards),
        "sim_version_hash": version_hash,
        "dataset_version": manifest.get("dataset_version"),
        "built": {
            "commits": sorted({str(origin.get("commit")) for origin in origins}),
            "platforms": sorted({str(origin.get("platform")) for origin in origins}),
            "pythons": sorted({str(origin.get("python")) for origin in origins}),
            "numpy": manifest.get("numpy"),
            "clean": not loose,
        },
    }
    return {"summary": summary, "seeds": stats.seeds, "hash": version_hash}


def run_guard(
    data_dir: Path, allow_partial: bool = False, allow_uncommitted: bool = False
) -> GuardReport:
    """Runs all checks on the dataset below ``data_dir``."""
    data_dir = Path(data_dir)
    findings: list[str] = []
    notes: list[str] = []
    parts: dict[str, dict] = {}

    for split, spec in splits.SPLITS.items():
        folder = data_dir / split
        manifest_path = folder / build.MANIFEST
        if not manifest_path.exists():
            if (folder / build.PARTIAL).exists():
                findings.append(f"G4 {split}: build not finished, only {build.PARTIAL} is there")
            else:
                findings.append(f"G4 {split}: no manifest at {manifest_path}")
            continue
        allow = (allow_partial, allow_uncommitted)
        part = _check_part(split, spec, folder, manifest_path, findings, notes, allow)
        if part is not None:
            parts[split] = part

    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sorted(parts[a]["seeds"] & parts[b]["seeds"])
            if shared:
                findings.append(
                    f"G1 {a} and {b} share {len(shared)} track seed(s), first {shared[0]}"
                )
    hashes = {split: part["hash"] for split, part in parts.items()}
    if len(set(hashes.values())) > 1:
        listing = ", ".join(f"{split} {value[:12]}" for split, value in hashes.items())
        findings.append(f"G8 parts were built by different code: {listing}")
    if hashes and set(hashes.values()) != {build.sim_version_hash()}:
        notes.append(
            "the data was built by other code than the code checking it; "
            "every episode was driven again with the checking code"
        )
    summary = {split: part["summary"] for split, part in parts.items()}
    return GuardReport(ok=not findings, findings=findings, summary=summary, notes=notes)


def not_covered(summary_path: Path, split: str, manifest_path: Path) -> str | None:
    """Why a guard summary does not cover a part, or ``None`` if it does.

    It covers the part when the guard passed and the summary names the
    checksum of exactly this manifest.
    """
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if summary.get("ok") is not True:
        return f"the guard did not pass on the data described by {summary_path}"
    described = summary.get("splits", {}).get(split, {}).get("manifest_sha256")
    if described != build.file_sha256(manifest_path):
        return f"{Path(manifest_path).parent} is not the data that {summary_path} describes"
    return None


def write_summary(report, path: Path) -> None:
    """Writes the summary of a guard run, the file that ``not_covered`` reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = build.source_state()
    content = {
        "checked": {
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": state["commit"],
            "git_dirty": state["dirty"],
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "ok": report.ok,
        "findings": report.findings,
        "notes": report.notes,
        "splits": report.summary,
    }
    path.write_text(
        json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a built dataset.")
    parser.add_argument("--data", required=True, type=Path, help="dataset folder")
    parser.add_argument("--summary", type=Path, help="write the summary to this JSON file")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--allow-uncommitted", action="store_true")
    args = parser.parse_args(argv)
    report = run_guard(
        args.data, allow_partial=args.allow_partial, allow_uncommitted=args.allow_uncommitted
    )
    for split, part in report.summary.items():
        print(f"{split}: {part['episodes']} episodes, {part['frames']} frames")
    for note in report.notes:
        print(f"note: {note}")
    for finding in report.findings:
        print(f"finding: {finding}")
    print("guard passed" if report.ok else f"guard failed with {len(report.findings)} finding(s)")
    if args.summary is not None:
        write_summary(report, args.summary)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
