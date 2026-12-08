"""Checks a built dataset before anything is trained or measured on it.

    python -m dwm.data.guard --data <dir> [--summary <file>] [--allow-partial]

The exit status is 1 if there is any finding. The checks:

    G1  The track seeds stored in the files of different parts do not overlap.
    G2  The stored track seeds follow the plan of their part, and every track,
        built again from its seed, has its tightest radius in the range of its part.
    G3  No part other than the novel one contains a track whose tightest radius
        lies below the range of the known parts.
    G4  Every part has a finished manifest, every file it names is there with the
        right checksum, and there is no shard file that the manifest does not name.
    G5  The number of episodes of every part is the planned one. Otherwise the
        finding is "partial dataset"; with ``allow_partial`` it is only a note.
    G6  No NaN, commands within [-1, 1], known driver kinds.
    G7  Every field has the expected shape and type.
    G8  All parts carry the same version hash and the current dataset version.

The summary holds, for every part, the numbers that the data card refers to.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

from dwm.data import build, splits
from dwm.sim.track import TrackGenerationError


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
        "track_seed": ((episodes,), np.dtype(np.int64)),
        "driver_kind": ((episodes,), np.dtype("<U16")),
    }


def _field_headers(path: Path) -> dict:
    """Shape and type of every field of a shard, without unpacking the values."""
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            with archive.open(member) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                else:
                    shape, _, dtype = np.lib.format.read_array_header_2_0(f)
            headers[member.removesuffix(".npy")] = (shape, dtype)
    return headers


class _PartStats:
    def __init__(self):
        self.episodes = self.frames = self.steps = 0
        self.off_road = self.takeover = self.invalid = 0
        self.speed_sum = 0.0
        self.kinds: dict[str, int] = {}
        self.seeds: set[int] = set()

    def add(self, arrays: dict) -> None:
        states = arrays["states"]
        self.episodes += states.shape[0]
        self.frames += states.shape[0] * states.shape[1]
        self.steps += arrays["takeover"].size
        self.off_road += int((states[..., 5] != 0).sum())
        self.takeover += int(arrays["takeover"].sum())
        self.invalid += int((~arrays["valid"]).sum())
        self.speed_sum += float(states[..., 3].sum(dtype=np.float64))
        for kind in arrays["driver_kind"].tolist():
            self.kinds[kind] = self.kinds.get(kind, 0) + 1
        self.seeds.update(int(seed) for seed in arrays["track_seed"])


def _share(count: float, total: int) -> float | None:
    return None if total == 0 else round(count / total, 6)


def _check_shard(split, spec, folder, manifest, entry, findings, stats) -> None:
    name = entry["name"]
    path = folder / name
    where = f"{split}/{name}"
    if not path.exists():
        findings.append(f"G4 {where}: file is missing")
        return
    if build.file_sha256(path) != entry["sha256"]:
        findings.append(f"G4 {where}: checksum differs from the manifest")
        return

    camera = manifest["config"]["sim"]["camera"]
    expected = _expected_fields(
        entry["episodes"], manifest["episode_steps"], camera["height"], camera["width"]
    )
    try:
        headers = _field_headers(path)
        with np.load(path) as z:
            arrays = {name: z[name] for name in z.files if name != "images"}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        findings.append(f"G7 {where}: cannot be read ({error})")
        return
    wrong = False
    for field, (shape, dtype) in expected.items():
        if field not in headers:
            findings.append(f"G7 {where}: field {field} is missing")
            wrong = True
        elif headers[field] != (shape, dtype):
            got_shape, got_dtype = headers[field]
            findings.append(
                f"G7 {where}: field {field} is {got_dtype} {got_shape}, expected {dtype} {shape}"
            )
            wrong = True
    for field in sorted(set(headers) - set(expected)):
        findings.append(f"G7 {where}: unexpected field {field}")
        wrong = True
    if wrong:
        return

    actions, states = arrays["actions"], arrays["states"]
    if np.isnan(actions).any() or np.isnan(states).any():
        findings.append(f"G6 {where}: NaN in actions or states")
    elif np.abs(actions).max(initial=0.0) > 1.0:
        findings.append(f"G6 {where}: commands outside of [-1, 1]")
    unknown = sorted(set(arrays["driver_kind"].tolist()) - set(splits.DRIVER_MIX))
    if unknown:
        findings.append(f"G6 {where}: unknown driver kinds {unknown}")

    # The position of a shard in its part follows from its name.
    first = int(name.removeprefix("shard-").removesuffix(".npz")) * (
        manifest["config"]["shard_episodes"]
    )
    planned = spec.seed_base + (first + np.arange(entry["episodes"])) % spec.n_tracks
    if not np.array_equal(arrays["track_seed"], planned):
        findings.append(f"G2 {where}: track seeds do not follow the plan of {split}")
    stats.add(arrays)


def run_guard(data_dir: Path, allow_partial: bool = False) -> GuardReport:
    """Runs all checks on the dataset below ``data_dir``."""
    data_dir = Path(data_dir)
    findings: list[str] = []
    notes: list[str] = []
    summary: dict = {}
    seeds: dict[str, set[int]] = {}
    hashes: dict[str, str] = {}

    for split, spec in splits.SPLITS.items():
        folder = data_dir / split
        manifest_path = folder / build.MANIFEST
        if not manifest_path.exists():
            if (folder / build.PARTIAL).exists():
                findings.append(f"G4 {split}: build not finished, only {build.PARTIAL} is there")
            else:
                findings.append(f"G4 {split}: no manifest at {manifest_path}")
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            shards = sorted(manifest["shards"], key=lambda entry: entry["name"])
            hashes[split] = manifest["sim_version_hash"]
            built_range = tuple(manifest["config"]["split"]["rmin_range"])
            listed = sum(entry["episodes"] for entry in shards)
        except (ValueError, KeyError, TypeError) as error:
            findings.append(f"G4 {split}: manifest cannot be used ({error!r})")
            continue

        if manifest.get("dataset_version") != splits.DATASET_VERSION:
            findings.append(
                f"G8 {split}: dataset version {manifest.get('dataset_version')!r}, "
                f"expected {splits.DATASET_VERSION!r}"
            )
        if listed != manifest["episodes"]:
            findings.append(
                f"G5 {split}: manifest claims {manifest['episodes']} episodes, "
                f"its shards hold {listed}"
            )
        if manifest["episodes"] != spec.n_episodes:
            message = (
                f"G5 {split}: partial dataset, {manifest['episodes']} of "
                f"{spec.n_episodes} episodes"
            )
            (notes if allow_partial else findings).append(message)
        named = {entry["name"] for entry in shards}
        for stray in sorted(p.name for p in folder.glob("shard-*.npz") if p.name not in named):
            findings.append(f"G4 {split}/{stray}: file is not named in the manifest")

        stats = _PartStats()
        for entry in shards:
            _check_shard(split, spec, folder, manifest, entry, findings, stats)
        seeds[split] = stats.seeds

        radii = []
        low, high = spec.rmin_range
        for seed in sorted(stats.seeds):
            try:
                r_min = build._track(seed, built_range).r_min
            except TrackGenerationError as error:
                findings.append(f"G2 {split}: track {seed} cannot be built again ({error})")
                continue
            radii.append(r_min)
            if not low <= r_min <= high:
                findings.append(
                    f"G2 {split}: track {seed} has r_min {r_min:.2f}, "
                    f"outside of the range {low} to {high} of its part"
                )
            if split != splits.NOVEL_SPLIT and r_min < splits.KNOWN_RMIN[0]:
                findings.append(
                    f"G3 {split}: track {seed} has r_min {r_min:.2f}, "
                    f"below {splits.KNOWN_RMIN[0]} which is reserved for {splits.NOVEL_SPLIT}"
                )

        summary[split] = {
            "episodes": stats.episodes,
            "frames": stats.frames,
            "tracks": len(stats.seeds),
            "driver_share": {
                kind: _share(stats.kinds.get(kind, 0), stats.episodes)
                for kind in splits.DRIVER_MIX
            },
            "off_road_share": _share(stats.off_road, stats.frames),
            "takeover_share": _share(stats.takeover, stats.steps),
            "invalid_share": _share(stats.invalid, stats.frames),
            "speed_mean": _share(stats.speed_sum, stats.frames),
            "r_min_smallest": round(min(radii), 3) if radii else None,
            "r_min_largest": round(max(radii), 3) if radii else None,
            "manifest_sha256": build.file_sha256(manifest_path),
            "sim_version_hash": manifest["sim_version_hash"],
            "dataset_version": manifest.get("dataset_version"),
        }

    names = list(seeds)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sorted(seeds[a] & seeds[b])
            if shared:
                findings.append(
                    f"G1 {a} and {b} share {len(shared)} track seed(s), first {shared[0]}"
                )
    if len(set(hashes.values())) > 1:
        listing = ", ".join(f"{split} {value[:12]}" for split, value in hashes.items())
        findings.append(f"G8 parts were built by different code: {listing}")
    if hashes and set(hashes.values()) != {build.sim_version_hash()}:
        notes.append(
            "the data was built by other code than the code checking it; "
            "tracks were built again with the checking code"
        )
    return GuardReport(ok=not findings, findings=findings, summary=summary, notes=notes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a built dataset.")
    parser.add_argument("--data", required=True, type=Path, help="dataset folder")
    parser.add_argument("--summary", type=Path, help="write the summary to this JSON file")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    report = run_guard(args.data, allow_partial=args.allow_partial)
    for split, part in report.summary.items():
        print(f"{split}: {part['episodes']} episodes, {part['frames']} frames")
    for note in report.notes:
        print(f"note: {note}")
    for finding in report.findings:
        print(f"finding: {finding}")
    print("guard passed" if report.ok else f"guard failed with {len(report.findings)} finding(s)")
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        content = {
            "ok": report.ok,
            "findings": report.findings,
            "notes": report.notes,
            "splits": report.summary,
        }
        args.summary.write_text(
            json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
