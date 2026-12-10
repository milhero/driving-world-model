"""Training data: one part of the dataset in memory, and windows cut from its episodes.

    part = load_split(data_dir, "train", guard_summary)
    clip = part.sample(batch_rng(seed, step), batch=32, length=16)

Only the parts in ``OPEN_SPLITS`` can be loaded. The test parts stay closed
until the hypotheses are registered; a request for one is refused before any
file of the dataset is opened. A part loads only if its files match its
manifest and a guard run that passed describes exactly this manifest.

A part is held as numpy arrays in the layout of the shards, one row per
episode: ``images`` (E, T + 1, 64, 96, 3) uint8 and so on (see
``dwm.data.build``). The training part of dataset v1 takes about 7.4 GB.

A window is ``length`` consecutive frames of one episode, never more than one.
``actions[:, k]`` of a window is the command that leads from its frame ``k``
to frame ``k + 1``, so a window of ``length`` frames holds ``length - 1``
commands. The batch of a training step is a function of the seed of the run
and the number of the step alone (``batch_rng``), so a run that is stopped
and continued sees the same batches as one that is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dwm.data import build, guard

OPEN_SPLITS = ("train", "val")
# Purpose number of the random stream that draws the windows of a batch. The
# purposes 0 to 2 belong to the dataset, see ``dwm.data.splits``.
PURPOSE_BATCH = 3
FIELDS = ("images", "actions", "states", "valid", "takeover", "curvature")


class ClosedSplitError(PermissionError):
    """A part of the dataset that this stage of the work must not read."""


def batch_rng(seed: int, step: int) -> np.random.Generator:
    """The random stream that draws the batch of training step ``step``."""
    return np.random.default_rng([int(seed), int(step), PURPOSE_BATCH])


@dataclass(frozen=True)
class Clip:
    """A batch of windows. Arrays have the batch on the first axis."""

    images: np.ndarray  # (B, L, H, W, 3) uint8
    actions: np.ndarray  # (B, L - 1, 2) float32
    states: np.ndarray  # (B, L, 6) float32
    valid: np.ndarray  # (B, L) bool
    episode: np.ndarray  # (B,) index of the episode within the part
    start: np.ndarray  # (B,) first frame of the window within its episode


@dataclass(frozen=True)
class SplitData:
    """All episodes of one part, as loaded by ``load_split``."""

    split: str
    manifest_sha256: str
    images: np.ndarray
    actions: np.ndarray
    states: np.ndarray
    valid: np.ndarray
    takeover: np.ndarray
    curvature: np.ndarray
    driver_kind: tuple[str, ...]
    track_seed: np.ndarray

    @property
    def n_episodes(self) -> int:
        return int(self.images.shape[0])

    @property
    def n_frames(self) -> int:
        """Frames per episode."""
        return int(self.images.shape[1])

    def windows(self, episode: np.ndarray, start: np.ndarray, length: int) -> Clip:
        """The windows of ``length`` frames that begin at ``start`` in ``episode``."""
        episode = np.asarray(episode, dtype=np.int64)
        start = np.asarray(start, dtype=np.int64)
        self._check_length(length)
        if ((start < 0) | (start + length > self.n_frames)).any():
            raise ValueError(f"a window of {length} frames must lie within one episode")
        frames = start[:, None] + np.arange(length)
        rows = episode[:, None]
        return Clip(
            images=self.images[rows, frames],
            actions=self.actions[rows, frames[:, :-1]],
            states=self.states[rows, frames],
            valid=self.valid[rows, frames],
            episode=episode,
            start=start,
        )

    def sample(self, rng: np.random.Generator, batch: int, length: int) -> Clip:
        """``batch`` windows of ``length`` frames, each episode and each start equally likely."""
        self._check_length(length)
        episode = rng.integers(0, self.n_episodes, size=batch)
        start = rng.integers(0, self.n_frames - length + 1, size=batch)
        return self.windows(episode, start, length)

    def _check_length(self, length: int) -> None:
        if not 2 <= length <= self.n_frames:
            raise ValueError(f"a window holds 2 to {self.n_frames} frames, got {length}")


def load_split(
    data_dir: Path, split: str, guard_summary: Path, *, episodes: int | None = None
) -> SplitData:
    """Loads part ``split`` of the dataset below ``data_dir`` into memory.

    ``guard_summary`` is the summary of a guard run that passed on this very
    data. ``episodes`` loads only the first episodes, from the shards that
    hold them; the checksums of all shards of the part are checked even so.
    Raises ``ClosedSplitError`` for a part outside of ``OPEN_SPLITS`` and
    ``build.DatasetError`` if the data is not what its manifest and the guard
    summary describe.
    """
    if split not in OPEN_SPLITS:
        raise ClosedSplitError(
            f"{split!r} is not open for training and selection; open are {OPEN_SPLITS}"
        )
    manifest_path, manifest = build.open_split(data_dir, split)
    refusal = guard.not_covered(guard_summary, split, manifest_path)
    if refusal is not None:
        raise build.DatasetError(refusal)
    total = manifest["episodes"] if episodes is None else int(episodes)
    if not 1 <= total <= manifest["episodes"]:
        raise ValueError(f"episodes must lie in 1..{manifest['episodes']}, got {episodes}")

    arrays: dict[str, np.ndarray] = {}
    kinds: list[str] = []
    seeds: list[np.ndarray] = []
    filled = 0
    for entry in manifest["shards"]:
        if filled == total:
            break
        with np.load(manifest_path.parent / entry["name"]) as z:
            take = min(int(entry["episodes"]), total - filled)
            for name in FIELDS:
                values = z[name]
                if name not in arrays:  # one allocation for the whole part
                    arrays[name] = np.empty((total, *values.shape[1:]), dtype=values.dtype)
                arrays[name][filled : filled + take] = values[:take]
            kinds.extend(str(kind) for kind in z["driver_kind"][:take])
            seeds.append(z["track_seed"][:take])
        filled += take
    return SplitData(
        split=split,
        manifest_sha256=build.file_sha256(manifest_path),
        driver_kind=tuple(kinds),
        track_seed=np.concatenate(seeds),
        **arrays,
    )
