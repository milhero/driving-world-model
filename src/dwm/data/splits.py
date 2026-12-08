"""The four parts of the dataset and the plan for every episode.

The parts are separated by track seed. ``test_novel`` is the only part whose
tracks have a tightest curve radius below the range used everywhere else.

Everything here is read when a function is called, not when the module is
imported, so a test can shrink the numbers.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

DATASET_VERSION = "v1"
EPISODE_STEPS = 200  # commands per episode, at 10 per second
SHARD_EPISODES = 100  # episodes per file
DRIVER_MIX = {"pursuit": 0.60, "random": 0.15, "recovery": 0.25}

KNOWN_RMIN = (30.0, 60.0)  # range of the tightest curve radius, metres
NOVEL_RMIN = (15.0, 25.0)
NOVEL_SPLIT = "test_novel"  # the only part with tracks below KNOWN_RMIN


class SplitSpec(NamedTuple):
    seed_base: int
    n_tracks: int
    n_episodes: int
    rmin_range: tuple[float, float]


SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec(1_000_000, 200, 2000, KNOWN_RMIN),
    "val": SplitSpec(2_000_000, 20, 100, KNOWN_RMIN),
    "test_known": SplitSpec(3_000_000, 20, 100, KNOWN_RMIN),
    "test_novel": SplitSpec(4_000_000, 20, 100, NOVEL_RMIN),
}


class EpisodePlan(NamedTuple):
    track_seed: int
    driver_kind: str
    rng_seed: tuple[int, int]  # the builder derives the random streams of the episode from it


def split_spec(split: str) -> SplitSpec:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {sorted(SPLITS)}")
    return SPLITS[split]


def track_seeds(split: str) -> list[int]:
    """The track seeds of a part: its seed base and the following numbers."""
    spec = split_spec(split)
    return [spec.seed_base + i for i in range(spec.n_tracks)]


def episode_plan(split: str, index: int) -> EpisodePlan:
    """Track and kind of driver for episode ``index`` of a part.

    Tracks take turns. The kind of driver is drawn with the shares of
    ``DRIVER_MIX`` from a random stream that belongs to this episode alone.
    """
    spec = split_spec(split)
    if not 0 <= index < spec.n_episodes:
        raise ValueError(f"episode {index} is outside of {split} (0 to {spec.n_episodes - 1})")
    kinds = list(DRIVER_MIX)
    shares = np.array([DRIVER_MIX[k] for k in kinds], dtype=np.float64)
    draw = float(np.random.default_rng([spec.seed_base, index]).random())
    pick = int(np.searchsorted(np.cumsum(shares / shares.sum()), draw, side="right"))
    return EpisodePlan(
        track_seed=spec.seed_base + index % spec.n_tracks,
        driver_kind=kinds[min(pick, len(kinds) - 1)],
        rng_seed=(spec.seed_base, index),
    )
