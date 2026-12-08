"""The four parts of the dataset and the plan for every episode.

The parts are separated by track seed. ``test_novel`` is the only part whose
tracks have a tightest curve radius below the range used everywhere else.
Track seeds from ``FIXTURE_SEED_BASE`` on belong to no part. Tests and the
golden files of the browser port take their tracks from there.

Everything here is read when a function is called, not when the module is
imported, so a test can shrink the numbers.

Random streams. Every stream of the dataset is ``default_rng([seed, n, purpose])``:

    purpose 0  a track: seed is the track seed, n the attempt of the generator
               (written there as ``[seed, attempt]``, which is the same stream)
    purpose 1  an episode, driver and start: seed is the seed base of the part,
               n the index of the episode
    purpose 2  the order of the driver kinds within a part: seed is the seed
               base of the part, n is 0

A new use of randomness gets a new purpose number, never 0.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

DATASET_VERSION = "v1"
EPISODE_STEPS = 200  # commands per episode, at 10 per second
SHARD_EPISODES = 100  # episodes per file
DRIVER_MIX = {"pursuit": 0.60, "random": 0.15, "recovery": 0.25}

KNOWN_RMIN = (30.0, 60.0)  # range of the tightest curve radius, metres
NOVEL_RMIN = (15.0, 25.0)
NOVEL_SPLIT = "test_novel"  # the only part with tracks below KNOWN_RMIN
FIXTURE_SEED_BASE = 9_000_000  # track seeds from here on are in no part of the dataset


class SplitSpec(NamedTuple):
    seed_base: int
    n_tracks: int
    n_episodes: int
    rmin_range: tuple[float, float]


# The novel part is larger than the other test part. A track of the novel range is
# tight only in places, so only a small share of its frames lies on a stretch below
# the known range (``novel_range_frame_share`` in the summary of the guard).
SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec(1_000_000, 200, 2000, KNOWN_RMIN),
    "val": SplitSpec(2_000_000, 20, 100, KNOWN_RMIN),
    "test_known": SplitSpec(3_000_000, 20, 100, KNOWN_RMIN),
    "test_novel": SplitSpec(4_000_000, 30, 300, NOVEL_RMIN),
}


class EpisodePlan(NamedTuple):
    track_seed: int
    driver_kind: str
    rng_seed: tuple[int, int, int]  # seed of the random stream for driver and start


def split_spec(split: str) -> SplitSpec:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {sorted(SPLITS)}")
    return SPLITS[split]


def track_seeds(split: str) -> list[int]:
    """The track seeds of a part: its seed base and the following numbers."""
    spec = split_spec(split)
    return [spec.seed_base + i for i in range(spec.n_tracks)]


def driver_order_stream(split: str) -> list[int]:
    """Seed of the random stream that orders the driver kinds of a part."""
    return [split_spec(split).seed_base, 0, 2]


@lru_cache(maxsize=16)
def _driver_order(stream: tuple[int, ...], count: int, mix: tuple[tuple[str, float], ...]):
    total = sum(share for _, share in mix)
    exact = [count * share / total for _, share in mix]
    numbers = [int(x) for x in exact]
    # Hand out what rounding down left over, largest remainder first.
    by_remainder = sorted(range(len(mix)), key=lambda i: (numbers[i] - exact[i], i))
    for i in by_remainder[: count - sum(numbers)]:
        numbers[i] += 1
    kinds = [kind for (kind, _), number in zip(mix, numbers, strict=True) for _ in range(number)]
    order = np.random.default_rng(list(stream)).permutation(count)
    return tuple(kinds[int(i)] for i in order)


def driver_kinds(split: str) -> tuple[str, ...]:
    """The kind of driver of every episode of a part, in the order of the episodes.

    Every part holds the shares of ``DRIVER_MIX`` exactly (as close as whole
    numbers allow), so that two parts never differ by the luck of a draw. The
    order is random and fixed by the seed base of the part.
    """
    spec = split_spec(split)
    stream = tuple(driver_order_stream(split))
    return _driver_order(stream, spec.n_episodes, tuple(DRIVER_MIX.items()))


def episode_plan(split: str, index: int) -> EpisodePlan:
    """Track and kind of driver for episode ``index`` of a part. Tracks take turns."""
    spec = split_spec(split)
    if not 0 <= index < spec.n_episodes:
        raise ValueError(f"episode {index} is outside of {split} (0 to {spec.n_episodes - 1})")
    return EpisodePlan(
        track_seed=spec.seed_base + index % spec.n_tracks,
        driver_kind=driver_kinds(split)[index],
        rng_seed=(spec.seed_base, index, 1),
    )
