"""Writes the golden rollouts that the browser port is checked against.

    python tools/export_golden.py

Python is the reference for the simulator. This tool records, for one track
of the known range and one of the novel range, what the reference does with
a fixed sequence of commands: the vehicle state and the true position on the
track at every step, and the driver view at every 30th step. It also writes
the two tracks in the file format the browser port loads, and all constants.

Each rollout starts shortly before the seam of the track. For the first 200
steps the commands come from the lane-holding driver, so the run stays on the
road and crosses the seam. After that the commands are random and held for a
while, so the run also leaves the road.

Both rollouts keep to their lane and to the direction of the track for as
long as they are on the road. A third rollout, the manoeuvre, covers what
they leave out. It starts on the track of the known range at a negative
distance, in the other lane, facing against the track and faster than the
vehicle can go. It holds the top speed, brakes to a standstill and keeps
braking, turns around across the left edge of the road and returns to its
lane.

A rollout only visits the part of the plane it drives through. The probes
cover the rest: points all over the map and beyond it with their projection
onto the track, and positions along the track with their pose. The track of
the novel range is one with a bend tighter than the reach of its map. Around
the centre of such a bend lie the points for which the projection finds no
foot point, and a third group of probes is placed there. It holds, on purpose,
points that need the last step of the segment walk and points that are one
step short, so a port with another bound of the walk cannot pass.

The files in ``tests/golden`` are checked in. ``tests/test_golden.py`` checks
that the Python simulator still reproduces them, and the tests of the browser
port check the same files with the same tolerances.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

from dwm.data.drivers import PursuitDriver
from dwm.data.splits import FIXTURE_SEED_BASE, KNOWN_RMIN, NOVEL_RMIN
from dwm.sim.config import SimConfig, config_to_dict
from dwm.sim.track import (
    _MAX_WALK,
    Track,
    generate_track,
    pose_at,
    project_with_tangent,
    track_to_json,
)
from dwm.sim.world import World, wrap_half

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "tests" / "golden"
# Both tracks come from seeds that no part of the dataset uses.
RUNS = {"known": (FIXTURE_SEED_BASE, KNOWN_RMIN), "novel": (FIXTURE_SEED_BASE + 1, NOVEL_RMIN)}
MANOEUVRE = "manoeuvre"  # name of the third rollout, on the track of the known range
STEPS = 300
DRIVEN_STEPS = 200  # steps with the lane-holding driver, the rest is random
IMAGE_EVERY = 30
START_SPEED = 8.0
START_BEFORE_SEAM = 40.0  # metres, so that every rollout crosses the seam of the track
MANOEUVRE_STEPS = 240
MANOEUVRE_STRETCH = 150.0  # metres of the straightest stretch of the track, where it starts
AGAINST_STEPS = 25  # steps at full throttle against the direction of the track
STANDING_STEPS = 8  # steps of full braking after the vehicle has come to a standstill
PROBES = 300  # per kind of probe
PROBE_REACH = 25.0  # metres to either side of the centre line, beyond what the map knows
BEND_REACH = 3.0  # metres around the centre of a tight bend
BEND_CANDIDATES = 200_000  # points tried there to find the rare kinds below
NO_FOOT_POINT_PROBES = 30  # points the map knows but the walk finds no foot point for
WALK_EDGE_PROBES = 20  # points on either side of the bound of the walk, per side
SEAM_PROBES = 20  # probes on the last segment, which leads back to the first point
SEAM_REACH = 6.0  # largest lateral offset of a probe on the last segment, in metres

# Tolerances of the gate, the same for the Python check and for the browser port.
STATE_TOLERANCE = 1e-9  # largest allowed difference of any recorded number at any step
PIXEL_STEP = 1  # a channel value may differ by this much without counting
PIXELS_ALLOWED = 6  # pixels per image that may differ by more
PIXELS_TOUCHED_SHARE = 0.01  # share of the pixels of an image that may differ at all
IMAGES_TOUCHED = 2  # images of all golden rollouts together that may differ at all


def golden_start(track: Track) -> dict:
    return {"s": track.length - START_BEFORE_SEAM, "speed": START_SPEED}


def golden_commands(track: Track, steps: int = STEPS) -> list[list[float]]:
    """The command sequence of a rollout: first the driver, then held random commands."""
    rng = np.random.default_rng([track.seed, 99])
    world = World(track, render_images=False)
    driver = PursuitDriver(rng)
    obs = world.reset(**golden_start(track))
    commands: list[list[float]] = []
    for _ in range(min(DRIVEN_STEPS, steps)):
        steer, accel = driver.act(obs, track)
        commands.append([float(steer), float(accel)])
        obs = world.step(steer, accel)
    while len(commands) < steps:
        hold = int(rng.integers(5, 16))
        steer = min(max(0.3 * float(rng.standard_normal()), -1.0), 1.0)
        accel = float(rng.uniform(-0.5, 1.0))
        commands += [[steer, accel]] * hold
    return commands[:steps]


def manoeuvre_start(track: Track) -> dict:
    """Start of the manoeuvre: near the end of the straightest stretch, one lap back."""
    n = len(track.points)
    window = int(MANOEUVRE_STRETCH / track.params.ds)
    bend = np.abs(np.concatenate([track.curvature, track.curvature[:window]]))
    first = int(np.lib.stride_tricks.sliding_window_view(bend, window)[:n].max(axis=1).argmin())
    return {
        "s": float(track.s_at[first]) + MANOEUVRE_STRETCH - 10.0 - track.length,
        "d": -track.params.lane_center,
        "heading_error": math.pi + 0.05,
        "speed": 30.0,
    }


def manoeuvre_commands(track: Track, steps: int = MANOEUVRE_STEPS) -> list[list[float]]:
    """The command sequence of the manoeuvre, from a fixed rule for each of its parts."""
    world = World(track, render_images=False)
    home = PursuitDriver(noise=0.0, vehicle=world.config.vehicle)
    obs = world.reset(**manoeuvre_start(track))
    lane = -track.params.lane_center
    commands: list[list[float]] = []
    standing = 0
    part = "against"
    for step in range(steps):
        if part == "against" and step >= AGAINST_STEPS:
            part = "brake"
        if part == "brake" and standing >= STANDING_STEPS:
            part = "turn"
        if part == "turn" and abs(obs.heading_error) < 0.4:
            part = "home"
        if part in ("against", "brake"):
            # Hold the other lane while facing against the track.
            turned = wrap_half(obs.heading_error - math.pi, math.tau)
            steer = min(max(0.3 * (obs.d - lane) - 1.5 * turned, -1.0), 1.0)
            accel = 1.0 if part == "against" else -1.0
        elif part == "turn":
            steer, accel = -1.0, 0.5
        else:
            steer, accel = home.act(obs, track)
        commands.append([float(steer), float(accel)])
        obs = world.step(steer, accel)
        if part == "brake" and obs.speed == 0.0:
            standing += 1
    return commands


def golden_rollout(track: Track, commands: list[list[float]], start: dict | None = None) -> dict:
    """Runs the commands from the start and records every step."""
    world = World(track)
    start = golden_start(track) if start is None else start
    obs = world.reset(**start)
    states, off_road, valid, images = [], [], [], {}

    def record(step: int) -> None:
        v = world.state
        states.append([v.x, v.y, v.heading, v.speed, v.steer, obs.s, obs.d, obs.heading_error])
        off_road.append(obs.off_road)
        valid.append(obs.valid)
        if step % IMAGE_EVERY == 0:
            images[str(step)] = base64.b64encode(obs.image.tobytes()).decode("ascii")

    record(0)
    for step, (steer, accel) in enumerate(commands, start=1):
        obs = world.step(steer, accel)
        record(step)
    return {
        "start": start,
        "commands": commands,
        "state_columns": ["x", "y", "heading", "speed", "steer", "s", "d", "heading_error"],
        "states": states,
        "off_road": off_road,
        "valid": valid,
        "image_shape": list(obs.image.shape),
        "images": images,
    }


def on_the_map(track: Track, xy: np.ndarray) -> np.ndarray:
    """True where the lookup grid of the track knows a segment near the point."""
    cell = track.params.index_cell
    ny, nx = track.grid.shape
    ix = np.floor((xy[:, 0] - track.grid_origin[0]) / cell).astype(int)
    iy = np.floor((xy[:, 1] - track.grid_origin[1]) / cell).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    known = np.zeros(len(xy), dtype=bool)
    known[inside] = track.grid[iy[inside], ix[inside]] >= 0
    return known


def golden_probe_points(track: Track) -> tuple[list[list[float]], list[list[float]]]:
    """Where the probes are taken: points of the plane, and (s, d) positions on the track."""
    rng = np.random.default_rng([track.seed, 98])
    ny, nx = track.grid.shape
    low = np.array(track.grid_origin) - PROBE_REACH
    high = np.array(track.grid_origin) + np.array([nx, ny]) * track.params.index_cell
    anywhere = rng.uniform(low, high + PROBE_REACH, (PROBES, 2))
    # Laps before the first and after it are included on purpose.
    along = rng.uniform(-track.length, 2.0 * track.length, 2 * PROBES)
    across = rng.uniform(-PROBE_REACH, PROBE_REACH, 2 * PROBES)
    near = [pose_at(track, float(along[i]), float(across[i]))[:2] for i in range(PROBES)]
    groups = [anywhere, np.array(near)]
    # Points whose bend is so tight that its centre lies on the map.
    tight = np.flatnonzero(np.abs(track.curvature) > 1.0 / track.params.index_margin)
    if len(tight) > 0:
        pick = rng.choice(tight, BEND_CANDIDATES)
        normal = np.stack([-track.tangent[pick, 1], track.tangent[pick, 0]], axis=1)
        centre = track.points[pick] + normal / track.curvature[pick, None]
        tried = centre + rng.uniform(-BEND_REACH, BEND_REACH, (BEND_CANDIDATES, 2))
        # Three kinds of points are rare and kept on purpose: the walk needs its last
        # step, the walk is one step short, the walk finds no foot point at all. The
        # points as they come fill up the group.
        rests = project_with_tangent(track, tried)[2]
        last_step = rests & ~project_with_tangent(track, tried, max_walk=_MAX_WALK - 1)[2]
        one_short = ~rests & project_with_tangent(track, tried, max_walk=_MAX_WALK + 1)[2]
        lost = on_the_map(track, tried) & ~rests & ~one_short
        rare = [
            tried[last_step][:WALK_EDGE_PROBES],
            tried[one_short][:WALK_EDGE_PROBES],
            tried[lost][:NO_FOOT_POINT_PROBES],
        ]
        usual = tried[~(last_step | one_short | lost)]
        groups += [*rare, usual[: PROBES - sum(len(group) for group in rare)]]
    # The last segment, from the last point back to the first one, and the seam itself.
    # These probes follow a fixed pattern and come last, so the ones before them stay.
    inside = (np.arange(SEAM_PROBES) + 0.5) / SEAM_PROBES
    seam_s = track.s_at[-2] + inside * (track.length - track.s_at[-2])
    seam_d = np.linspace(-SEAM_REACH, SEAM_REACH, SEAM_PROBES)
    seam = [[float(s), float(d)] for s, d in zip(seam_s, seam_d, strict=True)]
    groups.append(np.array([pose_at(track, s, d)[:2] for s, d in seam]))
    # A distance just below zero is folded to the track length itself by rounding.
    laps = [[0.0, 0.0], [track.length, 1.0], [-track.length, -1.0], [-1e-300, 0.5]]
    points = np.concatenate(groups).tolist()
    positions = np.stack([along[PROBES:], across[PROBES:]], axis=1).tolist()
    return points, positions + seam + laps


def golden_probes(track: Track, points: list[list[float]], positions: list[list[float]]) -> dict:
    """What the reference answers at the probes."""
    d, s, valid, ux, uy = project_with_tangent(track, np.array(points))
    projection = [
        [float(d[i]), float(s[i]), float(ux[i]), float(uy[i])] if valid[i] else None
        for i in range(len(points))
    ]
    return {
        "points": points,
        "projection_columns": ["d", "s", "ux", "uy"],
        "projection": projection,
        "positions": positions,
        "pose_columns": ["x", "y", "direction"],
        "poses": [list(pose_at(track, s, d)) for s, d in positions],
    }


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    config = config_to_dict(SimConfig())
    (GOLDEN_DIR / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    for name, (seed, rmin_range) in RUNS.items():
        track = generate_track(seed, rmin_range)
        rollout = golden_rollout(track, golden_commands(track))
        rollout["track"] = f"track-{name}.json"
        _write(GOLDEN_DIR / f"track-{name}.json", track_to_json(track))
        _write(GOLDEN_DIR / f"rollout-{name}.json", rollout)
        probes = golden_probes(track, *golden_probe_points(track))
        probes["track"] = rollout["track"]
        _write(GOLDEN_DIR / f"probes-{name}.json", probes)
        if name == "known":
            start = manoeuvre_start(track)
            manoeuvre = golden_rollout(track, manoeuvre_commands(track), start)
            manoeuvre["track"] = rollout["track"]
            _write(GOLDEN_DIR / f"rollout-{MANOEUVRE}.json", manoeuvre)
            m = np.array(manoeuvre["states"])
            print(
                f"{MANOEUVRE}: s from {m[:, 5].min():.0f} to {m[:, 5].max():.0f}, "
                f"speed from {m[:, 3].min():.1f} to {m[:, 3].max():.1f}, "
                f"d from {m[:, 6].min():.1f} to {m[:, 6].max():.1f}, "
                f"off road {np.mean(manoeuvre['off_road']):.0%}, "
                f"unknown {1 - np.mean(manoeuvre['valid']):.0%}"
            )
        known = np.mean([p is not None for p in probes["projection"]])
        d = np.array(rollout["states"])[:, 6]
        print(
            f"{name}: track {seed}, {track.length:.0f} m, {len(track.points)} points, "
            f"off road {np.mean(rollout['off_road']):.0%}, "
            f"unknown {1 - np.mean(rollout['valid']):.0%}, d from {d.min():.1f} to {d.max():.1f}, "
            f"probes on the map {known:.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
