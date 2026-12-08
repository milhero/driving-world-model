"""The Python simulator against the checked-in golden rollouts.

The browser port is tested against the same files with the same tolerances,
so these tests also say that the files still describe the reference.
"""

import base64
import json
import math

import numpy as np
import pytest

from dwm.data import splits
from dwm.sim.config import SimConfig, config_to_dict
from dwm.sim.track import generate_track, project, project_with_tangent, track_from_json
from tools import export_golden as golden

RUNS = sorted(golden.RUNS)


def load(name):
    return json.loads((golden.GOLDEN_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=RUNS)
def run(request):
    """One golden rollout: the stored record, its track and a fresh replay of its commands."""
    stored = load(f"rollout-{request.param}.json")
    track = track_from_json(load(stored["track"]))
    return request.param, stored, track, golden.golden_rollout(track, stored["commands"])


@pytest.fixture(scope="module")
def manoeuvre():
    """The manoeuvre rollout: the stored record, its track and a fresh replay."""
    stored = load("rollout-manoeuvre.json")
    track = track_from_json(load(stored["track"]))
    return stored, track, golden.golden_rollout(track, stored["commands"], stored["start"])


def images_of(record):
    shape = tuple(record["image_shape"])
    return {
        step: np.frombuffer(base64.b64decode(data), dtype=np.uint8).reshape(shape).astype(int)
        for step, data in record["images"].items()
    }


def test_manoeuvre_is_reproduced(manoeuvre):
    stored, _, replay = manoeuvre
    want, got = np.array(stored["states"]), np.array(replay["states"])
    assert want.shape == (golden.MANOEUVRE_STEPS + 1, len(stored["state_columns"]))
    assert np.abs(got - want).max() <= golden.STATE_TOLERANCE
    assert replay["off_road"] == stored["off_road"] and replay["valid"] == stored["valid"]
    fresh = images_of(replay)
    assert len(fresh) >= 8
    for step, want_image in images_of(stored).items():
        off = np.abs(fresh[step] - want_image).max(axis=-1)
        assert int((off > golden.PIXEL_STEP).sum()) <= golden.PIXELS_ALLOWED, step
        assert np.mean(off > 0) <= golden.PIXELS_TOUCHED_SHARE, step


def test_manoeuvre_covers_what_the_other_rollouts_leave_out(manoeuvre):
    stored, track, _ = manoeuvre
    vehicle = SimConfig().vehicle
    states, commands = np.array(stored["states"]), np.array(stored["commands"])
    speed, s, d, heading_error = states[:, 3], states[:, 5], states[:, 6], states[:, 7]
    start = stored["start"]
    assert stored["track"] == "track-known.json"
    assert start["s"] < 0.0 and s.max() < 0.0  # the distance is negative throughout
    assert s.min() < s[0] - 50.0  # the vehicle drives against the track
    # The start is faster than the vehicle can go and turned by more than half a turn.
    assert start["speed"] > vehicle.max_speed and speed[0] == vehicle.max_speed
    assert abs(start["heading_error"]) > math.pi and abs(heading_error[0]) <= math.pi
    assert int(((speed[1:] == vehicle.max_speed) & (commands[:, 1] > 0.0)).sum()) >= 10
    assert int(((speed[1:] == 0.0) & (commands[:, 1] < 0.0)).sum()) >= 5  # braking while standing
    assert np.abs(np.diff(heading_error)).max() > 6.0  # the heading error passes the fold
    assert d[0] > 0.0 and d.max() > track.params.half_width + 3.0  # beyond the left edge
    assert all(stored["valid"]) and any(stored["off_road"]) and not stored["off_road"][-1]


def test_manoeuvre_is_the_one_the_tool_produces(manoeuvre):
    stored, track, _ = manoeuvre
    assert golden.manoeuvre_start(track) == pytest.approx(stored["start"], abs=1e-6)
    fresh = np.array(golden.manoeuvre_commands(track))
    assert np.abs(fresh - np.array(stored["commands"])).max() < 1e-6


def test_few_images_differ_at_all(manoeuvre):
    # A wrong formula in the camera shows in most images, the last digit of another
    # machine in very few. The limit per image alone would let the first one pass.
    records = [(manoeuvre[0], manoeuvre[2])]
    for name in RUNS:
        stored = load(f"rollout-{name}.json")
        track = track_from_json(load(stored["track"]))
        records.append((stored, golden.golden_rollout(track, stored["commands"])))
    touched = total = 0
    for stored, replay in records:
        fresh = images_of(replay)
        for step, want_image in images_of(stored).items():
            touched += bool((fresh[step] != want_image).any())
            total += 1
    assert total >= 30 and touched <= golden.IMAGES_TOUCHED


def test_config_file_holds_the_constants_of_the_simulator():
    assert load("config.json") == json.loads(json.dumps(config_to_dict(SimConfig())))


def test_replay_reproduces_every_recorded_number(run):
    _, stored, _, replay = run
    want, got = np.array(stored["states"]), np.array(replay["states"])
    assert want.shape == (golden.STEPS + 1, len(stored["state_columns"]))
    assert np.abs(got - want).max() <= golden.STATE_TOLERANCE
    assert replay["off_road"] == stored["off_road"]
    assert replay["valid"] == stored["valid"]


def test_replay_reproduces_the_images(run):
    _, stored, _, replay = run
    shape = tuple(stored["image_shape"])
    assert sorted(stored["images"], key=int) == [
        str(i) for i in range(0, golden.STEPS + 1, golden.IMAGE_EVERY)
    ]
    for step, data in stored["images"].items():
        want = np.frombuffer(base64.b64decode(data), dtype=np.uint8).reshape(shape)
        got = np.frombuffer(base64.b64decode(replay["images"][step]), dtype=np.uint8)
        off = np.abs(got.reshape(shape).astype(int) - want.astype(int)).max(axis=-1)
        assert int((off > golden.PIXEL_STEP).sum()) <= golden.PIXELS_ALLOWED, step
        assert np.mean(off > 0) <= golden.PIXELS_TOUCHED_SHARE, step


def test_probes_are_reproduced(run):
    name, _, track, _ = run
    stored = load(f"probes-{name}.json")
    fresh = golden.golden_probes(track, stored["points"], stored["positions"])
    known = [p is not None for p in stored["projection"]]
    assert [p is not None for p in fresh["projection"]] == known
    assert 0.3 < np.mean(known) < 0.9  # both answers occur often
    # On the novel track the walk must also meet points where it finds no foot point.
    mapped = golden.on_the_map(track, np.array(stored["points"]))
    no_foot_point = int((mapped & ~np.array(known)).sum())
    assert no_foot_point >= (golden.NO_FOOT_POINT_PROBES if name == "novel" else 0)
    want = np.array([p for p in stored["projection"] if p is not None])
    got = np.array([p for p in fresh["projection"] if p is not None])
    assert np.abs(got - want).max() <= golden.STATE_TOLERANCE
    assert np.abs(np.array(fresh["poses"]) - np.array(stored["poses"])).max() <= (
        golden.STATE_TOLERANCE
    )
    assert np.abs(want[:, 0]).max() > track.params.index_margin - 1.0


def test_probes_pin_the_bound_of_the_walk():
    # A port that walks one step less or one step more than the reference must differ
    # at some probe: points that need the last step, and points that are one step short.
    stored = load("probes-novel.json")
    track = track_from_json(load(stored["track"]))
    xy = np.array(stored["points"])
    rests = {n: project_with_tangent(track, xy, max_walk=n)[2] for n in (15, 16, 17)}
    assert rests[16].tolist() == [p is not None for p in stored["projection"]]
    assert int((rests[16] & ~rests[15]).sum()) >= golden.WALK_EDGE_PROBES
    assert int((rests[17] & ~rests[16]).sum()) >= golden.WALK_EDGE_PROBES


def test_probes_cover_the_seam(run):
    # The last segment leads from the last point back to the first one. A port that
    # does not wrap around there must differ at some probe.
    name, _, track, _ = run
    stored = load(f"probes-{name}.json")
    s = np.array([p[1] for p in stored["projection"] if p is not None])
    assert int((s > track.s_at[-2]).sum()) >= golden.SEAM_PROBES
    along = np.array(stored["positions"])[:, 0]
    assert int((np.mod(along, track.length) > track.s_at[-2]).sum()) >= golden.SEAM_PROBES
    # A distance just below zero is folded to the track length itself by rounding.
    assert {0.0, track.length, -track.length, -1e-300} <= set(along.tolist())


def test_probe_points_are_the_ones_the_tool_produces(run):
    name, _, track, _ = run
    stored = load(f"probes-{name}.json")
    points, positions = golden.golden_probe_points(track)
    assert np.abs(np.array(points) - np.array(stored["points"])).max() < 1e-6
    assert np.abs(np.array(positions) - np.array(stored["positions"])).max() < 1e-6


def test_rollouts_cover_the_cases_the_port_has_to_get_right(run):
    _, stored, track, _ = run
    states = np.array(stored["states"])
    s, d = states[:, 5], states[:, 6]
    on_road = ~np.array(stored["off_road"])
    assert s[0] < track.length < s[golden.DRIVEN_STEPS]  # the run crosses the seam
    assert on_road[: golden.DRIVEN_STEPS + 1].all()  # and stays on the road while driven
    assert not on_road[-1] and not stored["valid"][-1]  # then leaves the road and the map
    assert np.abs(d).max() > track.params.half_width + 10.0
    assert np.abs(states[:, 4]).max() > 0.15  # real steering
    assert np.ptp(states[:, 3]) > 3.0  # real changes of speed


def test_golden_tracks_are_no_tracks_of_the_dataset():
    for seed, _ in golden.RUNS.values():
        assert seed >= splits.FIXTURE_SEED_BASE
    for spec in splits.SPLITS.values():
        assert spec.seed_base + spec.n_tracks <= splits.FIXTURE_SEED_BASE


def test_generator_still_gives_the_stored_track(run):
    name, _, stored_track, _ = run
    seed, rmin_range = golden.RUNS[name]
    fresh = generate_track(seed, rmin_range)
    assert fresh.params == stored_track.params
    assert fresh.points.shape == stored_track.points.shape
    # Last digits may differ between platforms, the track itself may not.
    assert np.abs(fresh.points - stored_track.points).max() < 1e-6
    assert fresh.grid.shape == stored_track.grid.shape
    assert fresh.grid_origin == pytest.approx(stored_track.grid_origin, abs=1e-6)
    assert np.mean(fresh.grid != stored_track.grid) < 1e-3


def test_commands_are_the_ones_the_tool_produces(run):
    _, stored, track, _ = run
    fresh = np.array(golden.golden_commands(track))
    assert np.abs(fresh - np.array(stored["commands"])).max() < 1e-6


def test_far_outside_the_grid_the_track_is_unknown(run):
    _, _, track, _ = run
    ny, nx = track.grid.shape
    cell = track.params.index_cell
    far = np.array(
        [
            [track.grid_origin[0] - 1000.0, track.grid_origin[1] - 1000.0],
            [track.grid_origin[0] + nx * cell + 1000.0, track.grid_origin[1] + ny * cell + 1000.0],
        ]
    )
    _, _, valid = project(track, far)
    assert not valid.any()
