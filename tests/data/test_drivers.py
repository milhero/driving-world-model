import math

import numpy as np
import pytest

from dwm.data.drivers import (
    PursuitDriver,
    RandomDriver,
    initial_conditions,
    make_driver,
    rollout,
)
from dwm.sim.track import curvature_at, generate_track
from dwm.sim.world import World


def ep(kind, seed, rmin=(30.0, 60.0), steps=300, images=False):
    t = generate_track(seed, rmin)
    r = np.random.default_rng([seed, 1])
    driver = make_driver(kind, r)
    init = initial_conditions(kind, r, t)
    world = World(t, render_images=images)
    return t, init, rollout(world, driver, steps, init)


@pytest.mark.parametrize("rmin", [(30.0, 60.0), (15.0, 25.0)])
def test_pursuit_stays_in_lane(rmin):
    for seed in range(5):
        _, _, e = ep("pursuit", seed, rmin)
        assert e.states[:, 5].sum() == 0 and not e.takeover.any() and e.valid.all()
        assert np.abs(e.states[50:, 1] + 1.75).mean() < 0.6
        assert 5.0 < e.states[50:, 3].mean() < 18.0


def test_pursuit_without_noise_tracks_the_lane_centre_closely():
    t = generate_track(4, (15.0, 25.0))
    world = World(t, render_images=False)
    driver = PursuitDriver(noise=0.0)
    init = {"s": 10.0, "d": -1.75, "heading_error": 0.0, "speed": 0.0}
    e = rollout(world, driver, 600, init)
    assert np.abs(e.states[:, 1] + 1.75).max() < 0.35
    assert e.states[-1, 0] - e.states[0, 0] > 500.0


def test_pursuit_drivers_differ_in_pace():
    speeds = [ep("pursuit", seed, steps=250)[2].states[100:, 3].mean() for seed in range(8)]
    assert max(speeds) - min(speeds) > 2.0


def test_recovery_starts_off_centre_and_returns():
    back = 0
    for seed in range(20):
        _, _, e = ep("recovery", seed, steps=150)
        assert -5.0 <= e.states[0, 1] <= 5.0 and abs(e.states[0, 2]) <= 0.5
        back += abs(e.states[-1, 1] + 1.75) < 1.0
    assert back >= 18


def test_random_driver_holds_commands_and_takeover_engages():
    held, took = [], 0
    for seed in range(10):
        _, _, e = ep("random", seed)
        assert np.abs(e.actions).max() <= 1.0
        free = e.actions[~e.takeover]
        took += int(e.takeover.any())
        held.append((np.abs(np.diff(free, axis=0)).sum(axis=1) == 0).mean())
    assert np.mean(held) > 0.7 and took >= 3


def test_random_driver_covers_the_command_range():
    driver = RandomDriver(np.random.default_rng(7))
    t = generate_track(0, (30.0, 60.0))
    obs = World(t, render_images=False).reset(0.0)
    a = np.array([driver.act(obs, t) for _ in range(4000)])
    assert a[:, 0].min() < -0.9 and a[:, 0].max() > 0.9 and abs(a[:, 0].mean()) < 0.1
    assert a[:, 1].min() < -0.8 and a[:, 1].max() > 0.9 and 0.65 < (a[:, 1] > 0).mean() < 0.92


def test_takeover_ends_near_the_lane_centre():
    for seed in range(6):
        _, _, e = ep("random", seed)
        ends = np.flatnonzero(e.takeover[:-1] & ~e.takeover[1:]) + 1  # first free step after
        for i in ends:
            assert abs(e.states[i, 1] + 1.75) < 1.0 and e.valid[i]
        starts = np.flatnonzero(~e.takeover[:-1] & e.takeover[1:]) + 1
        for i in starts:
            assert abs(e.states[i, 1]) > 6.5 or not e.valid[i]


def test_lost_vehicle_drives_back_without_a_jump():
    # Start beside the road, pointed away from it at full speed: the vehicle leaves the
    # area in which the track is known and has to find its way back by driving.
    t = generate_track(2, (30.0, 60.0))
    world = World(t, render_images=False)
    init = {"s": 50.0, "d": 15.0, "heading_error": math.pi / 2, "speed": 20.0}
    driver = RandomDriver(np.random.default_rng(3))
    e = rollout(world, driver, 400, init)
    assert not e.valid.all(), "the scenario is meant to leave the known area"
    assert e.takeover[~e.valid[:-1]].all()
    last_lost = int(np.flatnonzero(~e.valid)[-1])
    assert last_lost < 150 and not e.takeover[last_lost:].all(), "it comes back to the lane"
    # No jump: replaying the recorded commands in a fresh world gives the same states.
    w = World(t, render_images=False)
    o = w.reset(**init)
    prev = w.state
    for i, (steer, accel) in enumerate(e.actions):
        o = w.step(float(steer), float(accel))
        now = w.state
        assert math.hypot(now.x - prev.x, now.y - prev.y) <= 2.0 + 1e-9
        assert np.float32(o.d) == e.states[i + 1, 1] and bool(o.valid) == e.valid[i + 1]
        prev = now


def test_recorded_actions_reproduce_the_episode():
    t, init, e = ep("random", 1, steps=120)
    w = World(t, render_images=False)
    o = w.reset(**init)
    for i, (steer, accel) in enumerate(e.actions):
        assert np.float32(o.s) == e.states[i, 0] and np.float32(o.speed) == e.states[i, 3]
        o = w.step(float(steer), float(accel))
    assert np.float32(o.s) == e.states[-1, 0]


def test_initial_conditions_are_keys_of_reset_and_reject_unknown_kinds():
    t = generate_track(0, (30.0, 60.0))
    for kind in ("pursuit", "random", "recovery"):
        init = initial_conditions(kind, np.random.default_rng(5), t)
        assert set(init) == {"s", "d", "heading_error", "speed"}
        assert 0.0 <= init["s"] < t.length and init["speed"] >= 0.0
        World(t, render_images=False).reset(**init)
    with pytest.raises(ValueError):
        initial_conditions("drunk", np.random.default_rng(5), t)
    with pytest.raises(ValueError):
        make_driver("drunk", np.random.default_rng(5))


def test_shapes_and_determinism():
    _, _, a = ep("pursuit", 3, steps=40, images=True)
    _, _, b = ep("pursuit", 3, steps=40, images=True)
    assert a.images.shape == (41, 64, 96, 3) and a.images.dtype == np.uint8
    assert a.actions.shape == (40, 2) and a.actions.dtype == np.float32
    assert a.states.shape == (41, 6) and a.states.dtype == np.float32
    assert a.takeover.shape == (40,) and a.takeover.dtype == np.bool_
    assert a.valid.shape == (41,) and a.valid.dtype == np.bool_
    assert a.curvature.shape == (41,) and a.curvature.dtype == np.float32
    assert np.array_equal(a.images, b.images) and np.array_equal(a.actions, b.actions)
    assert np.array_equal(a.states, b.states)


def test_episode_records_the_curvature_of_the_track_under_the_vehicle():
    t, _, e = ep("pursuit", 2, rmin=(15.0, 25.0), steps=300)
    want = np.array([curvature_at(t, float(s)) for s in e.states[:, 0].astype(np.float64)])
    assert np.abs(e.curvature - want).max() < 1e-4
    # A track of the novel range is driven through curves tighter than any known one.
    assert np.abs(e.curvature).max() > 1.0 / 30.0
    assert np.abs(e.curvature).max() <= 1.0 / t.r_min + 1e-6


def test_a_driver_with_noise_needs_a_random_stream():
    with pytest.raises(ValueError, match="random"):
        PursuitDriver()
    PursuitDriver(noise=0.0)


def test_rollout_without_camera_has_no_images():
    _, _, e = ep("pursuit", 3, steps=5)
    assert e.images is None and e.states.shape == (6, 6)
