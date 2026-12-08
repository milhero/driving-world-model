import math

import numpy as np
import pytest

from dwm.sim.track import curvature_at, generate_track
from dwm.sim.world import World, wrap_half

T = generate_track(5, (30.0, 60.0))


def follow(world, obs):  # a simple controller, only for these tests
    k = curvature_at(T, obs.s % T.length)
    steer = math.atan(2.7 * k) / 0.5 - 0.4 * (obs.d + 1.75) - 1.2 * obs.heading_error
    return world.step(steer, 0.3 if obs.speed < 8.0 else 0.0)


def test_reset_places_car_on_lane_centre():
    o = World(T).reset(40.0)
    assert abs(o.d + 1.75) < 0.02 and abs(o.heading_error) < 0.02 and o.speed == 0.0
    assert o.s == pytest.approx(40.0, abs=0.02)
    assert o.image.shape == (64, 96, 3) and o.valid and not o.off_road


def test_reset_keeps_the_lap_count_of_the_given_distance():
    o = World(T).reset(40.0 + 3 * T.length, d=1.0, heading_error=0.2, speed=4.0)
    assert o.s == pytest.approx(40.0 + 3 * T.length, abs=0.02)
    assert o.d == pytest.approx(1.0, abs=0.02) and o.heading_error == pytest.approx(0.2, abs=0.02)
    assert o.speed == 4.0 and o.steer == 0.0


def test_one_step_is_a_tenth_of_a_second():
    w = World(T)
    o = w.reset(40.0, speed=10.0)
    assert w.step(0.0, 0.0).s - o.s == pytest.approx(1.0, abs=0.02)


def test_progress_is_continuous_over_more_than_a_lap():  # review focus 1
    w = World(T, render_images=False)
    o = w.reset(T.length - 30.0, speed=8.0)
    assert o.image is None
    start = last = o.s
    for _ in range(int((T.length + 100.0) / 0.8) + 50):
        o = follow(w, o)
        assert 0.0 <= o.s - last < 3.0 and -math.pi < o.heading_error <= math.pi
        assert not o.off_road
        last = o.s
    assert o.s - start > T.length


def test_heading_error_stays_in_range_when_spinning():
    w = World(T, render_images=False)
    o = w.reset(40.0, speed=3.0)
    seen = []
    for _ in range(400):
        o = w.step(1.0, 0.2)
        seen.append(o.heading_error)
    assert min(seen) > -math.pi and max(seen) <= math.pi and max(seen) - min(seen) > 6.0


def test_off_road_and_lost_flags():
    w = World(T)
    assert w.reset(40.0, d=4.0).off_road
    assert not w.reset(40.0, d=3.4).off_road
    w.reset(40.0, d=0.0, heading_error=math.pi / 2, speed=20.0)
    lost = [o for o in (w.step(0.0, 1.0) for _ in range(200)) if not o.valid]
    assert lost and all(o.off_road for o in lost)
    assert all(math.isfinite(o.s) and math.isfinite(o.d) for o in lost)


def test_same_actions_same_result():
    def run():
        w = World(T)
        w.reset(10.0, speed=5.0)
        return [w.step(0.1, 0.5) for _ in range(20)][-1]

    a, b = run(), run()
    assert a.s == b.s and np.array_equal(a.image, b.image)


def test_wrap_half_covers_the_half_open_interval():
    assert wrap_half(math.pi, math.tau) == math.pi
    assert wrap_half(-math.pi, math.tau) == math.pi
    assert wrap_half(3.0 * math.tau + 0.25, math.tau) == pytest.approx(0.25)
    assert wrap_half(-0.25, 10.0) == -0.25 and wrap_half(5.0, 10.0) == 5.0


def test_wrap_half_never_leaves_its_interval():
    assert wrap_half(-229.3362637120549, math.tau) <= math.pi
    for odd in range(-41, 42, 2):
        x = odd * math.pi
        for _ in range(6):
            x = math.nextafter(x, math.inf)
        for _ in range(12):
            x = math.nextafter(x, -math.inf)
            assert -math.pi < wrap_half(x, math.tau) <= math.pi, x


def test_reset_with_numpy_scalars_keeps_plain_floats():
    w = World(T, render_images=False)
    a = w.reset(np.float32(40.0), d=np.float32(1.0), heading_error=np.float32(0.2),
                speed=np.float32(4.0))
    b = World(T, render_images=False).reset(40.0, d=1.0, heading_error=float(np.float32(0.2)),
                                            speed=4.0)
    assert all(type(v) is float for v in (w.state.x, w.state.y, w.state.heading, w.state.speed))
    assert (a.s, a.d, a.heading_error) == (b.s, b.d, b.heading_error)


def test_reset_rejects_values_that_are_not_numbers():
    w = World(T, render_images=False)
    for bad in ({"s": math.nan}, {"s": 1.0, "d": math.nan}, {"s": 1.0, "speed": math.nan},
                {"s": 1.0, "heading_error": math.inf}):
        with pytest.raises(ValueError):
            w.reset(**bad)


def test_reset_outside_the_known_area_reports_the_given_pose():
    o = World(T, render_images=False).reset(40.0, d=40.0, heading_error=0.7)
    assert not o.valid and o.off_road
    assert o.s == 40.0 and o.d == 40.0 and o.heading_error == pytest.approx(0.7)
