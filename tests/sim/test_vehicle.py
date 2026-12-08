import math
from dataclasses import replace

import pytest

from dwm.sim.config import VehicleParams
from dwm.sim.vehicle import VehicleState, step

P, DT = VehicleParams(), 0.02
S0 = VehicleState(0.0, 0.0, 0.0, 10.0, 0.0)


def test_coasting_step_values():
    s = step(S0, 0.0, 0.0, P, DT)
    assert s.speed == pytest.approx(9.99) and s.x == pytest.approx(0.1998) and s.y == 0.0


def test_steering_is_rate_limited():
    assert step(S0, 1.0, 0.0, P, DT).steer == pytest.approx(0.02)
    assert step(S0, -1.0, 0.0, P, DT).steer == pytest.approx(-0.02)


def test_turn_rate_matches_bicycle_model():
    p = replace(P, drag=0.0)
    s = VehicleState(0.0, 0.0, 0.0, 10.0, 0.2)
    for _ in range(50):
        s = step(s, 0.4, 0.0, p, DT)  # 0.4 * max_steer = 0.2, steer stays
    assert s.heading == pytest.approx(10.0 / 2.7 * math.tan(0.2) * 1.0, rel=1e-9)


def test_positive_steer_turns_left():
    s = VehicleState(0.0, 0.0, 0.0, 10.0, 0.0)
    for _ in range(100):
        s = step(s, 1.0, 0.0, P, DT)
    assert s.heading > 0.0 and s.y > 0.0


def test_commands_are_clipped_and_nan_raises():  # review focus 3
    assert step(S0, 5.0, 9.0, P, DT) == step(S0, 1.0, 1.0, P, DT)
    assert step(S0, -5.0, -9.0, P, DT) == step(S0, -1.0, -1.0, P, DT)
    assert step(S0, math.inf, -math.inf, P, DT) == step(S0, 1.0, -1.0, P, DT)
    with pytest.raises(ValueError):
        step(S0, float("nan"), 0.0, P, DT)
    with pytest.raises(ValueError):
        step(S0, 0.0, float("nan"), P, DT)


def test_braking_is_stronger_than_accelerating():
    p = replace(P, drag=0.0)
    assert step(S0, 0.0, 1.0, p, DT).speed == pytest.approx(10.0 + 3.0 * DT)
    assert step(S0, 0.0, -1.0, p, DT).speed == pytest.approx(10.0 - 6.0 * DT)


def test_speed_stays_within_bounds():
    s = VehicleState(0.0, 0.0, 0.0, 0.1, 0.0)
    for _ in range(100):
        s = step(s, 0.0, -1.0, P, DT)
    assert s.speed == 0.0
    for _ in range(2000):
        s = step(s, 0.0, 1.0, P, DT)
    assert s.speed <= 20.0


def test_numpy_scalars_as_commands_do_not_change_the_number_type():
    import numpy as np

    s = step(S0, np.float32(0.3), np.float32(0.5), P, DT)
    assert all(type(v) is float for v in (s.x, s.y, s.heading, s.speed, s.steer))
    assert s == step(S0, float(np.float32(0.3)), float(np.float32(0.5)), P, DT)
