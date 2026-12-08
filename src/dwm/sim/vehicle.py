"""Kinematic bicycle model.

The state is the position of the rear axle, the heading, the speed and the
current steering angle. One step applies a steering and a throttle command,
each between -1 and 1. The order of the operations below is fixed, the
browser port repeats it line by line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from dwm.sim.config import VehicleParams


@dataclass(frozen=True)
class VehicleState:
    x: float
    y: float
    heading: float  # radians, counterclockwise from the x axis, not wrapped
    speed: float  # metres per second, never negative
    steer: float  # steering angle in radians, left positive


def step(
    state: VehicleState, steer_cmd: float, accel_cmd: float, p: VehicleParams, dt: float
) -> VehicleState:
    """Advances the vehicle by ``dt`` seconds.

    Commands outside [-1, 1] are clipped. A command that is not a number
    raises ``ValueError``.
    """
    # Plain floats: a numpy scalar would otherwise decide the number type of the state.
    steer_cmd, accel_cmd = float(steer_cmd), float(accel_cmd)
    if math.isnan(steer_cmd) or math.isnan(accel_cmd):
        raise ValueError("commands must be numbers, got NaN")
    u_s = min(max(steer_cmd, -1.0), 1.0)
    u_a = min(max(accel_cmd, -1.0), 1.0)
    delta = u_s * p.max_steer - state.steer
    limit = p.steer_rate * dt
    steer = state.steer + min(max(delta, -limit), limit)
    a = (u_a * p.max_accel if u_a >= 0.0 else u_a * p.max_brake) - p.drag * state.speed
    speed = min(max(state.speed + a * dt, 0.0), p.max_speed)
    x = state.x + speed * math.cos(state.heading) * dt
    y = state.y + speed * math.sin(state.heading) * dt
    heading = state.heading + speed / p.wheelbase * math.tan(steer) * dt
    return VehicleState(x, y, heading, speed, steer)
