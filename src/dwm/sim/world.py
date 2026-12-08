"""Track, vehicle and camera as one environment.

One call to ``World.step`` applies a command for a tenth of a second and
returns what the camera sees together with the true state. The true state is
what the test bench later compares a dream against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dwm.sim import vehicle
from dwm.sim.camera import render
from dwm.sim.config import SimConfig
from dwm.sim.track import Track, pose_at, project_with_tangent
from dwm.sim.vehicle import VehicleState


def wrap_half(x: float, period: float) -> float:
    """``x`` shifted by whole periods into (-period / 2, period / 2].

    The two comparisons at the end catch the rare inputs for which rounding
    puts the result a hair outside of the interval.
    """
    half = period / 2.0
    r = -(-x - period * math.floor((-x + half) / period))
    if r > half or r <= -half:
        return half
    return r


@dataclass(frozen=True, eq=False)
class Observation:
    image: np.ndarray | None  # (height, width, 3) uint8, None if the world renders no images
    s: float  # distance along the track, keeps counting over the seam
    d: float  # lateral offset from the centre line, left positive
    heading_error: float  # vehicle heading minus track direction, in (-pi, pi]
    speed: float
    steer: float
    off_road: bool  # the reference point of the vehicle is beyond the road edge
    valid: bool  # False when the vehicle is so far away that the track is unknown there


class World:
    """The simulator: the ground truth of the project."""

    def __init__(
        self, track: Track, config: SimConfig | None = None, render_images: bool = True
    ):
        self.track = track
        self.config = SimConfig() if config is None else config
        self.render_images = render_images  # switch off to drive without the camera
        self._state: VehicleState | None = None
        self._s = 0.0
        self._d = 0.0
        self._heading_error = 0.0

    @property
    def state(self) -> VehicleState:
        if self._state is None:
            raise RuntimeError("call reset() first")
        return self._state

    def reset(
        self, s: float, d: float | None = None, heading_error: float = 0.0, speed: float = 0.0
    ) -> Observation:
        """Places the vehicle at distance ``s`` with lateral offset ``d``.

        ``d=None`` means the centre of the driving lane. ``s`` may be any
        finite number; the returned distance keeps its lap count. Where the
        track is unknown the observation reports the pose as given here.
        """
        if d is None:
            d = self.track.params.lane_center
        s, d, heading_error, speed = float(s), float(d), float(heading_error), float(speed)
        if not all(math.isfinite(v) for v in (s, d, heading_error, speed)):
            raise ValueError("reset needs finite numbers")
        x, y, direction = pose_at(self.track, s, d)
        speed = min(max(speed, 0.0), self.config.vehicle.max_speed)
        self._state = VehicleState(x, y, direction + heading_error, speed, 0.0)
        self._s, self._d = s, d
        self._heading_error = wrap_half(heading_error, math.tau)
        return self._observe()

    def step(self, steer_cmd: float, accel_cmd: float) -> Observation:
        """Applies one command for ``substeps`` physics steps and observes."""
        state = self.state
        for _ in range(self.config.substeps):
            state = vehicle.step(
                state, steer_cmd, accel_cmd, self.config.vehicle, self.config.physics_dt
            )
        self._state = state
        return self._observe()

    def _observe(self) -> Observation:
        state, track = self._state, self.track
        d, s, valid, ux, uy = project_with_tangent(track, np.array([[state.x, state.y]]))
        is_valid = bool(valid[0])
        if is_valid:
            # Progress since the last valid observation, folded to at most half a lap.
            lap_position = self._s - track.length * math.floor(self._s / track.length)
            self._s += wrap_half(float(s[0]) - lap_position, track.length)
            self._d = float(d[0])
            direction = math.atan2(float(uy[0]), float(ux[0]))
            self._heading_error = wrap_half(state.heading - direction, math.tau)
        image = None
        if self.render_images:
            image = render(track, state, self.config.camera, self.config.scene)
        return Observation(
            image=image,
            s=self._s,
            d=self._d,
            heading_error=self._heading_error,
            speed=state.speed,
            steer=state.steer,
            off_road=(not is_valid) or abs(self._d) > track.params.half_width,
            valid=is_valid,
        )
