"""Drivers that collect data, and the recording of one episode.

The drivers in this module read the true state of the simulation. They exist
to fill the dataset with varied driving. They are not the driver that is
later judged inside a dream.

Three kinds of episodes come out of this module:

* ``pursuit``: a controller that holds the lane, with slowly wandering noise.
  Every such driver also has its own top speed and its own limit for the
  sideways acceleration in curves.
* ``random``: commands drawn at random and held for a while, independent of
  what the vehicle is doing.
* ``recovery``: a start beside or across the lane, then the pursuit driver.

An episode never contains a jump. If a driver takes the vehicle far off the
road, a quiet pursuit driver takes over and drives it back. Those steps are
marked. Every episode is therefore the result of its start and its recorded
commands alone, and can be replayed from them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dwm.sim.config import VehicleParams
from dwm.sim.track import Track, curvature_at, pose_at
from dwm.sim.vehicle import VehicleState
from dwm.sim.world import Observation, World, wrap_half

DRIVER_KINDS = ("pursuit", "random", "recovery")

TAKEOVER_MARGIN = 3.0  # metres beyond the road edge at which the takeover starts
TAKEOVER_RELEASE = 1.0  # distance to the lane centre at which the takeover ends
HOME_SPEED = 5.0  # speed while driving back into the area where the track is known

COMFORT_BRAKE = 2.0  # deceleration the pursuit driver plans with before curves
PREVIEW_TIME = 0.25  # seconds the steering looks ahead, about the lag of the steering
SPEED_GAIN = 0.8  # acceleration per unit of speed error, 1/s


class Driver(Protocol):
    def act(self, obs: Observation, track: Track) -> tuple[float, float]:
        """Steering and throttle command for the next step, each in [-1, 1]."""


def _throttle(accel: float, p: VehicleParams) -> float:
    """The command that asks for the acceleration ``accel`` on top of the drag."""
    return accel / p.max_accel if accel >= 0.0 else accel / p.max_brake


def _lane_curvature(track: Track, s: float, d: float) -> float:
    """Curvature of the path that runs ``d`` to the left of the centre line."""
    k = curvature_at(track, s)
    return k / max(1.0 - k * d, 0.2)


class PursuitDriver:
    """Holds the lane and picks its speed from the curvature ahead.

    ``noise`` between 0 and 1 scales everything random about the driver: its
    own top speed and curve limit, and a slowly wandering offset on the
    steering command, the target speed and the position in the lane. With
    ``noise=0`` the driver is fixed and needs no random stream.
    """

    # Wandering noise, one channel each for steering, pace and lane position.
    _MEMORY = np.array([10.0, 40.0, 40.0])  # steps after which a channel has mostly changed
    _SCALE = np.array([0.04, 0.08, 0.3])  # command units, share of the speed, metres
    _KEEP = np.exp(-1.0 / _MEMORY)
    _PUSH = np.sqrt(1.0 - _KEEP * _KEEP)

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        noise: float = 1.0,
        vehicle: VehicleParams | None = None,
    ):
        if not 0.0 <= noise <= 1.0:
            raise ValueError(f"noise must lie in [0, 1], got {noise}")
        if noise > 0.0 and rng is None:
            raise ValueError("a driver with noise needs a random stream")
        self._rng = rng
        self._noise = float(noise)
        self._vehicle = VehicleParams() if vehicle is None else vehicle
        self.top_speed = 14.0
        self.lat_accel = 2.5  # sideways acceleration the driver accepts in a curve
        self._wander = np.zeros(3)
        if self._noise > 0.0:
            self.top_speed += self._noise * float(rng.uniform(-4.0, 4.0))
            self.lat_accel += self._noise * float(rng.uniform(-0.75, 0.75))
            self._wander = rng.standard_normal(3)

    def act(self, obs: Observation, track: Track) -> tuple[float, float]:
        if self._noise > 0.0:
            self._wander = self._KEEP * self._wander + self._PUSH * self._rng.standard_normal(3)
        wander = self._noise * self._SCALE * np.clip(self._wander, -2.5, 2.5)
        steer_noise, pace, offset = float(wander[0]), float(wander[1]), float(wander[2])
        p = self._vehicle
        speed = obs.speed
        target_d = track.params.lane_center + offset
        error = obs.d - target_d

        # Steering in two layers. The outer one turns the lateral error into a heading
        # to hold, so that the error shrinks over the distance ``reach``. The inner one
        # steers towards that heading on top of the angle the curve itself needs.
        reach = 4.0 + 0.6 * speed
        hold = min(max(-error / reach, -0.45), 0.45)
        curve = _lane_curvature(track, obs.s + PREVIEW_TIME * speed, target_d)
        steer = math.atan(p.wheelbase * curve)
        steer -= p.wheelbase * 2.5 / reach * (obs.heading_error - hold)
        steer_cmd = steer / p.max_steer + steer_noise

        # Speed: the own top speed, lower when far from the lane or across it, and never
        # more than the curves ahead allow with gentle braking.
        calm = 1.0 + (error / 10.0) ** 2 + obs.heading_error**2
        top = max(self.top_speed * (1.0 + pace) / calm, 3.0)
        target = min(top, self._curve_speed(track, obs.s, target_d, speed))
        accel_cmd = _throttle(SPEED_GAIN * (target - speed) + p.drag * speed, p)
        return min(max(steer_cmd, -1.0), 1.0), min(max(accel_cmd, -1.0), 1.0)

    def _curve_speed(self, track: Track, s: float, d: float, speed: float) -> float:
        """Highest speed now from which every curve ahead is still reached slowly enough."""
        ahead = np.arange(0.0, speed * speed / (2.0 * COMFORT_BRAKE) + 15.0, 2.0)
        at = np.mod(s + ahead, track.length)
        index = np.clip(np.searchsorted(track.s_at, at, side="right") - 1, 0, len(track.points) - 1)
        k = track.curvature[index]
        k = np.abs(k / np.maximum(1.0 - k * d, 0.2))
        allowed = self.lat_accel / np.maximum(k, 1e-6) + 2.0 * COMFORT_BRAKE * ahead
        return math.sqrt(float(allowed.min()))


class RandomDriver:
    """Commands that do not depend on the state, each held for 3 to 20 steps.

    Steering is drawn in 3 of 10 draws from the full range and otherwise close
    to straight. Throttle is positive in 8 of 10 draws, which keeps the vehicle
    moving although the brake is stronger than the engine. Steering and
    throttle change at their own times.
    """

    def __init__(self, rng: np.random.Generator):
        self._rng = rng
        self._steer = self._accel = 0.0
        self._steer_left = self._accel_left = 0

    def act(self, obs: Observation, track: Track) -> tuple[float, float]:
        rng = self._rng
        if self._steer_left == 0:
            self._steer_left = int(rng.integers(3, 21))
            if rng.random() < 0.3:
                self._steer = float(rng.uniform(-1.0, 1.0))
            else:
                self._steer = min(max(0.15 * float(rng.standard_normal()), -1.0), 1.0)
        if self._accel_left == 0:
            self._accel_left = int(rng.integers(3, 21))
            sign = 1.0 if rng.random() < 0.8 else -1.0
            self._accel = sign * float(rng.uniform(0.0, 1.0))
        self._steer_left -= 1
        self._accel_left -= 1
        return self._steer, self._accel


def make_driver(kind: str, rng: np.random.Generator) -> Driver:
    """The driver for one kind of episode."""
    if kind in ("pursuit", "recovery"):
        return PursuitDriver(rng)
    if kind == "random":
        return RandomDriver(rng)
    raise ValueError(f"unknown driver kind {kind!r}, expected one of {DRIVER_KINDS}")


def initial_conditions(kind: str, rng: np.random.Generator, track: Track) -> dict:
    """Start of one episode as keyword arguments for ``World.reset``."""
    if kind not in DRIVER_KINDS:
        raise ValueError(f"unknown driver kind {kind!r}, expected one of {DRIVER_KINDS}")
    s = float(rng.uniform(0.0, track.length)) % track.length
    if kind == "recovery":
        d = float(rng.uniform(-5.0, 5.0))
        heading_error = float(rng.uniform(-0.5, 0.5))
        speed = float(rng.uniform(0.0, 8.0))
    else:
        d = track.params.lane_center + min(max(0.2 * float(rng.standard_normal()), -0.6), 0.6)
        heading_error = min(max(0.03 * float(rng.standard_normal()), -0.1), 0.1)
        # Any speed up to what the curve at the start allows.
        k = abs(_lane_curvature(track, s, d))
        speed = float(rng.uniform(0.0, 1.0)) * min(15.0, math.sqrt(2.5 / max(k, 1e-6)))
    return {"s": s, "d": d, "heading_error": heading_error, "speed": speed}


@dataclass(frozen=True, eq=False)
class Episode:
    images: np.ndarray | None  # (T + 1, height, width, 3) uint8, None without a camera
    actions: np.ndarray  # (T, 2) float32: steering and throttle command, as applied
    states: np.ndarray  # (T + 1, 6) float32: s, d, heading_error, speed, steer, off_road
    takeover: np.ndarray  # (T,) bool: the command of this step came from the takeover
    valid: np.ndarray  # (T + 1,) bool: False where s, d and heading_error are held over
    curvature: np.ndarray  # (T + 1,) float32: of the centre line at s, left turn positive


def _drive_home(state: VehicleState, target: tuple[float, float], p: VehicleParams):
    """Commands that head for the point ``target`` at a low speed."""
    dx, dy = target[0] - state.x, target[1] - state.y
    bearing = wrap_half(math.atan2(dy, dx) - state.heading, math.tau)
    distance = math.hypot(dx, dy)
    if abs(bearing) >= math.pi / 2.0 or distance < 1e-6:
        steer = math.copysign(p.max_steer, bearing)
    else:
        # The circle through the rear axle and the target that leaves along the heading.
        steer = math.atan(p.wheelbase * 2.0 * math.sin(bearing) / distance)
    accel = SPEED_GAIN * (HOME_SPEED - state.speed) + p.drag * state.speed
    return steer / p.max_steer, _throttle(accel, p)


def rollout(world: World, driver: Driver, steps: int, init: dict) -> Episode:
    """Drives ``steps`` commands from the start ``init`` and records everything.

    The takeover: once the vehicle is more than ``TAKEOVER_MARGIN`` beyond the
    road edge, or so far away that the track is unknown there, a pursuit driver
    without noise drives until the vehicle is within ``TAKEOVER_RELEASE`` of the
    lane centre. Where the track is unknown it first heads for the lane centre
    at the last known distance along the track. ``driver`` is not asked during
    the takeover and continues afterwards where it stopped.

    The recorded commands are the ones applied, already rounded to float32.
    """
    track = world.track
    tp = track.params
    vehicle = world.config.vehicle
    rescuer = PursuitDriver(noise=0.0, vehicle=vehicle)

    obs = world.reset(**init)
    images = None if obs.image is None else [obs.image]
    states = np.empty((steps + 1, 6), dtype=np.float32)
    valid = np.empty(steps + 1, dtype=np.bool_)
    curvature = np.empty(steps + 1, dtype=np.float32)
    actions = np.empty((steps, 2), dtype=np.float32)
    takeover = np.zeros(steps, dtype=np.bool_)

    def record(i: int) -> None:
        states[i] = (obs.s, obs.d, obs.heading_error, obs.speed, obs.steer, obs.off_road)
        valid[i] = obs.valid
        curvature[i] = curvature_at(track, obs.s)

    record(0)
    taking = False
    for i in range(steps):
        if taking and obs.valid and abs(obs.d - tp.lane_center) < TAKEOVER_RELEASE:
            taking = False
        if not obs.valid or abs(obs.d) > tp.half_width + TAKEOVER_MARGIN:
            taking = True
        if not taking:
            command = driver.act(obs, track)
        elif obs.valid:
            command = rescuer.act(obs, track)
        else:
            home = pose_at(track, obs.s, tp.lane_center)
            command = _drive_home(world.state, (home[0], home[1]), vehicle)
        takeover[i] = taking
        actions[i] = np.clip(np.asarray(command, dtype=np.float64), -1.0, 1.0)
        obs = world.step(float(actions[i, 0]), float(actions[i, 1]))
        if images is not None:
            images.append(obs.image)
        record(i + 1)

    stacked = None if images is None else np.stack(images)
    return Episode(
        images=stacked,
        actions=actions,
        states=states,
        takeover=takeover,
        valid=valid,
        curvature=curvature,
    )
