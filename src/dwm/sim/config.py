"""All constants of the driving world in one place.

Lengths are in metres, angles in radians unless the name says degrees, times
in seconds. Colours are RGB in 0..255. The browser port carries the same
values and is checked against them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class TrackParams:
    half_width: float = 3.5  # road edge to centre line
    lane_center: float = -1.75  # lateral offset of the driving lane, left positive
    ds: float = 0.5  # spacing of the centre line points
    min_length: float = 300.0
    max_length: float = 3000.0
    min_separation: float = 30.0  # between parts of the track that are far apart along it
    index_cell: float = 1.0  # cell size of the lookup grid
    index_margin: float = 20.0  # how far from the centre line the grid knows the track
    max_attempts: int = 50


@dataclass(frozen=True)
class VehicleParams:
    wheelbase: float = 2.7
    max_steer: float = 0.5  # steering angle at command 1, radians
    steer_rate: float = 1.0  # radians per second
    max_accel: float = 3.0
    max_brake: float = 6.0
    drag: float = 0.05  # deceleration per unit of speed, 1/s
    max_speed: float = 20.0


@dataclass(frozen=True)
class CameraParams:
    width: int = 96
    height: int = 64
    hfov_deg: float = 90.0
    cam_height: float = 1.3
    pitch_down_deg: float = 6.0
    forward_offset: float = 1.5  # camera position ahead of the rear axle
    supersample: int = 2
    haze_distance: float = 150.0


@dataclass(frozen=True)
class SceneStyle:
    sky_top: tuple[int, int, int] = (120, 170, 220)
    horizon: tuple[int, int, int] = (200, 215, 230)
    grass_a: tuple[int, int, int] = (70, 120, 60)
    grass_b: tuple[int, int, int] = (62, 110, 54)
    asphalt: tuple[int, int, int] = (70, 72, 78)
    line: tuple[int, int, int] = (235, 235, 225)
    edge_line_width: float = 0.15
    center_line_width: float = 0.15
    dash_period: float = 12.0  # of the centre line, fitted to the track length when drawn
    dash_length: float = 4.0
    grass_cell: float = 4.0
    grass_fade: float = 60.0


@dataclass(frozen=True)
class SimConfig:
    """Everything about the world except the track.

    The geometry of a road (``TrackParams``) belongs to the track it was
    generated with and is read from there, so that there is one source for it.
    """

    vehicle: VehicleParams = field(default_factory=VehicleParams)
    camera: CameraParams = field(default_factory=CameraParams)
    scene: SceneStyle = field(default_factory=SceneStyle)
    physics_dt: float = 0.02
    substeps: int = 5  # physics steps per command, 10 commands per second


def config_to_dict(config: SimConfig) -> dict:
    """The configuration as plain JSON data (tuples become lists)."""
    return _plain(asdict(config))


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value
