"""The driver's view.

A pinhole camera at a fixed height looks ahead and slightly down. Every pixel
is split into sub-samples. The viewing ray of a sub-sample either goes to the
sky or hits the ground plane; a ground point is coloured from the track map.
Lines and the road edge are not decided as yes or no per sub-sample. Each
sub-sample knows how much ground it covers across and along the road, and a
line contributes by the share of that footprint it fills. Thin lines far away
therefore fade instead of flickering.

There is no graphics library involved. The image is plain arithmetic, and the
browser port repeats it operation by operation:

    f = (W / 2) / tan(hfov / 2), theta = pitch_down, n = supersample, k = 1 / (n * f)
    for row r, column c, sub-sample (i, j) with i, j in 0 .. n - 1:
      u = (c + (i + 0.5) / n - W / 2) / f
      v = (r + (j + 0.5) / n - H / 2) / f
      ray in the vehicle frame (x ahead, y left, z up):
        rx = cos(theta) - v * sin(theta), ry = -u, rz = -sin(theta) - v * cos(theta)
      if rz >= -1e-6: sky
        e = clamp(3 * rz / sqrt(rx^2 + ry^2 + rz^2), 0, 1)
        colour = mix(horizon, sky_top, e)
      else: ground
        t = cam_height / -rz, px = forward_offset + t * rx, py = t * ry
        dist = t * sqrt(rx^2 + ry^2)
        ground shift per sub-sample step, in the vehicle frame:
          to the next column: (0, acy) with acy = -t * k
          to the next row: (arx, ary) with dt = -cam_height * cos(theta) / rz^2,
            arx = (dt * rx - t * sin(theta)) * k, ary = dt * ry * k
        world point (X, Y) = vehicle position + rotation by heading of (px, py)
        (d, s, valid, U) = project_with_tangent(track, world point)
        grass:
          tone = grass_a if floor(X / grass_cell) + floor(Y / grass_cell) is even else grass_b
          grass = mix(tone, (grass_a + grass_b) / 2, clamp(dist / grass_fade, 0, 1))
        if not valid: base = grass
        else:
          tangent in the vehicle frame:
            tx = cos(h) * Ux + sin(h) * Uy, ty = -sin(h) * Ux + cos(h) * Uy
          footprint across the road: wd = max(|acy * tx| + |ary * tx - arx * ty|, 1e-9)
          footprint along the road:  ws = max(|acy * ty| + |arx * tx + ary * ty|, 1e-9)
          a = |d|, lo = a - wd / 2, hi = a + wd / 2
          road = clamp((half_width - lo) / wd, 0, 1)
          edge = clamp(min(hi, half_width) - max(lo, half_width - edge_line_width), 0, wd) / wd
          c2 = center_line_width / 2
          centre = clamp(min(d + wd / 2, c2) - max(d - wd / 2, -c2), 0, wd) / wd
          dashes: P = length / round(length / dash_period), L = dash_length * P / dash_period
            F(x) = floor(x / P) * L + min(x - floor(x / P) * P, L)
            dash = clamp((F(s + ws / 2) - F(s - ws / 2)) / ws, 0, 1)
          line = clamp(edge + centre * dash, 0, 1)
          base = mix(mix(grass, asphalt, road), line colour, line)
        colour = mix(base, horizon, clamp(dist / haze_distance, 0, 1))
    pixel = floor(mean of the n * n sub-samples + 0.5) per channel

with mix(a, b, w) = a + (b - a) * w.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from dwm.sim.config import CameraParams, SceneStyle
from dwm.sim.track import Track, project_with_tangent
from dwm.sim.vehicle import VehicleState


@functools.lru_cache(maxsize=8)
def _rays(cam: CameraParams):
    """Everything about the sub-sample rays that does not depend on the vehicle."""
    n = cam.supersample
    f = (cam.width / 2.0) / math.tan(math.radians(cam.hfov_deg) / 2.0)
    k = 1.0 / (n * f)
    theta = math.radians(cam.pitch_down_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    sub_c = np.arange(cam.width * n)
    sub_r = np.arange(cam.height * n)
    u = ((sub_c // n) + ((sub_c % n) + 0.5) / n - cam.width / 2.0) / f
    v = ((sub_r // n) + ((sub_r % n) + 0.5) / n - cam.height / 2.0) / f
    shape = (len(v), len(u))
    rx = np.broadcast_to((cos_t - v * sin_t)[:, None], shape)
    ry = np.broadcast_to(-u[None, :], shape)
    rz = np.broadcast_to((-sin_t - v * cos_t)[:, None], shape)
    sky = rz >= -1e-6
    sky_blend = np.clip(3.0 * rz[sky] / np.sqrt(rx[sky] ** 2 + ry[sky] ** 2 + rz[sky] ** 2), 0, 1)
    ground = ~sky
    rx, ry, rz = rx[ground], ry[ground], rz[ground]
    t = cam.cam_height / -rz
    px = cam.forward_offset + t * rx
    py = t * ry
    dist = t * np.sqrt(rx * rx + ry * ry)
    dt = -cam.cam_height * cos_t / (rz * rz)
    acy = -t * k
    arx = (dt * rx - t * sin_t) * k
    ary = dt * ry * k
    out = (sky, sky_blend, ground, px, py, dist, acy, arx, ary)
    for arr in out:
        arr.setflags(write=False)
    return out


@functools.lru_cache(maxsize=8)
def _colours(scene: SceneStyle):
    names = ("sky_top", "horizon", "grass_a", "grass_b", "asphalt", "line")
    c = {name: np.array(getattr(scene, name), dtype=np.float64) for name in names}
    c["grass_mid"] = (c["grass_a"] + c["grass_b"]) / 2.0
    return c


def render(
    track: Track,
    state: VehicleState,
    cam: CameraParams | None = None,
    scene: SceneStyle | None = None,
) -> np.ndarray:
    """The driver's view as an RGB image of shape (height, width, 3), dtype uint8."""
    cam = CameraParams() if cam is None else cam
    scene = SceneStyle() if scene is None else scene
    sky, sky_blend, ground, px, py, dist, acy, arx, ary = _rays(cam)
    col = _colours(scene)
    tp = track.params

    cos_h, sin_h = math.cos(state.heading), math.sin(state.heading)
    wx = state.x + cos_h * px - sin_h * py
    wy = state.y + sin_h * px + cos_h * py
    d, s, valid, ux, uy = project_with_tangent(track, np.stack([wx, wy], axis=1))
    d = np.where(valid, d, 0.0)
    s = np.where(valid, s, 0.0)
    tx = np.where(valid, cos_h * ux + sin_h * uy, 1.0)
    ty = np.where(valid, -sin_h * ux + cos_h * uy, 0.0)

    wd = np.maximum(np.abs(acy * tx) + np.abs(ary * tx - arx * ty), 1e-9)
    ws = np.maximum(np.abs(acy * ty) + np.abs(arx * tx + ary * ty), 1e-9)
    lo, hi = np.abs(d) - wd / 2.0, np.abs(d) + wd / 2.0
    road = np.clip((tp.half_width - lo) / wd, 0.0, 1.0)
    edge = np.clip(
        np.minimum(hi, tp.half_width) - np.maximum(lo, tp.half_width - tp.edge_line_width), 0.0, wd
    ) / wd
    c2 = tp.center_line_width / 2.0
    centre = np.clip(np.minimum(d + wd / 2.0, c2) - np.maximum(d - wd / 2.0, -c2), 0.0, wd) / wd
    period = track.length / round(track.length / tp.dash_period)
    dash_len = tp.dash_length * period / tp.dash_period

    def painted(x):  # painted length of the dashed line from 0 to x
        whole = np.floor(x / period)
        return whole * dash_len + np.minimum(x - whole * period, dash_len)

    dash = np.clip((painted(s + ws / 2.0) - painted(s - ws / 2.0)) / ws, 0.0, 1.0)
    line = np.clip(edge + centre * dash, 0.0, 1.0)
    road = np.where(valid, road, 0.0)[:, None]
    line = np.where(valid, line, 0.0)[:, None]

    even = np.mod(np.floor(wx / scene.grass_cell) + np.floor(wy / scene.grass_cell), 2.0) == 0.0
    tone = np.where(even[:, None], col["grass_a"], col["grass_b"])
    fade = np.clip(dist / scene.grass_fade, 0.0, 1.0)[:, None]
    base = tone + (col["grass_mid"] - tone) * fade
    base = base + (col["asphalt"] - base) * road
    base = base + (col["line"] - base) * line
    haze = np.clip(dist / cam.haze_distance, 0.0, 1.0)[:, None]

    n = cam.supersample
    sub = np.empty((cam.height * n, cam.width * n, 3))
    sub[sky] = col["horizon"] + (col["sky_top"] - col["horizon"]) * sky_blend[:, None]
    sub[ground] = base + (col["horizon"] - base) * haze
    mean = sub.reshape(cam.height, n, cam.width, n, 3).sum(axis=(1, 3)) / (n * n)
    return np.floor(mean + 0.5).astype(np.uint8)
