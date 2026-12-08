"""Closed tracks: generation, lookup grid, projection and file format.

A track is a closed centre line stored as points with uniform spacing. The
vehicle and the camera only ever ask one question: for a point of the plane,
how far along the track is it (``s``) and how far to the left of the centre
line (``d``)? ``project`` answers it. A lookup grid gives a nearby segment,
a short walk finds the segment that owns the point, and the position inside
the segment follows from the tangents at its two ends. Because neighbouring
segments share the tangent at their common point, ``s`` and ``d`` are
continuous along the whole track, including the seam.

The browser port loads tracks from the JSON written here. It never generates
a track or builds a grid, so everything in the generation part exists only
in Python.
"""

from __future__ import annotations

import base64
import math
from dataclasses import asdict, dataclass

import numpy as np

from dwm.sim.config import TrackParams

FORMAT_VERSION = 1
_MAX_WALK = 16  # upper bound of the segment walk in project()
_FAR_ALONG_TRACK = 100.0  # separation check applies beyond this distance along the track
_SEPARATION_STRIDE = 8  # separation check looks at every 8th point


class TrackGenerationError(RuntimeError):
    """No track satisfying the request was found within the allowed attempts."""


@dataclass(frozen=True, eq=False)
class Track:
    seed: int
    points: np.ndarray  # (N, 2) float64, closed: point N is point 0
    s_at: np.ndarray  # (N + 1,) distance along the track at each point, s_at[N] == length
    length: float
    r_min: float  # smallest curve radius
    params: TrackParams
    grid: np.ndarray  # (ny, nx) int32, nearest segment per cell or -1
    grid_origin: tuple[float, float]  # lower left corner of cell (0, 0)
    # Derived from points:
    seg: np.ndarray  # (N, 2) vector from point k to point k + 1
    seg_len: np.ndarray  # (N,)
    tangent: np.ndarray  # (N, 2) unit tangent at each point
    curvature: np.ndarray  # (N,) signed curvature at each point, left turn positive


# ----------------------------------------------------------------- geometry


def _derive(points: np.ndarray):
    """Segment vectors, lengths, point tangents and curvatures of a closed polyline."""
    nxt = np.roll(points, -1, axis=0)
    prv = np.roll(points, 1, axis=0)
    seg = nxt - points
    seg_len = np.sqrt(seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1])
    chord = nxt - prv
    chord_len = np.sqrt(chord[:, 0] * chord[:, 0] + chord[:, 1] * chord[:, 1])
    tangent = chord / chord_len[:, None]
    a = points - prv
    a_len = np.roll(seg_len, 1)
    cross = a[:, 0] * seg[:, 1] - a[:, 1] * seg[:, 0]
    curvature = 2.0 * cross / (a_len * seg_len * chord_len)
    s_at = np.concatenate([[0.0], np.cumsum(seg_len)])
    return seg, seg_len, tangent, curvature, s_at


def _assemble(seed, points, params, grid, grid_origin) -> Track:
    points = np.ascontiguousarray(points, dtype=np.float64)
    seg, seg_len, tangent, curvature, s_at = _derive(points)
    for arr in (points, seg, seg_len, tangent, curvature, s_at, grid):
        arr.setflags(write=False)
    return Track(
        seed=int(seed),
        points=points,
        s_at=s_at,
        length=float(s_at[-1]),
        r_min=float(1.0 / np.abs(curvature).max()),
        params=params,
        grid=grid,
        grid_origin=(float(grid_origin[0]), float(grid_origin[1])),
        seg=seg,
        seg_len=seg_len,
        tangent=tangent,
        curvature=curvature,
    )


# --------------------------------------------------------------- generation
#
# A track starts as a polygon whose corners lie around the origin, some close
# to it and some far out. Every corner is replaced by a circular arc that
# touches both edges, which leaves straights between the arcs. The tightest
# arc gets the requested radius, the others are wider. The polygon is scaled
# up until all arcs fit, the transitions between straights and arcs are
# smoothed, and the result is sampled with uniform spacing.

_CORNERS = (7, 12)  # number of polygon corners, both ends included
_ANGLE_JITTER = 0.3  # of the angle between neighbouring corners
_INNER_SHARE = 0.4  # share of corners that lie close to the origin
_INNER_RADIUS = (0.40, 0.65)
_OUTER_RADIUS = (0.80, 1.00)
_MAX_TURN = math.radians(125.0)  # sharpest allowed change of direction at a corner
_RADIUS_SPREAD = 3.5  # the widest arc is at most this much wider than the tightest
_SLACK = (1.05, 1.80)  # extra size beyond the smallest polygon in which all arcs fit
_FINE_STEP = 0.125  # spacing of the fine sampling before smoothing
_SMOOTH_SIGMA = 5.0  # width of the smoothing of the transitions


def _fine_outline(rng: np.random.Generator, rmin_range) -> tuple[np.ndarray, float] | None:
    """Straights and arcs of one draw as a dense closed polyline, plus the requested radius.

    The order of the random draws is part of the definition of a track.
    """
    m = int(rng.integers(_CORNERS[0], _CORNERS[1] + 1))
    angle = (np.arange(m) + rng.uniform(-_ANGLE_JITTER, _ANGLE_JITTER, m)) * (math.tau / m)
    inner = rng.random(m) < _INNER_SHARE
    radius = np.where(inner, rng.uniform(*_INNER_RADIUS, m), rng.uniform(*_OUTER_RADIUS, m))
    target_rmin = float(rng.uniform(rmin_range[0], rmin_range[1]))
    mirror = bool(rng.random() < 0.5)
    spread = np.exp(rng.uniform(0.0, math.log(_RADIUS_SPREAD), m))
    spread[int(rng.integers(0, m))] = 1.0
    slack = float(rng.uniform(*_SLACK))

    corner = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    edge = np.roll(corner, -1, axis=0) - corner
    edge_len = np.sqrt((edge * edge).sum(axis=1))
    out_dir = edge / edge_len[:, None]  # direction leaving corner i
    in_dir = np.roll(out_dir, 1, axis=0)  # direction arriving at corner i
    turn = np.arctan2(
        in_dir[:, 0] * out_dir[:, 1] - in_dir[:, 1] * out_dir[:, 0], (in_dir * out_dir).sum(axis=1)
    )
    if np.abs(turn).max() > _MAX_TURN:
        return None

    arc_radius = target_rmin * spread
    tangent_len = arc_radius * np.tan(np.abs(turn) / 2.0)  # corner to the ends of its arc
    needed = tangent_len + np.roll(tangent_len, -1)  # on the edge from corner i to i + 1
    scale = (needed / edge_len).max() * slack
    corner = corner * scale
    straight_len = edge_len * scale - needed
    arc_len = arc_radius * np.abs(turn)

    # Pieces in order: arc at corner 0, straight on edge 0, arc at corner 1, ...
    piece_len = np.empty(2 * m)
    piece_len[0::2] = arc_len
    piece_len[1::2] = straight_len
    piece_start = np.concatenate([[0.0], np.cumsum(piece_len)])
    total = piece_start[-1]
    n = round(total / _FINE_STEP)
    s = np.arange(n) * (total / n)
    piece = np.clip(np.searchsorted(piece_start, s, side="right") - 1, 0, 2 * m - 1)
    along = s - piece_start[piece]
    i = piece // 2
    side = np.sign(turn)[i]
    arc_begin = corner[i] - in_dir[i] * tangent_len[i][:, None]
    normal = np.stack([-in_dir[i][:, 1], in_dir[i][:, 0]], axis=1) * side[:, None]
    centre = arc_begin + normal * arc_radius[i][:, None]
    rel = arc_begin - centre
    phi = along / arc_radius[i] * side
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    on_arc = centre + np.stack(
        [rel[:, 0] * cos_phi - rel[:, 1] * sin_phi, rel[:, 0] * sin_phi + rel[:, 1] * cos_phi],
        axis=1,
    )
    on_straight = corner[i] + out_dir[i] * (tangent_len[i] + along)[:, None]
    points = np.where((piece % 2 == 0)[:, None], on_arc, on_straight)
    if mirror:
        points[:, 1] = -points[:, 1]
    return points, target_rmin


def _smooth_closed(points: np.ndarray, step: float, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a closed polyline along its length."""
    half = math.ceil(4.0 * sigma / step)
    offset = np.arange(-half, half + 1) * step
    kernel = np.exp(-0.5 * (offset / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([points[-half:], points, points[:half]])
    return np.stack(
        [np.convolve(padded[:, 0], kernel, "valid"), np.convolve(padded[:, 1], kernel, "valid")],
        axis=1,
    )


def _resample_closed(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points with uniform spacing on the smooth closed curve through ``points``."""
    nxt = np.roll(points, -1, axis=0)
    chord = np.sqrt(((nxt - points) ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(chord)])
    n = round(cum[-1] / spacing)
    u = np.interp(np.arange(n) * (cum[-1] / n), cum, np.arange(len(points) + 1.0))
    i = np.minimum(u.astype(np.intp), len(points) - 1)
    f = (u - i)[:, None]
    p0, p1 = points[i - 1], points[i]
    p2, p3 = points[(i + 1) % len(points)], points[(i + 2) % len(points)]
    # Catmull-Rom segment between p1 and p2.
    return 0.5 * (
        2.0 * p1
        + (p2 - p0) * f
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f * f
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * f * f * f
    )


def _candidate(seed: int, attempt: int, rmin_range, params: TrackParams):
    """One draw of the generator. Returns the points or None if the draw is rejected."""
    rng = np.random.default_rng([seed, attempt])
    outline = _fine_outline(rng, rmin_range)
    if outline is None:
        return None
    fine, target_rmin = outline
    if len(fine) * _FINE_STEP > 4.0 * params.max_length:
        return None
    fine = _smooth_closed(fine, _FINE_STEP, _SMOOTH_SIGMA)
    # Smoothing widens short arcs. Scale the whole track so that its tightest
    # curve has exactly the requested radius again.
    fine_curvature = _derive(fine)[3]
    fine = fine * (target_rmin * np.abs(fine_curvature).max())
    fine_length = float(_derive(fine)[4][-1])
    if not params.min_length <= fine_length <= params.max_length:
        return None
    points = _resample_closed(fine, params.ds)

    _, _, _, curvature, s_at = _derive(points)
    total = s_at[-1]
    r_min = 1.0 / np.abs(curvature).max()
    if not params.min_length <= total <= params.max_length:
        return None
    if not rmin_range[0] <= r_min <= rmin_range[1]:
        return None

    # Parts of the track that are far apart along it must also be far apart in the plane.
    sub = points[::_SEPARATION_STRIDE]
    s_sub = s_at[:-1][::_SEPARATION_STRIDE]
    along = np.abs(s_sub[:, None] - s_sub[None, :])
    along = np.minimum(along, total - along)
    diff = sub[:, None, :] - sub[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=2))
    if (dist[along > _FAR_ALONG_TRACK] < params.min_separation).any():
        return None
    return points


def _build_grid(points: np.ndarray, params: TrackParams):
    """Nearest segment for every grid cell within ``index_margin`` of the track."""
    cell, margin = params.index_cell, params.index_margin
    seg = np.roll(points, -1, axis=0) - points
    seg_len2 = seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1]
    x0 = math.floor(points[:, 0].min() - margin)
    y0 = math.floor(points[:, 1].min() - margin)
    nx = math.ceil((points[:, 0].max() + margin - x0) / cell)
    ny = math.ceil((points[:, 1].max() + margin - y0) / cell)
    best = np.full((ny, nx), np.inf)
    grid = np.full((ny, nx), -1, dtype=np.int32)
    reach = math.ceil(margin / cell) + 1
    mid = points + 0.5 * seg
    cx = np.floor((mid[:, 0] - x0) / cell).astype(int)
    cy = np.floor((mid[:, 1] - y0) / cell).astype(int)
    for k in range(len(points)):
        ix0, ix1 = max(cx[k] - reach, 0), min(cx[k] + reach + 1, nx)
        iy0, iy1 = max(cy[k] - reach, 0), min(cy[k] + reach + 1, ny)
        ax = (x0 + (np.arange(ix0, ix1) + 0.5) * cell - points[k, 0])[None, :]
        ay = (y0 + (np.arange(iy0, iy1) + 0.5) * cell - points[k, 1])[:, None]
        t = np.clip((ax * seg[k, 0] + ay * seg[k, 1]) / seg_len2[k], 0.0, 1.0)
        dx, dy = ax - t * seg[k, 0], ay - t * seg[k, 1]
        dist2 = dx * dx + dy * dy
        view = best[iy0:iy1, ix0:ix1]
        closer = dist2 < view
        view[closer] = dist2[closer]
        grid[iy0:iy1, ix0:ix1][closer] = k
    grid[best > margin * margin] = -1
    return grid, (float(x0), float(y0))


def generate_track(
    seed: int, rmin_range: tuple[float, float], params: TrackParams | None = None
) -> Track:
    """A closed track whose tightest curve radius lies in ``rmin_range``.

    The same seed, range and parameters always give the same track.
    """
    params = TrackParams() if params is None else params
    for attempt in range(params.max_attempts):
        points = _candidate(seed, attempt, rmin_range, params)
        if points is not None:
            grid, origin = _build_grid(points, params)
            return _assemble(seed, points, params, grid, origin)
    raise TrackGenerationError(
        f"no track for seed {seed} with r_min in {tuple(rmin_range)} "
        f"after {params.max_attempts} attempts"
    )


# --------------------------------------------------------------- projection


def project(track: Track, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lateral offset ``d`` (left positive), distance ``s`` in [0, length) and validity.

    ``xy`` has shape (M, 2). A point is invalid when the lookup grid does not
    know a segment near it, or when it lies so close to the centre of a tight
    bend that no single foot point exists; ``d`` and ``s`` are NaN there.

    Within 14 m of the centre line ``|d|`` is the distance to the line. Farther
    out, where two parts of the line are about equally near, the foot point is
    the one the lookup grid leads to, and ``|d|`` can exceed the shortest
    distance by up to one grid cell.
    """
    d, s, valid, _, _ = project_with_tangent(track, xy)
    return d, s, valid


def project_with_tangent(
    track: Track, xy: np.ndarray, max_walk: int = _MAX_WALK
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like ``project``, and also the unit tangent (ux, uy) of the track at the foot point.

    The computation is fixed, the browser port repeats it operation by operation:
    1. Look up the start segment k in the grid cell of the point.
    2. Walk: with g(i) = (p - P_i) . T_i for point P_i and unit tangent T_i,
       step back while g(k) < 0, else forward while g(k + 1) >= 0, at most
       16 steps in total. Indices wrap around the closed line in both
       directions (index -1 is the last point).
    3. The walk has come to rest when g(k) >= 0 and g(k + 1) < 0. A point for
       which it has not come to rest after the 16 steps is invalid.
    4. t = g(k) / (g(k) - g(k + 1)), clamped to [0, 1] (0 if the denominator
       is not positive). Foot point F = P_k + t * (P_k+1 - P_k).
    5. Tangent at the foot point U = normalised((1 - t) * T_k + t * T_k+1).
       d = |p - F| with the sign of U x (p - F). s = s_at[k] + t * seg_len[k],
       and s - length if that reaches the track length.

    ``max_walk`` is the bound of step 2. The simulator always uses the default.
    Other values exist to find the points whose answer depends on the bound.
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    cell = track.params.index_cell
    ny, nx = track.grid.shape
    with np.errstate(invalid="ignore"):
        fx = np.floor((x - track.grid_origin[0]) / cell)
        fy = np.floor((y - track.grid_origin[1]) / cell)
        inside = (fx >= 0) & (fx < nx) & (fy >= 0) & (fy < ny)
    ix = np.where(inside, fx, 0).astype(np.intp)
    iy = np.where(inside, fy, 0).astype(np.intp)
    start = track.grid[iy, ix]
    valid = inside & (start >= 0)
    n = len(track.points)
    px, py = track.points[:, 0], track.points[:, 1]
    tx, ty = track.tangent[:, 0], track.tangent[:, 1]
    xs = np.where(valid, x, 0.0)
    ys = np.where(valid, y, 0.0)
    k = np.where(valid, start, 0).astype(np.intp)

    def offsets(k):
        k1 = (k + 1) % n
        g0 = (xs - px[k]) * tx[k] + (ys - py[k]) * ty[k]
        g1 = (xs - px[k1]) * tx[k1] + (ys - py[k1]) * ty[k1]
        return k1, g0, g1

    for _ in range(max_walk):
        k1, g0, g1 = offsets(k)
        back = g0 < 0.0
        forward = ~back & (g1 >= 0.0)
        if not (back | forward).any():
            break
        k = np.where(back, (k - 1) % n, np.where(forward, k1, k))
    k1, g0, g1 = offsets(k)
    valid = valid & (g0 >= 0.0) & (g1 < 0.0)

    den = g0 - g1
    safe = den > 0.0
    t = np.where(safe, g0 / np.where(safe, den, 1.0), 0.0)
    t = np.minimum(np.maximum(t, 0.0), 1.0)
    fx_ = px[k] + t * track.seg[k, 0]
    fy_ = py[k] + t * track.seg[k, 1]
    ux = (1.0 - t) * tx[k] + t * tx[k1]
    uy = (1.0 - t) * ty[k] + t * ty[k1]
    norm = np.sqrt(ux * ux + uy * uy)
    ux, uy = ux / norm, uy / norm
    wx, wy = xs - fx_, ys - fy_
    dist = np.sqrt(wx * wx + wy * wy)
    d = np.where(ux * wy - uy * wx >= 0.0, dist, -dist)
    s = track.s_at[k] + t * track.seg_len[k]
    s = np.where(s >= track.length, s - track.length, s)
    nan = np.nan
    return (
        np.where(valid, d, nan),
        np.where(valid, s, nan),
        valid,
        np.where(valid, ux, nan),
        np.where(valid, uy, nan),
    )


def _locate(track: Track, s: float) -> tuple[int, int, float]:
    """Segment index, next point index and position within the segment for distance ``s``."""
    s = math.fmod(s, track.length)
    if s < 0.0:
        s += track.length
    n = len(track.points)
    k = min(int(np.searchsorted(track.s_at, s, side="right")) - 1, n - 1)
    t = (s - float(track.s_at[k])) / float(track.seg_len[k])
    return k, (k + 1) % n, min(max(t, 0.0), 1.0)


def pose_at(track: Track, s: float, d: float = 0.0) -> tuple[float, float, float]:
    """Position and tangent direction at distance ``s``, shifted ``d`` to the left."""
    k, k1, t = _locate(track, s)
    ux = (1.0 - t) * float(track.tangent[k, 0]) + t * float(track.tangent[k1, 0])
    uy = (1.0 - t) * float(track.tangent[k, 1]) + t * float(track.tangent[k1, 1])
    norm = math.sqrt(ux * ux + uy * uy)
    ux, uy = ux / norm, uy / norm
    x = float(track.points[k, 0]) + t * float(track.seg[k, 0]) - d * uy
    y = float(track.points[k, 1]) + t * float(track.seg[k, 1]) + d * ux
    return x, y, math.atan2(uy, ux)


def curvature_at(track: Track, s: float) -> float:
    """Signed curvature of the centre line at distance ``s``, left turn positive."""
    k, k1, t = _locate(track, s)
    return (1.0 - t) * float(track.curvature[k]) + t * float(track.curvature[k1])


# -------------------------------------------------------------- file format


def track_to_json(track: Track) -> dict:
    """The track as JSON data. The grid is stored as base64 of little-endian int16."""
    if len(track.points) > np.iinfo(np.int16).max:
        raise ValueError("track has too many points for the int16 grid format")
    ny, nx = track.grid.shape
    return {
        "format": FORMAT_VERSION,
        "seed": track.seed,
        "params": asdict(track.params),
        "points": track.points.tolist(),
        "grid": {
            "origin": list(track.grid_origin),
            "shape": [ny, nx],
            "data": base64.b64encode(track.grid.astype("<i2").tobytes()).decode("ascii"),
        },
    }


def track_from_json(obj: dict) -> Track:
    """Rebuilds a track from ``track_to_json`` data."""
    if obj.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported track format {obj.get('format')!r}")
    ny, nx = obj["grid"]["shape"]
    raw = np.frombuffer(base64.b64decode(obj["grid"]["data"]), dtype="<i2")
    if raw.size != ny * nx:
        raise ValueError("grid data does not match its shape")
    grid = raw.astype(np.int32).reshape(ny, nx)
    points = np.array(obj["points"], dtype=np.float64)
    return _assemble(obj["seed"], points, TrackParams(**obj["params"]), grid, obj["grid"]["origin"])
