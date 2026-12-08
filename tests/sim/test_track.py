import functools
import json
import math
import time

import numpy as np
import pytest

from dwm.sim.config import TrackParams
from dwm.sim.track import (
    TrackGenerationError,
    curvature_at,
    generate_track,
    pose_at,
    project,
    track_from_json,
    track_to_json,
)

KNOWN, NOVEL = (30.0, 60.0), (15.0, 25.0)


@functools.cache
def cached(seed, rmin_range):
    return generate_track(seed, rmin_range)


def signed_area(p):
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def test_same_seed_same_track():
    a, b = generate_track(11, KNOWN), generate_track(11, KNOWN)
    assert np.array_equal(a.points, b.points) and np.array_equal(a.grid, b.grid)


def test_different_seeds_give_different_tracks():
    a, b = generate_track(11, KNOWN), generate_track(12, KNOWN)
    assert a.points.shape != b.points.shape or not np.array_equal(a.points, b.points)


@pytest.mark.parametrize("rng_", [KNOWN, NOVEL])
def test_rmin_and_length_hold(rng_):
    for seed in range(20):
        t = cached(seed, rng_)
        assert rng_[0] <= t.r_min <= rng_[1] and 300.0 <= t.length <= 3000.0


def test_tracks_have_straights_and_curves_in_both_directions():
    straight, against = [], []
    for seed in range(20):
        k = cached(seed, KNOWN).curvature
        left, right = (k > 1e-3).mean(), (k < -1e-3).mean()
        straight.append(1.0 - left - right)
        against.append(min(left, right) / (left + right))
    assert 0.3 <= np.mean(straight) <= 0.75
    assert np.mean(against) >= 0.08


def test_spacing_is_uniform_and_closed():
    t = cached(3, KNOWN)
    seg = np.linalg.norm(np.roll(t.points, -1, axis=0) - t.points, axis=1)
    assert np.allclose(seg, t.length / len(t.points), atol=1e-3)
    assert t.s_at[0] == 0.0 and t.s_at[-1] == pytest.approx(t.length)
    assert abs(t.length / len(t.points) - TrackParams().ds) < 0.01


def test_both_directions_occur():
    ccw = sum(signed_area(cached(s, KNOWN).points) > 0 for s in range(40))
    assert 10 <= ccw <= 30


def test_project_inverts_pose_at():
    t = cached(5, NOVEL)
    r = np.random.default_rng(0)
    for _ in range(200):
        s, d = r.uniform(0, t.length), r.uniform(-10, 10)
        x, y, _ = pose_at(t, s, d)
        dd, ss, ok = project(t, np.array([[x, y]]))
        wrap = (ss[0] - s + t.length / 2) % t.length - t.length / 2
        assert ok[0] and abs(dd[0] - d) < 0.02 and abs(wrap) < 0.05


def test_projection_is_continuous_along_a_straight_walk():
    # A point moving in small steps next to the track must not see jumps in s or d.
    t = cached(5, NOVEL)
    for d in (-3.0, 0.0, 3.0):
        walk = np.array([pose_at(t, s, d)[:2] for s in np.arange(20.0, 80.0, 0.01)])
        dd, ss, ok = project(t, walk)
        assert ok.all()
        assert np.abs(np.diff(ss) - 0.01).max() < 0.002 and np.abs(np.diff(dd)).max() < 0.002


def test_seam_is_continuous():  # review focus 1
    t = cached(5, KNOWN)
    before = project(t, np.array([pose_at(t, t.length - 0.1)[:2]]))[1][0]
    after = project(t, np.array([pose_at(t, 0.1)[:2]]))[1][0]
    assert before == pytest.approx(t.length - 0.1, abs=0.05)
    assert after == pytest.approx(0.1, abs=0.05)
    x0, y0, h0 = pose_at(t, t.length - 1e-6)
    x1, y1, h1 = pose_at(t, 1e-6)
    assert math.hypot(x1 - x0, y1 - y0) < 1e-4 and abs(math.remainder(h1 - h0, math.tau)) < 1e-4


def test_far_point_is_not_on_track():  # review focus 2
    t = cached(5, KNOWN)
    far = t.points.max(axis=0) + 500.0
    d, s, ok = project(t, np.array([far, [1e9, -1e9], [np.nan, 0.0], [np.inf, 0.0]]))
    assert not ok.any() and np.isnan(d).all() and np.isnan(s).all()


def test_left_of_the_track_is_positive():
    t = cached(5, KNOWN)
    x, y, h = pose_at(t, 100.0)
    left = np.array([[x - 2.0 * math.sin(h), y + 2.0 * math.cos(h)]])
    assert project(t, left)[0][0] == pytest.approx(2.0, abs=0.01)


def test_impossible_request_raises():  # review focus 5
    with pytest.raises(TrackGenerationError):
        generate_track(1, (0.5, 0.6))


def test_curvature_matches_r_min_and_direction():
    t = cached(5, KNOWN)
    k = np.array([curvature_at(t, s) for s in np.arange(0.0, t.length, 0.5)])
    assert np.abs(k).max() == pytest.approx(1.0 / t.r_min, rel=0.02)
    turning = k.sum() * 0.5  # integral of curvature over one lap
    assert abs(turning) == pytest.approx(math.tau, rel=0.01)
    assert np.sign(turning) == np.sign(signed_area(t.points))


def test_json_roundtrip():
    t = cached(8, KNOWN)
    u = track_from_json(json.loads(json.dumps(track_to_json(t))))
    assert np.array_equal(t.points, u.points) and np.array_equal(t.grid, u.grid)
    assert u.r_min == t.r_min and u.seed == t.seed and u.length == t.length
    assert u.params == t.params and u.grid_origin == t.grid_origin


def test_generation_is_fast():
    t0 = time.perf_counter()
    generate_track(21, KNOWN)
    assert time.perf_counter() - t0 < 3.0


def distance_to_polyline(track, xy):
    """Distance of every point to the closed centre line, segment by segment."""
    a = track.points
    seg = np.roll(a, -1, axis=0) - a
    best = np.full(len(xy), np.inf)
    for i in range(0, len(a), 500):
        rel = xy[:, None, :] - a[None, i : i + 500, :]
        along = (rel * seg[None, i : i + 500]).sum(-1) / (seg[i : i + 500] ** 2).sum(-1)
        foot = np.clip(along, 0.0, 1.0)[..., None] * seg[None, i : i + 500]
        best = np.minimum(best, np.sqrt(((rel - foot) ** 2).sum(-1)).min(axis=1))
    return best


def test_projection_matches_the_true_distance_on_a_tight_track():
    t = cached(9_000_001, NOVEL)
    rng = np.random.default_rng(1)
    s = rng.uniform(0.0, t.length, 3000)
    side = rng.uniform(-8.0, 8.0, 3000)
    xy = np.array([pose_at(t, a, b)[:2] for a, b in zip(s, side, strict=True)])
    d, s_back, valid = project(t, xy)
    assert valid.all()
    assert np.abs(np.abs(d) - distance_to_polyline(t, xy)).max() < 2e-3
    assert (np.sign(d) == np.sign(side)).all()
    gap = np.abs(s_back - s)
    assert np.minimum(gap, t.length - gap).max() < 0.2


def test_projection_that_does_not_settle_is_invalid():
    # A point about 18 m inside a tight bend, next to its centre of curvature. The walk along
    # the track does not come to rest there, so there is no distance to report.
    t = cached(9_000_001, NOVEL)
    d, s, valid = project(t, np.array([[-83.34959343740509, -99.82370052887698]]))
    assert not valid[0] and np.isnan(d[0]) and np.isnan(s[0])


def test_projection_is_exact_near_the_road_and_bounded_far_from_it():
    t = cached(9_000_001, NOVEL)
    rng = np.random.default_rng(0)
    lo, hi = t.points.min(axis=0) - 20.0, t.points.max(axis=0) + 20.0
    xy = rng.uniform(lo, hi, size=(200_000, 2))
    d, _, valid = project(t, xy)
    assert valid.sum() > 50_000
    true = distance_to_polyline(t, xy[valid])
    excess = np.abs(d[valid]) - true
    # The offset is never shorter than the true distance. Within 14 m of the centre
    # line it is the true distance. Farther out, next to the centre of a tight bend,
    # two foot points are about equally near and the lookup grid decides between them;
    # the offset is then at most one grid cell longer than the shortest one.
    assert excess.min() > -1e-9
    assert excess[true < 14.0].max() < 0.005
    assert excess.max() < t.params.index_cell
