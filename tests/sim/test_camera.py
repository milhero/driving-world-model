import time
from dataclasses import replace

import numpy as np
import pytest

from dwm.sim.camera import render
from dwm.sim.config import CameraParams, SceneStyle, TrackParams
from dwm.sim.track import generate_track, pose_at
from dwm.sim.vehicle import VehicleState

T = generate_track(5, (30.0, 60.0))
LINE = np.array(SceneStyle().line)
ASPHALT = np.array(SceneStyle().asphalt)
# Distance along the track where the next 40 m are the straightest.
_window = np.convolve(np.abs(np.tile(T.curvature, 2)), np.ones(80), "valid")[: len(T.points)]
STRAIGHT = float(T.s_at[int(np.argmin(_window))])


LANE = TrackParams().lane_center


def at(s, d=LANE):
    x, y, h = pose_at(T, s, d)
    return VehicleState(x, y, h, 0.0, 0.0)


def is_line(img):
    return np.abs(img.astype(int) - LINE).sum(axis=-1) < 60


def test_shape_dtype_and_determinism():
    a, b = render(T, at(50.0)), render(T, at(50.0))
    assert a.shape == (64, 96, 3) and a.dtype == np.uint8 and np.array_equal(a, b)


def test_sky_above_horizon_and_asphalt_ahead():
    img = render(T, at(50.0))
    assert (img[:24, :, 2] > img[:24, :, 1]).all()  # blue dominates at the top
    assert np.abs(img[63, 48].astype(int) - ASPHALT).sum() < 30


def test_centre_line_is_under_the_car_only_when_driving_on_it():
    def box(img):
        return is_line(img)[56:, 40:56].any()

    assert any(box(render(T, at(50.0 + k, d=0.0))) for k in range(12))
    assert not any(box(render(T, at(50.0 + k))) for k in range(12))


def test_dashes_move_with_the_car():
    a, b = is_line(render(T, at(50.0)))[40:], is_line(render(T, at(56.0)))[40:]
    assert (a != b).sum() > 0


def test_road_edge_is_left_and_right_of_the_car():
    # Standing on the centre line of a straight: about 8 m ahead the road fills the
    # middle of the image row and grass lies at both sides.
    img = render(T, at(STRAIGHT, d=0.0)).astype(int)
    row = img[34]
    green = row[:, 1] > row[:, 0] + 20
    assert green[:15].all() and green[-15:].all() and not green[36:60].any()


def test_far_from_track_shows_only_sky_and_grass():  # review focus 2
    far = T.points.max(axis=0) + 500.0
    img = render(T, VehicleState(far[0], far[1], 0.3, 0.0, 0.0))
    assert not is_line(img).any()
    assert (img[40:, :, 1] > img[40:, :, 0]).all()  # green dominates at the bottom


def test_grass_pattern_moves_with_the_car():
    far = T.points.max(axis=0) + 500.0
    a = render(T, VehicleState(far[0], far[1], 0.3, 0.0, 0.0))
    b = render(T, VehicleState(far[0] + 1.0, far[1], 0.3, 0.0, 0.0))
    assert (a[40:] != b[40:]).any() and np.array_equal(a[:20], b[:20])


def test_other_resolutions_and_sampling_work():
    cam = replace(CameraParams(), width=48, height=32, supersample=1)
    assert render(T, at(50.0), cam).shape == (32, 48, 3)


def test_render_is_fast_enough():
    render(T, at(10.0))
    t0 = time.perf_counter()
    for k in range(100):
        render(T, at(10.0 + k))
    assert time.perf_counter() - t0 < 3.0


def test_distant_lines_change_smoothly_under_small_shifts():
    # Thin lines far away must fade instead of flickering: moving the car sideways by
    # one centimetre may only change distant pixels a little.
    frames = [render(T, at(STRAIGHT, d=-1.75 + 0.01 * k)).astype(int) for k in range(12)]
    jumps = [np.abs(a[28:38] - b[28:38]).max() for a, b in zip(frames, frames[1:], strict=False)]
    assert max(jumps) < 12


def test_ground_cover_counts_both_sides_of_the_road():
    from dwm.sim.camera import ground_cover

    scene = SceneStyle()
    one = np.array([0.0])

    def cover(d, wd, ws=0.01, s=0.0):
        road, line = ground_cover(one + d, one + s, one + wd, one + ws, 600.0, 3.5, scene)
        return float(road[0]), float(line[0])

    # A footprint of 20 m across, centred on the road: 7 m of it are road, and both
    # edge lines lie inside it. At s = 1 the centre line is painted.
    road, line = cover(0.0, 20.0, s=1.0)
    assert road == pytest.approx(7.0 / 20.0)
    assert line == pytest.approx((2 * scene.edge_line_width + scene.center_line_width) / 20.0)
    # Mirror symmetry and the plain cases.
    assert cover(2.0, 9.0) == pytest.approx(cover(-2.0, 9.0))
    assert cover(1.0, 0.1, s=6.0) == (1.0, 0.0)  # asphalt between the lines
    assert cover(5.0, 0.1) == (0.0, 0.0)  # grass
    assert cover(3.45, 0.01)[1] == pytest.approx(1.0)  # on the left edge line
    assert cover(-3.45, 0.01)[1] == pytest.approx(1.0)  # on the right edge line
    assert cover(0.0, 0.01, s=6.0)[1] == 0.0  # between two dashes
    assert cover(0.0, 0.01, s=1.0)[1] == pytest.approx(1.0)  # on a dash


def test_line_widths_belong_to_the_scene_style():
    wide = replace(SceneStyle(), center_line_width=0.8)
    state = at(STRAIGHT, d=0.0)
    assert is_line(render(T, state, scene=wide)).sum() > 1.5 * is_line(render(T, state)).sum()
    assert not hasattr(TrackParams(), "center_line_width")


def test_left_is_left():
    # Close to the right road edge on a straight: the edge line and the grass are in the
    # right half of the image, the asphalt of the other lane in the left half.
    img = render(T, at(STRAIGHT, d=-3.0)).astype(int)
    row = img[50]
    green = row[:, 1] > row[:, 0] + 20
    assert green[60:].any() and not green[:48].any()
    line_columns = np.flatnonzero(is_line(img)[50])
    assert len(line_columns) and line_columns.min() >= 48


def test_view_changes_smoothly_across_the_seam():
    # The dashed line is fitted to the track length, so nothing jumps where the
    # distance along the track starts again at zero.
    jumps = []
    for k in range(-40, 40):
        a = render(T, at(T.length + 0.25 * k, d=0.0)).astype(int)
        b = render(T, at(T.length + 0.25 * (k + 1), d=0.0)).astype(int)
        jumps.append(np.abs(a - b).mean())
    assert max(jumps) < 2.5 * np.median(jumps) + 0.5
