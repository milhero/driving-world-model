import time
from dataclasses import replace

import numpy as np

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
