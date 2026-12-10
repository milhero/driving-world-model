import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dwm.learn import state_reader as sr  # noqa: E402
from dwm.learn.data import load_split  # noqa: E402
from dwm.runs import read_run_record  # noqa: E402

H, W = 64, 96


def frames(batch, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(batch, sr.STACK, H, W, 3), dtype=np.uint8)


def stats(mean=(0.0, 0.0, 10.0), std=(2.0, 0.2, 3.0), off_road=0.1):
    return sr.TargetStats(mean=np.array(mean), std=np.array(std), off_road_share=off_road)


# The network


def test_the_reader_has_about_half_a_million_parameters():
    model = sr.StateReader(sr.ReaderConfig(), stats())
    n = sum(p.numel() for p in model.parameters())
    assert 400_000 <= n <= 700_000


def test_the_reader_turns_four_frames_into_four_values():
    model = sr.StateReader(sr.ReaderConfig(), stats())
    out = model(torch.from_numpy(frames(3)))
    assert out.shape == (3, 4) and torch.isfinite(out).all()


def test_the_reader_carries_the_norms_of_its_targets():
    model = sr.StateReader(sr.ReaderConfig(), stats(mean=(1.0, 0.1, 12.0), std=(3.0, 0.5, 4.0)))
    z = torch.tensor([[1.0, -2.0, 0.5, 0.0]])
    values = model.to_values(z)
    assert torch.allclose(values["d"], torch.tensor([4.0]))
    assert torch.allclose(values["heading_error"], torch.tensor([-0.9]))
    assert torch.allclose(values["speed"], torch.tensor([14.0]))
    assert torch.allclose(values["off_road"], torch.tensor([0.5]))
    # the norms are part of the weights, so a checkpoint alone is a complete instrument
    state = model.state_dict()
    other = sr.StateReader(sr.ReaderConfig(), stats())
    other.load_state_dict(state)
    assert torch.allclose(other.to_values(z)["speed"], torch.tensor([14.0]))


# Targets and loss


def test_the_norms_come_from_valid_frames_only():
    states = np.zeros((2, 3, 6), dtype=np.float32)
    states[..., 1] = [[1000.0, 1.0, 3.0], [1.0, 3.0, 2.0]]  # the first is held over
    states[..., 3] = [[4.0, 6.0, 8.0], [4.0, 6.0, 8.0]]
    states[1, 2, 5] = 1.0
    valid = np.ones((2, 3), dtype=bool)
    valid[0, 0] = False
    found = sr.target_stats(states, valid)
    assert found.mean[0] == pytest.approx(2.0)
    assert found.std[0] == pytest.approx(np.std([1, 3, 1, 3, 2]))
    assert found.mean[2] == pytest.approx(6.0)
    assert found.off_road_share == pytest.approx(1 / 6)


def standardized(target, s):
    z = torch.zeros(target.shape[0], 4)
    for i in range(3):
        z[:, i] = (target[:, i] - float(s.mean[i])) / float(s.std[i])
    return z


def test_the_loss_of_the_three_quantities_is_zero_for_a_perfect_reading():
    s = stats()
    target = torch.tensor([[1.0, 0.1, 9.0, 0.0], [-2.0, -0.2, 12.0, 1.0]])
    parts = sr.reader_loss(standardized(target, s), target, torch.ones(2, dtype=torch.bool), s)
    for name in sr.QUANTITIES:
        assert parts[name].item() == pytest.approx(0.0, abs=1e-6)
    assert set(parts) == {"loss", *sr.QUANTITIES, "off_road"}


def test_a_heading_error_is_measured_the_short_way_round():
    s = stats(mean=(0.0, 0.0, 10.0), std=(1.0, 1.0, 1.0))
    target = torch.tensor([[0.0, -math.pi + 0.05, 10.0, 0.0]])
    z = standardized(target, s)
    z[0, 1] = math.pi - 0.05  # 0.1 apart across the wrap, not 2 pi - 0.1
    parts = sr.reader_loss(z, target, torch.ones(1, dtype=torch.bool), s)
    assert parts["heading_error"].item() == pytest.approx(0.5 * 0.1**2, rel=1e-3)


def test_invalid_frames_do_not_teach_offset_and_heading():
    s = stats()
    target = torch.tensor([[1.0, 0.1, 9.0, 0.0], [-2.0, -0.2, 12.0, 1.0]])
    valid = torch.tensor([True, False])
    z = standardized(target, s)
    z[1, 0], z[1, 1] = 50.0, 3.0
    parts = sr.reader_loss(z, target, valid, s)
    assert parts["d"].item() == pytest.approx(0.0, abs=1e-6)
    assert parts["heading_error"].item() == pytest.approx(0.0, abs=1e-6)
    none_valid = sr.reader_loss(z, target, torch.tensor([False, False]), s)
    assert torch.isfinite(none_valid["loss"])


# Batches and windows


def small_reader(train):
    norms = sr.target_stats(train.states, train.valid)
    return sr.StateReader(sr.ReaderConfig(width=8, hidden=8), norms)


@pytest.fixture
def parts(tiny_dataset, guard_summary):
    return load_split(tiny_dataset, "train", guard_summary), load_split(
        tiny_dataset, "val", guard_summary
    )


def test_a_batch_holds_four_frames_and_the_state_of_the_last(parts):
    train, val = parts
    train.valid[:, ::2] = False  # first and last frame of a window then differ
    task = sr.ReaderTask(train, val, sr.ReaderConfig(batch=5))
    images, target, valid = task.batch(np.random.default_rng([1, 2, 3]), torch.device("cpu"))
    clip = train.sample(np.random.default_rng([1, 2, 3]), 5, sr.STACK)
    assert images.shape == (5, sr.STACK, H, W, 3) and images.dtype == torch.uint8
    assert np.array_equal(images.numpy(), clip.images)
    last = clip.states[:, -1]
    assert np.allclose(target.numpy(), last[:, [1, 2, 3, 5]])
    assert np.array_equal(valid.numpy(), clip.valid[:, -1])


def test_the_task_names_both_parts_and_its_norms_come_from_train(parts):
    train, val = parts
    task = sr.ReaderTask(train, val, sr.ReaderConfig())
    assert task.kind == "train-state-reader"
    assert task.data_manifest_sha256 == train.manifest_sha256
    assert task.describe()["val_manifest_sha256"] == val.manifest_sha256
    expected = sr.target_stats(train.states, train.valid)
    assert np.allclose(task.stats.mean, expected.mean)


def test_the_truth_of_a_window_is_the_state_of_its_last_frame(parts):
    _, val = parts
    truth, valid = sr.window_truth(val)
    for k in range(val.n_frames - sr.STACK + 1):
        assert np.array_equal(truth[:, k], val.states[:, k + sr.STACK - 1][:, [1, 2, 3, 5]])
        assert np.array_equal(valid[:, k], val.valid[:, k + sr.STACK - 1])


def test_predictions_cover_every_window_that_ends_at_frame_three_or_later(parts):
    train, val = parts
    model = small_reader(train)
    got = sr.predict(model, val, torch.device("cpu"), batch=7)
    assert got.shape == (val.n_episodes, val.n_frames - sr.STACK + 1, 4)
    # the same windows read one by one give the same values
    one = sr.predict(model, val, torch.device("cpu"), batch=1)
    assert np.allclose(got, one, atol=1e-5)


def test_a_transform_is_applied_to_the_frames_before_reading(parts):
    train, val = parts
    model = small_reader(train)
    seen = []

    def spy(images, rng):
        seen.append(images.shape)
        return sr.static_stack(images, rng)

    sr.predict(model, val, torch.device("cpu"), batch=16, transform=spy)
    assert seen and all(shape[1:] == (sr.STACK, H, W, 3) for shape in seen)


# Measures


def test_errors_per_quantity_against_the_baseline():
    s = stats(mean=(0.0, 0.0, 10.0))
    truth = np.array([[[1.0, 0.0, 10.0, 0.0], [3.0, math.pi - 0.1, 12.0, 1.0]]])
    pred = np.array([[[2.0, 0.0, 11.0, 0.2], [3.0, -math.pi + 0.1, 12.0, 0.9]]])
    valid = np.array([[True, True]])
    got = sr.errors(pred, truth, valid, s, kinds=("pursuit",))
    assert got["d"]["mae"] == pytest.approx(0.5)
    assert got["d"]["rmse"] == pytest.approx(math.sqrt(0.5))
    assert got["d"]["baseline_mae"] == pytest.approx(2.0)
    assert got["heading_error"]["mae"] == pytest.approx(0.1, rel=1e-6)
    assert got["speed"]["mae"] == pytest.approx(0.5)
    assert got["speed"]["baseline_mae"] == pytest.approx(1.0)
    assert got["speed"]["by_kind"]["pursuit"] == pytest.approx(0.5)
    off = got["off_road"]
    assert off["brier"] == pytest.approx((0.04 + 0.01) / 2)
    assert off["baseline_brier"] == pytest.approx((0.01 + 0.81) / 2)
    assert off["accuracy"] == 1.0 and off["detected"] == 1.0 and off["false_alarms"] == 0.0


def test_offset_and_heading_errors_skip_invalid_frames():
    s = stats()
    truth = np.array([[[1.0, 0.0, 10.0, 0.0], [1.0, 0.0, 10.0, 1.0]]])
    pred = truth.copy()
    pred[0, 1, :2] = [99.0, 2.0]
    got = sr.errors(pred, truth, np.array([[True, False]]), s, kinds=("random",))
    assert got["d"]["mae"] == 0.0 and got["heading_error"]["mae"] == 0.0
    assert got["d"]["n"] == 1 and got["speed"]["n"] == 2


def test_position_along_the_track_from_summed_speed():
    s = stats(mean=(0.0, 0.0, 8.0))
    dt = sr.FRAME_SECONDS
    speed = np.full((1, 30), 10.0)
    along = np.cumsum(np.full((1, 30), 10.0 * dt), axis=1)
    valid = np.ones((1, 30), dtype=bool)
    reading = speed[:, sr.STACK - 1 :] + 1.0  # reads 1 m/s too fast
    got = sr.along_track(reading, speed, along, valid, s, horizons=(10, 20))
    assert got["10"]["true_speed_mae"] == pytest.approx(0.0, abs=1e-9)
    assert got["10"]["reader_mae"] == pytest.approx(1.0)
    assert got["20"]["reader_mae"] == pytest.approx(2.0)
    assert got["10"]["baseline_mae"] == pytest.approx(2.0)
    # starts at frames 3, 13: two windows for 10 frames, one for 20
    assert got["10"]["n"] == 2 and got["20"]["n"] == 1


def ramp(frames=40):
    """A speed that changes from frame to frame and the distance it covers, summed alike."""
    speed = np.arange(frames, dtype=np.float64)[None] + 5.0
    steps = sr.FRAME_SECONDS * (speed[:, 1:] + speed[:, :-1]) / 2
    along = np.concatenate([np.zeros((1, 1)), np.cumsum(steps, axis=1)], axis=1)
    return speed, along


def test_a_reading_of_each_frame_is_summed_with_the_truth_of_the_same_frame():
    speed, along = ramp()
    valid = np.ones_like(speed, dtype=bool)
    got = sr.along_track(speed[:, sr.STACK - 1 :], speed, along, valid, stats(), horizons=(10, 20))
    assert got["10"]["reader_mae"] == pytest.approx(0.0, abs=1e-9)
    assert got["20"]["reader_mae"] == pytest.approx(0.0, abs=1e-9)


def test_the_error_of_the_reader_alone_is_reported_beside_the_summing():
    speed, along = ramp()
    along = along * 1.1  # the speed is not the whole progress along the centre line
    valid = np.ones_like(speed, dtype=bool)
    reading = speed[:, sr.STACK - 1 :] + 2.0
    got = sr.along_track(reading, speed, along, valid, stats(), horizons=(10,))
    assert got["10"]["reader_vs_true_speed_mae"] == pytest.approx(10 * sr.FRAME_SECONDS * 2.0)
    assert got["10"]["true_speed_mae"] > 0.0


def test_position_along_the_track_skips_stretches_with_an_invalid_frame():
    s = stats()
    speed = np.full((1, 30), 10.0)
    along = np.cumsum(speed * sr.FRAME_SECONDS, axis=1)
    valid = np.ones((1, 30), dtype=bool)
    valid[0, 20] = False
    got = sr.along_track(speed[:, sr.STACK - 1 :], speed, along, valid, s, horizons=(10,))
    assert got["10"]["n"] == 1  # the stretch from 13 to 23 holds the invalid frame


def test_a_horizon_longer_than_an_episode_is_left_out():
    s = stats()
    speed = np.full((1, 12), 10.0)
    got = sr.along_track(
        speed[:, sr.STACK - 1 :], speed, np.cumsum(speed, axis=1), np.ones((1, 12), bool), s,
        horizons=(5, 10),
    )
    assert set(got) == {"5"}


# Probes


def test_the_still_probe_repeats_the_last_frame():
    images = frames(2)
    still = sr.static_stack(images, np.random.default_rng(0))
    assert all(np.array_equal(still[:, k], images[:, -1]) for k in range(sr.STACK))


def test_the_shuffled_probe_never_keeps_the_true_order():
    images = np.zeros((200, sr.STACK, 1, 1, 1), dtype=np.uint8)
    images[:, :, 0, 0, 0] = np.arange(sr.STACK)
    shuffled = sr.shuffled_stack(images, np.random.default_rng(0))
    order = shuffled[:, :, 0, 0, 0]
    assert all(sorted(row) == list(range(sr.STACK)) for row in order.tolist())
    assert not (order == np.arange(sr.STACK)).all(axis=1).any()
    assert len({tuple(row) for row in order.tolist()}) > 10


def information_case(reading_of):
    rng = np.random.default_rng(5)
    truth = rng.uniform(2.0, 18.0, size=(8, 30))
    groups = np.repeat(np.arange(4), 2)  # four tracks of two episodes
    return sr.kept_information(reading_of(truth, rng), truth, groups)


def test_a_reading_that_is_off_by_a_constant_or_a_factor_still_keeps_all_information():
    assert information_case(lambda truth, rng: truth - 3.0)["kept"] == pytest.approx(1.0, abs=1e-6)
    assert information_case(lambda truth, rng: 0.5 * truth + 3.0)["kept"] == pytest.approx(
        1.0, abs=1e-6
    )


def test_a_reading_that_knows_nothing_keeps_no_information():
    constant = information_case(lambda truth, rng: np.full_like(truth, 1.3))
    assert constant["kept"] == pytest.approx(0.0, abs=1e-6)
    noise = information_case(lambda truth, rng: rng.normal(size=truth.shape))
    assert abs(noise["kept"]) < 0.05


def test_information_is_fitted_on_some_tracks_and_measured_on_the_others():
    rng = np.random.default_rng(1)
    truth = rng.uniform(2.0, 18.0, size=(8, 30))
    groups = np.repeat(np.arange(4), 2)
    # A reading that matches the truth on two tracks and is noise on the other two
    # keeps nothing: what is fitted on one half does not carry over to the other.
    reading = np.where(np.isin(groups, [0, 1])[:, None], truth, rng.normal(size=truth.shape))
    assert sr.kept_information(reading, truth, groups)["kept"] < 0.2


def test_the_probe_draws_from_a_stream_of_its_own():
    old = np.random.default_rng([3, sr.PURPOSE_PROBE]).integers(0, 1000, size=8)
    dataset = np.random.default_rng([3, sr.PURPOSE_PROBE, 0]).integers(0, 1000, size=8)
    probe = sr.probe_rng(3).integers(0, 1000, size=8)
    assert not np.array_equal(probe, old) and not np.array_equal(probe, dataset)


def test_a_probe_passes_on_information_when_it_keeps_little():
    assert sr.information_passed(0.0) and sr.information_passed(sr.KEPT_LIMIT)
    assert not sr.information_passed(sr.KEPT_LIMIT + 0.01)


def test_a_probe_passes_when_the_speed_is_no_longer_read():
    assert sr.probe_passed(speed_mae=3.0, baseline_mae=2.9)
    assert sr.probe_passed(speed_mae=2.9, baseline_mae=2.9)
    assert not sr.probe_passed(speed_mae=1.0, baseline_mae=2.9)


# The commands


def test_train_and_measure_write_records_on_the_tiny_dataset(
    tiny_dataset, guard_summary, tmp_path, monkeypatch
):
    monkeypatch.setattr("dwm.runs.Path.home", lambda: tmp_path)  # records show it as ~
    common = ["--data", str(tiny_dataset), "--summary", str(guard_summary)]
    small = ["--width", "8", "--hidden", "8", "--batch", "4", "--steps", "6"]
    runs, records = tmp_path / "runs", tmp_path / "records"
    assert sr.main(["train", *common, *small, "--seed", "3", "--runs", str(runs),
                    "--records", str(records)]) == 0
    run_dir = runs / "state-reader-seed3"
    assert (run_dir / "checkpoint.pt").exists()
    (trained,) = records.glob("train-state-reader-*.json")
    record = read_run_record(trained)
    assert record["metrics"]["status"] == "finished" and record["seed"] == 3
    assert {"loss", "d_mae", "speed_mae"} <= set(record["metrics"]["evaluations"][-1])

    assert sr.main(["measure", *common, "--run", str(run_dir), "--records", str(records)]) == 0
    (measured,) = records.glob("measure-state-reader-*.json")
    metrics = read_run_record(measured)["metrics"]
    assert {"d", "heading_error", "speed", "off_road", "along_track", "probes"} <= set(metrics)
    assert set(metrics["probes"]) == {"still", "shuffled", "rule", "information_rule"}
    assert {"passed", "kept_information", "passed_information"} <= set(metrics["probes"]["still"])
    for name in ("still", "shuffled"):
        probe = metrics["probes"][name]
        assert probe["passed_information"] == sr.information_passed(probe["kept_information"])
        assert probe["passed"] == sr.probe_passed(probe["speed_mae"], probe["baseline_speed_mae"])
    assert metrics["checkpoint_sha256"]
    assert read_run_record(measured)["config"]["run_dir"] == "~/runs/state-reader-seed3"
    assert metrics["checkpoint"] == "~/runs/state-reader-seed3/checkpoint.pt"
    # 4 episodes of 13 frames: windows end at frames 3 to 12
    assert metrics["n_windows"] == 4 * 10


def test_measure_refuses_a_val_other_than_the_one_of_the_training(
    tiny_dataset, guard_summary, tmp_path
):
    common = ["--data", str(tiny_dataset), "--summary", str(guard_summary)]
    small = ["--width", "8", "--hidden", "8", "--batch", "4", "--steps", "2"]
    runs, records = tmp_path / "runs", tmp_path / "records"
    place = ["--runs", str(runs), "--records", str(records)]
    sr.main(["train", *common, *small, "--seed", "0", *place])
    path = runs / "state-reader-seed0" / "checkpoint.pt"
    saved = torch.load(path, weights_only=True)
    described = json.loads(saved["task"])
    described["val_manifest_sha256"] = "ab" * 32
    saved["task"] = json.dumps(described)
    torch.save(saved, path)
    with pytest.raises(ValueError, match="val"):
        sr.main(["measure", *common, "--run", str(path.parent), "--records", str(records)])


def test_train_on_a_gpu_needs_a_deadline(tiny_dataset, guard_summary, tmp_path):
    with pytest.raises(SystemExit):
        sr.main(["train", "--data", str(tiny_dataset), "--summary", str(guard_summary),
                 "--seed", "0", "--runs", str(tmp_path), "--records", str(tmp_path),
                 "--device", "cuda"])
