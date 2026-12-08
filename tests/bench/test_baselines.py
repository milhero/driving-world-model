import hashlib
import json

import numpy as np
import pytest

from dwm.bench import baselines
from dwm.bench.baselines import copy_last_frame, mean_frame, train_mean_frame
from dwm.bench.metrics import psnr, psnr_per_image
from dwm.data import build, guard
from dwm.runs import read_run_record
from tests.conftest import rewrite_shard


def test_psnr_reference_values():
    z = np.zeros((64, 96, 3), np.uint8)
    assert psnr(z, z) == 100.0
    assert psnr(z, z + 255) == pytest.approx(0.0)
    assert psnr(z, z + 16) == pytest.approx(20 * np.log10(255 / 16))


def test_psnr_does_not_wrap_around_and_is_symmetric():
    a = np.full((4, 4, 3), 10, np.uint8)
    b = np.full((4, 4, 3), 250, np.uint8)
    assert psnr(a, b) == pytest.approx(20 * np.log10(255 / 240)) and psnr(a, b) == psnr(b, a)


def test_psnr_is_capped_at_100():
    a = np.zeros((1000, 1000, 3), np.uint8)
    b = a.copy()
    b[0, 0, 0] = 1  # without the cap this would be about 113
    assert psnr(a, b) == 100.0
    assert psnr(a[:10, :10], b[:10, :10]) == pytest.approx(10 * np.log10(255**2 * 300))


def test_psnr_rejects_wrong_input():
    z = np.zeros((64, 96, 3), np.uint8)
    with pytest.raises(ValueError):
        psnr(z, z.astype(np.float32))
    with pytest.raises(ValueError):
        psnr(z, z[:32])


def test_psnr_per_image_keeps_leading_axes():
    a = np.zeros((5, 2, 8, 8, 3), np.uint8)
    b = a.copy()
    b[3, 1] = 16
    values = psnr_per_image(a, b)
    assert values.shape == (5, 2) and values[0, 0] == 100.0
    assert values[3, 1] == pytest.approx(20 * np.log10(255 / 16))


def test_copy_last_frame_gets_worse_with_horizon(tiny_dataset):
    r = copy_last_frame(tiny_dataset, "val", horizons=(1, 2, 5))
    assert r[1]["psnr_mean"] >= r[2]["psnr_mean"] >= r[5]["psnr_mean"]
    assert r[1]["n"] > r[5]["n"] > 0


def test_copy_last_frame_counts_every_pair_and_matches_a_direct_computation(tiny_dataset):
    r = copy_last_frame(tiny_dataset, "val", horizons=(1, 12))
    assert r[1]["n"] == 4 * 12 and r[12]["n"] == 4
    images = np.concatenate(
        [np.load(tiny_dataset / "val" / f"shard-0000{i}.npz")["images"] for i in (0, 1)]
    )
    direct = np.array([psnr(e[0], e[12]) for e in images])
    assert r[12]["psnr_mean"] == pytest.approx(direct.mean())
    assert r[12]["psnr_std"] == pytest.approx(direct.std())
    assert r[12]["psnr_median"] == pytest.approx(np.median(direct))
    assert 0.0 <= r[1]["identical_share"] <= 1.0


def test_copy_last_frame_rejects_impossible_horizons(tiny_dataset):
    with pytest.raises(ValueError):
        copy_last_frame(tiny_dataset, "val", horizons=(13,))
    with pytest.raises(ValueError):
        copy_last_frame(tiny_dataset, "val", horizons=(0,))
    with pytest.raises(ValueError, match="twice"):
        copy_last_frame(tiny_dataset, "val", horizons=(1, 2, 1))
    with pytest.raises(FileNotFoundError):
        copy_last_frame(tiny_dataset / "nowhere", "val")


def test_copy_last_frame_refuses_files_that_differ_from_the_manifest(tiny_dataset):
    p = tiny_dataset / "val" / "shard-00000.npz"
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(build.DatasetError):
        copy_last_frame(tiny_dataset, "val", horizons=(1,))


def test_pairs_of_equal_frames_are_reported_apart(tiny_dataset):
    def stand_still(arrays):
        arrays["images"][0, :] = arrays["images"][0, 0]  # the first episode never moves

    plain = copy_last_frame(tiny_dataset, "val", horizons=(1, 5))
    for values in plain.values():
        assert values["identical_share"] == 0.0 and values["n_changed"] == values["n"]
        assert values["psnr_mean_changed"] == pytest.approx(values["psnr_mean"])
    rewrite_shard(tiny_dataset, "val", "shard-00000.npz", stand_still)
    still = copy_last_frame(tiny_dataset, "val", horizons=(1, 5))
    for h, values in still.items():
        assert values["n"] == plain[h]["n"]
        assert values["n_changed"] == plain[h]["n"] * 3 // 4
        assert values["identical_share"] == pytest.approx(0.25)
        assert values["psnr_mean"] > values["psnr_mean_changed"] + 10.0
        assert values["psnr_mean_changed"] < 100.0


def test_result_is_also_given_per_driver_kind(tiny_dataset):
    kinds = np.concatenate(
        [np.load(tiny_dataset / "val" / f"shard-0000{i}.npz")["driver_kind"] for i in (0, 1)]
    ).tolist()
    r = copy_last_frame(tiny_dataset, "val", horizons=(2,))[2]
    assert set(r["by_driver"]) == set(kinds)
    assert sum(part["n"] for part in r["by_driver"].values()) == r["n"]
    for kind, part in r["by_driver"].items():
        assert part["n"] == kinds.count(kind) * 11
        assert set(part) == {"psnr_mean", "psnr_mean_changed", "identical_share", "n", "n_changed"}
    weighted = sum(part["psnr_mean"] * part["n"] for part in r["by_driver"].values()) / r["n"]
    assert weighted == pytest.approx(r["psnr_mean"])


def test_result_is_also_given_for_the_novel_range(tiny_dataset):
    def tighten(arrays):
        arrays["curvature"][0, 6:] = 1.0 / 20.0  # frames 6 to 12 of the first episode
        arrays["curvature"][1, 3] = -1.0 / 20.0
        arrays["valid"][1, 3] = False  # the position is unknown there, so it does not count

    plain = copy_last_frame(tiny_dataset, "val", horizons=(1,))[1]["by_range"]
    assert plain["novel"] == {
        "psnr_mean": None, "psnr_mean_changed": None, "identical_share": None,
        "n": 0, "n_changed": 0,
    }
    assert plain["known"]["n"] == 48
    rewrite_shard(tiny_dataset, "test_novel", "shard-00000.npz", tighten)
    r = copy_last_frame(tiny_dataset, "test_novel", horizons=(1, 5))
    images = np.load(tiny_dataset / "test_novel" / "shard-00000.npz")["images"]
    for h in (1, 5):
        # A pair belongs to the range of the frame that is predicted.
        novel, known = r[h]["by_range"]["novel"], r[h]["by_range"]["known"]
        assert novel["n"] == 7 and known["n"] == r[h]["n"] - 7
        direct = psnr_per_image(images[0, 6 - h : 13 - h], images[0, 6:13])
        assert novel["psnr_mean"] == pytest.approx(direct.mean())
        total = novel["psnr_mean"] * novel["n"] + known["psnr_mean"] * known["n"]
        assert total / r[h]["n"] == pytest.approx(r[h]["psnr_mean"])


@pytest.fixture
def summary(tiny_dataset, tmp_path):
    """The summary of a guard run that passed on the tiny dataset."""
    path = tmp_path / "cards" / "summary.json"
    assert guard.main(["--data", str(tiny_dataset), "--summary", str(path)]) == 0
    return path


def test_command_line_needs_a_guard_summary_that_covers_the_data(
    tiny_dataset, summary, tmp_path, capsys
):
    out = tmp_path / "results"
    args = ["--data", str(tiny_dataset), "--split", "val", "--out", str(out), "--horizons", "1"]
    with pytest.raises(SystemExit):
        baselines.main(args)  # no summary named
    failed = json.loads(summary.read_text())
    failed["ok"] = False
    bad = tmp_path / "failed.json"
    bad.write_text(json.dumps(failed))
    assert baselines.main([*args, "--summary", str(bad)]) == 1
    assert "did not pass" in capsys.readouterr().err
    # The manifest changes after the guard ran: the summary describes other data.
    manifest = tiny_dataset / "val" / "manifest.json"
    content = json.loads(manifest.read_text())
    content["numpy"] = "0.0"
    manifest.write_text(json.dumps(content))
    assert baselines.main([*args, "--summary", str(summary)]) == 1
    assert "not the data" in capsys.readouterr().err
    assert not out.exists()


def test_command_line_writes_a_run_record(tiny_dataset, summary, tmp_path, capsys):
    out = tmp_path / "results"
    args = ["--data", str(tiny_dataset), "--split", "val", "--out", str(out)]
    args += ["--summary", str(summary), "--horizons", "1", "5"]
    assert baselines.main(args) == 0
    (path,) = out.glob("baseline-copy-last-frame-*.json")
    record = read_run_record(path)
    manifest = tiny_dataset / "val" / "manifest.json"
    assert record["kind"] == "baseline-copy-last-frame"
    assert record["data_manifest_sha256"] == build.file_sha256(manifest)
    assert record["config"]["split"] == "val" and record["config"]["horizons"] == [1, 5]
    assert record["config"]["guard_summary_sha256"] == build.file_sha256(summary)
    assert record["config"]["sim_version_hash"] == json.loads(manifest.read_text())[
        "sim_version_hash"
    ]
    assert set(record["metrics"]) == {"1", "5"} and record["metrics"]["1"]["n"] == 48
    assert str(path) in capsys.readouterr().out


def _all_images(data, split):
    files = sorted((data / split).glob("shard-*.npz"))
    return np.concatenate([np.load(p)["images"] for p in files])


def test_train_mean_frame_is_the_rounded_mean_of_every_training_frame(tiny_dataset):
    frames = _all_images(tiny_dataset, "train").reshape(-1, 64, 96, 3).astype(np.int64)
    frame = train_mean_frame(tiny_dataset)
    assert frame.dtype == np.uint8 and frame.shape == (64, 96, 3)
    count = len(frames)
    assert count == 4 * 13
    assert (frame == (2 * frames.sum(axis=0) + count) // (2 * count)).all()  # halves go up


def test_mean_frame_is_scored_on_the_pairs_of_copy_last_frame(tiny_dataset):
    def stand_still(arrays):
        arrays["images"][0, :] = arrays["images"][0, 0]  # the first episode never moves

    rewrite_shard(tiny_dataset, "val", "shard-00000.npz", stand_still)
    copy = copy_last_frame(tiny_dataset, "val", horizons=(1, 5))
    mean = mean_frame(tiny_dataset, "val", horizons=(1, 5))
    images = _all_images(tiny_dataset, "val")
    frame = train_mean_frame(tiny_dataset)
    for h in (1, 5):
        assert set(mean[h]) == set(copy[h])
        for key in ("n", "n_changed", "identical_share"):
            assert mean[h][key] == copy[h][key]
        for group in ("by_driver", "by_range"):
            assert {k: v["n_changed"] for k, v in mean[h][group].items()} == {
                k: v["n_changed"] for k, v in copy[h][group].items()
            }
        # The prediction for every pair is the mean frame, whatever the frame before.
        target = images[:, h:]
        direct = psnr_per_image(np.broadcast_to(frame, target.shape), target)
        assert mean[h]["psnr_mean"] == pytest.approx(direct.mean())
        assert mean[h]["psnr_mean_changed"] == pytest.approx(direct[1:].mean())
        assert mean[h]["n_changed"] == mean[h]["n"] * 3 // 4


def test_command_line_runs_the_mean_frame_baseline(tiny_dataset, summary, tmp_path, capsys):
    out = tmp_path / "results"
    args = ["--data", str(tiny_dataset), "--split", "val", "--out", str(out)]
    args += ["--summary", str(summary), "--horizons", "1", "5", "--baseline", "mean-frame"]
    assert baselines.main(args) == 0
    assert not list(out.glob("baseline-copy-last-frame-*.json"))
    (path,) = out.glob("baseline-mean-frame-*.json")
    record = read_run_record(path)
    assert record["kind"] == "baseline-mean-frame"
    assert record["data_manifest_sha256"] == build.file_sha256(
        tiny_dataset / "val" / "manifest.json"
    )
    config = record["config"]
    assert config["split"] == "val" and config["horizons"] == [1, 5]
    assert config["train_manifest_sha256"] == build.file_sha256(
        tiny_dataset / "train" / "manifest.json"
    )
    frame = train_mean_frame(tiny_dataset)
    assert config["mean_frame_sha256"] == hashlib.sha256(frame.tobytes()).hexdigest()
    want = mean_frame(tiny_dataset, "val", horizons=(1, 5))
    assert record["metrics"]["5"]["psnr_mean_changed"] == pytest.approx(
        want[5]["psnr_mean_changed"]
    )
    assert "mean frame" in capsys.readouterr().out


def test_mean_frame_needs_a_guard_summary_that_covers_the_training_data(
    tiny_dataset, summary, tmp_path, capsys
):
    out = tmp_path / "results"
    args = ["--data", str(tiny_dataset), "--split", "val", "--out", str(out)]
    args += ["--summary", str(summary), "--horizons", "1"]
    manifest = tiny_dataset / "train" / "manifest.json"
    content = json.loads(manifest.read_text())
    content["numpy"] = "0.0"
    manifest.write_text(json.dumps(content))
    assert baselines.main([*args, "--baseline", "mean-frame"]) == 1
    assert "not the data" in capsys.readouterr().err
    assert not out.exists()
    assert baselines.main(args) == 0  # copy-last-frame does not read the training data


def test_command_line_refuses_an_unknown_baseline(tiny_dataset, summary, tmp_path):
    args = ["--data", str(tiny_dataset), "--split", "val", "--out", str(tmp_path / "r")]
    with pytest.raises(SystemExit):
        baselines.main([*args, "--summary", str(summary), "--baseline", "zero"])
