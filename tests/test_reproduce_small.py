import json

import pytest

from dwm.data import build, splits
from tools import reproduce_small


@pytest.fixture(autouse=True)
def few_reader_steps(monkeypatch):
    """The state reader of the small run trains for a few steps only in the tests."""
    monkeypatch.setattr(reproduce_small, "READER_STEPS", 3)


def test_small_run_goes_through(shrunk_constants, tmp_path, capsys):
    assert reproduce_small.main(["--episodes", "2", "--out", str(tmp_path / "data")]) == 0
    out = capsys.readouterr().out
    assert "guard passed" in out and "val h=1: PSNR" in out and "val h=10: PSNR" in out
    assert "changed pairs" in out
    assert "state reader: speed MAE" in out
    assert (tmp_path / "data" / "test_novel" / "manifest.json").exists()


def test_small_run_goes_through_on_uncommitted_code(shrunk_constants, monkeypatch, capsys):
    monkeypatch.setattr(build, "source_state", lambda: {"commit": "c" * 40, "dirty": True})
    assert reproduce_small.main(["--episodes", "2"]) == 0
    out = capsys.readouterr().out
    assert "note: G10" in out and "clean commit" in out and "guard passed" in out


def test_small_run_fails_when_the_guard_finds_something(shrunk_constants, monkeypatch, capsys):
    real = reproduce_small.run_guard

    def spoiled(data_dir, **allowed):
        (data_dir / "val" / "shard-00000.npz").unlink()
        return real(data_dir, **allowed)

    monkeypatch.setattr(reproduce_small, "run_guard", spoiled)
    assert reproduce_small.main(["--episodes", "2"]) == 1
    assert "G4" in capsys.readouterr().out


@pytest.fixture
def expected(shrunk_constants, tmp_path, capsys):
    """Expected values written by a small run of two episodes, and the arguments to compare."""
    path = tmp_path / "expected.json"
    args = ["--episodes", "2", "--expected", str(path)]
    assert reproduce_small.main([*args, "--write-expected"]) == 0
    assert "written" in capsys.readouterr().out
    return path, args


def test_small_run_agrees_with_the_values_it_wrote(expected, capsys):
    path, args = expected
    stored = json.loads(path.read_text())
    assert stored["episodes"] == 2 and stored["episode_steps"] == 12
    assert stored["sim_version_hash"] == build.sim_version_hash()
    assert set(stored["splits"]) == set(splits.SPLITS)
    assert set(stored["val"]) == {"1", "2", "5", "10"}
    assert set(stored["val"]["5"]) == {"copy_last_frame", "mean_frame", "n_changed"}
    assert set(stored["state_reader"]) == set(reproduce_small.READER_VALUES) | set(
        reproduce_small.KEPT_VALUES
    ) | {"still_passed", "shuffled_passed"}
    assert reproduce_small.main(args) == 0
    assert "agrees with the expected values" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        lambda stored: stored["val"]["5"].update(
            copy_last_frame=stored["val"]["5"]["copy_last_frame"] + 0.05
        ),
        lambda stored: stored["val"]["1"].update(
            mean_frame=stored["val"]["1"]["mean_frame"] - 0.05
        ),
        lambda stored: stored["val"]["2"].update(n_changed=stored["val"]["2"]["n_changed"] + 1),
        lambda stored: stored["splits"]["train"].update(
            speed_mean=stored["splits"]["train"]["speed_mean"] + 0.1
        ),
        lambda stored: stored["splits"]["test_novel"].update(frames=1),
        lambda stored: stored["state_reader"].update(
            speed_mae=stored["state_reader"]["speed_mae"] * 1.5
        ),
        lambda stored: stored["state_reader"].update(
            still_passed=not stored["state_reader"]["still_passed"]
        ),
    ],
)
def test_small_run_fails_on_a_value_that_differs(expected, capsys, change):
    path, args = expected
    stored = json.loads(path.read_text())
    change(stored)
    path.write_text(json.dumps(stored))
    assert reproduce_small.main(args) == 1
    assert "differs from the expected value" in capsys.readouterr().out


def test_small_run_accepts_differences_of_the_last_digit(expected, capsys):
    path, args = expected
    stored = json.loads(path.read_text())
    stored["val"]["5"]["copy_last_frame"] += 0.5 * reproduce_small.TOLERANCE_DB
    stored["splits"]["train"]["speed_mean"] += 0.5 * reproduce_small.TOLERANCE_SPEED
    stored["state_reader"]["d_mae"] *= 1 + 0.5 * reproduce_small.TOLERANCE_READER
    stored["state_reader"]["off_road_brier"] += 0.5 * reproduce_small.TOLERANCE_BRIER
    path.write_text(json.dumps(stored))
    assert reproduce_small.main(args) == 0


def reader_values(**changed):
    values = dict.fromkeys(reproduce_small.READER_VALUES, 1.0)
    values.update(dict.fromkeys(reproduce_small.KEPT_VALUES, 0.5))
    values.update(still_passed=True, shuffled_passed=False, **changed)
    return {"splits": {}, "val": {}, "state_reader": values}


def test_a_small_brier_score_is_compared_with_an_absolute_tolerance():
    near = 0.5 * reproduce_small.TOLERANCE_BRIER
    got = reader_values(off_road_brier=0.001)
    assert reproduce_small._differences(got, reader_values(off_road_brier=0.001 + near)) == []
    far = reader_values(off_road_brier=0.001 + 2 * reproduce_small.TOLERANCE_BRIER)
    assert reproduce_small._differences(got, far)


def test_small_run_fails_when_the_state_reader_is_missing_from_the_expected_values(
    expected, capsys
):
    path, args = expected
    stored = json.loads(path.read_text())
    del stored["state_reader"]
    path.write_text(json.dumps(stored))
    assert reproduce_small.main(args) == 1
    assert "state reader" in capsys.readouterr().out


def test_small_run_can_be_repeated_into_the_same_folder(shrunk_constants, tmp_path):
    args = ["--episodes", "2", "--out", str(tmp_path / "data")]
    assert reproduce_small.main(args) == 0
    assert reproduce_small.main(args) == 0


def test_small_run_fails_when_the_expected_values_belong_to_other_code(expected, capsys):
    path, args = expected
    stored = json.loads(path.read_text())
    stored["sim_version_hash"] = "0" * 64
    path.write_text(json.dumps(stored))
    assert reproduce_small.main(args) == 1
    assert "other code" in capsys.readouterr().out


def test_small_run_says_when_it_compares_nothing(expected, capsys):
    path, _ = expected
    assert reproduce_small.main(["--episodes", "3", "--expected", str(path)]) == 0
    assert "nothing is compared" in capsys.readouterr().out


def test_stored_expected_values_belong_to_this_code_and_the_default_run():
    stored = json.loads(reproduce_small.EXPECTED.read_text())
    assert stored["sim_version_hash"] == build.sim_version_hash()
    assert stored["episodes"] == reproduce_small.DEFAULT_EPISODES
    assert stored["episode_steps"] == splits.EPISODE_STEPS
    assert "state_reader" in stored and "torch" in stored
