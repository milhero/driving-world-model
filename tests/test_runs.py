import json
import time

import pytest

from dwm import runs
from dwm.runs import read_run_record, write_run_record


def test_record_roundtrip(tmp_path):
    p = write_run_record(tmp_path, "unit-test", {"a": 1}, 7, {"m": 0.5}, None, time.time())
    r = read_run_record(p)
    assert r["schema_version"] == 1 and r["kind"] == "unit-test"
    assert r["config"] == {"a": 1} and r["seed"] == 7 and r["metrics"] == {"m": 0.5}
    assert len(r["git_commit"]) == 40 and isinstance(r["git_dirty"], bool)
    assert p.name.startswith("unit-test-") and p.suffix == ".json"


def test_record_carries_all_fields(tmp_path):
    p = write_run_record(tmp_path, "unit-test", {}, None, {}, "ab" * 32, time.time() - 2.0)
    r = read_run_record(p)
    assert set(r) == {
        "schema_version", "kind", "created_utc", "duration_s", "git_commit", "git_dirty",
        "platform", "python", "numpy", "config", "seed", "metrics", "data_manifest_sha256",
    }
    assert r["duration_s"] >= 2.0 and r["data_manifest_sha256"] == "ab" * 32


def test_a_record_may_name_its_environment(tmp_path):
    env = {"torch": "2.13.0", "device_name": "cpu"}
    p = write_run_record(tmp_path, "unit-test", {}, None, {}, None, time.time(), environment=env)
    assert read_run_record(p)["environment"] == env


def test_second_record_in_the_same_second_does_not_overwrite(tmp_path):
    t = time.time()
    a = write_run_record(tmp_path, "unit-test", {"n": 1}, 0, {}, None, t)
    b = write_run_record(tmp_path, "unit-test", {"n": 2}, 0, {}, None, t)
    assert a != b and read_run_record(a)["config"] == {"n": 1}


def test_unknown_schema_is_rejected(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema_version": 99}))
    with pytest.raises(ValueError):
        read_run_record(p)


def test_values_that_are_not_finite_are_written_as_text(tmp_path):
    metrics = {"loss": float("nan"), "best": [1.0, float("inf")], "worst": -float("inf")}
    p = write_run_record(tmp_path, "unit-test", {"lr": float("inf")}, 0, metrics, None, time.time())
    text = p.read_text(encoding="utf-8")
    r = json.loads(text, parse_constant=lambda name: pytest.fail(f"not strict JSON: {name}"))
    assert r["metrics"] == {"loss": "nan", "best": [1.0, "inf"], "worst": "-inf"}
    assert r["config"] == {"lr": "inf"}


@pytest.mark.parametrize(
    ("status", "dirty"),
    [
        ("", False),
        ("?? results/|?? data_cards/v1.summary.json", False),
        ("A  results/baselines/a.json| M data_cards/v1.summary.json", False),
        ("?? results/| M src/dwm/runs.py", True),
        ("M src/dwm/runs.py", True),
        ("?? notes.txt", True),
        ("?? results.py", True),
        ('?? "results of today.txt"', True),
    ],
)
def test_result_files_do_not_make_a_checkout_dirty(tmp_path, monkeypatch, status, dirty):
    def git(*args):
        return status.replace("|", chr(10)) if args[0] == "status" else "c" * 40

    monkeypatch.setattr(runs, "_git", git)
    path = write_run_record(tmp_path, "smoke", {}, None, {}, None, time.time())
    assert read_run_record(path)["git_dirty"] is dirty


def test_kind_must_be_a_plain_name(tmp_path):
    for bad in ("../escape", "a/b", "", "Has Space", "x.json"):
        with pytest.raises(ValueError):
            write_run_record(tmp_path / "out", bad, {}, None, {}, None, time.time())
    assert not (tmp_path / "escape").exists() and not list(tmp_path.rglob("*.json"))


def test_code_outside_of_a_checkout_records_no_commit(tmp_path, monkeypatch):
    # An installed copy of the package may lie inside some other repository. The commit
    # of that repository says nothing about the code that ran.
    from dwm import runs

    copy = tmp_path / "site-packages" / "dwm" / "runs.py"
    copy.parent.mkdir(parents=True)
    copy.write_text("")
    monkeypatch.setattr(runs, "_SOURCE_FILE", copy)
    p = write_run_record(tmp_path / "out", "unit-test", {}, None, {}, None, time.time())
    r = read_run_record(p)
    assert r["git_commit"] is None and r["git_dirty"] is None and "nogit" in p.name


def test_a_path_below_the_home_folder_is_shown_without_it(tmp_path):
    from dwm.runs import shown_path

    home = tmp_path / "home" / "someone"
    assert shown_path(home / "data" / "runs" / "a", home=home) == "~/data/runs/a"
    assert shown_path(home, home=home) == "~"
    assert shown_path(tmp_path / "elsewhere", home=home) == str(tmp_path / "elsewhere")
