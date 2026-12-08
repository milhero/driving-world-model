import json
import time

import pytest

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
