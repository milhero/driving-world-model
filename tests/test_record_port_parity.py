import json
import re
from pathlib import Path

from dwm.data import guard
from dwm.runs import read_run_record
from tools import export_golden as golden
from tools import record_port_parity

MEASURED = {
    "runtime": {"node": "24.0.0", "v8": "13.6", "platform": "linux", "arch": "x64"},
    "rollouts": {
        "known": {
            "steps": 300,
            "largest_state_difference": 2.5e-13,
            "images": 13,
            "images_differing": 0,
            "pixels_differing_max": 0,
            "pixels_above_step_max": 0,
        }
    },
    "probes": {"known": {"points": 640, "positions": 324, "largest_difference": 4e-16}},
}


def test_record_holds_what_the_tests_of_the_port_measured(tmp_path, capsys):
    def tests_pass(measured_path):
        measured_path.write_text(json.dumps(MEASURED))
        return 0

    assert record_port_parity.main(["--out", str(tmp_path)], run_tests=tests_pass) == 0
    (path,) = tmp_path.glob("port-parity-*.json")
    record = read_run_record(path)
    assert record["kind"] == "port-parity"
    assert record["metrics"] == {"rollouts": MEASURED["rollouts"], "probes": MEASURED["probes"]}
    assert record["config"]["runtime"] == MEASURED["runtime"]
    assert record["config"]["golden_sha256"] == record_port_parity.golden_sha256()
    assert record["config"]["tolerances"]["state"] == golden.STATE_TOLERANCE
    assert record["config"]["tolerances"]["images_touched"] == golden.IMAGES_TOUCHED
    assert str(path) in capsys.readouterr().out


def test_no_record_when_the_tests_of_the_port_fail(tmp_path, capsys):
    def tests_fail(measured_path):
        measured_path.write_text(json.dumps(MEASURED))
        return 1

    assert record_port_parity.main(["--out", str(tmp_path)], run_tests=tests_fail) == 1
    assert not list(tmp_path.glob("*.json"))
    assert "failed" in capsys.readouterr().err


def test_no_record_when_nothing_was_measured(tmp_path, capsys):
    assert record_port_parity.main(["--out", str(tmp_path)], run_tests=lambda path: 0) == 1
    assert not list(tmp_path.glob("*.json"))
    assert "nothing" in capsys.readouterr().err


def test_golden_checksum_follows_the_golden_files(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("[]")
    before = record_port_parity.golden_sha256(tmp_path)
    assert before == record_port_parity.golden_sha256(tmp_path)
    (tmp_path / "b.json").write_text("[1]")
    assert record_port_parity.golden_sha256(tmp_path) != before


def test_port_and_guard_use_the_tolerances_of_the_reference():
    # The tests of the port and the guard hold their own copies of the limits.
    text = Path("web/sim/test/parity.test.ts").read_text(encoding="utf-8")
    port = {
        name: float(value)
        for name, value in re.findall(r"^const ([A-Z_]+) = ([0-9.e-]+);", text, re.MULTILINE)
    }
    for name in (
        "STATE_TOLERANCE", "PIXEL_STEP", "PIXELS_ALLOWED", "PIXELS_TOUCHED_SHARE",
        "IMAGES_TOUCHED", "SEAM_PROBES",
    ):
        assert port[name] == getattr(golden, name), name
    assert guard.PIXEL_STEP == golden.PIXEL_STEP
    assert guard.PIXELS_ALLOWED == golden.PIXELS_ALLOWED
    assert guard.PIXELS_TOUCHED_SHARE == golden.PIXELS_TOUCHED_SHARE
