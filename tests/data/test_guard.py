import json
import shutil

import numpy as np
import pytest

from dwm.data import build, guard, splits
from dwm.data.guard import run_guard


@pytest.fixture
def data(tiny_dataset):
    return tiny_dataset


def rewrite(data, split, shard, change):
    """Changes the arrays of one shard and keeps the manifest consistent with the new file."""
    path = data / split / shard
    with np.load(path) as z:
        arrays = {name: z[name] for name in z.files}
    change(arrays)
    build._write_npz(path, arrays)
    manifest_path = data / split / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["shards"]:
        if entry["name"] == shard:
            entry["sha256"] = build.file_sha256(path)
    manifest_path.write_text(json.dumps(manifest))


def edit_manifest(data, split, change):
    path = data / split / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def test_clean_dataset_passes(data):
    r = run_guard(data)
    assert r.ok and r.findings == [] and set(r.summary) == set(splits.SPLITS)
    assert r.notes == []


def test_summary_describes_each_part(data):
    s = run_guard(data).summary
    for name, part in s.items():
        assert part["episodes"] == 4 and part["frames"] == 4 * 13 and part["tracks"] == 2
        assert sum(part["driver_share"].values()) == pytest.approx(1.0)
        assert set(part["driver_share"]) == set(splits.DRIVER_MIX)
        assert 0.0 <= part["off_road_share"] <= 1.0 and 0.0 <= part["takeover_share"] <= 1.0
        assert 0.0 <= part["invalid_share"] <= 1.0
        lo, hi = splits.SPLITS[name].rmin_range
        assert lo <= part["r_min_smallest"] <= part["r_min_largest"] <= hi
        manifest = data / name / "manifest.json"
        assert part["manifest_sha256"] == build.file_sha256(manifest)
        assert part["sim_version_hash"] == build.sim_version_hash()
    json.dumps(s)  # plain data


def test_flipped_byte_is_found(data):
    p = data / "train" / "shard-00000.npz"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 1
    p.write_bytes(bytes(b))
    r = run_guard(data)
    assert not r.ok and any("G4" in f for f in r.findings)


def test_missing_shard_is_found(data):  # review focus 4
    (data / "val" / "shard-00001.npz").unlink()
    assert any("G4" in f for f in run_guard(data).findings)


def test_missing_part_and_unfinished_build_are_found(data):
    shutil.rmtree(data / "val")
    d = data / "test_known"
    (d / "manifest.json").rename(d / "manifest.partial.json")
    r = run_guard(data)
    assert not r.ok
    assert any("G4" in f and "val" in f for f in r.findings)
    assert any("G4" in f and "test_known" in f and "not finished" in f for f in r.findings)
    assert set(r.summary) == set(splits.SPLITS) - {"val", "test_known"}


def test_file_that_no_manifest_names_is_found(data):
    shutil.copy(data / "val" / "shard-00000.npz", data / "val" / "shard-00007.npz")
    assert any("G4" in f and "shard-00007" in f for f in run_guard(data).findings)


def test_novel_track_in_training_is_found(data, monkeypatch):
    shutil.rmtree(data / "train")
    novel = splits.SPLITS["test_novel"]
    monkeypatch.setitem(
        splits.SPLITS,
        "train",
        splits.SPLITS["train"]._replace(seed_base=novel.seed_base, rmin_range=novel.rmin_range),
    )
    build.build_split("train", data)
    r = run_guard(data)
    assert not r.ok and any("G1" in f for f in r.findings) and any("G3" in f for f in r.findings)


def test_track_seed_outside_the_plan_is_found(data):
    def change(arrays):
        arrays["track_seed"][1] += 5

    rewrite(data, "val", "shard-00000.npz", change)
    r = run_guard(data)
    assert not r.ok and any("G2" in f and "val" in f for f in r.findings)


def test_track_outside_the_radius_range_is_found(data, monkeypatch):
    # The same seeds, but the part now claims a range the tracks were not built for.
    monkeypatch.setitem(
        splits.SPLITS, "val", splits.SPLITS["val"]._replace(rmin_range=(40.0, 41.0))
    )
    findings = run_guard(data).findings
    assert any("G2" in f and "val" in f for f in findings)


def test_partial_dataset_is_a_finding_unless_allowed(data):
    shutil.rmtree(data / "val")
    build.build_split("val", data, episodes=2)
    r = run_guard(data)
    assert not r.ok and [f for f in r.findings if "G5" in f and "partial dataset" in f]
    r = run_guard(data, allow_partial=True)
    assert r.ok and r.findings == [] and any("partial dataset" in n for n in r.notes)
    assert r.summary["val"]["episodes"] == 2


def test_bad_values_are_found(data):
    def nan(arrays):
        arrays["states"][0, 3, 1] = np.nan

    def too_large(arrays):
        arrays["actions"][1, 2, 0] = 1.5

    rewrite(data, "train", "shard-00000.npz", nan)
    rewrite(data, "val", "shard-00001.npz", too_large)
    findings = run_guard(data).findings
    assert any("G6" in f and "train" in f and "NaN" in f for f in findings)
    assert any("G6" in f and "val" in f and "[-1, 1]" in f for f in findings)


def test_wrong_shape_or_type_is_found(data):
    def as_double(arrays):
        arrays["states"] = arrays["states"].astype(np.float64)

    def shorter(arrays):
        arrays["takeover"] = arrays["takeover"][:, :-1]

    def no_images(arrays):
        del arrays["images"]

    rewrite(data, "train", "shard-00000.npz", as_double)
    rewrite(data, "val", "shard-00000.npz", shorter)
    rewrite(data, "test_known", "shard-00001.npz", no_images)
    findings = run_guard(data).findings
    assert any("G7" in f and "train" in f and "states" in f for f in findings)
    assert any("G7" in f and "val" in f and "takeover" in f for f in findings)
    assert any("G7" in f and "test_known" in f and "images" in f for f in findings)


def test_parts_from_different_code_are_found(data):
    def other(manifest):
        manifest["sim_version_hash"] = "f" * 64

    edit_manifest(data, "test_novel", other)
    assert any("G8" in f for f in run_guard(data).findings)


def test_data_from_other_code_than_the_checker_is_noted(data, monkeypatch):
    monkeypatch.setattr(build, "sim_version_hash", lambda: "e" * 64)
    r = run_guard(data)
    assert r.ok and any("other code" in n for n in r.notes)


def test_command_line_reports_and_writes_the_summary(data, tmp_path, capsys):
    out = tmp_path / "cards" / "summary.json"
    assert guard.main(["--data", str(data), "--summary", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["ok"] is True and set(written["splits"]) == set(splits.SPLITS)
    (data / "val" / "shard-00001.npz").unlink()
    assert guard.main(["--data", str(data)]) == 1
    assert "G4" in capsys.readouterr().out
