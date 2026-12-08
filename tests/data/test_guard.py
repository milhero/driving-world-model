import hashlib
import json
import platform
import shutil
from datetime import datetime

import numpy as np
import pytest

from dwm.data import build, guard, splits
from dwm.data.guard import run_guard
from tests.conftest import rewrite_shard


@pytest.fixture
def data(tiny_dataset):
    return tiny_dataset


rewrite = rewrite_shard


def arrays_of(data, split, shard):
    with np.load(data / split / shard) as z:
        return {name: z[name] for name in z.files}


def findings_after(data, split, shard, change):
    rewrite(data, split, shard, change)
    return run_guard(data).findings


def edit_manifest(data, split, change):
    path = data / split / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def test_clean_dataset_passes(data):
    r = run_guard(data)
    assert r.ok and r.findings == [] and set(r.summary) == set(splits.SPLITS)
    # Twelve steps are too short to reach a tight bend, and the guard says so.
    assert r.notes == ["test_novel: no frame lies on a stretch of the novel range"]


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
        assert part["track_length_shortest"] <= part["track_length_mean"]
        assert part["track_length_mean"] <= part["track_length_longest"]
        assert 0.0 <= part["novel_range_frame_share"] <= 1.0
        assert 0 <= part["episodes_in_novel_range"] <= part["episodes"]
        if name != "test_novel":
            assert part["novel_range_frame_share"] == 0.0 and part["episodes_in_novel_range"] == 0
        assert part["built"]["commits"] == ["c" * 40] and part["built"]["clean"] is True
        manifest = data / name / "manifest.json"
        assert part["manifest_sha256"] == build.file_sha256(manifest)
        base = splits.SPLITS[name].seed_base
        assert base <= part["track_seed_smallest"] < part["track_seed_largest"] < base + 2
        assert part["shards"] == 2
        assert part["sim_version_hash"] == build.sim_version_hash()
    json.dumps(s)  # plain data


def test_flipped_byte_is_found(data):
    p = data / "train" / "shard-00000.npz"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 1
    p.write_bytes(bytes(b))
    r = run_guard(data)
    assert not r.ok and any("G4" in f for f in r.findings)


def test_missing_shard_is_found(data):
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


def test_part_built_for_another_radius_range_is_found(data, monkeypatch):
    # The same seeds, but the plan now asks for a range the tracks were not built for.
    monkeypatch.setitem(
        splits.SPLITS, "val", splits.SPLITS["val"]._replace(rmin_range=(40.0, 41.0))
    )
    findings = run_guard(data).findings
    assert any("G8" in f and "val" in f and "split" in f for f in findings)
    assert any("G9" in f and "val" in f for f in findings)


def test_manifest_that_claims_other_constants_is_found(data):
    def known_range(manifest):
        manifest["config"]["split"]["rmin_range"] = [30.0, 60.0]

    def shorter(manifest):
        manifest["episode_steps"] = 7

    edit_manifest(data, "test_novel", known_range)
    edit_manifest(data, "val", shorter)
    findings = run_guard(data).findings
    assert any("G8" in f and "test_novel" in f and "split" in f for f in findings)
    assert any("G8" in f and "val" in f and "7 steps" in f for f in findings)


def test_content_of_another_part_under_the_right_labels_is_found(data):
    train = arrays_of(data, "train", "shard-00000.npz")

    def take_train(arrays):
        for field in ("images", "actions", "states", "takeover", "valid", "curvature"):
            arrays[field] = train[field]

    findings = findings_after(data, "val", "shard-00000.npz", take_train)
    assert any("G9" in f and "val/shard-00000" in f for f in findings)
    assert not any("G1" in f or "G2" in f for f in findings)  # the labels are untouched


def test_images_of_another_part_are_found(data):
    train = arrays_of(data, "train", "shard-00001.npz")

    def take_images(arrays):
        arrays["images"] = train["images"]

    findings = findings_after(data, "test_novel", "shard-00001.npz", take_images)
    assert any("G9" in f and "test_novel" in f and "image" in f for f in findings)


def test_blank_images_are_found(data):
    def blank(arrays):
        arrays["images"][:] = 0

    findings = findings_after(data, "val", "shard-00001.npz", blank)
    assert any("G9" in f and "first image" in f for f in findings)


def test_changed_last_image_is_found(data):
    def repaint(arrays):
        arrays["images"][1, -1, 40:, :, :] = 255

    findings = findings_after(data, "val", "shard-00001.npz", repaint)
    assert any("G9" in f and "last image" in f for f in findings)


def test_relabelled_driver_kind_is_found(data):
    def relabel(arrays):
        kinds = arrays["driver_kind"]
        kinds[0] = "random" if kinds[0] != "random" else "pursuit"

    findings = findings_after(data, "val", "shard-00000.npz", relabel)
    assert any("G2" in f and "driver kinds" in f for f in findings)


def test_states_that_were_never_driven_are_found(data):
    def far_and_fast(arrays):
        arrays["states"][..., 1] = 500.0
        arrays["states"][..., 3] = 900.0

    def all_lost(arrays):
        arrays["valid"][:] = False

    findings = findings_after(data, "train", "shard-00000.npz", far_and_fast)
    assert any("G9" in f and "train" in f and "states" in f for f in findings)
    findings = findings_after(data, "val", "shard-00000.npz", all_lost)
    assert any("G9" in f and "val" in f and "valid" in f for f in findings)


def test_changed_command_is_found(data):
    def nudge(arrays):
        arrays["actions"][1, 5, 0] *= 0.5
        arrays["actions"][1, 5, 0] += 0.01

    findings = findings_after(data, "test_known", "shard-00000.npz", nudge)
    assert any("G9" in f and "actions" in f for f in findings)


def test_frame_of_the_novel_range_in_a_known_part_is_found(data):
    def tighten(arrays):
        arrays["curvature"][0, 3] = 1.0 / 20.0

    findings = findings_after(data, "train", "shard-00001.npz", tighten)
    assert any("G3" in f and "train" in f and "1 frame" in f for f in findings)


def test_manifest_of_another_part_is_found(data):
    shutil.rmtree(data / "test_known")
    shutil.copytree(data / "val", data / "test_known")
    findings = run_guard(data).findings
    assert any("G4" in f and "test_known" in f and "'val'" in f for f in findings)


def test_shard_listed_twice_or_out_of_order_is_found(data):
    def twice(manifest):
        manifest["shards"][1] = dict(manifest["shards"][0])

    def gap(manifest):
        manifest["shards"][1]["name"] = "shard-00003.npz"

    edit_manifest(data, "val", twice)
    (data / "val" / "shard-00001.npz").unlink()
    edit_manifest(data, "train", gap)
    (data / "train" / "shard-00001.npz").rename(data / "train" / "shard-00003.npz")
    findings = run_guard(data).findings
    assert any("G4" in f and "val" in f and "expected" in f for f in findings)
    assert any("G4" in f and "train" in f and "expected" in f for f in findings)


def test_wrong_content_checksum_and_leftover_files_are_found(data):
    def other(manifest):
        manifest["shards"][0]["content_sha256"] = "0" * 64

    edit_manifest(data, "val", other)
    (data / "train" / "shard-00000.npz.4711.tmp").write_bytes(b"left over")
    findings = run_guard(data).findings
    assert any("G4" in f and "val/shard-00000" in f and "content" in f for f in findings)
    assert any("G4" in f and "4711.tmp" in f for f in findings)


def test_build_from_an_uncommitted_tree_is_a_finding_unless_allowed(data):
    def dirty(manifest):
        manifest["shards"][1]["built"]["dirty"] = True

    def unknown(manifest):
        manifest["shards"][0]["built"]["commit"] = None

    edit_manifest(data, "val", dirty)
    edit_manifest(data, "train", unknown)
    r = run_guard(data)
    assert not r.ok
    assert any("G10" in f and "val" in f and "shard-00001" in f for f in r.findings)
    assert any("G10" in f and "train" in f and "shard-00000" in f for f in r.findings)
    r = run_guard(data, allow_uncommitted=True)
    assert r.ok and sum("G10" in n for n in r.notes) == 2
    assert r.summary["val"]["built"]["clean"] is False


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

    def infinite(arrays):
        arrays["states"][1, 2, 3] = np.inf

    def not_a_flag(arrays):
        arrays["states"][0, 0, 5] = 7.0

    rewrite(data, "train", "shard-00000.npz", nan)
    rewrite(data, "val", "shard-00001.npz", too_large)
    rewrite(data, "test_known", "shard-00000.npz", infinite)
    rewrite(data, "test_novel", "shard-00000.npz", not_a_flag)
    findings = run_guard(data).findings
    assert any("G6" in f and "train" in f and "not finite" in f for f in findings)
    assert any("G6" in f and "val" in f and "[-1, 1]" in f for f in findings)
    assert any("G6" in f and "test_known" in f and "not finite" in f for f in findings)
    assert any("G6" in f and "test_novel" in f and "off_road" in f for f in findings)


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


def test_summary_identifies_the_content_of_each_part(data):
    # The checksum of a manifest changes with the platform and the time of a build.
    # The checksum of the content must not, and it must change with the content.
    before = run_guard(data).summary["val"]
    entries = json.loads((data / "val" / "manifest.json").read_text())["shards"]
    joined = "".join(f"{e['name']} {e['content_sha256']}" + chr(10) for e in entries)
    assert before["content_sha256"] == hashlib.sha256(joined.encode()).hexdigest()

    def other_machine(manifest):
        manifest["numpy"] = "0.0"
        for entry in manifest["shards"]:
            entry["sha256"] = build.file_sha256(data / "val" / entry["name"])
            entry["built"]["platform"] = "elsewhere"

    edit_manifest(data, "val", other_machine)
    moved = run_guard(data).summary["val"]
    assert moved["manifest_sha256"] != before["manifest_sha256"]
    assert moved["content_sha256"] == before["content_sha256"]

    def one_bit(arrays):
        arrays["images"][1, 3, 0, 0, 0] ^= 1

    rewrite(data, "val", "shard-00001.npz", one_bit)
    assert run_guard(data).summary["val"]["content_sha256"] != before["content_sha256"]


def test_summary_gives_the_takeover_share_of_each_kind_of_driver(data):
    part = run_guard(data).summary["train"]
    shares = part["takeover_share_by_driver"]
    assert set(shares) == set(splits.DRIVER_MIX)
    files = sorted((data / "train").glob("shard-*.npz"))
    kinds = np.concatenate([np.load(p)["driver_kind"] for p in files])
    takeover = np.concatenate([np.load(p)["takeover"] for p in files])
    for kind, share in shares.items():
        mine = takeover[kinds == kind]
        assert share == (pytest.approx(mine.mean()) if mine.size else None)
    counts = {kind: int((kinds == kind).sum()) for kind in shares}
    weighted = sum(shares[kind] * n for kind, n in counts.items() if n) / len(kinds)
    assert weighted == pytest.approx(part["takeover_share"])


def test_command_line_reports_and_writes_the_summary(data, tmp_path, capsys):
    out = tmp_path / "cards" / "summary.json"
    assert guard.main(["--data", str(data), "--summary", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["ok"] is True and set(written["splits"]) == set(splits.SPLITS)
    # The summary says which code checked the data, where and when.
    checked = written["checked"]
    assert set(checked) == {
        "created_utc", "git_commit", "git_dirty", "platform", "python", "numpy",
    }
    assert checked["platform"] == platform.platform()
    assert checked["python"] == platform.python_version() and checked["numpy"] == np.__version__
    assert datetime.strptime(checked["created_utc"], "%Y-%m-%dT%H:%M:%SZ").year >= 2026
    (data / "val" / "shard-00001.npz").unlink()
    assert guard.main(["--data", str(data)]) == 1
    assert "G4" in capsys.readouterr().out
