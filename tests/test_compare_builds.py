import shutil

import numpy as np
import pytest

from dwm.data import build
from dwm.runs import read_run_record
from tests.conftest import rewrite_shard
from tools import compare_builds


@pytest.fixture
def copy(tiny_dataset, tmp_path):
    """A second copy of the tiny dataset, as if it had been built somewhere else."""
    other = tmp_path / "other"
    shutil.copytree(tiny_dataset, other)
    return other


def test_equal_builds_have_no_difference(tiny_dataset, copy):
    r = compare_builds.compare_parts(tiny_dataset, copy, "val")
    assert r["same_code"] is True and r["episodes"] == 4
    assert set(r["fields"]) == set(build.EPISODE_FIELDS) | {"track_seed", "driver_kind"}
    for name, field in r["fields"].items():
        assert field["differing"] == 0 and field["episodes_touched"] == 0, name
    assert r["fields"]["states"]["of"] == 4 * 13 * 6
    assert r["fields"]["images"]["of"] == 4 * 13  # images are counted, not their bytes
    assert r["fields"]["states"]["max_abs_difference"] == 0.0
    assert r["fields"]["driver_kind"]["max_abs_difference"] is None


def test_differences_are_counted_per_field(tiny_dataset, copy):
    def change(arrays):
        arrays["states"][0, 3, 1] += 0.5
        arrays["states"][0, 4, 1] += 0.25
        arrays["actions"][1, 2, 0] = np.nextafter(arrays["actions"][1, 2, 0], np.float32(2.0))
        arrays["takeover"][1, 0] = ~arrays["takeover"][1, 0]
        pixel = arrays["images"][0, 5, 10, 20]
        arrays["images"][0, 5, 10, 20] = np.where(pixel >= 128, pixel - 7, pixel + 7)
        arrays["images"][0, 6, 0, 0, 1] ^= 1
        arrays["images"][0, 6, 0, 1, 1] ^= 1

    rewrite_shard(copy, "val", "shard-00000.npz", change)
    f = compare_builds.compare_parts(tiny_dataset, copy, "val")["fields"]
    assert f["states"]["differing"] == 2 and f["states"]["max_abs_difference"] == 0.5
    assert f["states"]["episodes_touched"] == 1
    assert f["actions"]["differing"] == 1 and 0.0 < f["actions"]["max_abs_difference"] < 1e-6
    assert f["takeover"]["differing"] == 1 and f["takeover"]["max_abs_difference"] is None
    assert f["images"]["differing"] == 2 and f["images"]["episodes_touched"] == 1
    assert f["images"]["max_pixels_per_image"] == 2
    assert f["images"]["max_channel_difference"] == 7
    assert f["valid"]["differing"] == 0 and f["curvature"]["differing"] == 0


def test_only_builds_of_the_same_part_are_compared(tiny_dataset, copy):
    def drop(arrays):
        for name in list(arrays):
            arrays[name] = arrays[name][:1]

    with pytest.raises(FileNotFoundError):
        compare_builds.compare_parts(tiny_dataset, copy / "nowhere", "val")
    rewrite_shard(copy, "val", "shard-00001.npz", drop)
    with pytest.raises(ValueError, match="shape"):
        compare_builds.compare_parts(tiny_dataset, copy, "val")


def test_command_line_writes_a_run_record(tiny_dataset, copy, tmp_path, capsys):
    out = tmp_path / "results"
    args = ["--a", str(tiny_dataset), "--b", str(copy), "--split", "val", "--out", str(out)]
    assert compare_builds.main(args) == 0
    (path,) = out.glob("build-comparison-*.json")
    record = read_run_record(path)
    manifest = build.file_sha256(tiny_dataset / "val" / "manifest.json")
    assert record["data_manifest_sha256"] == manifest
    assert record["config"]["manifest_sha256_b"] == manifest and record["config"]["split"] == "val"
    assert record["metrics"]["fields"]["images"]["differing"] == 0
    assert "images" in capsys.readouterr().out
