import json

import numpy as np
import pytest

from dwm.bench import baselines
from dwm.bench.baselines import copy_last_frame
from dwm.bench.metrics import psnr, psnr_per_image
from dwm.data import build
from dwm.runs import read_run_record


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
    with pytest.raises(FileNotFoundError):
        copy_last_frame(tiny_dataset / "nowhere", "val")


def test_command_line_writes_a_run_record(tiny_dataset, tmp_path, capsys):
    out = tmp_path / "results"
    args = ["--data", str(tiny_dataset), "--split", "val", "--out", str(out)]
    args += ["--horizons", "1", "5"]
    assert baselines.main(args) == 0
    (path,) = out.glob("baseline-copy-last-frame-*.json")
    record = read_run_record(path)
    manifest = tiny_dataset / "val" / "manifest.json"
    assert record["kind"] == "baseline-copy-last-frame"
    assert record["data_manifest_sha256"] == build.file_sha256(manifest)
    assert record["config"]["split"] == "val" and record["config"]["horizons"] == [1, 5]
    assert record["config"]["sim_version_hash"] == json.loads(manifest.read_text())[
        "sim_version_hash"
    ]
    assert set(record["metrics"]) == {"1", "5"} and record["metrics"]["1"]["n"] == 48
    assert str(path) in capsys.readouterr().out
