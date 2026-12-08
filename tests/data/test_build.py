import collections
import json

import numpy as np
import pytest

from dwm.data import build, splits
from dwm.data.drivers import initial_conditions, make_driver, rollout
from dwm.sim.track import generate_track
from dwm.sim.world import World


def tiny(tmp_path, monkeypatch, n=4, workers=1):
    monkeypatch.setattr(splits, "SHARD_EPISODES", 2)
    monkeypatch.setattr(splits, "EPISODE_STEPS", 12)
    return build.build_split("val", tmp_path, episodes=n, workers=workers)


def test_shards_and_manifest(tmp_path, monkeypatch):
    m = json.loads(tiny(tmp_path, monkeypatch).read_text())
    assert m["split"] == "val" and m["episodes"] == 4 and len(m["shards"]) == 2
    assert len(m["sim_version_hash"]) == 64 and m["dataset_version"] == "v1"
    assert m["episode_steps"] == 12 and m["config"]["driver_mix"] == splits.DRIVER_MIX
    assert [s["name"] for s in m["shards"]] == ["shard-00000.npz", "shard-00001.npz"]
    assert all(s["episodes"] == 2 and len(s["sha256"]) == 64 for s in m["shards"])
    z = np.load(tmp_path / "val" / "shard-00000.npz")
    assert z["images"].shape == (2, 13, 64, 96, 3) and z["images"].dtype == np.uint8
    assert z["actions"].shape == (2, 12, 2) and z["states"].shape == (2, 13, 6)
    assert z["takeover"].shape == (2, 12) and z["valid"].shape == (2, 13)
    assert z["track_seed"].tolist() == [2_000_000, 2_000_001]
    assert set(z["driver_kind"].tolist()) <= set(splits.DRIVER_MIX)


def test_rebuild_is_identical(tmp_path, monkeypatch):
    a = json.loads(tiny(tmp_path / "a", monkeypatch).read_text())["shards"]
    b = json.loads(tiny(tmp_path / "b", monkeypatch).read_text())["shards"]
    assert [s["sha256"] for s in a] == [s["sha256"] for s in b]
    assert (tmp_path / "a" / "val" / "manifest.json").read_bytes() == (
        tmp_path / "b" / "val" / "manifest.json"
    ).read_bytes()


def test_interrupted_build_resumes(tmp_path, monkeypatch):  # review focus 4
    tiny(tmp_path, monkeypatch)
    d = tmp_path / "val"
    (d / "manifest.json").rename(d / "manifest.partial.json")
    keep = (d / "shard-00000.npz").stat().st_mtime_ns
    (d / "shard-00001.npz").unlink()
    tiny(tmp_path, monkeypatch)
    assert (d / "manifest.json").exists() and not (d / "manifest.partial.json").exists()
    assert (d / "shard-00000.npz").stat().st_mtime_ns == keep and (d / "shard-00001.npz").exists()


def test_damaged_shard_is_rebuilt(tmp_path, monkeypatch):
    before = json.loads(tiny(tmp_path, monkeypatch).read_text())
    p = tmp_path / "val" / "shard-00001.npz"
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 1
    p.write_bytes(bytes(raw))
    after = json.loads(tiny(tmp_path, monkeypatch).read_text())
    assert after == before
    assert build.file_sha256(p) == before["shards"][1]["sha256"]


def test_build_refuses_to_continue_a_different_dataset(tmp_path, monkeypatch):
    tiny(tmp_path, monkeypatch)
    with pytest.raises(build.BuildMismatchError, match="episodes"):
        tiny(tmp_path, monkeypatch, n=6)
    monkeypatch.setattr(build, "sim_version_hash", lambda: "0" * 64)
    with pytest.raises(build.BuildMismatchError, match="sim_version_hash"):
        tiny(tmp_path, monkeypatch)
    # Nothing was touched by the refused builds.
    assert json.loads((tmp_path / "val" / "manifest.json").read_text())["episodes"] == 4


def test_parallel_build_gives_the_same_files(tmp_path, monkeypatch):
    a = json.loads(tiny(tmp_path / "a", monkeypatch).read_text())["shards"]
    b = json.loads(tiny(tmp_path / "b", monkeypatch, workers=2).read_text())["shards"]
    assert a == b


def test_episode_in_shard_is_the_planned_rollout(tmp_path, monkeypatch):
    tiny(tmp_path, monkeypatch)
    z = np.load(tmp_path / "val" / "shard-00001.npz")
    plan = splits.episode_plan("val", 3)  # second episode of the second shard
    track = generate_track(plan.track_seed, splits.SPLITS["val"].rmin_range)
    rng = np.random.default_rng([*plan.rng_seed, 1])
    driver = make_driver(plan.driver_kind, rng)
    init = initial_conditions(plan.driver_kind, rng, track)
    e = rollout(World(track), driver, 12, init, np.random.default_rng([*plan.rng_seed, 2]))
    assert np.array_equal(z["images"][1], e.images) and np.array_equal(z["actions"][1], e.actions)
    assert np.array_equal(z["states"][1], e.states) and z["driver_kind"][1] == plan.driver_kind
    assert z["track_seed"][1] == plan.track_seed


def test_build_rejects_bad_requests(tmp_path):
    with pytest.raises(ValueError):
        build.build_split("holdout", tmp_path)
    with pytest.raises(ValueError):
        build.build_split("val", tmp_path, episodes=0)
    with pytest.raises(ValueError):
        build.build_split("val", tmp_path, episodes=splits.SPLITS["val"].n_episodes + 1)
    with pytest.raises(ValueError):
        build.build_split("val", tmp_path, episodes=1, workers=0)


def test_source_hash_ignores_line_endings_but_not_content(tmp_path):
    for name, newline in (("lf", b"\n"), ("crlf", b"\r\n")):
        root = tmp_path / name
        (root / "sim").mkdir(parents=True)
        (root / "sim" / "a.py").write_bytes(b"x = 1" + newline + b"y = 2" + newline)
        (root / "b.py").write_bytes(b"z = 3" + newline)
    names = ["sim/a.py", "b.py"]
    lf = build.hash_sources(tmp_path / "lf", names)
    assert lf == build.hash_sources(tmp_path / "crlf", names) and len(lf) == 64
    assert lf == build.hash_sources(tmp_path / "lf", reversed(names))
    (tmp_path / "crlf" / "b.py").write_bytes(b"z = 4\r\n")
    assert lf != build.hash_sources(tmp_path / "crlf", names)
    assert lf != build.hash_sources(tmp_path / "lf", ["sim/a.py"])


def test_sim_version_hash_covers_simulator_and_data_generation():
    names = build.hashed_sources()
    for needed in ("sim/track.py", "sim/vehicle.py", "sim/camera.py", "sim/world.py",
                   "sim/config.py", "data/drivers.py", "data/splits.py", "data/build.py"):
        assert needed in names
    assert build.sim_version_hash() == build.sim_version_hash()


def test_plan_follows_mix_and_uses_all_tracks():
    plans = [splits.episode_plan("train", i) for i in range(2000)]
    share = collections.Counter(p.driver_kind for p in plans)
    assert abs(share["pursuit"] / 2000 - 0.60) < 0.04
    assert abs(share["recovery"] / 2000 - 0.25) < 0.04
    assert {p.track_seed for p in plans} == set(splits.track_seeds("train"))
    assert splits.episode_plan("train", 7) == splits.episode_plan("train", 7)
    with pytest.raises(ValueError):
        splits.episode_plan("train", 2000)


def test_split_seeds_do_not_overlap():
    all_ = [set(splits.track_seeds(s)) for s in splits.SPLITS]
    assert sum(len(a) for a in all_) == len(set().union(*all_))
    assert sum(splits.DRIVER_MIX.values()) == pytest.approx(1.0)
